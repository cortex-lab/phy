"""Test correlogram view."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import numpy as np
import pytest
from phylib.io.mock import artificial_correlograms
from phylib.utils import connect, emit, unconnect

from phy.plot.tests import mouse_click

from ..correlogram import CorrelogramView
from . import _stop_and_close

# ------------------------------------------------------------------------------
# Test correlogram view
# ------------------------------------------------------------------------------


def test_correlogram_view(qtbot, gui):
    def get_correlograms(cluster_ids, bin_size, window_size):
        return artificial_correlograms(len(cluster_ids), int(window_size / bin_size))

    def get_firing_rate(cluster_ids, bin_size):
        return 0.5 * np.ones((len(cluster_ids), len(cluster_ids)))

    v = CorrelogramView(
        correlograms=get_correlograms,
        firing_rate=get_firing_rate,
        sample_rate=100.0,
    )
    with qtbot.waitExposed(v.canvas):
        v.show()
    v.attach(gui)

    v.on_select(cluster_ids=[])
    v.on_select(cluster_ids=[0])
    v.on_select(cluster_ids=[0, 2, 3])
    v.on_select(cluster_ids=[0, 2])

    transferred = []

    @connect(sender=v)
    def on_request_correlogram_transfer(sender, cluster_id_a, cluster_id_b):
        transferred.append((cluster_id_a, cluster_id_b))

    cluster_ids = list(range(v.max_n_clusters))
    v.on_select(cluster_ids=cluster_ids)
    width, height = v.canvas.get_size()
    # Exercise every visual diagonal center, including the first/best cluster. The
    # entire matrix is scaled to leave room for labels, so unscaled hit-testing
    # would map outer cells to an adjacent index when many clusters are displayed.
    n = len(cluster_ids)
    sx, sy = v._display_scale.amount
    for k in range(n):
        x_ndc = sx * (-1 + (2 * k + 1) / n)
        y_ndc = sy * (+1 - (2 * k + 1) / n)
        mouse_click(
            qtbot,
            v.canvas,
            (0.5 * width * (x_ndc + 1), 0.5 * height * (1 - y_ndc)),
            button='Right',
        )
    # An off-diagonal click reports both axes; the application targets its row.
    first_x = 0.5 * (1 - sx * (1 - 1 / n))
    second_x = 0.5 * (1 - sx * (1 - 3 / n))
    first_y = 0.5 * (1 - sy * (1 - 1 / n))
    mouse_click(
        qtbot,
        v.canvas,
        (first_x * width, first_y * height),
        button='Right',
        modifiers=('Control',),
    )
    mouse_click(
        qtbot,
        v.canvas,
        (second_x * width, first_y * height),
        button='Right',
    )

    assert transferred == [(cluster_id, cluster_id) for cluster_id in cluster_ids] + [(0, 1)]
    unconnect(on_request_correlogram_transfer)

    v.toggle_normalization(True)
    v.toggle_labels(False)
    v.toggle_labels(True)

    v.set_bin(1)
    v.set_window(100)
    v.set_refractory_period(3)

    assert v.bin_size == 0.001
    assert v.window_size == 0.1
    assert v.refractory_period == 3e-3
    assert set(v.local_state_attrs) == {'bin_size', 'window_size', 'refractory_period'}

    v.increase()
    v.decrease()

    v.set_state(v.state)

    _stop_and_close(qtbot, v)


def test_correlogram_label_gutter_tracks_id_width_and_canvas_size():
    v = CorrelogramView(
        correlograms=lambda cluster_ids, bin_size, window_size: artificial_correlograms(
            len(cluster_ids), int(window_size / bin_size)
        ),
        sample_rate=100.0,
    )
    v.cluster_ids = [138, 144, 148]

    wide = v._display_scale_for_size(1000, 800)
    narrow = v._display_scale_for_size(400, 800)
    v.cluster_ids = [101234, 144, 148]
    long_id = v._display_scale_for_size(1000, 800)

    assert narrow[0] < wide[0]
    assert long_id[0] < wide[0]
    assert narrow[1] == wide[1] == long_id[1]
    v.canvas.close()


def test_correlogram_bounds_include_chance_line_with_empty_histogram(qtbot):
    baseline = np.array([[2.0, 4.0], [4.0, 6.0]])
    view = CorrelogramView(
        correlograms=lambda *args: np.zeros((2, 2, 5)),
        firing_rate=lambda *args: baseline,
        sample_rate=1000,
    )
    view.cluster_ids = [0, 1]
    try:
        bunches = view.get_clusters_data()
        np.testing.assert_array_equal([b.data_bounds[3] for b in bunches], baseline.ravel())
        view.uniform_normalization = True
        assert all(b.data_bounds[3] == 6 for b in view.get_clusters_data())
        view.plot()
        # One chance line plus two refractory markers in every subplot.
        assert view.line_visual._acc.pos.shape == (12, 4)
    finally:
        view.canvas.close()


def test_row_colors_are_computed_once_and_remain_independent(qtbot, monkeypatch):
    from phy.cluster.views import correlogram as module
    from phy.utils.color import add_alpha, selected_cluster_color

    view = CorrelogramView(correlograms=lambda *a: np.ones((3, 3, 5)), sample_rate=30000)
    view.cluster_ids = [1, 2, 3]
    view.cluster_color_index = lambda cluster, row: row
    original = module._override_hsv
    calls = []

    def override(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(module, '_override_hsv', override)
    try:
        bunches = view.get_clusters_data()
        assert len(calls) == 3
        for bunch in bunches:
            i, j = bunch.pair_index
            color = selected_cluster_color(i, 1)
            expected = color if i == j else add_alpha(original(color[:3], s=0.1, v=1))
            np.testing.assert_array_equal(bunch.color, expected)
        assert all(isinstance(b.color, tuple) for b in bunches)
        before = bunches[2].color
        bunches[1].color = (0, 0, 0, 0)
        np.testing.assert_array_equal(bunches[2].color, before)
    finally:
        view.canvas.close()


# ------------------------------------------------------------------------------
# Max units shown (grid size as a view setting)
# ------------------------------------------------------------------------------


def _get_correlograms(cluster_ids, bin_size, window_size):
    return artificial_correlograms(len(cluster_ids), int(window_size / bin_size))


class Supervisor:  # a sender allowed to drive the view's selection
    def __init__(self, color_indices=None):
        if color_indices is not None:
            self.selection_color_indices = color_indices


def _attached_view(qtbot, gui):
    v = CorrelogramView(correlograms=_get_correlograms, sample_rate=100.0)
    with qtbot.waitExposed(v.canvas):
        v.show()
    v.attach(gui)
    plotted = []
    on_select = v.on_select

    def recording_on_select(cluster_ids=None, **kwargs):
        plotted.append(list(cluster_ids or ()))
        return on_select(cluster_ids=cluster_ids, **kwargs)

    v.on_select = recording_on_select
    return v, plotted


def test_max_units_shown_menu_setting(qtbot, gui):
    v, plotted = _attached_view(qtbot, gui)
    assert v.max_n_clusters == 20
    assert 'set_max_units_shown' in v.actions._actions_dict

    v.on_select_threaded(Supervisor(), list(range(30)), gui=gui)
    assert list(v.cluster_ids) == list(range(20))
    # A new maximum applies at once to the units already selected, and is persisted.
    v.set_max_units_shown(25)
    assert list(v.cluster_ids) == list(range(25))
    assert v.state['max_n_clusters'] == 25
    v.set_max_units_shown('5')
    assert list(v.cluster_ids) == list(range(5))
    assert v.canvas.grid.shape == (5, 5)
    for bad in (0, 65, -1, float('nan'), float('inf'), 'many', None):
        with pytest.raises(ValueError):
            v.set_max_units_shown(bad)
    assert v.max_n_clusters == 5
    # An unchanged visible grid is not redrawn.
    n = len(plotted)
    v.set_max_units_shown(5)
    assert len(plotted) == n

    _stop_and_close(qtbot, v)


@pytest.mark.parametrize('n_units', [32, 64])
def test_max_units_shown_large_grids_and_bounded_retention(qtbot, gui, n_units):
    v, _ = _attached_view(qtbot, gui)
    # A selection far larger than the menu range retains at most 64 IDs.
    v.on_select_threaded(Supervisor(), list(range(10_000)), gui=gui, marker='m')
    ids, kwargs = v._full_selection
    assert ids == tuple(range(64)) and kwargs == {'marker': 'm'}
    v.set_max_units_shown(n_units)
    assert list(v.cluster_ids) == list(range(n_units))
    assert v.canvas.grid.shape == (n_units, n_units)
    assert v.correlogram_visual.n_vertices > 0
    v.set_max_units_shown(20)
    assert list(v.cluster_ids) == list(range(20))
    _stop_and_close(qtbot, v)


def test_max_units_shown_keeps_accepted_colors_without_retaining_sender(qtbot, gui):
    import gc
    import weakref
    from types import MappingProxyType

    v, _ = _attached_view(qtbot, gui)
    colors = MappingProxyType({k: 40 - k for k in range(30)})
    sender = Supervisor(colors)
    v.on_select_threaded(sender, list(range(30)), gui=gui)
    ref = weakref.ref(sender)
    # The Supervisor moves on (its mapping no longer covers these units).
    sender.selection_color_indices = MappingProxyType({})
    del sender
    gc.collect()
    assert ref() is None
    v.set_max_units_shown(30)
    assert list(v.cluster_ids) == list(range(30))
    assert v.cluster_color_index(29, 29) == 11
    _stop_and_close(qtbot, v)


def test_max_units_shown_ignores_empty_frozen_and_table_selections(qtbot, gui):
    class ClusterView:
        pass

    v, plotted = _attached_view(qtbot, gui)
    v.on_select_threaded(Supervisor(), list(range(30)), gui=gui)
    # Table views cannot drive the view, nor replace the retained selection.
    v.on_select_threaded(ClusterView(), [100, 101], gui=gui)
    assert v._full_selection[0] == tuple(range(30))

    # Frozen: newer selections are neither shown nor retained, and the
    # setting does not change the frozen units.
    v.toggle_auto_update(False)
    v.on_select_threaded(Supervisor(), list(range(50, 90)), gui=gui)
    n = len(plotted)
    v.set_max_units_shown(25)
    assert len(plotted) == n
    assert list(v.cluster_ids) == list(range(20))
    v.toggle_auto_update(True)
    v.set_max_units_shown(30)
    assert list(v.cluster_ids) == list(range(30))

    # An explicit empty selection forgets the retained units: no stale redraw.
    v.on_select_threaded(Supervisor(), [], gui=gui)
    assert v._full_selection is None
    n = len(plotted)
    v.set_max_units_shown(10)
    assert len(plotted) == n
    assert v.max_n_clusters == 10
    _stop_and_close(qtbot, v)


def test_max_units_shown_hidden_view_defers_redraw(qtbot, gui):
    v, plotted = _attached_view(qtbot, gui)
    v.on_select_threaded(Supervisor(), list(range(40)), gui=gui)
    v.dock.hide()
    qtbot.waitUntil(lambda: not v._dock_visible)
    n = len(plotted)
    v.set_max_units_shown(32)
    assert len(plotted) == n
    assert list(v.cluster_ids) == list(range(32))
    v.dock.show()
    qtbot.waitUntil(lambda: plotted[-1] == list(range(32)))
    assert v._pending_selection is None
    # The flushed (truncated) replay does not shrink the retained selection.
    assert v._full_selection[0] == tuple(range(40))
    _stop_and_close(qtbot, v)


def test_max_units_shown_state_roundtrip_and_close(qtbot, gui):
    v = CorrelogramView(correlograms=_get_correlograms, sample_rate=100.0)
    v.set_state({'max_n_clusters': 1000, 'bin_size': 2e-3})
    assert v.max_n_clusters == 20 and v.bin_size == 2e-3
    v.set_state({'max_n_clusters': None})
    assert v.max_n_clusters == 20
    v.set_state({'max_n_clusters': 48.0})
    assert v.max_n_clusters == 48 and isinstance(v.max_n_clusters, int)

    from phylib.utils import Bunch

    gui.state['CorrelogramView'] = Bunch(max_n_clusters=32)
    v.attach(gui)
    assert v.max_n_clusters == 32
    v.on_select_threaded(Supervisor(), list(range(40)), gui=gui)
    assert list(v.cluster_ids) == list(range(32))
    emit('close_view', v, gui)
    assert v._full_selection is None
    v.canvas.close()
