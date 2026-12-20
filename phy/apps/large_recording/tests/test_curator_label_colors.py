"""Pending SLAY suggestions take precedence over curator labels on both grid axes."""

import numpy as np
import pytest

from phy.apps.large_recording.views import SampledCorrelogramView
from phy.cluster._proposition_annotations import WHITE, proposition_label_color
from phy.cluster._propositions import decode_curation_mapping
from phy.gui import GUI

from . import test_adapter
from .test_adapter import make_controller

# Expected shades, independent of the production constants: #808080 and #595959.
MUA = (0x80 / 255, 0x80 / 255, 0x80 / 255, 1.0)
NOISE = (0x59 / 255, 0x59 / 255, 0x59 / 255, 1.0)


def _provider(ids, bin_size, window_size):
    n = len(ids)
    return np.ones((n, n, 5), dtype=np.int64), np.zeros((n, n))


def _label_colors(view):
    # Two labels per unit: the row edge, then the column edge.
    colors = np.asarray(view.text_visual._acc.color)
    np.testing.assert_allclose(colors[0::2], colors[1::2])
    return [tuple(c) for c in colors[0::2]]


def _catalog_view(gui, groups=None):
    catalog = decode_curation_mapping(
        {'format_version': '2', 'unit_ids': [1, 2, 3], 'merges': [{'unit_ids': [1, 2, 3]}]}
    )
    keys = tuple(p.key for p in catalog.propositions)
    view = SampledCorrelogramView(
        correlograms=_provider,
        proposition_context=lambda: (catalog, keys, keys),
        sample_rate=30000,
    )
    if groups is not None:
        view.cluster_group = groups.get
    return view


def test_pending_slay_colors_take_precedence_over_curator_labels(qtbot, tmp_path):
    groups = {1: 'noise', 2: None, 3: 'good', 4: 'mua'}
    gui = GUI(config_dir=tmp_path / 'config')
    qtbot.addWidget(gui)
    view = _catalog_view(gui, groups)
    try:
        view.attach(gui)
        with qtbot.waitExposed(gui):
            gui.show()
        view.on_select(cluster_ids=[1, 2, 3, 4, 6])
        assert view.text_visual._acc.text == [str(u) for u in (1, 2, 3, 4, 6) for _ in range(2)]
        # Units 1-3 are in a pending SLAY proposition: its color wins, even for
        # unit 1 labelled noise. Units outside it show the curator's label.
        slay = tuple(proposition_label_color(0))
        assert view._proposition_labels.annotations[2].color == proposition_label_color(0)
        assert np.allclose(_label_colors(view), [slay, slay, slay, MUA, WHITE])

        # The legend keeps the SLAY colors and explains the other IDs' colors.
        legend = view.proposition_legend
        assert 'SLAY IDs:' in legend.text()
        assert 'rgb(' in legend.text()
        assert 'grey: MUA/noise' in legend.text()
        assert 'take its color' in legend.toolTip()

        # Label-only refreshes read the current curator decision.
        groups[2] = 'mua'
        groups[4] = None
        groups[6] = 'noise'
        view.refresh_proposition_labels()
        assert np.allclose(_label_colors(view), [slay, slay, slay, WHITE, NOISE])
    finally:
        view.close()
        gui.close()


def test_rejected_slay_group_falls_back_to_curator_label_colors(qtbot, tmp_path):
    catalog = decode_curation_mapping(
        {'format_version': '2', 'unit_ids': [1, 2, 3], 'merges': [{'unit_ids': [1, 2, 3]}]}
    )
    (key,) = (p.key for p in catalog.propositions)
    state = {'catalog': catalog}
    calls = []

    def provider(ids, bin_size, window_size):
        calls.append(tuple(ids))
        return _provider(ids, bin_size, window_size)

    view = SampledCorrelogramView(
        correlograms=provider,
        proposition_context=lambda: (state['catalog'], (key,), (key,)),
        sample_rate=30000,
    )
    view.cluster_group = {1: 'mua', 2: 'noise'}.get
    gui = GUI(config_dir=tmp_path / 'config')
    qtbot.addWidget(gui)
    try:
        view.attach(gui)
        with qtbot.waitExposed(gui):
            gui.show()
        view.on_select(cluster_ids=[1, 2, 3])
        slay = tuple(proposition_label_color(0))
        assert np.allclose(_label_colors(view), [slay] * 3)

        # Once the group is rejected, every ID shows the curator's label: exact
        # MUA/noise greys and white, on both axes, without recomputing counts.
        n_calls = len(calls)
        state['catalog'] = catalog.reject(key)
        view.refresh_proposition_labels()
        assert len(calls) == n_calls
        assert np.allclose(_label_colors(view), [MUA, NOISE, WHITE])
        assert not view.proposition_legend.isVisible()
    finally:
        view.close()
        gui.close()


def test_standalone_view_keeps_proposition_colors_and_legend(qtbot, tmp_path):
    gui = GUI(config_dir=tmp_path / 'config')
    qtbot.addWidget(gui)
    view = _catalog_view(gui)
    try:
        view.attach(gui)
        with qtbot.waitExposed(gui):
            gui.show()
        view.on_select(cluster_ids=[1, 2, 6])
        slay = tuple(proposition_label_color(0))
        assert np.allclose(_label_colors(view), [slay, slay, WHITE])
        assert view.proposition_legend.text().startswith('SLAY IDs: ')
        assert 'rgb(' in view.proposition_legend.text()
        assert 'White IDs have no current pending' in view.proposition_legend.toolTip()
    finally:
        view.close()
        gui.close()


def test_view_without_propositions_keeps_white_labels(qtbot, tmp_path):
    gui = GUI(config_dir=tmp_path / 'config')
    qtbot.addWidget(gui)
    view = SampledCorrelogramView(correlograms=_provider, sample_rate=30000)
    try:
        view.attach(gui)
        with qtbot.waitExposed(gui):
            gui.show()
        view.on_select(cluster_ids=[3, 7])
        assert np.allclose(_label_colors(view), [WHITE, WHITE])
    finally:
        view.close()
        gui.close()


@pytest.mark.parametrize('with_propositions', [True, False])
def test_bounded_id_colors_respect_slay_priority_during_label_undo(
    qtbot, tmp_path, monkeypatch, with_propositions
):
    make_sorting = test_adapter.make_gui_sorting

    def unlabelled_sorting(path):
        # The shared fixture labels its units; start from an unlabelled sorting.
        params = make_sorting(path)
        (params.parent / 'cluster_group.tsv').write_text('cluster_id\tgroup\n')
        return params

    monkeypatch.setattr(test_adapter, 'make_gui_sorting', unlabelled_sorting)
    mapping = {'format_version': '2', 'unit_ids': [0, 1, 2], 'merges': [{'unit_ids': [0, 1, 2]}]}
    _, controller = make_controller(tmp_path, propositions=mapping if with_propositions else None)
    gui = controller.create_gui(default_views=['SampledCorrelogramView'], do_prompt_save=False)
    qtbot.addWidget(gui)
    supervisor = controller.supervisor
    try:
        with qtbot.waitExposed(gui):
            gui.show()
        view = gui.get_view('SampledCorrelogramView')
        assert callable(view.cluster_group)
        supervisor.select([0])
        supervisor.similarity_view.select([1, 2])
        supervisor.block()
        controller.wait_evidence_views()
        qtbot.waitUntil(lambda: set(view.displayed_cluster_ids) == {0, 1, 2})

        def colors():
            controller.wait_evidence_views()
            return dict(zip(view.cluster_ids, _label_colors(view)))

        # With pending SLAY membership, IDs keep their SLAY colors whatever the
        # curator's label; without it, they follow the label.
        annotations = view._proposition_labels.annotations
        if with_propositions:
            assert all(annotations[u].groups for u in (0, 1, 2))
            assert all(annotations[u].color != WHITE for u in (0, 1, 2))
        slay = {u: tuple(annotations[u].color) for u in (0, 1, 2)}

        def expected(u, label):
            return (
                slay[u] if with_propositions else {None: WHITE, 'noise': NOISE, 'mua': MUA}[label]
            )

        assert all(supervisor.cluster_meta.get('group', u) is None for u in (0, 1, 2))
        assert np.allclose(
            [colors()[u] for u in (0, 1, 2)], [expected(u, None) for u in (0, 1, 2)]
        )

        # Labelling redraws edge IDs without a manual refresh, and without a
        # correlogram replot: the label-only path alone must update them.
        replots = []
        monkeypatch.setattr(view, 'plot', lambda *args, **kwargs: replots.append(1))
        supervisor.label('group', 'noise', [1])
        supervisor.block()
        assert np.allclose(colors()[1], expected(1, 'noise'))
        supervisor.label('group', 'mua', [2])
        supervisor.block()
        assert np.allclose(colors()[2], expected(2, 'mua'))
        assert np.allclose(colors()[0], expected(0, None))

        # Undo and redo of a label redraw the edge IDs too.
        supervisor.undo()
        supervisor.block()
        assert supervisor.cluster_meta.get('group', 2) is None
        assert np.allclose(colors()[2], expected(2, None))
        assert np.allclose(colors()[1], expected(1, 'noise'))
        supervisor.redo()
        supervisor.block()
        assert np.allclose(colors()[2], expected(2, 'mua'))
    finally:
        gui.close()
        controller.close()
