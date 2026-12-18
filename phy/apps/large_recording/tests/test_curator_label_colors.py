"""Correlogram edge IDs reflect the curator's own labels in the bounded GUI."""

import numpy as np
import pytest

from phy.apps.large_recording.views import SampledCorrelogramView
from phy.cluster._proposition_annotations import WHITE, proposition_label_color
from phy.cluster._propositions import decode_curation_mapping
from phy.gui import GUI

from . import test_adapter
from .test_adapter import make_controller

MUA = SampledCorrelogramView._CURATOR_GROUP_LABEL_COLORS['mua']
NOISE = SampledCorrelogramView._CURATOR_GROUP_LABEL_COLORS['noise']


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


def test_curator_group_overrides_proposition_colors(qtbot, tmp_path):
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
        # Unit 2 is unlabelled with a pending SLAY proposition: still white.
        assert view._proposition_labels.annotations[2].color == proposition_label_color(0)
        assert np.allclose(_label_colors(view), [NOISE, WHITE, WHITE, MUA, WHITE])

        # The legend lists pending groups uncolored and explains ID colors.
        legend = view.proposition_legend
        assert 'SLAY pending:' in legend.text()
        assert 'rgb(' not in legend.text()
        assert 'grey: MUA/noise' in legend.text()
        assert 'ID colors show your own labels' in legend.toolTip()
        assert 'White IDs have no current pending' not in legend.toolTip()

        # Label-only refreshes read the current curator decision.
        groups[2] = 'mua'
        groups[1] = None
        view.refresh_proposition_labels()
        assert np.allclose(_label_colors(view), [WHITE, MUA, WHITE, MUA, WHITE])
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
def test_bounded_unlabelled_ids_white_and_follow_label_undo(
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

        # Pending SLAY membership is known, yet unlabelled IDs are white.
        annotations = view._proposition_labels.annotations
        if with_propositions:
            assert all(annotations[u].groups for u in (0, 1, 2))
            assert all(annotations[u].color != WHITE for u in (0, 1, 2))
        assert all(supervisor.cluster_meta.get('group', u) is None for u in (0, 1, 2))
        assert np.allclose([colors()[u] for u in (0, 1, 2)], [WHITE] * 3)

        # Labelling redraws edge IDs without a manual refresh, and without a
        # correlogram replot: the label-only path alone must update them.
        replots = []
        monkeypatch.setattr(view, 'plot', lambda *args, **kwargs: replots.append(1))
        supervisor.label('group', 'noise', [1])
        supervisor.block()
        assert np.allclose(colors()[1], NOISE)
        supervisor.label('group', 'mua', [2])
        supervisor.block()
        assert np.allclose(colors()[2], MUA)
        assert np.allclose(colors()[0], WHITE)

        # Undo and redo of a label redraw the edge IDs too.
        supervisor.undo()
        supervisor.block()
        assert supervisor.cluster_meta.get('group', 2) is None
        assert np.allclose(colors()[2], WHITE)
        assert np.allclose(colors()[1], NOISE)
        supervisor.redo()
        supervisor.block()
        assert np.allclose(colors()[2], MUA)
    finally:
        gui.close()
        controller.close()
