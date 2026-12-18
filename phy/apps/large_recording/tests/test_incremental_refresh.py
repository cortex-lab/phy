"""Incremental table refresh in the bounded GUI equals a full rebuild."""

import threading

from phy.apps.large_recording.live_summaries import LiveSummaryEngine
from phy.apps.large_recording.supervisor import _table_values_equal
from phy.apps.large_recording.tests.test_adapter import make_controller


def _views(supervisor):
    return [
        v
        for v in (supervisor.cluster_view, supervisor.similarity_view, supervisor.merge_view)
        if v is not None
    ]


def _assert_tables_match_full_rebuild(supervisor):
    live = {int(c) for c in supervisor.clustering.cluster_ids}
    for view in _views(supervisor):
        for row in view.iter_rows():
            assert row['id'] in live
            expected = supervisor.get_cluster_info(row['id'])
            for key, value in expected.items():
                assert key in row and _table_values_equal(row[key], value), (
                    view.name,
                    row['id'],
                    key,
                    row.get(key),
                    value,
                )


def _settle(qtbot, service):
    qtbot.waitUntil(
        lambda: (
            service._running is None and not service._pending and not service._timer.isActive()
        ),
        timeout=10000,
    )


def _count_rebuilds(supervisor, monkeypatch):
    calls = []
    original = type(supervisor).get_cluster_info

    def counted(self, cluster_id, *args, **kwargs):
        calls.append(cluster_id)
        return original(self, cluster_id, *args, **kwargs)

    monkeypatch.setattr(type(supervisor), 'get_cluster_info', counted)
    return calls


def _gate_summary_jobs(monkeypatch):
    """Hold worker jobs in ``LiveSummaryEngine.resolve`` until released."""
    started, release, published = threading.Event(), threading.Event(), threading.Event()
    resolve = LiveSummaryEngine.resolve

    def gated(self, *args, **kwargs):
        started.set()
        if not release.wait(10):
            raise TimeoutError('summary job was never released')
        try:
            return resolve(self, *args, **kwargs)
        finally:
            published.set()

    monkeypatch.setattr(LiveSummaryEngine, 'resolve', gated)
    return started, release, published


def test_unit_merged_during_its_parts_job_settles(qtbot, tmp_path, monkeypatch):
    _, controller = make_controller(tmp_path)
    gui = controller.create_gui(default_views=['UnitStabilityView'], do_prompt_save=False)
    supervisor = controller.supervisor
    service = controller._live_summaries
    release = threading.Event()
    try:
        _settle(qtbot, service)
        started, release, _ = _gate_summary_jobs(monkeypatch)
        selected, remainder = supervisor.split_source_amplitude(0, 4).added
        qtbot.waitUntil(started.is_set, timeout=10000)
        # Merge a split child while the job computing it is still running: the
        # merged unit becomes available from its parts, without its own job.
        assert service._running is not None
        merged = supervisor.merge([selected, 1]).added[0]
        assert service._running is not None
        release.set()
        _settle(qtbot, service)
        assert controller.get_full_count(merged) is not None
        row = supervisor.cluster_view.get(merged)
        assert row['full_count'] == controller.get_full_count(merged)
        assert row['evidence'] == 'sampled windows'
        _assert_tables_match_full_rebuild(supervisor)

        supervisor.undo()
        _settle(qtbot, service)
        _assert_tables_match_full_rebuild(supervisor)
        supervisor.redo()
        _settle(qtbot, service)
        _assert_tables_match_full_rebuild(supervisor)
        supervisor.label('group', 'good', [remainder])
        _settle(qtbot, service)
        _assert_tables_match_full_rebuild(supervisor)
    finally:
        release.set()
        gui.close()
        controller.close()


def test_summary_published_while_a_row_is_built_keeps_cells_consistent(
    qtbot, tmp_path, monkeypatch
):
    _, controller = make_controller(tmp_path)
    gui = controller.create_gui(default_views=['UnitStabilityView'], do_prompt_save=False)
    supervisor = controller.supervisor
    service = controller._live_summaries
    release = threading.Event()
    try:
        _settle(qtbot, service)
        started, release, published = _gate_summary_jobs(monkeypatch)
        selected, remainder = supervisor.split_source_amplitude(0, 4).added
        qtbot.waitUntil(started.is_set, timeout=10000)
        assert controller.get_full_count(remainder) is None

        # The merge rebuilds every row. While the remainder's row is built, its
        # first summary read misses; the held job then publishes the remainder's
        # summary to the real disk cache before the row's next summary read.
        total_count = service.total_count
        reads = []

        def interleaved(cluster_id):
            value = total_count(cluster_id)
            if cluster_id == remainder and not release.is_set():
                reads.append(value)
                release.set()
                assert published.wait(10)
            return value

        monkeypatch.setattr(service, 'total_count', interleaved)
        supervisor.merge([selected, 1])
        assert reads == [None] and release.is_set()

        full_count = controller.get_full_count(remainder)
        assert full_count is not None
        row = supervisor.cluster_view.get(remainder)
        assert row['full_count'] == full_count
        assert row['fr'] == controller.get_mean_firing_rate(remainder)
        assert row['evidence'] == 'sampled windows'
        _settle(qtbot, service)
        _assert_tables_match_full_rebuild(supervisor)
    finally:
        release.set()
        gui.close()
        controller.close()


def test_summary_change_skips_settled_rows(qtbot, tmp_path, monkeypatch):
    _, controller = make_controller(tmp_path)
    gui = controller.create_gui(default_views=['UnitStabilityView'], do_prompt_save=False)
    supervisor = controller.supervisor
    service = controller._live_summaries
    try:
        _settle(qtbot, service)
        assert all(row['full_count'] is not None for row in supervisor.cluster_view.iter_rows())
        calls = _count_rebuilds(supervisor, monkeypatch)
        service.changed.emit()
        assert calls == []
        _assert_tables_match_full_rebuild(supervisor)
    finally:
        gui.close()
        controller.close()


def test_custom_metric_forces_a_full_rebuild(qtbot, tmp_path, monkeypatch):
    _, controller = make_controller(tmp_path)
    gui = controller.create_gui(default_views=['UnitStabilityView'], do_prompt_save=False)
    supervisor = controller.supervisor
    service = controller._live_summaries
    try:
        _settle(qtbot, service)
        supervisor.cluster_metrics['custom'] = lambda cluster_id: 1
        calls = _count_rebuilds(supervisor, monkeypatch)
        service.changed.emit()
        assert set(calls) == {int(c) for c in supervisor.clustering.cluster_ids}
    finally:
        gui.close()
        controller.close()


def test_stability_view_replots_only_for_pending_shown_units(qtbot, tmp_path, monkeypatch):
    from matplotlib.collections import PolyCollection
    from phylib.utils import emit

    _, controller = make_controller(tmp_path)
    gui = controller.create_gui(default_views=['UnitStabilityView'], do_prompt_save=False)
    supervisor = controller.supervisor
    service = controller._live_summaries
    view = gui.get_view('UnitStabilityView')
    try:
        _settle(qtbot, service)
        view._dock_visible = True
        view.on_select([1])
        assert not view._selected_summaries[1].pending
        # Evidence windows and gaps are drawn as collections, not one patch each.
        assert any(
            isinstance(c, PolyCollection) for ax in view.canvas.iter_ax() for c in ax.collections
        )
        plots = []
        monkeypatch.setattr(view, 'plot', lambda *a, **k: plots.append(1))
        emit('bounded_summary_changed', supervisor)
        assert plots == []

        monkeypatch.undo()
        service.suspend()
        children = supervisor.split_source_amplitude(0, 4).added
        view.on_select(list(children))
        assert view._selected_summaries[children[0]].pending
        plots.clear()
        monkeypatch.setattr(view, 'plot', lambda *a, **k: plots.append(1))
        # Progress on shown pending units rewrites their status lines only.
        monkeypatch.setattr(controller, 'get_summary_status', lambda c: 'recomputing: 50%')
        emit('bounded_summary_changed', supervisor)
        assert plots == []
        artist, _, lines = view._pending_notes
        assert set(lines) == set(children)
        assert artist.get_text().count('recomputing: 50%') == len(children)
        monkeypatch.undo()
        service.resume()
        qtbot.waitUntil(lambda: controller.get_full_count(children[0]) is not None, timeout=10000)
        _settle(qtbot, service)
        assert all(not view.get_data(c).pending for c in children)
    finally:
        gui.close()
        controller.close()
