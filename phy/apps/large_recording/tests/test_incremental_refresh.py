"""Incremental table refresh in the bounded GUI equals a full rebuild."""

from phy.apps.large_recording.supervisor import _table_values_equal
from phy.apps.large_recording.tests.test_adapter import make_controller


def _views(supervisor):
    return [
        v
        for v in (supervisor.cluster_view, supervisor.similarity_view, supervisor.merge_view)
        if v is not None
    ]


def _assert_tables_match_full_rebuild(supervisor):
    live = set(int(c) for c in supervisor.clustering.cluster_ids)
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
        lambda: service._running is None and not service._pending and not service._timer.isActive(),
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


def test_unit_merged_during_its_parts_job_settles(qtbot, tmp_path):
    _, controller = make_controller(tmp_path)
    gui = controller.create_gui(default_views=['UnitStabilityView'], do_prompt_save=False)
    supervisor = controller.supervisor
    service = controller._live_summaries
    try:
        _settle(qtbot, service)
        selected, remainder = supervisor.split_source_amplitude(0, 4).added
        qtbot.waitUntil(lambda: service._running is not None, timeout=10000)
        # Merge a split child while the job computing it is still running: the
        # merged unit becomes available from its parts, without its own job.
        merged = supervisor.merge([selected, 1]).added[0]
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
        assert set(calls) == set(int(c) for c in supervisor.clustering.cluster_ids)
    finally:
        gui.close()
        controller.close()
