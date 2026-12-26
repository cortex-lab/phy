"""Bounded template rank caching, navigation, and GUI delivery regressions."""

from threading import Event, get_ident

import numpy as np
import pytest
from phylib.utils import connect, unconnect

from phy.apps.large_recording.similarity_service import TemplateMembershipCache
from phy.apps.large_recording.tests.test_adapter import make_controller
from phy.cluster.similarity import (
    combined_similarity,
    rank_template_selection,
    ranked_template_similarity,
    template_similarity_scores,
)


def reference_ranking(matrix, template_ids, live, seeds):
    return combined_similarity(
        seeds,
        lambda seed: ranked_template_similarity(matrix, template_ids, live, seed),
        live_ids=live,
        score_candidates=lambda seed, candidates: template_similarity_scores(
            matrix, template_ids, seed, candidates
        ),
    )


@pytest.mark.parametrize('seeds', [(3,), (3, 0, 7), (7, 0, 3)])
def test_cached_rank_preserves_top_100_union_and_exact_scores(seeds):
    rng = np.random.default_rng(1428)
    matrix = rng.integers(0, 100, size=(150, 150)).astype(np.float32)
    matrix[1, 0] = np.nan
    matrix[7, 3] = np.inf
    template_ids = {i: np.array([i]) for i in range(len(matrix))}
    template_ids[3] = np.array([1, 3])
    template_ids[7] = np.array([5, 7, 149])
    expected = reference_ranking(matrix, template_ids.__getitem__, template_ids, seeds)
    assert rank_template_selection(matrix, template_ids, seeds, lambda: None) == expected
    assert len(expected) < len(template_ids) - len(seeds)


def test_membership_cache_reuses_only_authoritative_live_arrays(qtbot, tmp_path):
    _, controller = make_controller(tmp_path)
    gui = controller.create_gui(default_views=[], do_prompt_save=False)
    supervisor = controller.supervisor
    try:
        supervisor.select([0, 1])
        supervisor.block()
        cache = supervisor._similarity_worker._cache

        def verify(expected_scans):
            supervisor.block()
            state = supervisor.selection.state
            live = supervisor.clustering.spikes_per_cluster
            expected = reference_ranking(
                controller.model.similar_templates,
                lambda unit: np.flatnonzero(controller.get_template_counts(unit)),
                sorted(live),
                state.merge_ids,
            )
            view = supervisor.similarity_view
            assert [
                (unit, view.get(unit)['similarity'], view.get(unit)['closest_to'])
                for unit in view.get_ids()
            ] == expected
            for unit, _, _ in expected:
                info = supervisor.get_cluster_info(unit)
                row = view.get(unit)
                assert {name: row[name] for name in ('ch', 'depth', 'group')} == {
                    name: info[name] for name in ('ch', 'depth', 'group')
                }
            assert cache.scans == expected_scans
            assert cache._entries.keys() == live.keys()
            assert all(
                identity() is live[unit] and not ids.flags.writeable
                for unit, (identity, ids) in cache._entries.items()
            )

        verify(4)
        supervisor.select([2])
        verify(4)
        supervisor.label('group', 'good', [1])
        verify(4)
        assert supervisor.similarity_view.get(1)['group'] == 'good'
        supervisor.merge([0, 1], to=100)
        verify(5)
        supervisor.undo()
        verify(7)
        supervisor.redo()
        verify(8)
        supervisor.restore_parents(100)
        verify(10)
        supervisor.undo()
        verify(11)
        supervisor.split_source_amplitude(100, 4)
        verify(13)
        supervisor.undo()
        verify(14)
        supervisor.redo()
        verify(16)
    finally:
        gui.close()
        controller.close()


def test_latest_rank_only_and_views_publish_while_pending(qtbot, tmp_path, monkeypatch):
    _, controller = make_controller(tmp_path)
    gui = controller.create_gui(default_views=[], do_prompt_save=False)
    supervisor = controller.supervisor
    started, release = Event(), Event()
    delivered, ranks = [], []
    gui_thread = get_ident()
    original = TemplateMembershipCache.rank

    def rank(cache, snapshot, seeds, cancelled):
        ranks.append((seeds, get_ident()))
        if seeds == (1,):
            started.set()
            assert release.wait(5)
            # Deliberately finish the obsolete rank despite its cancellation flag.
            return original(cache, snapshot, seeds, Event())
        return original(cache, snapshot, seeds, cancelled)

    monkeypatch.setattr(TemplateMembershipCache, 'rank', rank)

    @connect(event='select', sender=supervisor)
    def on_select(sender, ids, **kwargs):
        delivered.append(tuple(ids))

    try:
        supervisor.select([0])
        supervisor.block()
        assert supervisor.similarity_view.get_ids()

        supervisor.select([1])
        supervisor.cluster_view.debouncer.flush()
        qtbot.waitUntil(started.is_set)
        assert delivered[-1] == (1,)
        assert supervisor.similarity_view.get_ids() == []
        supervisor._on_action(supervisor.action_creator, 'select_first_similar')
        assert supervisor.selected == [1]

        supervisor.select([2])
        supervisor.cluster_view.debouncer.flush()
        supervisor.select([0, 2])
        supervisor.cluster_view.debouncer.flush()
        assert delivered[-2:] == [(2,), (0, 2)]
        assert supervisor.similarity_view.get_ids() == []
        supervisor.similarity_view.select([1])
        assert supervisor.selected == [0, 2]

        release.set()
        supervisor.block()
        assert supervisor.similarity_view.get_ids() == [1, 99]
        assert supervisor.similarity_view.get_selected_ids() == [1]
        assert supervisor.selected == [0, 2, 1]
        assert [seeds for seeds, _ in ranks] == [(0,), (1,), (0, 2)]
        assert all(thread != gui_thread for _, thread in ranks)
    finally:
        release.set()
        unconnect(on_select)
        gui.close()
        controller.close()


def test_metric_replacement_rejects_pending_builtin_and_runs_plugin_on_gui(
    qtbot, tmp_path, monkeypatch
):
    _, controller = make_controller(tmp_path)
    gui = controller.create_gui(default_views=[], do_prompt_save=False)
    supervisor = controller.supervisor
    started, release = Event(), Event()
    calls = []

    def rank(cache, snapshot, seeds, cancelled):
        started.set()
        assert release.wait(5)
        return [(2, 1.0, seeds[0])]

    def plugin(seed):
        calls.append((seed, get_ident()))
        return [(99, -0.5), (1, 0.9), (2, 0.95)]

    monkeypatch.setattr(TemplateMembershipCache, 'rank', rank)
    try:
        supervisor.select([0])
        supervisor.cluster_view.debouncer.flush()
        qtbot.waitUntil(started.is_set)
        supervisor.similarity = plugin
        release.set()
        supervisor.block()
        assert supervisor.similarity_view.get_ids() == []
        supervisor.select([2])
        supervisor.block()
        assert supervisor.similarity_view.get_ids() == [99, 1]
        assert calls == [(2, get_ident())]
        supervisor.select([0, 2])
        supervisor.block()
        assert supervisor.similarity_view.get_ids() == [1, 99]
        assert calls[1:] == [(0, get_ident()), (2, get_ident())]
    finally:
        release.set()
        gui.close()
        controller.close()


def test_builtin_ranking_respects_an_earlier_similarity_event_responder(qtbot, tmp_path):
    _, controller = make_controller(tmp_path)
    calls = []

    @connect(event='request_similar_clusters')
    def plugin(sender, seed):
        calls.append((seed, get_ident()))
        return [{'id': 99, 'similarity': 0.1}, {'id': 1, 'similarity': 0.9}]

    gui = controller.create_gui(default_views=[], do_prompt_save=False)
    supervisor = controller.supervisor
    try:
        supervisor.select([0])
        supervisor.block()
        assert supervisor.similarity_view.get_ids() == [99, 1]
        assert supervisor._similarity_worker is None
        assert calls == [(0, get_ident())]
    finally:
        unconnect(plugin)
        gui.close()
        controller.close()


def test_closing_gui_cancels_running_rank_without_publishing(qtbot, tmp_path, monkeypatch):
    _, controller = make_controller(tmp_path)
    gui = controller.create_gui(default_views=[], do_prompt_save=False)
    supervisor = controller.supervisor
    started, stopped = Event(), Event()

    def rank(cache, snapshot, seeds, cancelled):
        started.set()
        assert cancelled.wait(5)
        stopped.set()
        return [(2, 1.0, seeds[0])]

    monkeypatch.setattr(TemplateMembershipCache, 'rank', rank)
    try:
        supervisor.select([0])
        supervisor.cluster_view.debouncer.flush()
        qtbot.waitUntil(started.is_set)
        assert gui.close()
        assert stopped.is_set()
        assert supervisor._similarity_worker is None
        qtbot.wait(10)
        assert supervisor.similarity_view.get_ids() == []
    finally:
        gui.close()
        controller.close()


def test_builtin_projection_reuses_core_rows_and_recomputes_plugin_metrics(
    qtbot, tmp_path, monkeypatch
):
    _, controller = make_controller(tmp_path)
    gui = controller.create_gui(default_views=[], do_prompt_save=False)
    supervisor = controller.supervisor
    computed, plugin_calls = [], []
    get_cluster_info = supervisor.get_cluster_info

    def tracked_info(unit, *args, **kwargs):
        computed.append(unit)
        return get_cluster_info(unit, *args, **kwargs)

    def plugin_metric(unit):
        plugin_calls.append((unit, get_ident()))
        return unit + 42

    monkeypatch.setattr(supervisor, 'get_cluster_info', tracked_info)
    try:
        supervisor.select([0])
        supervisor.block()
        assert supervisor.similarity_view.get_ids() == [1, 2, 99]
        assert not computed

        monkeypatch.setitem(supervisor.cluster_metrics, 'depth', plugin_metric)
        supervisor.select([2])
        supervisor.block()
        assert computed == [0, 1, 99]
        assert plugin_calls == [(unit, get_ident()) for unit in computed]
        assert supervisor.similarity_view.get(99)['depth'] == 141
    finally:
        gui.close()
        controller.close()


def test_merge_cancel_restores_similarity_selection_sort_and_filter(qtbot, tmp_path):
    _, controller = make_controller(tmp_path)
    gui = controller.create_gui(default_views=[], do_prompt_save=False)
    supervisor = controller.supervisor
    view = supervisor.similarity_view
    try:
        supervisor.select([0])
        supervisor.block()
        view.sort_by('id', 'desc')
        view.filter('id != 99')
        view.select([1])
        supervisor.block()
        assert view.get_ids() == [2, 1]
        state = supervisor.selection.snapshot()
        context = supervisor._workflow_context()

        supervisor.toggle_merge_mode()
        supervisor.block()
        assert view.get_ids() == [2]
        view.sort_by('id', 'asc')
        view.filter('')
        supervisor.toggle_merge_mode()
        supervisor.block()
        assert supervisor.selection.state == state
        assert supervisor._workflow_context() == context
        assert view.get_ids() == [2, 1]
        assert view.get_selected_ids() == [1]
    finally:
        gui.close()
        controller.close()


def test_immediate_merge_settles_explicit_similarity_selection_before_preflight(qtbot, tmp_path):
    _, controller = make_controller(tmp_path)
    gui = controller.create_gui(default_views=[], do_prompt_save=False)
    supervisor = controller.supervisor
    try:
        supervisor.select([0])
        supervisor.similarity_view.select([2])
        assert supervisor._similarity_pending
        assert supervisor.selected == [0]

        result = supervisor.merge(to=100)
        assert result.added == [100]
        assert supervisor.session.events[-1]['parents'] == [0, 2]
        history = supervisor._global_history.current_item.selection_before
        assert history.cluster_ids == (0,)
        assert history.similar_ids == (2,)
    finally:
        gui.close()
        controller.close()
