"""Edit stars stay sparse, yield to selections and survive RAM eviction."""

from queue import Queue
from threading import Event, Lock, Thread, current_thread

import pytest
from phylib.utils import Bunch

from phy.apps.large_recording import correlogram_engine as engine_module
from phy.apps.large_recording import correlogram_service as module
from phy.apps.large_recording.correlogram_engine import CorrelogramEngine
from phy.apps.large_recording.correlogram_service import CorrelogramService, _Worker
from phy.apps.large_recording.curation import BoundedSession
from phy.apps.large_recording.live_summaries import LiveSummaryEngine
from phy.apps.large_recording.tests.test_refractory_engine import make_package
from phy.gui.tasks import heavy_io


def controller(package, session):
    return Bunch(
        dir_path=package,
        bounded_session=session,
        similarity='current',
        similarity_functions={
            'current': lambda u: [
                (other, 1.0) for other in session.membership_snapshot() if other != u
            ]
        },
    )


def test_retry_cannot_replace_newer_job_during_submission():
    drained, resume, retried = Event(), Event(), Event()

    class PausedQueue(Queue):
        def get_nowait(self):
            value = super().get_nowait()
            drained.set()
            assert resume.wait(5)
            return value

    worker = object.__new__(_Worker)
    worker.jobs, worker.stopped, worker._queue_lock = PausedQueue(1), Event(), Lock()
    old, new = (0, {}, {}, Event()), (1, {}, {}, Event())
    worker.jobs.put_nowait(old)
    submitter = Thread(target=worker.submit, args=(new,))
    submitter.start()
    assert drained.wait(5)

    def retry():
        worker._retry(old)
        retried.set()

    retry_thread = Thread(target=retry)
    retry_thread.start()
    try:
        assert not retried.wait(0.05)
    finally:
        resume.set()
        submitter.join(5)
        retry_thread.join(5)
    assert not submitter.is_alive() and not retry_thread.is_alive()
    assert worker.jobs.get_nowait() is new
    worker.stop()
    worker._retry(old)
    assert worker.jobs.get_nowait() is None


def test_other_views_foreground_io_preempts_and_resumes_prefetch(qtbot, tmp_path, monkeypatch):
    _, package = make_package(tmp_path)
    background_started, foreground_entered, release_foreground = Event(), Event(), Event()
    passes, errors = [], []
    original = engine_module.source_batches
    with BoundedSession(package) as session:
        service = CorrelogramService(controller(package, session))

        def batches(source, expressions, cancel=None, *args, **kwargs):
            background = (
                service._prefetch_worker is not None
                and current_thread() is service._prefetch_worker.thread
            )
            if background:
                passes.append(1)
            for batch in original(source, expressions, cancel, *args, **kwargs):
                if background and len(passes) == 1:
                    background_started.set()
                    while not cancel():
                        release_foreground.wait(0.01)
                    engine_module._check_cancel(cancel)
                yield batch

        def foreground():
            try:
                # This is the ordinary permit used by stability/RP task workers,
                # with no request or signal from this CorrelogramService.
                with heavy_io(lambda: None):
                    foreground_entered.set()
                    assert release_foreground.wait(10)
            except BaseException as error:
                errors.append(error)

        thread = Thread(target=foreground)
        monkeypatch.setattr(engine_module, 'source_batches', batches)
        try:
            service.request([0], bin_size=0.0002, window_size=0.1, dedup=False)
            qtbot.waitUntil(lambda: service.state in ('complete', 'failed'), timeout=15000)
            assert service.state == 'complete', service.message
            session.record_merge([0, 1], 100)
            service.memberships_changed()
            qtbot.waitUntil(background_started.is_set, timeout=15000)
            thread.start()
            qtbot.waitUntil(foreground_entered.is_set, timeout=5000)
            assert len(passes) == 1  # Interrupted work waits, without spinning.
            release_foreground.set()
            thread.join(5)
            qtbot.waitUntil(lambda: service._active_prefetch_payload is None, timeout=15000)
            assert not errors
            assert len(passes) == 2
            assert service._shared['session_cache'].used_bytes > 0
        finally:
            release_foreground.set()
            service.close()
            if thread.ident is not None:
                thread.join(5)


def test_prefetch_star_planning_and_foreground_preemption(qtbot, tmp_path, monkeypatch):
    jobs = []

    class Worker:
        def __init__(self, *args, **kwargs):
            pass

        def submit(self, job):
            jobs.append(job)

        def stop(self):
            pass

    monkeypatch.setattr(module, '_Worker', Worker)
    expressions = {u: {'kind': 'source', 'unit': u} for u in range(55)}
    session = Bunch(
        membership_snapshot=lambda ids=None: {
            u: e for u, e in expressions.items() if ids is None or u in ids
        }
    )
    service = CorrelogramService(controller(tmp_path, session))
    try:
        service.request([0], bin_size=0.0002, window_size=0.1, dedup=False)
        service._timer.stop()
        service.state = 'complete'
        expressions[100] = {'kind': 'union', 'parts': [expressions.pop(0), expressions.pop(1)]}
        service.memberships_changed()
        pending = service._prefetch_payload
        assert len(pending[1]['pairs']) == 51
        assert all(100 in pair for pair in pending[1]['pairs'])
        # A second independent edit must retain the first active anchor.
        expressions[101] = {'kind': 'union', 'parts': [expressions.pop(2), expressions.pop(3)]}
        service.memberships_changed()
        pending = service._prefetch_payload
        assert set(pending[1]['anchors']) == {100, 101}
        assert (100, 100) in pending[1]['pairs']
        assert (101, 101) in pending[1]['pairs']
        assert all(u not in (0, 1, 2, 3) for pair in pending[1]['pairs'] for u in pair)
        service.state = 'planned'
        service._start_prefetch()
        assert not jobs
        service.state = 'complete'
        service._start_prefetch()
        assert len(jobs) == 1
        token = service._prefetch_cancel
        service.request([100], bin_size=0.0002, window_size=0.1, dedup=False)
        service._timer.stop()
        assert token.is_set()
        assert service._prefetch_payload == pending
        service._prefetch_finished((token, None))
        assert service._prefetch_payload == pending
        service.state = 'complete'
        service._start_prefetch()
        assert len(jobs) == 2
        assert service._prefetch_cancel is not token
        service._prefetch_finished((token, 'stale failure'))
        assert 'stale failure' not in service.message
        active = service._prefetch_cancel
        service.request(
            [100], bin_size=0.0002, window_size=0.1, enabled=False, prefetch_enabled=True
        )
        service._timer.stop()
        assert not active.is_set()  # Hidden dock does not cancel edit work.
        assert service.state == 'complete'
        expressions[102] = {'kind': 'union', 'parts': [expressions.pop(4), expressions.pop(5)]}
        service.memberships_changed()
        assert 102 in service._prefetch_payload[1]['anchors']
        service.request(
            [100], bin_size=0.0002, window_size=0.1, enabled=False, prefetch_enabled=False
        )
        service._timer.stop()
        assert active.is_set()  # Explicitly disabling full mode stops prefetch.
    finally:
        service.close()


def test_real_prefetch_survives_ram_eviction_without_source_reads(qtbot, tmp_path, monkeypatch):
    _, package = make_package(tmp_path)
    with BoundedSession(package) as session:
        service = CorrelogramService(controller(package, session))
        try:
            service.request([0], bin_size=0.0002, window_size=0.1, dedup=False)
            qtbot.waitUntil(lambda: service.state == 'complete', timeout=15000)
            session.record_merge([0, 1], 100)
            service.memberships_changed()
            qtbot.waitUntil(lambda: service._prefetch_cancel is not None, timeout=15000)
            qtbot.waitUntil(lambda: service._active_prefetch_payload is None, timeout=15000)
            cache = service._shared['session_cache']
            assert 'unavailable' not in service.message, service.message
            assert cache.used_bytes > 0
            with LiveSummaryEngine(package, batch_size=3) as reader:
                engine = CorrelogramEngine(reader)
                engine.session_cache = cache
                reader._open = lambda *a, **k: pytest.fail(
                    'A retained star must not read spike rows'
                )
                result = engine.resolve(
                    session.membership_snapshot([100, 2]),
                    dedup=False,
                    pairs=[(100, 100), (2, 100)],
                    prepared_only=True,
                )
                assert len(result) == 2, (
                    service.message,
                    list(cache._entries),
                    list(service._shared.get('evidence', {})),
                    reader.binding_digest,
                )
                assert all(
                    r['status'] == 'full' and r['firing_rate'] is not None for r in result.values()
                )
                assert engine.evidence
                engine.evidence.clear()
                engine.cache_order.clear()
                again = engine.resolve(
                    session.membership_snapshot([100, 2]),
                    dedup=False,
                    pairs=[(100, 100), (2, 100)],
                    prepared_only=True,
                    exclude_auto=True,
                    exclude_cross=True,
                )
                assert all(r['status'] == 'full' for r in again.values())
        finally:
            service.close()


def test_quota_and_stale_background_notifications(qtbot, tmp_path):
    session = Bunch(membership_snapshot=lambda ids=None: {})
    service = CorrelogramService(controller(tmp_path, session))
    token = Event()
    try:
        service._prefetch_cancel = token
        cache = service._shared['session_cache']
        cache._full = True
        service._prefetch_finished((token, None))
        assert 'prefetch paused' in service.message
        service.close()
        service._prefetch_finished((token, 'late close'))
        assert service.message == ''
    finally:
        service.close()


def test_resume_discards_units_merged_while_full_mode_was_off(qtbot, tmp_path, monkeypatch):
    jobs = []

    class Worker:
        def __init__(self, *args, **kwargs):
            pass

        def submit(self, job):
            jobs.append(job)

        def stop(self):
            pass

    monkeypatch.setattr(module, '_Worker', Worker)
    expressions = {u: {'kind': 'source', 'unit': u} for u in range(3)}
    session = Bunch(
        membership_snapshot=lambda ids=None: {
            u: e for u, e in expressions.items() if ids is None or u in ids
        }
    )
    service = CorrelogramService(controller(tmp_path, session))
    try:
        service.request([0], bin_size=0.0002, window_size=0.1)
        service._timer.stop()
        expressions[100] = {'kind': 'union', 'parts': [expressions.pop(0), expressions.pop(1)]}
        service.memberships_changed()
        service.state = 'complete'
        service._start_prefetch()
        assert len(jobs) == 1
        service.request([100], bin_size=0.0002, window_size=0.1, enabled=False)
        service._timer.stop()
        expressions[101] = {'kind': 'union', 'parts': [expressions.pop(100), expressions.pop(2)]}
        service.memberships_changed()
        assert not service._pending_anchors
        service.request([101], bin_size=0.0002, window_size=0.1)
        service._timer.stop()
        service.state = 'complete'
        service._start_prefetch()
        assert len(jobs) == 1
        assert service._prefetch_payload is None
    finally:
        service.close()


def _service_with_ranking(monkeypatch, calls, units=range(8)):
    expressions = {u: {'kind': 'source', 'unit': u} for u in units}
    session = Bunch(
        membership_snapshot=lambda ids=None: {
            u: e for u, e in expressions.items() if ids is None or u in ids
        }
    )

    def ranking(unit):
        calls.append(unit)
        return [(u, 1.0 / (1 + abs(u - unit))) for u in sorted(expressions) if u != unit]

    ctl = Bunch(
        dir_path='.',
        bounded_session=session,
        similarity='current',
        similarity_functions={'current': ranking},
    )
    monkeypatch.setattr(
        module, '_Worker', lambda *a, **k: Bunch(submit=lambda j: None, stop=lambda: None)
    )
    return CorrelogramService(ctl), expressions


def test_planner_ranks_each_anchor_once_per_membership(qtbot, monkeypatch):
    """Planning runs on the GUI thread after every action: re-ranking is cached."""
    calls = []
    service, expressions = _service_with_ranking(monkeypatch, calls)
    try:
        service._pending_anchors = {u: expressions[u] for u in (1, 2)}
        current = {u: e for u, e in expressions.items()}
        for _ in range(5):
            service._plan_prefetch(current, {}, schedule=False)
        assert sorted(calls) == [1, 2]
        assert service._plan_stats['hits'] == 2 and service._plan_stats['ranked'] == 0
        # A changed membership is ranked again; the old entry stays harmless.
        merged = {'kind': 'union', 'parts': [expressions[1], expressions[3]]}
        service._pending_anchors = {1: merged}
        current[1] = merged
        service._plan_prefetch(current, {}, schedule=False)
        assert sorted(calls) == [1, 1, 2]
        assert service._prefetch_payload is not None
    finally:
        service.close()


def test_planner_ranking_cache_is_bounded(qtbot, monkeypatch):
    calls = []
    service, expressions = _service_with_ranking(monkeypatch, calls)
    monkeypatch.setattr(module, 'RANKING_CACHE_MAX', 3)
    try:
        ranking = service.controller.similarity_functions['current']
        for u in range(6):
            service._ranked_neighbours(u, expressions[u], ranking)
        assert len(service._ranking_cache) == 3
        service._ranked_neighbours(0, expressions[0], ranking)  # evicted: ranked again
        assert calls.count(0) == 2
    finally:
        service.close()


def test_planner_time_and_monitor_lifetime_are_traced(qtbot, tmp_path, monkeypatch):
    import json

    from phy.apps.large_recording import perf_trace

    monkeypatch.setenv(perf_trace.TRACE_ENV, '1')
    perf_trace.stop_trace()
    trace = perf_trace.start_trace(tmp_path)
    users = perf_trace._monitor['users']
    calls = []
    service, expressions = _service_with_ranking(monkeypatch, calls)
    try:
        assert perf_trace._monitor['users'] == users + 1
        service._pending_anchors = {1: expressions[1]}
        service._plan_prefetch(dict(expressions), {}, schedule=False)
    finally:
        service.close()
        perf_trace.stop_trace()
    assert perf_trace._monitor['users'] == users
    assert service._ranking_cache == {}
    plans = [json.loads(x) for x in trace.read_text().splitlines()]
    plans = [e for e in plans if e['type'] == 'plan']
    assert plans and plans[0]['ranked'] == 1 and plans[0]['pending'] == 1


def test_no_activity_monitor_without_tracing(qtbot, monkeypatch):
    from phy.apps.large_recording import perf_trace

    monkeypatch.delenv(perf_trace.TRACE_ENV, raising=False)
    users = perf_trace._monitor['users']
    service, _ = _service_with_ranking(monkeypatch, [])
    try:
        assert perf_trace._monitor['users'] == users  # No event filter for ordinary users.
    finally:
        service.close()


def test_planner_budget_ranks_few_anchors_and_skips_dead_neighbours(qtbot, monkeypatch):
    calls = []
    units = range(400)
    service, expressions = _service_with_ranking(monkeypatch, calls, units)
    try:
        service._pending_anchors = {u: expressions[u] for u in range(0, 200, 2)}
        current = dict(expressions)
        del current[1]  # A dead neighbour never enters a star.
        service._plan_prefetch(current, {}, schedule=False)
        anchors = service._prefetch_payload[1]['anchors']
        assert len(anchors) <= module.PREFETCH_MAX_PAIRS // 51 + 1
        assert len(calls) <= len(anchors) + 1  # At most the overflowing anchor is extra.
        assert all(1 not in pair for pair in service._prefetch_payload[1]['pairs'])
        service._plan_prefetch(current, {}, schedule=False)
        assert service._plan_stats['ranked'] <= 1  # The overflow anchor was cached.
    finally:
        service.close()


def _background_service(monkeypatch, n_units=6):
    """A service whose controller uses the built-in template similarity."""
    import numpy as np

    spike_templates = np.repeat(np.arange(n_units), 5)
    similar = np.eye(n_units)
    for u in range(n_units - 1):
        similar[u, u + 1] = similar[u + 1, u] = 0.5
    rows = {u: np.flatnonzero(spike_templates == u) for u in range(n_units)}
    clustering = Bunch(
        spikes_per_cluster=rows,
        cluster_ids=list(rows),
        membership_snapshot=lambda ids=None: {u: rows[u] for u in (ids or rows)},
    )
    expressions = {u: {'kind': 'source', 'unit': u} for u in rows}
    session = Bunch(
        membership_snapshot=lambda ids=None: {
            u: e for u, e in expressions.items() if ids is None or u in ids
        }
    )
    sync_calls = []
    ctl = Bunch(
        dir_path='.',
        bounded_session=session,
        similarity='template',
        similarity_functions={'template': lambda u: sync_calls.append(u) or []},
        supervisor=Bunch(clustering=clustering, _uses_background_similarity=lambda: True),
        model=Bunch(spike_templates=spike_templates, similar_templates=similar),
    )
    monkeypatch.setattr(
        module, '_Worker', lambda *a, **k: Bunch(submit=lambda j: None, stop=lambda: None)
    )
    return CorrelogramService(ctl), expressions, sync_calls


def test_planner_ranks_new_anchors_off_the_gui_thread(qtbot, monkeypatch):
    service, expressions, sync_calls = _background_service(monkeypatch)
    try:
        service._payload = ({}, {})
        service._prefetch_enabled = True
        service._pending_anchors = {2: expressions[2]}
        current = dict(expressions)
        service._plan_prefetch(current, {}, schedule=False)
        # The GUI thread neither ranked nor planned the anchor: it was requested.
        assert not sync_calls and service._prefetch_payload is None
        assert service._plan_stats['deferred'] == 1 and len(service._ranking_inflight) == 1
        qtbot.waitUntil(lambda: service._prefetch_payload is not None, timeout=5000)
        pairs = service._prefetch_payload[1]['pairs']
        assert (2, 2) in pairs and (1, 2) in pairs and (2, 3) in pairs  # Neighbours of 2.
        assert not sync_calls and not service._ranking_inflight
        service._plan_prefetch(current, {}, schedule=False)  # Cached now: no new request.
        assert service._plan_stats['deferred'] == 0 and service._plan_stats['hits'] == 1
    finally:
        service.close()


def test_plugin_similarity_keeps_the_synchronous_ranking(qtbot, monkeypatch):
    service, expressions, sync_calls = _background_service(monkeypatch)
    service.controller.supervisor._uses_background_similarity = lambda: False
    try:
        service._pending_anchors = {2: expressions[2]}
        service._plan_prefetch(dict(expressions), {}, schedule=False)
        assert sync_calls == [2] and service._ranker is None
    finally:
        service.close()


def test_closing_the_service_discards_ranking_requests(qtbot, monkeypatch):
    service, expressions, _ = _background_service(monkeypatch)
    try:
        service._payload = ({}, {})
        service._prefetch_enabled = True
        service._pending_anchors = {2: expressions[2]}
        service._plan_prefetch(dict(expressions), {}, schedule=False)
        service.close()  # Closing cancels the request: nothing is delivered or stored.
        qtbot.wait(100)
        assert service._ranking_cache == {} and service._ranker is None
    finally:
        service.close()


def test_cancelled_job_does_not_strand_a_replanned_job(qtbot, monkeypatch):
    """Rankings arriving before the cancelled job's packet must still start the new plan."""
    service, expressions, _ = _background_service(monkeypatch)
    try:
        service._payload = ({}, {})
        service._prefetch_enabled = True
        cancel = module.Event()
        service._prefetch_cancel = cancel
        service._active_prefetch_payload = ({}, {'anchors': []})
        cancel.set()
        service._pending_anchors = {2: expressions[2]}
        service._plan_prefetch(dict(expressions), {}, schedule=False)
        qtbot.waitUntil(lambda: service._prefetch_payload is not None, timeout=5000)
        service._prefetch_timer.stop()
        assert not service._prefetch_timer.isActive()  # The cancelled job blocked scheduling.
        service._prefetch_finished((cancel, None))
        assert service._prefetch_timer.isActive()  # Its packet now starts the replanned job.
    finally:
        service.close()


def test_overlapping_ranking_requests_keep_their_own_results(qtbot, monkeypatch):
    service, expressions, _ = _background_service(monkeypatch)
    try:
        ranker = service._prefetch_ranker()
        service._ranking_inflight = {'a': 1, 'b': 3}
        service._rankings_ready(({'a': 1}, {'a': [2]}))
        assert service._ranking_inflight == {'b': 3}  # B is still running.
        service._rankings_ready(({'b': 3}, {'b': [2, 4]}))
        assert service._ranking_cache == {'a': [2], 'b': [2, 4]}
        service._ranking_inflight = {'c': 5}
        service._rankings_ready(({'c': 5}, None))  # A failed request frees its keys.
        assert not service._ranking_inflight and ranker is service._ranker
    finally:
        service.close()


def test_failing_seed_is_planned_alone_and_more_than_one_batch_drains(qtbot, monkeypatch):
    service, expressions, _ = _background_service(monkeypatch)
    monkeypatch.setattr(module, 'MAX_SEEDS_PER_REQUEST', 2)
    try:
        ranker = service._prefetch_ranker()
        real = ranker._cache.rank
        monkeypatch.setattr(
            ranker._cache,
            'rank',
            lambda snap, seeds, cancelled: (
                (_ for _ in ()).throw(RuntimeError('boom'))
                if seeds == [1]
                else real(snap, seeds, cancelled)
            ),
        )
        service._payload = ({}, {})
        service._prefetch_enabled = True
        service._pending_anchors = {u: expressions[u] for u in (1, 2, 3, 4)}
        service._plan_prefetch(dict(expressions), {}, schedule=False)
        qtbot.waitUntil(lambda: len(service._ranking_cache) == 4, timeout=5000)
        assert not service._ranking_inflight
        assert service._prefetch_payload[1]['anchors']  # Planned once ranked.
    finally:
        service.close()
