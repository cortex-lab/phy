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
