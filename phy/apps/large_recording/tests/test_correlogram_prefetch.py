"""Edit stars stay sparse, yield to selections and survive RAM eviction."""

from threading import Event

import pytest
from phylib.utils import Bunch

from phy.apps.large_recording import correlogram_service as module
from phy.apps.large_recording.correlogram_engine import CorrelogramEngine
from phy.apps.large_recording.correlogram_service import CorrelogramService
from phy.apps.large_recording.curation import BoundedSession
from phy.apps.large_recording.live_summaries import LiveSummaryEngine
from phy.apps.large_recording.tests.test_refractory_engine import make_package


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
