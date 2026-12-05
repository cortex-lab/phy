"""Generation/configuration/close barriers and independently scheduled hits."""

from queue import Queue
from threading import Event

import pytest
from phylib.utils import Bunch

from phy.apps.large_recording import correlogram_service
from phy.apps.large_recording.correlogram_store import build_correlogram_store
from phy.apps.large_recording.curation import BoundedSession, project_assignments
from phy.apps.large_recording.tests.test_correlogram_storage import oracle
from phy.apps.large_recording.tests.test_refractory_engine import make_package
from phy.gui.tasks import heavy_io


def test_late_fast_delivery_cannot_revive_failed_integrity_check(qtbot, tmp_path):
    _, package = make_package(tmp_path)
    with BoundedSession(package) as session:
        service = correlogram_service.CorrelogramService(
            Bunch(dir_path=package, bounded_session=session)
        )
        try:
            service.request([0], bin_size=0.0002, window_size=0.1)
            service._timer.stop()
            service._cancel = cancel = Event()
            generation = service._generation
            service._completed((generation, cancel, False, {}, 'Payload changed'))
            message = service.message
            service._completed((generation, cancel, True, {(0, 0): {'status': 'full'}}, None))
            assert not service.results
            assert service.message == message
            assert 'Payload changed' in message
        finally:
            service.close()


def test_progress_delivery_coalesces_without_overriding_terminal(qtbot):
    delivery = correlogram_service._Delivery()
    cancel = Event()
    phase = 'computing full correlograms from timestamp rows; prepared counts unavailable'
    delivery.post(
        correlogram_service.CellDelivery(1, cancel, False, {}, terminal=False, phase=phase)
    )
    delivery.post(
        correlogram_service.CellDelivery(
            1, cancel, False, {(0, 0): {'status': 'full'}}, terminal=False
        )
    )
    packet = delivery.pending[False]
    assert packet.phase == phase
    assert packet.results == {(0, 0): {'status': 'full'}}
    assert not packet.terminal

    delivery.post(correlogram_service.CellDelivery(1, cancel, False, {}, terminal=True))
    packet = delivery.pending[False]
    assert packet.terminal
    assert packet.phase is None
    delivered = packet
    delivery.post(
        correlogram_service.CellDelivery(1, cancel, False, {}, terminal=False, phase=phase)
    )
    assert delivery.pending[False] is delivered


def test_progress_phase_is_generation_guarded_and_clears_on_terminal(qtbot, tmp_path, monkeypatch):
    _, package = make_package(tmp_path)
    workers = []

    class Worker:
        def __init__(self, *args):
            self.jobs, self.stopped = Queue(), False
            workers.append(self)

        def submit(self, job):
            self.jobs.put_nowait(job)

        def stop(self):
            self.stopped = True

    monkeypatch.setattr(correlogram_service, '_Worker', Worker)
    with BoundedSession(package) as session:
        service = correlogram_service.CorrelogramService(
            Bunch(dir_path=package, bounded_session=session)
        )
        try:
            config = {'bin_size': 0.0002, 'window_size': 0.1}
            service.request([0], **config)
            service._start()
            old_generation, _, _, old_cancel = workers[0].jobs.get_nowait()
            service.request([1], **config)
            service._start()
            generation, expressions, _, cancel = workers[0].jobs.get_nowait()
            assert generation != old_generation

            phase = 'computing full correlograms from timestamp rows; prepared counts unavailable'
            service._completed(
                correlogram_service.CellDelivery(
                    old_generation,
                    old_cancel,
                    False,
                    {},
                    terminal=False,
                    phase=phase,
                )
            )
            assert service.message == 'sampled / computing full'
            assert service.state == 'running'

            service._completed(
                correlogram_service.CellDelivery(
                    generation, cancel, False, {}, terminal=False, phase=phase
                )
            )
            assert service.message == phase
            assert service.state == 'running'

            service._completed(
                correlogram_service.CellDelivery(
                    generation,
                    cancel,
                    False,
                    {(1, 1): {'status': 'full'}},
                )
            )
            assert service.state == 'complete'
            assert service.message == ''
        finally:
            service.close()
            assert service.message == ''
            assert all(worker.stopped for worker in workers)


def test_terminal_fast_subset_keeps_pending_demand_phase(qtbot, tmp_path, monkeypatch):
    _, package = make_package(tmp_path)
    workers = []

    class Worker:
        def __init__(self, *args):
            self.jobs, self.stopped = Queue(), False
            workers.append(self)

        def submit(self, job):
            self.jobs.put_nowait(job)

        def stop(self):
            self.stopped = True

    monkeypatch.setattr(correlogram_service, '_Worker', Worker)
    with BoundedSession(package) as session:
        service = correlogram_service.CorrelogramService(
            Bunch(dir_path=package, bounded_session=session)
        )
        try:
            service.request([0, 1], bin_size=0.0002, window_size=0.1)
            service._start()
            generation, _, _, cancel = workers[0].jobs.get_nowait()
            phase = 'computing full correlograms from timestamp rows; prepared counts unavailable'
            service._completed(
                correlogram_service.CellDelivery(
                    generation, cancel, False, {}, terminal=False, phase=phase
                )
            )
            service._completed(
                correlogram_service.CellDelivery(
                    generation, cancel, True, {(0, 0): {'status': 'full'}}
                )
            )
            assert service.message == phase
            assert service.state == 'running'

            service._completed(
                correlogram_service.CellDelivery(
                    generation,
                    cancel,
                    True,
                    {
                        (0, 1): {'status': 'full'},
                        (1, 1): {'status': 'full'},
                    },
                )
            )
            assert service.state == 'complete'
            assert service.message == ''
        finally:
            service.close()


def test_stale_config_membership_coalescing_and_close(qtbot, tmp_path, monkeypatch):
    _, package = make_package(tmp_path)
    workers = []

    class Worker:
        def __init__(self, *args):
            self.jobs, self.stopped = Queue(), False
            workers.append(self)

        def submit(self, job):
            self.jobs.put_nowait(job)

        def stop(self):
            self.stopped = True

    monkeypatch.setattr(correlogram_service, '_Worker', Worker)
    with BoundedSession(package) as session:
        service = correlogram_service.CorrelogramService(
            Bunch(dir_path=package, bounded_session=session)
        )
        config = {'bin_size': 0.0002, 'window_size': 0.1}
        service.request([0], enabled=False, **config)
        service._start()
        assert not workers
        service.request([0], **config)
        service._start()
        first = workers[0].jobs.get_nowait()
        assert len(workers) == 2
        assert workers[1].jobs.qsize() == 1
        service.request([0], **config)
        assert not first[-1].is_set()
        service.request([0], dedup=False, **config)
        assert first[-1].is_set()
        service._completed((first[0], first[-1], True, {(0, 0): {'status': 'full'}}, None))
        assert not service.results
        service._start()
        second = workers[0].jobs.get_nowait()
        # A membership mutation is rejected even before the caller requests again.
        session.record_merge([0, 1], 100)
        service._completed((second[0], second[-1], False, {(0, 0): {'status': 'full'}}, None))
        assert not service.results
        service.request([100], **config)
        service._start()
        third = workers[0].jobs.get_nowait()
        service._completed((third[0], third[-1], True, {(100, 100): {'status': 'full'}}, None))
        assert service.results[100, 100]['status'] == 'full'
        service.request([], enabled=False, **config)
        assert third[-1].is_set()
        service.close()
        assert all(w.stopped for w in workers)
        service._completed((third[0], third[-1], False, {(100, 100): {'late': True}}, None))
        assert not service.results


def test_prepared_hits_bypass_heavy_io_lease_and_workers_close(qtbot, tmp_path):
    source, package = make_package(tmp_path)
    build_correlogram_store(package, neighbors=0, batch_size=2)
    source.rename(tmp_path / 'offline')
    with BoundedSession(package) as session:
        service = correlogram_service.CorrelogramService(
            Bunch(dir_path=package, bounded_session=session)
        )
        try:
            with heavy_io(lambda: None):
                service.request([0, 1], bin_size=0.0002, window_size=0.1)
                qtbot.waitUntil(lambda: (0, 0) in service.results, timeout=10000)
                assert service.results[0, 0]['status'] == 'full'
                assert service.results[1, 1]['status'] == 'full'
                assert (0, 1) not in service.results
            qtbot.waitUntil(lambda: (0, 1) in service.results, timeout=10000)
            assert service.results[0, 1]['status'] == 'unavailable'
        finally:
            service.close()
            qtbot.waitUntil(
                lambda: all(not w.thread.is_alive() for w in service._workers), timeout=10000
            )


def test_demand_evidence_policy_projection_bypasses_heavy_io_lease(qtbot, tmp_path, monkeypatch):
    import numpy as np

    source, package = make_package(tmp_path)
    ticks = np.load(source / 'spike_times.npy')
    labels = np.load(source / 'spike_clusters.npy')
    amplitudes = np.load(source / 'amplitudes.npy')
    with BoundedSession(package) as session:
        session.record_merge([0, 1], 100)
        session.record_threshold_split(
            100,
            [101, 102],
            {
                'attribute': 'amplitudes.npy',
                'operator': '<',
                'threshold': 0,
                'nonfinite': 'keep',
            },
        )
        units = [101, 102, 2]
        assignments = project_assignments(labels, session.events, {'amplitudes.npy': amplitudes})
        masks = {unit: assignments == unit for unit in units}
        service = correlogram_service.CorrelogramService(
            Bunch(dir_path=package, bounded_session=session)
        )
        try:
            service.request(units, bin_size=0.0002, window_size=0.1, dedup=False)
            qtbot.waitUntil(
                lambda: (
                    service.state == 'complete'
                    and len(service.results) == 6
                    and all(value['status'] == 'full' for value in service.results.values())
                    and bool(service._shared.get('evidence'))
                ),
                timeout=10000,
            )

            def no_batches(*args, **kwargs):
                pytest.fail('A warm fast-lane evidence projection read source batches')

            import phy.apps.large_recording.correlogram_engine as engine_module

            monkeypatch.setattr(engine_module, 'source_batches', no_batches)
            monkeypatch.setattr(engine_module, 'timestamp_batches', no_batches)
            for exclude_auto in (False, True):
                for exclude_cross in (False, True):
                    with heavy_io(lambda: None):
                        service.request(
                            units,
                            bin_size=0.0002,
                            window_size=0.1,
                            dedup=False,
                            exclude_auto=exclude_auto,
                            exclude_cross=exclude_cross,
                        )
                        qtbot.waitUntil(
                            lambda: (
                                service.state == 'complete'
                                and len(service.results) == 6
                                and all(
                                    value['status'] == 'full' for value in service.results.values()
                                )
                            ),
                            timeout=10000,
                        )
                        for (left, right), result in service.results.items():
                            assert result['status'] == 'full', result
                            cutoff = (
                                9 if (exclude_auto if left == right else exclude_cross) else None
                            )
                            np.testing.assert_array_equal(
                                result['counts'],
                                oracle(
                                    ticks,
                                    masks[left],
                                    masks[right],
                                    auto=left == right,
                                    cutoff=cutoff,
                                ),
                            )
        finally:
            # The demand lane can only wait on heavy_io; release it before stop.
            service.close()
            qtbot.waitUntil(
                lambda: all(not worker.thread.is_alive() for worker in service._workers),
                timeout=10000,
            )

            assert not service._shared.get('evidence')
            assert not service._shared.get('cache_order')
