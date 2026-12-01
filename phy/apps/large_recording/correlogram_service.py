"""Selection-scoped trusted-hit and serialized demand lanes; Qt delivery only."""

from collections import OrderedDict
from concurrent.futures import CancelledError
from contextlib import nullcontext, suppress
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Lock, Thread

from phy.gui.qt import QObject, Qt, QTimer, pyqtSignal
from phy.gui.tasks import heavy_io

from .correlogram_engine import CorrelogramEngine
from .correlograms import CorrelogramGrid
from .live_summaries import LiveSummaryEngine, _check_cancel
from .source import hash_json


class _Delivery(QObject):
    finished = pyqtSignal(object)


class _Worker:
    """Each lane owns its reader/stream. Shared cache snapshots are immutable."""

    def __init__(self, path, source_dir, delivery, fast, shared):
        self.path, self.source_dir, self.delivery = path, source_dir, delivery
        self.fast, self.shared = fast, shared
        self.jobs, self.stopped = Queue(maxsize=1), Event()
        self.thread = Thread(target=self.run, daemon=True)
        self.thread.start()

    def submit(self, job):
        # Latest selection wins; queues cannot grow with mouse/keyboard events.
        with suppress(Empty):
            self.jobs.get_nowait()
        with suppress(Full):
            self.jobs.put_nowait(job)

    def stop(self):
        self.stopped.set()
        self.submit(None)

    def run(self):
        source = engine = None
        try:
            while not self.stopped.is_set():
                job = self.jobs.get()
                if job is None:
                    break
                generation, expressions, config, cancel = job
                results, error = {}, None

                def cancelled(cancel=cancel):
                    return cancel.is_set() or self.stopped.is_set()

                try:
                    if source is None:
                        source = LiveSummaryEngine(
                            self.path,
                            source_dir=self.source_dir,
                            batch_size=4096,
                            max_bytes=67108864,
                        )
                        engine = CorrelogramEngine(source)
                    with self.shared['lock']:
                        engine.results = OrderedDict(self.shared['cache'])
                    # The fast lane never waits for the recording-I/O lease.
                    with (
                        nullcontext() if self.fast else heavy_io(lambda: _check_cancel(cancelled))
                    ):
                        _check_cancel(cancelled)
                        grid = CorrelogramGrid(
                            source.manifest['sample_rate'],
                            config['bin_size'],
                            config['window_size'],
                        )
                        results = engine.resolve(
                            expressions,
                            grid,
                            dedup=config['dedup'],
                            cancel=cancelled,
                            prepared_only=self.fast,
                            **config['policy'],
                        )
                    _check_cancel(cancelled)
                    if not self.fast:
                        with self.shared['lock']:
                            self.shared['cache'] = OrderedDict(engine.results)
                except CancelledError:
                    continue
                except Exception as exc:
                    error = str(exc)
                if not cancelled():
                    self.delivery.finished.emit((generation, cancel, self.fast, results, error))
        finally:
            if source:
                source.close()


class CorrelogramService(QObject):
    """One coalesced generation, bounded queues/cache; no worker touches widgets.

    Trusted original/cache cells arrive independently of grouped demand work.
    Demand completion is grouped, not per-cell progressive.
    """

    changed = pyqtSignal()

    def __init__(self, controller):
        super().__init__()
        self.controller = controller
        self.results, self.message = {}, ''
        self._closed, self._generation = False, 0
        self._token = self._payload = self._cancel = None
        self._started_generation = None
        self._demand_done = False
        self._workers = []
        self._delivery = _Delivery()
        self._delivery.finished.connect(self._completed, Qt.QueuedConnection)
        self._shared = {'lock': Lock(), 'cache': OrderedDict()}
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._start)

    def request(
        self,
        ids,
        *,
        bin_size,
        window_size,
        dedup=True,
        enabled=True,
        exclusion_ms=0.3,
        exclude_auto=False,
        exclude_cross=False,
    ):
        if self._closed:
            return
        session = getattr(self.controller, 'bounded_session', None)
        expressions = session.membership_snapshot(tuple(ids)) if enabled and session else {}
        config = {
            'bin_size': bin_size,
            'window_size': window_size,
            'dedup': dedup,
            'policy': {
                'exclusion_ms': exclusion_ms,
                'exclude_auto': exclude_auto,
                'exclude_cross': exclude_cross,
            },
        }
        # Numeric IDs alone are never a membership identity. The session returns
        # immutable expression snapshots, including any inherited/history tokens.
        token = hash_json(
            {'ids': list(ids), 'expressions': expressions, 'config': config, 'enabled': enabled}
        )
        if token == self._token:
            return
        self._token = token
        self._generation += 1
        self._demand_done = False
        if self._cancel:
            self._cancel.set()
        self.results = {}
        self.message = 'sampled / computing full' if expressions else 'sampled'
        self._payload = expressions, config
        self._timer.start(0)

    def _start(self):
        if self._closed or not self._payload or not self._payload[0]:
            return
        if self._started_generation == self._generation:
            return
        self._started_generation = self._generation
        if not self._workers:
            summary = getattr(self.controller, '_live_summaries', None)
            self._workers = [
                _Worker(
                    Path(self.controller.dir_path),
                    getattr(summary, '_source_path', None),
                    self._delivery,
                    fast,
                    self._shared,
                )
                for fast in (True, False)
            ]
        self._cancel = Event()
        expressions, config = self._payload
        job = self._generation, expressions, config, self._cancel
        for worker in self._workers:
            worker.submit(job)

    def _completed(self, delivery):
        generation, cancel, fast, results, error = delivery
        if (
            self._closed
            or generation != self._generation
            or cancel is not self._cancel
            or cancel.is_set()
            or (fast and self._demand_done)
        ):
            return
        expressions, config = self._payload
        current = self.controller.bounded_session.membership_snapshot(tuple(expressions))
        if hash_json(current) != hash_json(expressions):
            self.request(
                tuple(expressions),
                **config['policy'],
                dedup=config['dedup'],
                bin_size=config['bin_size'],
                window_size=config['window_size'],
            )
            return
        # Late fast deliveries must never replace a newer demand cell.
        for pair, result in results.items():
            if pair not in self.results or not fast:
                self.results[pair] = result
        self._demand_done |= not fast
        if error and not fast:
            # Integrity failures invalidate even a preceding fast-lane delivery.
            self.results.clear()
        self.message = (
            f'sampled / full unavailable: {error}'
            if error
            else ('sampled / computing full' if not self._demand_done else '')
        )
        self.changed.emit()

    def close(self):
        self._closed = True
        self._timer.stop()
        if self._cancel:
            self._cancel.set()
        for worker in self._workers:
            worker.stop()
        self.results.clear()
        self._payload = None
        with self._shared['lock']:
            self._shared['cache'].clear()
