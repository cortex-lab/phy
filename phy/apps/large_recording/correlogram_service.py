"""Selection-scoped trusted-hit and serialized demand lanes; Qt delivery only."""

from collections import OrderedDict
from concurrent.futures import CancelledError
from contextlib import nullcontext, suppress
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Lock, Thread

from phy.gui.qt import QObject, Qt, QTimer, pyqtSignal
from phy.gui.tasks import heavy_io

from .correlogram_engine import CorrelogramEngine
from .correlograms import CorrelogramGrid
from .live_summaries import LiveSummaryEngine, _check_cancel
from .source import hash_json


@dataclass(frozen=True)
class CellDelivery:
    generation: int
    cancel: object
    fast: bool
    results: dict
    error: str | None = None
    terminal: bool = True
    phase: str | None = None


_DEMAND_PHASES = {
    'computing full correlograms from timestamp rows; prepared counts unavailable',
    'computing full correlograms from original source; prepared counts unavailable',
}


class _Delivery(QObject):
    finished = pyqtSignal(object)
    wake = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.lock, self.pending, self.scheduled = Lock(), {}, False
        self.generation = -1
        self.wake.connect(self._drain, Qt.QueuedConnection)

    def post(self, packet):
        with self.lock:
            if packet.generation < self.generation:
                return
            if packet.generation > self.generation:
                self.pending.clear()
                self.generation = packet.generation
            old = self.pending.get(packet.fast)
            if old is not None:
                if old.error:
                    return
                if old.terminal and not packet.terminal:
                    return
                values = {} if packet.error else {**old.results, **packet.results}
                terminal = old.terminal or packet.terminal
                packet = CellDelivery(
                    packet.generation,
                    packet.cancel,
                    packet.fast,
                    values,
                    packet.error,
                    terminal,
                    None if terminal else (packet.phase or old.phase),
                )
            self.pending[packet.fast] = packet
            if self.scheduled:
                return
            self.scheduled = True
        with suppress(RuntimeError):
            self.wake.emit()

    def _drain(self):
        with self.lock:
            pending, self.pending = self.pending, {}
            self.scheduled = False
        for packet in pending.values():
            self.finished.emit(packet)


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

                def report_progress(stage, *args, generation=generation, cancel=cancel):
                    if not self.fast and stage in _DEMAND_PHASES and not cancelled():
                        self.delivery.post(
                            CellDelivery(
                                generation,
                                cancel,
                                False,
                                {},
                                terminal=False,
                                phase=stage,
                            )
                        )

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
                        engine.evidence = OrderedDict(self.shared.get('evidence', {}))
                        engine.cache_order = OrderedDict(self.shared.get('cache_order', {}))
                        engine.catalog = self.shared.get('catalog')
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
                            allow_incompatible=config.get('allow_incompatible', False),
                            progress=report_progress if not self.fast else None,
                            deliver=(
                                lambda cells, terminal, generation=generation, cancel=cancel: (
                                    self.delivery.post(
                                        CellDelivery(
                                            generation, cancel, self.fast, cells, terminal=terminal
                                        )
                                    )
                                )
                            )
                            if not self.fast
                            else None,
                            **config['policy'],
                        )
                    _check_cancel(cancelled)
                    with self.shared['lock']:
                        _check_cancel(cancelled)
                        self.shared['catalog'] = engine.catalog
                        if not self.fast:
                            self.shared['cache'] = OrderedDict(engine.results)
                            self.shared['evidence'] = OrderedDict(engine.evidence)
                            self.shared['cache_order'] = OrderedDict(engine.cache_order)
                except CancelledError:
                    continue
                except Exception as exc:
                    error = str(exc)
                if not cancelled():
                    self.delivery.post(CellDelivery(generation, cancel, self.fast, results, error))
        finally:
            if source:
                source.close()


class CorrelogramService(QObject):
    """One coalesced generation, bounded queues/cache; no worker touches widgets.

    Trusted original/cache cells arrive independently of grouped demand work.
    Disjoint indexed root cohorts publish independently after authentication.
    """

    changed = pyqtSignal()

    def __init__(self, controller):
        super().__init__()
        self.controller = controller
        self.results, self.message = {}, ''
        self._phase = None
        self._closed, self._generation = False, 0
        self._token = self._payload = self._cancel = None
        self._started_generation = None
        self.state = 'planned'
        self._cell_priorities = {}
        self._workers = []
        self._delivery = _Delivery()
        self._delivery.finished.connect(self._completed)
        self._shared = {'lock': Lock(), 'cache': OrderedDict()}
        self.prepared_grid = None
        from .correlogram_store import read_prepared_grid

        try:
            hint = read_prepared_grid(controller.dir_path, with_catalog=True, hint_only=True)
            if hint:
                self.prepared_grid, self._shared['catalog'] = hint
        except (OSError, ValueError, KeyError, TypeError):
            pass  # The worker reports invalid optional evidence; sampling stays usable.
        self._notification = QTimer(self)
        self._notification.setSingleShot(True)
        self._notification.timeout.connect(self.changed.emit)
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
        allow_incompatible=False,
    ):
        if self._closed:
            return
        session = getattr(self.controller, 'bounded_session', None)
        expressions = session.membership_snapshot(tuple(ids)) if enabled and session else {}
        config = {
            'bin_size': bin_size,
            'window_size': window_size,
            'dedup': dedup,
            'allow_incompatible': bool(allow_incompatible),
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
        self.state = 'planned'
        self._cell_priorities.clear()
        self._phase = None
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
        self.state = 'running'
        expressions, config = self._payload
        job = self._generation, expressions, config, self._cancel
        for worker in self._workers:
            worker.submit(job)

    def _completed(self, delivery):
        if isinstance(delivery, tuple):
            delivery = CellDelivery(*delivery)
        generation, cancel, fast, results, error = (
            delivery.generation,
            delivery.cancel,
            delivery.fast,
            delivery.results,
            delivery.error,
        )
        if (
            self._closed
            or generation != self._generation
            or cancel is not self._cancel
            or cancel.is_set()
            or self.state == 'failed'
            or (fast and self.state == 'complete')
        ):
            return
        if error or (delivery.terminal and not fast):
            self._phase = None
        elif delivery.phase in _DEMAND_PHASES:
            self._phase = delivery.phase
        expressions, config = self._payload
        current = self.controller.bounded_session.membership_snapshot(tuple(expressions))
        if hash_json(current) != hash_json(expressions):
            self.request(
                tuple(expressions),
                **config['policy'],
                dedup=config['dedup'],
                bin_size=config['bin_size'],
                window_size=config['window_size'],
                allow_incompatible=config.get('allow_incompatible', False),
            )
            return
        # Late fast deliveries must never replace a newer demand cell.
        for pair, result in results.items():
            priority = 1 if fast else 2
            if priority >= self._cell_priorities.get(pair, 0):
                self.results[pair] = result
                self._cell_priorities[pair] = priority
        if error:
            # Integrity failures invalidate even a preceding fast-lane delivery.
            self.results.clear()
            self.state = 'failed'
        elif (not fast and delivery.terminal) or len(self.results) == len(expressions) * (
            len(expressions) + 1
        ) // 2:
            self.state = 'complete'
        if self.state == 'complete':
            self._phase = None
        reasons = sorted({r.get('message', '') for r in self.results.values() if r.get('message')})
        self.message = (
            f'sampled / full unavailable: {error}'
            if error
            else (
                self._phase
                or (
                    '; '.join(reasons)
                    if reasons
                    else ('sampled / computing full' if self.state != 'complete' else '')
                )
            )
        )
        if delivery.terminal and not fast:
            self._notification.stop()
            self.changed.emit()
        elif not self._notification.isActive():
            self._notification.start(40)

    def close(self):
        self._closed = True
        self.state = 'cancelled'
        self._notification.stop()
        self._timer.stop()
        if self._cancel:
            self._cancel.set()
        for worker in self._workers:
            worker.stop()
        self.results.clear()
        self._phase = None
        self.message = ''
        self._payload = None
        with self._shared['lock']:
            self._shared['cache'].clear()
            self._shared.get('evidence', {}).clear()
            self._shared.get('cache_order', {}).clear()
            self._shared['catalog'] = None
