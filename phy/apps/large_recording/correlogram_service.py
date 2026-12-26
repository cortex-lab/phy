"""Selection-scoped trusted-hit and serialized demand lanes; Qt delivery only."""

import time
from collections import OrderedDict
from concurrent.futures import CancelledError
from contextlib import nullcontext, suppress
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Lock, Thread

from phy.gui.qt import QObject, Qt, QTimer, pyqtSignal
from phy.gui.tasks import heavy_io

from . import perf_trace
from .correlogram_engine import CorrelogramEngine
from .correlograms import CorrelogramGrid
from .live_summaries import LiveSummaryEngine, _check_cancel
from .prefetch_ranking import MAX_SEEDS_PER_REQUEST, PrefetchRanker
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


# A foreground lease or a new selection restarts an unfinished prefetch job from
# scratch, so smaller edit-star jobs publish (and keep their work) sooner.
PREFETCH_MAX_PAIRS = 256
RANKING_CACHE_MAX = 4096

_DEMAND_PHASES = {
    'computing full correlograms from timestamp rows; prepared counts unavailable',
    'computing full correlograms from original source; prepared counts unavailable',
}


class _Delivery(QObject):
    finished = pyqtSignal(object)
    prefetch_finished = pyqtSignal(object)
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

    def __init__(self, path, source_dir, delivery, fast, shared, prefetch=False):
        self.path, self.source_dir, self.delivery = path, source_dir, delivery
        self.fast, self.shared = fast, shared
        self.prefetch = prefetch
        self.jobs, self.stopped = Queue(maxsize=1), Event()
        self._queue_lock = Lock()
        self.thread = Thread(target=self.run, daemon=True)
        self.thread.start()

    def submit(self, job):
        # Latest selection wins; queues cannot grow with mouse/keyboard events.
        with self._queue_lock:
            with suppress(Empty):
                self.jobs.get_nowait()
            with suppress(Full):
                self.jobs.put_nowait(job)

    def _retry(self, job):
        # A foreground lease may interrupt a still-current background job.
        # Never replace a newer submission, including the stop sentinel.
        with self._queue_lock:
            if self.stopped.is_set() or job[3].is_set():
                return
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
                preempted = None
                lease_state = {'preempted': None}

                def own_cancelled(cancel=cancel):
                    return cancel.is_set() or self.stopped.is_set()

                def cancelled(cancel=cancel, lease_state=lease_state):
                    interrupted = lease_state['preempted']
                    return own_cancelled(cancel) or (
                        self.prefetch and interrupted is not None and interrupted.is_set()
                    )

                def report_progress(stage, *args, generation=generation, cancel=cancel):
                    if (
                        not self.fast
                        and not self.prefetch
                        and stage in _DEMAND_PHASES
                        and not cancelled()
                    ):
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

                lane = 'prefetch' if self.prefetch else ('fast' if self.fast else 'demand')
                with (
                    perf_trace.job(
                        lane,
                        units=len(expressions),
                        pairs=len(config.get('pairs') or ()),
                        anchors=len(config.get('anchors') or ()),
                    ) as record,
                ):
                    try:
                        if source is None:
                            source = LiveSummaryEngine(
                                self.path,
                                source_dir=self.source_dir,
                                batch_size=4096,
                                max_bytes=67108864,
                            )
                            engine = CorrelogramEngine(source)
                            engine.session_cache = self.shared.get('session_cache')
                            engine.persistent_cache = self.shared.get('persistent_cache')
                        with self.shared['lock']:
                            engine.results = OrderedDict(self.shared['cache'])
                            engine.evidence = OrderedDict(self.shared.get('evidence', {}))
                            engine.cache_order = OrderedDict(self.shared.get('cache_order', {}))
                            engine.catalog = self.shared.get('catalog')
                        # The fast lane never waits for the recording-I/O lease.
                        lease = (
                            nullcontext()
                            if self.fast
                            else (
                                heavy_io(lambda: _check_cancel(own_cancelled), background=True)
                                if self.prefetch
                                else heavy_io(lambda: _check_cancel(own_cancelled))
                            )
                        )
                        with lease as preempted:
                            lease_state['preempted'] = preempted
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
                                pairs=config.get('pairs'),
                                progress=report_progress if not self.fast else None,
                                deliver=(
                                    lambda cells, terminal, generation=generation, cancel=cancel: (
                                        self.delivery.post(
                                            CellDelivery(
                                                generation,
                                                cancel,
                                                self.fast,
                                                cells,
                                                terminal=terminal,
                                            )
                                        )
                                    )
                                )
                                if not self.fast and not self.prefetch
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
                        if (
                            self.prefetch
                            and not own_cancelled()
                            and preempted is not None
                            and preempted.is_set()
                        ):
                            record['outcome'] = 'preempted'
                            self._retry(job)
                            continue
                        record['outcome'] = 'cancelled'
                        if self.prefetch:
                            self.delivery.prefetch_finished.emit((cancel, None))
                        continue
                    except Exception as exc:
                        error = str(exc)
                    record['outcome'] = 'error' if error else 'done'
                    record['path'] = getattr(engine, 'last_path', None)
                    if not cancelled() and not self.prefetch:
                        self.delivery.post(
                            CellDelivery(generation, cancel, self.fast, results, error)
                        )
                    elif self.prefetch:
                        self.delivery.prefetch_finished.emit((cancel, error))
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
        self.fast_pending = False
        self._cell_priorities = {}
        self._workers = []
        self._delivery = _Delivery()
        self._delivery.finished.connect(self._completed)
        self._delivery.prefetch_finished.connect(self._prefetch_finished)
        self._shared = {'lock': Lock(), 'cache': OrderedDict()}
        from .correlogram_session_cache import PersistentEvidenceCache, SessionEvidenceCache

        self._shared['session_cache'] = SessionEvidenceCache()
        # Next to the round, like .phy/live-summary-cache; created on first use.
        self._shared['persistent_cache'] = PersistentEvidenceCache(controller.dir_path)
        self._prefetch_worker = None
        self._prefetch_cancel = None
        self._prefetch_payload = None
        self._active_prefetch_payload = None
        self._pending_anchors = {}
        self._prefetch_enabled = False
        session = getattr(controller, 'bounded_session', None)
        self._known_memberships = session.membership_snapshot() if session else {}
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
        self._ranking_cache = {}
        self._ranker = None
        self._ranking_inflight = {}
        self._ranking_missing = {}
        self._plan_stats = {'hits': 0, 'ranked': 0, 'rank_s': 0.0, 'deferred': 0}
        self._prefetch_timer = QTimer(self)
        self._prefetch_timer.setSingleShot(True)
        self._prefetch_timer.timeout.connect(self._start_prefetch)
        # GUI heartbeat and last input, for the opt-in performance trace.
        # Only while tracing: the monitor adds an event filter to every Qt event.
        traced = perf_trace.start_trace(controller.dir_path) is not None
        self._monitoring = traced and perf_trace.acquire_monitor()

    def memberships_changed(self):
        """Coalesce edit stars using current GUI similarity and memberships."""
        session = getattr(self.controller, 'bounded_session', None)
        if self._closed or session is None:
            return
        current = session.membership_snapshot()
        changed = [u for u, e in current.items() if self._known_memberships.get(u) != e]
        self._known_memberships = current
        self._pending_anchors = {
            u: e for u, e in self._pending_anchors.items() if current.get(u) == e
        }
        if not changed or not self._prefetch_enabled or not self._payload:
            return
        self._pending_anchors.update((u, current[u]) for u in changed)
        selected, _ = self._payload
        if any(current.get(unit) != expression for unit, expression in selected.items()):
            # A progressive foreground delivery may have completed the visible
            # cells before its terminal packet arrives. That old packet must
            # not restart a deleted selection or cancel independent edit work.
            if self._cancel:
                self._cancel.set()
            self.results.clear()
            self.fast_pending = False
            self.state = 'complete'
        if self._prefetch_cancel:
            self._prefetch_cancel.set()
        self._plan_prefetch(current, self._payload[1])

    def _ranked_neighbours(self, unit, expression, ranking):
        """Neighbours of an anchor, ranked once per (unit, membership).

        Planning runs on the GUI thread after every edit and finished job, and
        template similarity over all live units is expensive on large sorts.
        """
        key = (self.controller.similarity, unit, hash_json(expression))
        cached = self._ranking_cache.get(key)
        if cached is not None:
            self._plan_stats['hits'] += 1
            self._ranking_cache[key] = self._ranking_cache.pop(key)  # least recently used last
            return cached
        ranker = self._prefetch_ranker()
        if ranker is not None:
            # Rank off the GUI thread; the planner skips this anchor until it arrives.
            self._plan_stats['deferred'] += 1
            if key not in self._ranking_inflight:
                self._ranking_missing[key] = unit
            return None
        self._plan_stats['ranked'] += 1
        started = time.monotonic()
        neighbours = [other for other, _ in ranking(unit)]
        self._plan_stats['rank_s'] += time.monotonic() - started
        self._store_ranking(key, neighbours)
        return neighbours

    def _store_ranking(self, key, neighbours):
        self._ranking_cache[key] = neighbours
        while len(self._ranking_cache) > RANKING_CACHE_MAX:
            self._ranking_cache.pop(next(iter(self._ranking_cache)))

    def _prefetch_ranker(self):
        """The off-thread ranker, only for the built-in template similarity."""
        if self._closed:
            return None
        supervisor = getattr(self.controller, 'supervisor', None)
        uses = getattr(supervisor, '_uses_background_similarity', None)
        model = getattr(self.controller, 'model', None)
        if not (callable(uses) and uses() and model is not None):
            return None  # Plugin similarity (now or later): rank synchronously.
        if self._ranker is None:
            self._ranker = PrefetchRanker(model.spike_templates, model.similar_templates)
            self._ranker.ready.connect(self._rankings_ready)
        return self._ranker

    def _request_rankings(self):
        missing, self._ranking_missing = self._ranking_missing, {}
        if not missing or self._ranker is None:
            return
        seeds = dict(list(missing.items())[:MAX_SEEDS_PER_REQUEST])
        snapshot = self._ranker.snapshot(self.controller.supervisor.clustering)
        self._ranking_inflight.update(seeds)
        self._ranker.request(snapshot, seeds)

    def _rankings_ready(self, result):
        seeds, rankings = result
        for key in seeds:  # Only this request's keys: newer ones may still be running.
            self._ranking_inflight.pop(key, None)
        if self._closed or rankings is None:
            return
        for key, neighbours in rankings.items():
            self._store_ranking(key, neighbours)  # Keys encode unit and membership.
        if not self._pending_anchors or not self._payload or not self._prefetch_enabled:
            return
        if self._shared['session_cache'].full:
            return
        current = self.controller.bounded_session.membership_snapshot()
        self._plan_prefetch(
            current, self._payload[1], schedule=self._active_prefetch_payload is None
        )

    def _plan_prefetch(self, current, selected_config, *, schedule=True):
        started = time.monotonic()
        self._plan_stats = {'hits': 0, 'ranked': 0, 'rank_s': 0.0, 'deferred': 0}
        try:
            self._ranking_missing = {}
            self._plan_prefetch_unmeasured(current, selected_config, schedule=schedule)
            self._request_rankings()
        finally:
            perf_trace.write(
                {
                    'type': 'plan',
                    'gui_s': round(time.monotonic() - started, 4),
                    'pending': len(self._pending_anchors),
                    'rank_s': round(self._plan_stats['rank_s'], 4),
                    'ranked': self._plan_stats['ranked'],
                    'deferred': self._plan_stats['deferred'],
                    'cache_hits': self._plan_stats['hits'],
                    'schedule': schedule,
                }
            )

    def _plan_prefetch_unmeasured(self, current, selected_config, *, schedule=True):
        ranking = self.controller.similarity_functions[self.controller.similarity]
        pairs, anchors = set(), []
        for unit, expression in self._pending_anchors.items():
            if current.get(unit) != expression:
                continue
            star = {(unit, unit)}
            count = 0
            seen = {unit}
            neighbours = self._ranked_neighbours(unit, expression, ranking)
            if neighbours is None:  # Ranking in the background: plan this anchor later.
                continue
            for other in neighbours:
                if other in seen or other not in current:
                    continue
                seen.add(other)
                star.add((min(unit, other), max(unit, other)))
                count += 1
                if count == 50:
                    break
            if len(pairs | star) > PREFETCH_MAX_PAIRS:
                # Retain later anchors for a subsequent bounded job.
                break
            pairs.update(star)
            anchors.append(unit)
        if not pairs:
            self._prefetch_payload = None
            return
        pairs = sorted(pairs)
        ids = {u for pair in pairs for u in pair}
        config = {
            **selected_config,
            'pairs': pairs,
            'anchors': anchors,
            'dedup': False,
            'allow_incompatible': True,
            'policy': {'exclude_auto': False, 'exclude_cross': False, 'exclusion_ms': 0.3},
        }
        self._prefetch_payload = {u: current[u] for u in ids}, config
        if schedule:
            self._prefetch_timer.start(0)

    def _start_prefetch(self):
        if (
            self._closed
            or not self._prefetch_enabled
            or self._prefetch_payload is None
            or self.state != 'complete'
        ):
            return
        if self._shared['session_cache'].full:
            self._prefetch_payload = None
            return
        current = self.controller.bounded_session.membership_snapshot()
        self._pending_anchors = {
            u: e for u, e in self._pending_anchors.items() if current.get(u) == e
        }
        self._plan_prefetch(current, self._prefetch_payload[1], schedule=False)
        if self._prefetch_payload is None:
            return
        if self._prefetch_worker is None:
            summary = getattr(self.controller, '_live_summaries', None)
            self._prefetch_worker = _Worker(
                Path(self.controller.dir_path),
                getattr(summary, '_source_path', None),
                self._delivery,
                False,
                self._shared,
                prefetch=True,
            )
        self._prefetch_cancel = Event()
        expressions, config = self._prefetch_payload
        self._active_prefetch_payload = self._prefetch_payload
        self._prefetch_payload = None
        self._prefetch_worker.submit(
            (self._generation, expressions, config, self._prefetch_cancel)
        )

    def _prefetch_finished(self, packet):
        cancel, error = packet
        if self._closed or cancel is not self._prefetch_cancel:
            return
        payload = self._active_prefetch_payload
        self._active_prefetch_payload = None
        if cancel.is_set():
            if self._prefetch_payload is not None and not self._closed:
                # A replan stored a job while this cancelled one was still active.
                self._prefetch_timer.start(0)
            return
        if payload is not None:
            expressions, config = payload
            for unit in config['anchors']:
                if self._pending_anchors.get(unit) == expressions.get(unit):
                    self._pending_anchors.pop(unit, None)
        cache = self._shared['session_cache']
        if cache.full:
            self.message = (
                f'Background CCG cache full ({cache.used_bytes // 1048576} MiB); prefetch paused'
            )
            self.changed.emit()
        elif error and self.state == 'complete':
            self.message = f'Background CCG prefetch unavailable: {error}'
            self.changed.emit()
        if self._pending_anchors and not cache.full and self._payload and self._prefetch_enabled:
            current = self.controller.bounded_session.membership_snapshot()
            self._plan_prefetch(current, self._payload[1])

    def request(
        self,
        ids,
        *,
        bin_size,
        window_size,
        dedup=True,
        enabled=True,
        prefetch_enabled=None,
        exclusion_ms=0.3,
        exclude_auto=False,
        exclude_cross=False,
        allow_incompatible=False,
    ):
        if self._closed:
            return
        session = getattr(self.controller, 'bounded_session', None)
        expressions = session.membership_snapshot(tuple(ids)) if enabled and session else {}
        self._prefetch_enabled = bool(enabled if prefetch_enabled is None else prefetch_enabled)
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
            {
                'ids': list(ids),
                'expressions': expressions,
                'config': config,
                'enabled': enabled,
                'prefetch_enabled': self._prefetch_enabled,
            }
        )
        if token == self._token:
            return
        if self._prefetch_cancel and (expressions or not self._prefetch_enabled):
            if self._prefetch_payload is None:
                self._prefetch_payload = self._active_prefetch_payload
            self._prefetch_cancel.set()
        self._token = token
        self._generation += 1
        self.state = 'planned' if expressions else 'complete'
        self._cell_priorities.clear()
        self._phase = None
        if self._cancel:
            self._cancel.set()
        self.results = {}
        self.message = 'sampled / computing full' if expressions else 'sampled'
        self._payload = expressions, config
        self.fast_pending = bool(expressions)
        self._timer.start(0)
        if not expressions and self._prefetch_enabled:
            self._prefetch_timer.start(0)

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
        if (fast and delivery.terminal) or error:
            self.fast_pending = False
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
            self.fast_pending = False
            self._prefetch_timer.start(0)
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
        self._ranking_cache.clear()
        if self._ranker is not None:
            self._ranker.close()
            self._ranker = None
        if self._monitoring:
            self._monitoring = False
            perf_trace.release_monitor()
        self.state = 'cancelled'
        self.fast_pending = False
        self._notification.stop()
        self._timer.stop()
        self._prefetch_timer.stop()
        if self._prefetch_cancel:
            self._prefetch_cancel.set()
        if self._prefetch_worker:
            self._prefetch_worker.stop()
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
        self._shared['session_cache'].close()
        self._shared['persistent_cache'].close()

    @property
    def persistent_cache(self):
        """The cross-session product cache shared by every lane and the precompute."""
        return self._shared['persistent_cache']
