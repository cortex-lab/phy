"""Live per-unit jitter-adjusted contamination medians for the cluster table.

Every current unit, including units created during curation, gets the median
over 6 h windows of its jitter-adjusted contamination, from the same exact
per-bin counters as the UnitStabilityView curve:

- original units read the scalar published with the prepared RP counters, then
  the sidecar apply-curation wrote into a curated source, or recompute it from
  prepared timestamp rows; they never trigger a source scan;
- merged and split units are computed exactly, from prepared timestamp rows when
  available, otherwise from one shared background source scan per job.

Work runs on one daemon thread under the background I/O permit, so foreground
views preempt it. Values are immutable per membership expression and kept in a
bounded cache of scalars; no curve or spike array is retained.
"""

import logging
from collections import OrderedDict
from concurrent.futures import CancelledError
from contextlib import suppress
from pathlib import Path
from queue import Full, Queue
from threading import Event, Thread

from phy.gui.qt import QObject, Qt, QTimer, pyqtSignal
from phy.gui.tasks import heavy_io

from .jitter import FIELD, read_sidecar
from .live_summaries import _check_cancel, acquire_source_engine, release_source_engine
from .source import hash_json

logger = logging.getLogger(__name__)

# Scalars only: a few hundred bytes per entry.
MAX_VALUES = 65536
# Original units resolve from catalog scalars; derived units need counters.
ORIGINALS_PER_JOB = 4096
DERIVED_PER_JOB = 32
RETRY_MS = 500


def _value(result):
    """('ready', median or None) or ('unavailable', message) for an RP result."""
    if result.get('status') == 'unavailable':
        return 'unavailable', result.get('message', 'RP evidence unavailable')
    if result.get('jitter_status') == 'unavailable' or 'jitter_median' not in result:
        return 'unavailable', result.get('jitter_message', 'jitter counters unavailable')
    median = result['jitter_median']
    return 'ready', None if median is None else float(median)


def column_values(engine, expressions, cancel=None):
    """Exact medians of ``{unit: expression}`` using one ``RefractoryEngine``."""
    from .refractory_store import _result_bytes, prepared_jitter_medians, resolve_prepared

    source = engine.source
    values = {}
    originals = {u: e for u, e in expressions.items() if e['kind'] == 'source'}
    if originals:
        try:
            medians = prepared_jitter_medians(source, [e['unit'] for e in originals.values()])
        except (OSError, ValueError, KeyError, TypeError):
            medians = {}
        missing = [e['unit'] for e in originals.values() if e['unit'] not in medians]
        if missing:
            # Later rounds: apply-curation's sidecar in the source, bound to the
            # exact source revision this package was prepared from.
            m, source_dir = source.manifest, getattr(source, 'source_dir', None)
            sidecar = (
                read_sidecar(
                    source_dir,
                    m['sample_rate'],
                    m['source']['revision'],
                    m['source']['identity']['sha256'],
                )
                if source_dir is not None
                else None
            )
            if sidecar:
                medians = {**{u: sidecar[u] for u in missing if u in sidecar}, **medians}
        for unit, expression in originals.items():
            if expression['unit'] in medians:
                values[unit] = ('ready', medians[expression['unit']])
    _check_cancel(cancel)
    chunk = max(1, engine.result_bytes // _result_bytes(source, 1))
    remaining = [(u, e) for u, e in expressions.items() if u not in values]
    for start in range(0, len(remaining), chunk):
        _check_cancel(cancel)
        part = dict(remaining[start : start + chunk])
        if all(e['kind'] == 'source' for e in part.values()):
            # Originals never pay for a recording scan; prepare RP summaries.
            results = resolve_prepared(engine, part, cancel, None)
        else:
            results = engine.resolve(part, cancel)
        for unit in part:
            result = results.get(unit)
            values[unit] = (
                _value(result)
                if result is not None
                else ('unavailable', 'prepare RP summaries for jitter medians')
            )
    return values


class _Delivery(QObject):
    finished = pyqtSignal(object)


class _Worker:
    def __init__(self, path, source_path, delivery):
        self.path, self.source_path, self.delivery = Path(path), source_path, delivery
        self.stopped = Event()
        self.jobs = Queue(maxsize=1)
        self.thread = Thread(target=self.run, daemon=True, name='phy-jitter-column')
        self.thread.start()

    def stop(self):
        self.stopped.set()
        with suppress(Full):
            self.jobs.put_nowait(None)

    def run(self):
        from .refractory_engine import RefractoryEngine

        lease = engine = None
        try:
            while not self.stopped.is_set():
                job = self.jobs.get()
                if job is None:
                    break
                expressions, cancel = job
                values, error, preempted = {}, None, False
                state = {'preempt': None}

                def own(cancel=cancel):
                    return self.stopped.is_set() or cancel.is_set()

                def cancelled(state=state, own=own):
                    preempt = state['preempt']
                    return own() or (preempt is not None and preempt.is_set())

                try:
                    with heavy_io(lambda: _check_cancel(own), background=True) as preempt:
                        state['preempt'] = preempt
                        if engine is None:
                            lease, reader = acquire_source_engine(self.path, self.source_path)
                            engine = RefractoryEngine(reader)
                        values = column_values(engine, expressions, cancelled)
                except CancelledError:
                    preempted = not own()
                except Exception as exc:  # noqa: BLE001
                    error = exc
                self.delivery.finished.emit((cancel, expressions, values, error, preempted))
        finally:
            if lease is not None:
                release_source_engine(lease)


class ContaminationColumnService(QObject):
    """GUI-thread owner of the column's values; one cancellable job at a time."""

    changed = pyqtSignal(object)

    def __init__(self, controller):
        super().__init__()
        self.controller = controller
        self._values = OrderedDict()
        self._messages = OrderedDict()
        self._expressions, self._keys, self._revision = {}, {}, None
        self._pending = OrderedDict()
        self._running = self._worker = None
        self._suspended, self._closed = True, False
        self._delivery = _Delivery()
        self._delivery.finished.connect(self._completed, Qt.QueuedConnection)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._start)

    @property
    def _session(self):
        return getattr(self.controller, 'bounded_session', None)

    def _refresh(self):
        session = self._session
        if session is None or self._closed:
            return
        revision = session.membership_revision
        if revision is self._revision:
            return
        expressions = session.membership_snapshot()
        keys = {}
        for unit, expression in expressions.items():
            previous = self._expressions.get(unit)
            # Immutable runtime expressions: identity proves the same membership.
            keys[unit] = self._keys[unit] if previous is expression else hash_json(expression)
        self._expressions, self._keys, self._revision = expressions, keys, revision
        self._pending = OrderedDict(
            (u, e) for u, e in self._pending.items() if self._expressions.get(u) is e
        )

    def _store(self, key, entry):
        state, value = entry
        self._values[key] = value if state == 'ready' else None
        self._values.move_to_end(key)
        if state == 'ready':
            self._messages.pop(key, None)
        else:
            # Same bound and eviction as values: a failure is never forgotten
            # while its key stays cached, so it cannot be requeued in a loop.
            self._messages[key] = str(value)[:256]
        while len(self._values) > MAX_VALUES:
            old, _ = self._values.popitem(last=False)
            self._messages.pop(old, None)

    def value(self, cluster_id):
        """The unit's median, or None while pending, unavailable or undefined."""
        if self._closed:
            return None
        self._refresh()
        unit = int(cluster_id)
        key = self._keys.get(unit)
        if key is None:
            return None
        if key in self._values:
            return self._values[key]
        if unit not in self._pending:
            self._pending[unit] = self._expressions[unit]
            self._schedule()
        return None

    def status(self, cluster_id):
        """Why a unit has no value: 'pending', an unavailability message, or 'ready'."""
        self._refresh()
        key = self._keys.get(int(cluster_id))
        if key is None:
            return 'unavailable: inactive unit'
        if key in self._messages:
            return f'unavailable: {self._messages[key]}'
        return 'ready' if key in self._values else 'pending'

    def remember(self, expressions, results):
        """Adopt medians already computed for the same memberships (RP view jobs)."""
        if self._closed:
            return
        self._refresh()
        entries = {}
        for unit, result in results.items():
            expression = expressions.get(unit)
            if not isinstance(expression, dict) or not isinstance(result, dict):
                continue
            entry = _value(result)
            if entry[0] != 'ready':
                continue  # A selection job budget failure is not the unit's state.
            key = (
                self._keys[unit]
                if self._expressions.get(unit) is expression
                else hash_json(expression)
            )
            if key not in self._values or self._messages.get(key) is not None:
                entries[unit] = entry
        self._apply(expressions, entries)

    def _schedule(self, delay=0):
        if not self._closed and not self._suspended and not self._timer.isActive():
            self._timer.start(delay)

    def _start(self):
        if self._closed or self._suspended or self._running is not None:
            return
        self._refresh()
        for unit in [u for u in self._pending if self._keys.get(u) in self._values]:
            del self._pending[unit]
        if not self._pending:
            return
        originals = [u for u, e in self._pending.items() if e['kind'] == 'source']
        units = originals[:ORIGINALS_PER_JOB] or list(self._pending)[:DERIVED_PER_JOB]
        expressions = {u: self._pending.pop(u) for u in units}
        path = getattr(self.controller, 'dir_path', None)
        if path is None:
            return
        if self._worker is None:
            summary = getattr(self.controller, '_live_summaries', None)
            self._worker = _Worker(path, getattr(summary, '_source_path', None), self._delivery)
        self._running = Event()
        self._worker.jobs.put_nowait((expressions, self._running))

    def _completed(self, payload):
        cancel, expressions, values, error, preempted = payload
        if self._closed or cancel is not self._running:
            return
        self._running = None
        self._refresh()
        if cancel.is_set() or preempted:
            # Retry the memberships still current, after foreground work.
            for unit, expression in expressions.items():
                if self._expressions.get(unit) is expression:
                    self._pending.setdefault(unit, expression)
            self._schedule(RETRY_MS)
            return
        if error is not None:
            logger.debug('Jitter column job failed: %s', error)
            values = {u: ('unavailable', str(error)) for u in expressions}
        self._apply(expressions, values)
        self._schedule()

    def _apply(self, expressions, entries):
        """Store entries and emit the changed values of every current unit sharing them."""
        stored = set()
        for unit, entry in entries.items():
            expression = expressions[unit]
            key = (
                self._keys[unit]
                if self._expressions.get(unit) is expression
                else hash_json(expression)
            )
            self._store(key, entry)
            stored.add(key)
        if not stored:
            return
        # One pass over the current units, independent of the job size.
        updates = {u: self._values[k] for u, k in self._keys.items() if k in stored}
        if updates:
            self.changed.emit(updates)

    def retry(self, source_path=None):
        """Forget unavailable values and recompute them, e.g. after relocating the source."""
        for key in list(self._messages):
            self._values.pop(key, None)
        self._messages.clear()
        if self._worker is not None and source_path is not None:
            self._stop_worker()
        self._refresh()
        self._pending.update(
            (u, e) for u, e in self._expressions.items() if self._keys[u] not in self._values
        )
        self._schedule()

    def resume(self):
        if not self._closed:
            self._suspended = False
            self._schedule()

    def _stop_worker(self):
        if self._running is not None:
            self._running.set()
            self._running = None
        if self._worker is not None:
            self._worker.stop()
            self._worker = None

    def suspend(self):
        self._suspended = True
        self._timer.stop()
        self._stop_worker()

    def close(self):
        if self._closed:
            return
        self.suspend()
        self._closed = True
        self._values.clear()
        self._messages.clear()
        self._pending.clear()
        self._expressions, self._keys = {}, {}
        self.controller = None


__all__ = ('FIELD', 'ContaminationColumnService', 'column_values')
