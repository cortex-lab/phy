"""Bounded background computation for interactive bounded-evidence views.

Threading contract
------------------

* Callers capture every input on the GUI thread: immutable membership row
  views, read-only model arrays and plain parameters. A job never reads the
  Supervisor, Qt objects or other mutable controller state.
* A runner owns one worker thread, at most one running job and at most one
  pending job. A new request replaces the pending one and cancels the running
  one; queues therefore never grow with input rate.
* Results are delivered on the GUI thread through a queued Qt signal. Every
  delivery carries the token supplied with its request; views compare it with
  their latest token and discard superseded results.
* ``close()`` cancels, joins the thread and disconnects delivery, so no callback
  can reach a view, canvas or model after teardown.
"""

import logging
from bisect import bisect_left
from concurrent.futures import CancelledError, ThreadPoolExecutor, wait
from contextlib import suppress
from threading import Event, RLock

import numpy as np

from phy.gui.qt import QObject, Qt, pyqtSignal

logger = logging.getLogger(__name__)


class ViewJobRunner(QObject):
    """One running job and one replaceable latest request, with queued delivery."""

    _finished = pyqtSignal(object)

    def __init__(self, name='phy-view'):
        super().__init__()
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix=name)
        self._active = None  # (future, cancelled event, token, callback)
        self._pending = None  # (token, function, callback)
        self._closed = False
        self.completed = 0
        self.discarded = 0
        self._finished.connect(self._complete, Qt.QueuedConnection)

    @property
    def closed(self):
        return self._closed

    @property
    def pending(self):
        return self._pending is not None or self._active is not None

    def submit(self, token, function, callback):
        """Run ``function(check)`` off the GUI thread, then ``callback(token, result, error)``.

        ``check()`` raises ``CancelledError`` once the request is superseded.
        Only the latest request is retained; a superseded callback never runs.
        """
        if self._closed:
            return False
        if self._pending is not None:
            self.discarded += 1
        self._pending = (token, function, callback)
        if self._active is not None:
            self._active[1].set()
        self._start()
        return True

    def cancel(self):
        if self._pending is not None:
            self.discarded += 1
        self._pending = None
        if self._active is not None:
            self._active[1].set()

    def _start(self):
        if self._closed or self._active is not None or self._pending is None:
            return
        token, function, callback = self._pending
        self._pending = None
        cancelled = Event()

        def check():
            if cancelled.is_set():
                raise CancelledError()

        def run():
            check()
            return function(check)

        future = self._pool.submit(run)
        self._active = (future, cancelled, token, callback)
        future.add_done_callback(self._emit)

    def _emit(self, future):
        # Worker thread: only queue the future for the GUI thread.
        if not self._closed:
            # A deleted Qt object raises RuntimeError; nothing may be delivered.
            with suppress(RuntimeError):
                self._finished.emit(future)

    def _complete(self, future):
        active = self._active
        if active is None or active[0] is not future:
            return
        _, cancelled, token, callback = active
        self._active = None
        try:
            if self._closed or cancelled.is_set() or future.cancelled():
                self.discarded += 1
                return
            error = future.exception()
            result = None if error is not None else future.result()
            if isinstance(error, CancelledError):
                self.discarded += 1
                return
            self.completed += 1
            callback(token, result, error)
        finally:
            self._start()

    def wait(self, timeout=10.0):
        """Deliver the running and pending jobs synchronously (tests, explicit actions)."""
        for _ in range(16):
            active = self._active
            if active is None:
                self._start()
                active = self._active
                if active is None:
                    return True
            done, _ = wait((active[0],), timeout=timeout)
            if not done:
                return False
            self._complete(active[0])
        return self._active is None and self._pending is None

    def close(self):
        if self._closed:
            return
        self._closed = True
        self._pending = None
        if self._active is not None:
            self._active[1].set()
        self._active = None
        # Jobs check cancellation between bounded steps; joining guarantees no
        # worker still reads model arrays when the controller closes them.
        self._pool.shutdown(wait=True, cancel_futures=True)
        with suppress(TypeError, RuntimeError):
            self._finished.disconnect(self._complete)


class CheckedWindows:
    """Window sequence that checks cancellation before each window is consumed."""

    def __init__(self, windows, check):
        self._windows = windows
        self._check = check

    def __len__(self):
        return len(self._windows)

    def __iter__(self):
        for window in self._windows:
            self._check()
            yield window


def membership_rows(clustering, cluster_ids):
    """GUI thread: immutable row views plus the identity of their source arrays."""
    snapshot = clustering.membership_snapshot(cluster_ids)
    active = clustering.spikes_per_cluster
    rows = tuple(snapshot.get(c, np.empty(0, dtype=np.int64)) for c in cluster_ids)
    identities = tuple(active.get(c) for c in cluster_ids)
    return rows, identities


def identities_current(clustering, cluster_ids, identities):
    """GUI thread: whether captured membership arrays are still authoritative."""
    active = clustering.spikes_per_cluster
    return all(active.get(c) is identity for c, identity in zip(cluster_ids, identities))


_SORTED_CHUNK = 1 << 20


def verify_sorted_rows(rows, n_rows, check=None):
    """Worker: require strictly increasing in-range row arrays.

    Scans in fixed chunks (bounded scratch, no copy or sort), checking
    cancellation between chunks. Window lookups bisect these arrays, so an
    unsorted snapshot would silently drop rows instead of failing.
    """
    for r in rows:
        if r.ndim != 1 or (len(r) and r.dtype.kind not in 'iu'):
            raise ValueError('Membership rows must be one-dimensional integer arrays.')
        if not len(r):
            continue
        if int(r[0]) < 0 or int(r[-1]) >= n_rows:
            raise ValueError('Membership rows are outside the spike table.')
        for start in range(0, len(r) - 1, _SORTED_CHUNK):
            if check is not None:
                check()
            # Overlap one element so increments across chunk boundaries are checked.
            chunk = r[start : start + _SORTED_CHUNK + 1]
            if np.any(chunk[1:] <= chunk[:-1]):
                raise ValueError('Membership rows must be strictly increasing.')


class WindowClusters:
    """Lazy window-local unit labels for the selected units, from sorted row snapshots.

    Behaves, for ``statistics.window_correlograms``, like the live assignment
    array restricted to the selected units: ``len`` equals the spike table and
    a contiguous slice returns, in source row order, each selected row's unit
    ID and ``sentinel`` (``-1`` unless that is a selected ID) elsewhere. Only
    the requested slice is allocated, after the caller's row budget check; the
    rows of each unit are located by bisection, so a window costs
    ``O(window + units * log(rows))`` regardless of total membership size.
    """

    def __init__(self, n_rows, rows, cluster_ids, check=None):
        if len(rows) != len(cluster_ids):
            raise ValueError('One row snapshot is required per selected unit.')
        self._n = int(n_rows)
        self._rows = tuple(rows)
        self._ids = tuple(int(c) for c in cluster_ids)
        self._check = check
        self.sentinel = -1 if -1 not in self._ids else min(self._ids) - 1
        self._last = None  # (start, stop, read-only labels)
        self.fills = 0

    def __len__(self):
        return self._n

    def __getitem__(self, key):
        if not isinstance(key, slice):
            raise TypeError('Window cluster labels support contiguous slices only.')
        start, stop, step = key.indices(self._n)
        if step != 1:
            raise TypeError('Window cluster labels support contiguous slices only.')
        stop = max(start, stop)
        last = self._last
        if last is not None and last[0] == start and last[1] == stop:
            return last[2]
        if self._check is not None:
            self._check()
        out = np.full(stop - start, self.sentinel, dtype=np.int64)
        for r, unit in zip(self._rows, self._ids):
            # Bisect in place: np.searchsorted with Python-int keys casts the
            # whole int32/uint64 row array to a common dtype (a full copy per
            # window, and float64 for uint64).
            first = bisect_left(r, start)
            end = bisect_left(r, stop, first)
            if end > first:
                local = np.asarray(r[first:end], dtype=np.int64) - start
                if np.any(out[local] != self.sentinel):
                    raise ValueError('Selected units share spike rows.')
                out[local] = unit
        out.flags.writeable = False
        # Callers slice the same window more than once; keep only that window.
        self._last = (start, stop, out)
        self.fills += 1
        return out


def snapshot_window_correlograms(function, samples, windows, rows, cluster_ids, **kwargs):
    """Return a worker job computing ``window_correlograms`` from row snapshots.

    The job passes the original spike samples and a lazy :class:`WindowClusters`
    provider, so ``function``'s per-window row budget is checked before any
    window-sized allocation, and nothing proportional to the selected units'
    total membership is copied or sorted.
    """
    cluster_ids = tuple(cluster_ids)
    # Views of the captured snapshots; ``asarray`` never copies an ndarray.
    rows = tuple(np.asarray(r) for r in rows)

    def job(check):
        check()
        verify_sorted_rows(rows, len(samples), check)
        check()
        clusters = WindowClusters(len(samples), rows, cluster_ids, check)
        return function(
            samples, clusters, CheckedWindows(windows, check), list(cluster_ids), **kwargs
        )

    return job


class LockedWaveforms:
    """Serialize waveform reads: raw/compressed readers keep seek and cache state."""

    def __init__(self, get_waveforms):
        self._get_waveforms = get_waveforms
        self.lock = RLock()

    def __call__(self, *args, **kwargs):
        with self.lock:
            return self._get_waveforms(*args, **kwargs)
