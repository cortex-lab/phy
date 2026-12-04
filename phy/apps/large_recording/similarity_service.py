"""Per-GUI ranking of immutable bounded spike membership snapshots."""

from collections import OrderedDict
from concurrent.futures import CancelledError, ThreadPoolExecutor, wait
from threading import Event
from weakref import ref

import numpy as np

from phy.cluster.similarity import rank_template_selection
from phy.gui.qt import QObject, Qt, pyqtSignal


def membership_snapshot(clustering):
    """Pair immutable row views with identities of their authoritative arrays."""
    active = clustering.spikes_per_cluster
    return {
        unit: (ref(active[unit]), rows)
        for unit, rows in clustering.membership_snapshot(clustering.cluster_ids).items()
    }


def memberships_match(clustering, snapshot):
    active = clustering.spikes_per_cluster
    return len(active) == len(snapshot) and all(
        unit in active and identity() is active[unit] for unit, (identity, _) in snapshot.items()
    )


class TemplateMembershipCache:
    """One compact set per retained live membership, up to 32 MiB of indices."""

    def __init__(self, spike_templates, similar_templates):
        self.spike_templates = spike_templates
        self.similar_templates = similar_templates
        self._entries = OrderedDict()
        self.bytes = 0
        self.scans = 0

    def _remove(self, unit):
        self.bytes -= self._entries.pop(unit)[1].nbytes

    def _nonzero_templates(self, rows, check):
        present = np.zeros(self.similar_templates.shape[1], dtype=bool)
        for start in range(0, len(rows), 131072):
            check()
            present[self.spike_templates[rows[start : start + 131072]]] = True
        ids = np.flatnonzero(present)
        ids.flags.writeable = False
        self.scans += 1
        return ids

    def rank(self, snapshot, seeds, cancelled):
        def check():
            if cancelled.is_set():
                raise CancelledError()

        check()
        for unit, (identity, _) in tuple(self._entries.items()):
            if unit not in snapshot or identity() is None or identity() is not snapshot[unit][0]():
                self._remove(unit)

        template_ids = {}
        for unit, (identity, rows) in snapshot.items():
            check()
            cached = self._entries.get(unit)
            if cached is None:
                ids = self._nonzero_templates(rows, check)
                self._entries[unit] = (identity, ids)
                self.bytes += ids.nbytes
                while self.bytes > 32 * 1024**2:
                    self._remove(next(iter(self._entries)))
            else:
                _, ids = cached
                self._entries.move_to_end(unit)
            template_ids[unit] = ids
        return rank_template_selection(self.similar_templates, template_ids, seeds, check)


class BoundedSimilarityService(QObject):
    """One active job and a replaceable latest request, with queued Qt delivery."""

    _finished = pyqtSignal(object)
    snapshot = staticmethod(membership_snapshot)
    matches = staticmethod(memberships_match)

    def __init__(self, spike_templates, similar_templates):
        super().__init__()
        self._cache = TemplateMembershipCache(spike_templates, similar_templates)
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='phy-similarity')
        self._active = self._pending = None
        self._finished.connect(self._complete, Qt.QueuedConnection)

    @property
    def pending(self):
        return self._pending is not None or (
            self._active is not None and not self._active[1].is_set()
        )

    def cancel(self):
        self._pending = None
        if self._active is not None:
            self._active[1].set()

    def request(self, snapshot, seeds, callback):
        self.cancel()
        self._pending = (snapshot, seeds, callback)
        self._start()

    def _start(self):
        if self._active is not None or self._pending is None:
            return
        snapshot, seeds, callback = self._pending
        self._pending = None
        cancelled = Event()
        future = self._pool.submit(self._cache.rank, snapshot, seeds, cancelled)
        self._active = (future, cancelled, callback)
        future.add_done_callback(self._finished.emit)

    def _complete(self, future):
        if self._active is None or self._active[0] is not future:
            return
        _, cancelled, callback = self._active
        self._active = None
        try:
            if not cancelled.is_set():
                callback(future)
        finally:
            self._start()

    def finish_active(self):
        """Deliver a rank synchronously when an explicit curation action needs it."""
        if self._active is not None:
            future = self._active[0]
            wait((future,))
            self._complete(future)

    def rank_for_navigation(self, snapshot, seeds):
        """Resolve compound actions whose next selection depends on table navigation."""
        self.cancel()
        # A cancelled running job checks between spike chunks and seed scores.
        # The executor keeps the next request behind it on the same cache owner.
        self._active = None
        return self._pool.submit(self._cache.rank, snapshot, seeds, Event()).result()

    def close(self):
        self.cancel()
        self._active = None
        self._pool.shutdown(wait=True, cancel_futures=True)
        self._finished.disconnect(self._complete)
