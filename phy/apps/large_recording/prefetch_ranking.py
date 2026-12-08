"""Neighbour ranking for prefetch planning, computed off the GUI thread."""

import logging
from concurrent.futures import CancelledError, ThreadPoolExecutor
from threading import Event

from phy.gui.qt import QObject, Qt, pyqtSignal

from .similarity_service import TemplateMembershipCache, membership_snapshot

logger = logging.getLogger(__name__)

MAX_SEEDS_PER_REQUEST = 64


class PrefetchRanker(QObject):
    """Rank anchors one by one with a private template-set cache.

    The planner runs on the GUI thread, where one template similarity ranking
    costs about 0.3 s on large sorts. This ranker owns its own single worker and
    cache, so it never cancels or waits for the visible similarity table.
    ``ready`` delivers ``(seeds, {key: [neighbour ids]} or None)`` on the GUI thread,
    where ``seeds`` is the request it answers and ``None`` means it failed.
    """

    ready = pyqtSignal(object)
    _finished = pyqtSignal(object)

    def __init__(self, spike_templates, similar_templates):
        super().__init__()
        self._cache = TemplateMembershipCache(spike_templates, similar_templates)
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='phy-prefetch-rank')
        self._cancel = Event()
        self._closed = False
        self._finished.connect(self._deliver, Qt.QueuedConnection)

    @staticmethod
    def snapshot(clustering):
        return membership_snapshot(clustering)

    def request(self, snapshot, seeds):
        """Rank ``seeds`` (``{key: unit}``) against an immutable membership snapshot."""
        if self._closed or not seeds:
            return
        seeds = dict(list(seeds.items())[:MAX_SEEDS_PER_REQUEST])
        cancelled = self._cancel
        future = self._pool.submit(self._rank, snapshot, seeds, cancelled)
        future.add_done_callback(lambda f: self._finished.emit((f, seeds)))

    def _rank(self, snapshot, seeds, cancelled):
        out = {}
        for key, unit in seeds.items():
            if cancelled.is_set():
                raise CancelledError()
            if unit not in snapshot:
                out[key] = []
                continue
            try:
                rows = self._cache.rank(snapshot, [unit], cancelled)
            except CancelledError:
                raise
            except Exception:
                # One failing seed must not starve the rest: plan it as a lone unit.
                logger.warning('Prefetch ranking failed for unit %s', unit, exc_info=True)
                out[key] = []
                continue
            out[key] = [candidate for candidate, *_ in rows]
        return out

    def _deliver(self, packet):
        future, seeds = packet
        if self._closed:
            return
        try:
            result = future.result()
        except Exception:  # Cancelled or failed: the planner asks again later.
            result = None
        self.ready.emit((seeds, result))

    def close(self):
        self._closed = True
        self._cancel.set()
        self._pool.shutdown(wait=True, cancel_futures=True)
