"""Exact diagnostic refractory contamination, independent of display binning.

The fixed contract follows phytastic reference 992b2588. Streaming keeps complete
close components across input boundaries; resource exhaustion never approximates.
"""

import numpy as np

from .jitter import JitterAccumulator, JitterUnavailable, attach_curve, summary_scalars
from .preparation_resources import check_cancel as _check_cancel

VERSION = 1
BIN_SECONDS = 1800.0


class RefractoryUnavailable(ValueError):  # noqa: N818
    """Required scientific evidence or exact-computation resources are unavailable."""


def deduplicate(ticks, amplitudes, radius, cancel=None):
    """Amplitude-priority suppression in O(n log n), stable on finite ties.

    Scores use float64 absolute raw amplitudes, as in the reference. Signed raw
    values must remain available separately for membership predicates.
    """
    t = np.asarray(ticks)
    if np.asarray(amplitudes).dtype.kind not in 'fiu':
        raise RefractoryUnavailable('Real numeric source amplitudes required.')
    scores = np.abs(np.asarray(amplitudes, dtype=np.float64))
    if not np.isfinite(scores).all():
        raise RefractoryUnavailable('Nonfinite source amplitudes.')
    keep = np.ones(len(t), dtype=bool)
    boundaries = np.r_[0, np.flatnonzero(np.diff(t) > radius) + 1, len(t)]
    starts, ends = boundaries[:-1], boundaries[1:]
    pairs = starts[ends - starts == 2]
    keep[np.where(scores[pairs + 1] > scores[pairs], pairs, pairs + 1)] = False
    large = ends - starts > 2
    for start, end in zip(starts[large], ends[large]):
        _check_cancel(cancel)
        local = t[start:end]
        blocked = np.zeros(end - start, dtype=bool)
        chosen = np.zeros(end - start, dtype=bool)
        for k, index in enumerate(np.argsort(-scores[start:end], kind='stable')):
            if k % 4096 == 0:
                _check_cancel(cancel)
            if blocked[index]:
                continue
            chosen[index] = True
            lo = np.searchsorted(local, local[index] - radius)
            hi = np.searchsorted(local, local[index] + radius, side='right')
            blocked[lo:hi] = True
        keep[start:end] = chosen
    return keep


class CompleteComponentResolver:
    """Row-preserving complete-chain decisions with stable source-row ties.

    feed emits only complete components; pending rows retain uint64 identity.
    The output is bounded by the admitted component and incoming batch sizes.
    Consumers can slice it into smaller transport frames without losing identity.
    """

    def __init__(self, radius, max_component=1000000):
        if radius < 0 or max_component <= 0:
            raise ValueError('Positive component budget and nonnegative radius required.')
        self.radius, self.max_component = int(radius), int(max_component)
        self.ticks = np.empty(0, dtype=np.int64)
        self.scores = np.empty(0, dtype=np.float64)
        self.rows = np.empty(0, dtype=np.uint64)
        self.last_tick, self.last_row = -1, -1
        self.removed = self.largest_component = self.processed = 0
        self.finalized = False

    def feed(self, ticks, amplitudes, rows=None, cancel=None, *, final=False):
        if self.finalized:
            raise ValueError('Duplicate resolver finalized twice.')
        ticks, amplitudes = np.asarray(ticks), np.asarray(amplitudes)
        if ticks.ndim != 1 or ticks.dtype.kind not in 'iu' or ticks.shape != amplitudes.shape:
            raise RefractoryUnavailable('Integer ticks and scalar raw amplitudes required.')
        if amplitudes.dtype.kind not in 'fiu' or not np.isfinite(amplitudes).all():
            raise RefractoryUnavailable('Finite real scalar raw amplitudes required.')
        if len(ticks) and (ticks.min() < 0 or ticks.max() > np.iinfo(np.int64).max):
            raise RefractoryUnavailable('Source ticks outside signed int64 range.')
        ticks = ticks.astype(np.int64, copy=False)
        if rows is None:
            rows = np.arange(self.last_row + 1, self.last_row + 1 + len(ticks), dtype=np.uint64)
        rows = np.asarray(rows)
        if (
            rows.shape != ticks.shape
            or rows.dtype.kind not in 'iu'
            or (len(rows) and rows.min() < 0)
        ):
            raise ValueError('Nonnegative global source rows required.')
        rows = rows.astype(np.uint64, copy=False)
        if len(ticks) and (
            ticks[0] < self.last_tick
            or np.any(ticks[1:] < ticks[:-1])
            or int(rows[0]) <= self.last_row
            or np.any(rows[1:] <= rows[:-1])
        ):
            raise RefractoryUnavailable('Source ticks/rows must preserve global row order.')
        t = np.concatenate((self.ticks, ticks))
        a = np.concatenate((self.scores, amplitudes.astype(np.float64, copy=False)))
        r = np.concatenate((self.rows, rows))
        boundaries = np.r_[0, np.flatnonzero(np.diff(t) > self.radius) + 1, len(t)]
        largest = int(np.max(np.diff(boundaries), initial=0))
        if largest > self.max_component:
            raise RefractoryUnavailable('Exact duplicate component exceeds memory budget.')
        stop = len(t) if final else int(boundaries[-2])
        keep = deduplicate(t[:stop], a[:stop], self.radius, cancel)
        _check_cancel(cancel)
        self.ticks, self.scores, self.rows = t[stop:].copy(), a[stop:].copy(), r[stop:].copy()
        self.removed += int(np.count_nonzero(~keep))
        self.largest_component = max(self.largest_component, largest)
        self.processed += len(ticks)
        self.finalized = final
        if len(ticks):
            self.last_tick, self.last_row = int(ticks[-1]), int(rows[-1])
        return t[:stop], r[:stop], keep


def window_curve(violations, spikes, recorded_seconds, fs):
    """Fixed centered six-hour windows every hour, including the padded endpoint."""
    n_bins = len(spikes)
    centres = np.arange(0, n_bins + 1, 2)
    lo, hi = np.clip(centres - 6, 0, n_bins), np.clip(centres + 6, 0, n_bins)
    cv, cn, cr = (np.r_[0, np.cumsum(x)] for x in (violations, spikes, recorded_seconds))
    v, n, total = cv[hi] - cv[lo], cn[hi] - cn[lo], (cr[hi] - cr[lo]) * fs
    tr, tc = round(1.0 * fs * 1e-3), round(0.3 * fs * 1e-3)
    with np.errstate(invalid='ignore', divide='ignore'):
        arg = 1 - v * (total - 2 * n * tc) / (n.astype(float) ** 2 * (tr - tc))
        contamination = np.where(arg < 0, 1.0, 1 - np.sqrt(np.maximum(arg, 0)))
    return centres / 2, np.where(n >= 1000, contamination, np.nan)


class RefractoryGeometry:
    """Validated scientific grid and immutable exposure shared by memberships."""

    def __init__(self, fs, num_samples, valid_intervals):
        self.fs, self.num_samples = float(fs), int(num_samples)
        if not np.isfinite(self.fs) or self.fs <= 0:
            raise RefractoryUnavailable('Unsupported sample rate.')
        self.radius = round(0.3 * self.fs * 1e-3)
        self.tr = round(1.0 * self.fs * 1e-3)
        self.bin_samples = round(BIN_SECONDS * self.fs)
        if not np.isfinite(fs) or self.radius < 0 or self.tr <= self.radius:
            raise RefractoryUnavailable('Unsupported sample rate.')
        if num_samples <= 0 or self.bin_samples <= 0:
            raise RefractoryUnavailable('Recording duration unavailable.')
        self.n_bins = (self.num_samples + self.bin_samples - 1) // self.bin_samples
        if self.num_samples > np.iinfo(np.int64).max - self.tr or self.n_bins > 200000:
            raise RefractoryUnavailable(
                'Scientific grid or sample arithmetic exceeds resource budget.'
            )
        self.recorded = np.zeros(self.n_bins)
        self.valid_intervals = tuple(tuple(interval) for interval in valid_intervals)
        previous = 0
        for a, b in self.valid_intervals:
            if not (0 <= previous <= a < b <= num_samples):
                raise RefractoryUnavailable('Invalid recorded exposure intervals.')
            for k in range(
                int(a // self.bin_samples),
                min((int(b) + self.bin_samples - 1) // self.bin_samples, self.n_bins),
            ):
                self.recorded[k] += max(
                    0, min(b, (k + 1) * self.bin_samples) - max(a, k * self.bin_samples)
                )
            previous = b
        if not np.any(self.recorded):
            raise RefractoryUnavailable('Recorded exposure unavailable.')
        self.recorded /= self.fs
        self.recorded.flags.writeable = False


class RefractoryAccumulator:
    """Bounded streaming state for one globally monotonic current membership."""

    def __init__(self, fs, num_samples, valid_intervals, max_component=1000000, *, geometry=None):
        geometry = geometry or RefractoryGeometry(fs, num_samples, valid_intervals)
        if (
            geometry.fs != fs
            or geometry.num_samples != num_samples
            or geometry.valid_intervals != tuple(tuple(interval) for interval in valid_intervals)
        ):
            raise ValueError('RP geometry does not match recording.')
        for name in ('fs', 'num_samples', 'radius', 'tr', 'bin_samples', 'n_bins', 'recorded'):
            setattr(self, name, getattr(geometry, name))
        self.spikes = np.zeros(self.n_bins, dtype=np.int64)
        self.violations = np.zeros(self.n_bins, dtype=np.int64)
        self.max_component = int(max_component)
        self.resolver = CompleteComponentResolver(self.radius, self.max_component)
        # Jitter pairs use the raw train; its 0.3 ms censor mirrors the dedup.
        # Jitter failures never cost the RP result: a rate too low for its
        # windows, or pending spikes beyond the budget, only drop the jitter.
        self.jitter_message = None
        try:
            self.jitter = JitterAccumulator(
                self.fs, self.bin_samples, self.n_bins, max_pending=self.max_component
            )
        except JitterUnavailable:
            self.jitter = None
            self.jitter_message = 'Sample rate too low for jitter-adjusted contamination.'
        self.partners = np.empty(0, dtype=np.int64)
        self.removed = self.largest_component = 0
        self.last_tick = -1

    @property
    def ticks(self):
        return self.resolver.ticks

    @property
    def scores(self):
        return self.resolver.scores

    def feed(self, ticks, amplitudes, cancel=None, final=False, *, rows=None):
        ticks, amplitudes = np.asarray(ticks), np.asarray(amplitudes)
        if amplitudes.dtype.kind not in 'fiu':
            raise RefractoryUnavailable('Real numeric source amplitudes required.')
        if ticks.ndim != 1 or ticks.dtype.kind not in 'iu' or ticks.shape != amplitudes.shape:
            raise RefractoryUnavailable('Integer ticks and scalar raw amplitudes required.')
        if len(ticks) and (ticks.min() < 0 or ticks.max() > np.iinfo(np.int64).max):
            raise RefractoryUnavailable('Source ticks outside signed int64 range.')
        if len(ticks) and (ticks[0] < 0 or ticks[-1] >= self.num_samples):
            raise RefractoryUnavailable('Source timestamps outside recording.')
        t, row_ids, keep = self.resolver.feed(ticks, amplitudes, rows, cancel, final=final)
        if self.jitter is not None:
            try:
                self.jitter.feed(ticks, final=final)
            except JitterUnavailable as error:
                self.jitter, self.jitter_message = None, str(error)
        self.last_tick = self.resolver.last_tick
        resolved = t[keep]
        self.removed = self.resolver.removed
        self.largest_component = self.resolver.largest_component
        if len(resolved):
            bins = resolved // self.bin_samples
            starts = np.r_[0, np.flatnonzero(np.diff(bins)) + 1]
            indices = bins[starts]
            increments = np.diff(np.r_[starts, len(bins)])
            if np.any(self.spikes[indices] > np.iinfo(np.int64).max - increments):
                raise OverflowError('RP spike counter overflow; discard job.')
            self.spikes[indices] += increments
        partners = np.concatenate((self.partners, resolved))
        # The first unresolved original tick bounds every future kept tick.
        watermark = (
            self.ticks[0] if len(self.ticks) else (self.num_samples + self.tr if final else -1)
        )
        done = len(partners) if final else np.searchsorted(partners, watermark - self.tr)
        # Deduplication guarantees strictly more than radius between retained
        # ticks. Only spikes with a successor inside tr can contribute a pair.
        candidates = np.flatnonzero(np.diff(partners) <= self.tr)
        candidates = candidates[candidates < done]
        if len(candidates):
            earlier = partners[candidates]
            nv = np.searchsorted(partners, earlier + self.tr, side='right') - candidates - 1
            bins = earlier // self.bin_samples
            starts = np.r_[0, np.flatnonzero(np.diff(bins)) + 1]
            indices = bins[starts]
            increments = np.add.reduceat(nv, starts)
            if np.any(self.violations[indices] > np.iinfo(np.int64).max - increments):
                raise OverflowError('RP violation counter overflow; discard job.')
            self.violations[indices] += increments
        self.partners = partners[done:].copy()
        return t, row_ids, keep

    def finish_counters(self, cancel=None):
        """Resolve pending evidence without allocating display curves."""
        self.feed(np.empty(0, dtype=np.int64), np.empty(0), cancel, final=True)
        result = {
            'status': 'ready',
            'duplicates_removed': self.removed,
            'spikes': self.spikes,
            'violations': self.violations,
            'largest_component': self.largest_component,
        }
        if self.jitter is None:
            result.update(jitter_status='unavailable', jitter_message=self.jitter_message)
        else:
            result.update(
                jitter_observed=self.jitter.observed,
                jitter_expected=self.jitter.expected,
                **summary_scalars(self.jitter.observed, self.jitter.expected, self.jitter.scale),
            )
        for value in result.values():
            if isinstance(value, np.ndarray):
                value.flags.writeable = False
        return result

    def finish(self, cancel=None):
        """Return counters with exposure and the fixed diagnostic curve."""
        result = self.finish_counters(cancel)
        centres, curve = window_curve(self.violations, self.spikes, self.recorded, self.fs)
        for value in (centres, curve):
            value.flags.writeable = False
        result.update(
            recorded_seconds=self.recorded, window_centres_h=centres, contamination=curve
        )
        return result if self.jitter is None else attach_curve(result, self.fs)
