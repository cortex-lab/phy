"""Exact centered-lag histograms with bounded chronological streaming state.

Each unordered cluster pair is stored once. Cross-pair central counts include
both temporal orientations; auto central counts count unordered pairs once.
All bins use rational clock arithmetic, including nonintegral sample widths.
"""

from fractions import Fraction

import numpy as np

from .live_summaries import _check_cancel
from .refractory import RefractoryUnavailable, deduplicate
from .statistics import _exclusion_sample_radius

try:
    from . import _correlograms as _native
except ImportError:
    _native = None

VERSION = 1
MAX_INT = np.iinfo(np.int64).max


class CorrelogramGrid:
    """Centered bins, outward half-bin ties and inclusive window endpoints."""

    def __init__(self, sample_rate, bin_size=0.00025, window_size=0.1):
        values = (sample_rate, bin_size, window_size)
        if any(not np.isfinite(v) or v <= 0 for v in values):
            raise ValueError('Correlogram clock, bin and window must be finite and positive.')
        self.sample_rate, self.bin_size, self.window_size = map(float, values)
        clock, width, window = (Fraction(str(v)) for v in values)
        ticks = clock * width
        self.numerator, self.denominator = ticks.numerator, ticks.denominator
        self.max_lag = int(clock * window / 2)
        half_bins = window / width / 2
        self.half_bins = (2 * half_bins.numerator + half_bins.denominator) // (
            2 * half_bins.denominator
        )
        if self.half_bins > 100000 or self.max_lag > MAX_INT:
            raise ValueError('Correlogram grid exceeds supported bounds.')
        if (
            self.numerator > MAX_INT // 2
            or self.denominator > MAX_INT
            or 2 * self.max_lag * self.denominator + self.numerator > MAX_INT
        ):
            raise ValueError('Correlogram rational clock arithmetic exceeds int64.')
        self.n_bins = 2 * self.half_bins + 1

    @property
    def binding(self):
        return {
            'version': VERSION,
            'grid': 'centered-outward-ties',
            'sample_rate': self.sample_rate,
            'bin_size': self.bin_size,
            'window_size': self.window_size,
        }

    def positive_bins(self, delays):
        return (2 * delays * self.denominator + self.numerator) // (2 * self.numerator)


def _ticks(values):
    values = np.asarray(values)
    if values.ndim != 1 or values.dtype.kind not in 'iu':
        raise ValueError('One-dimensional integer timestamps required.')
    if len(values) and (values.min() < 0 or values.max() > MAX_INT):
        raise ValueError('Timestamps exceed signed int64 coordinates.')
    return values.astype(np.int64, copy=False)


def checked_add(target, increments):
    """Add nonnegative counts, refusing wraparound before changing the array."""
    increments = np.asarray(increments)
    if target.dtype != np.dtype('int64') or increments.dtype.kind not in 'iu':
        raise ValueError('Integer increments and an int64 count target required.')
    if increments.dtype.kind == 'u' and np.any(increments > np.uint64(MAX_INT)):
        raise OverflowError('Correlogram counts exceed int64.')
    increments = increments.astype(np.int64, copy=False)
    if np.any(increments < 0) or np.any(target > MAX_INT - increments):
        raise OverflowError('Correlogram counts exceed int64.')
    target += increments


class PairAccumulator:
    """Count a sparse pair graph once, assigning every pair to its later row.

    A batch owns pairs ending at one of its rows, including equal timestamps.
    The retained tail is only the preceding maximum-lag window. Dense bursts
    exceeding the explicit row budget fail rather than dropping evidence.
    An optional native sweep releases the GIL inside each bounded feed; NumPy
    remains the compiler-free fallback. Do not mutate input/output buffers from
    another thread during feed. Discard an accumulator after any feed error or
    cancellation: counts can already contain part of the failed batch.
    """

    def __init__(
        self,
        grid,
        pairs,
        *,
        batch_size=100000,
        max_tail=1000000,
        max_bytes=536870912,
        max_pair_checks=20000000,
        counts=None,
        exclusion_ms=0.3,
        exclude_auto=False,
        exclude_cross=False,
    ):
        self.grid = grid
        pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
        if np.any(pairs < 0):
            raise ValueError('Nonnegative cluster IDs required.')
        self.pairs = np.unique(np.sort(pairs, axis=1), axis=0)
        self.units = np.unique(self.pairs)
        self.batch_size, self.max_tail = int(batch_size), int(max_tail)
        self.max_pair_checks = int(max_pair_checks)
        if min(self.batch_size, self.max_tail, max_bytes, self.max_pair_checks) <= 0:
            raise ValueError('Correlogram budgets must be positive.')
        shape = (len(self.pairs), grid.n_bins)
        histogram_bytes = len(self.pairs) * grid.n_bins * 8
        lookup_bytes = len(self.units) ** 2 * 8
        scratch_bytes = (self.batch_size + self.max_tail) * 128
        if histogram_bytes + lookup_bytes + scratch_bytes > max_bytes:
            raise ValueError('Correlogram graph and scratch exceed memory budget.')
        self.counts = np.zeros(shape, dtype=np.int64) if counts is None else counts
        if (
            self.counts.shape != shape
            or self.counts.dtype != np.dtype('int64')
            or not self.counts.flags.c_contiguous
            or np.any(self.counts < 0)
        ):
            raise ValueError('Correlogram output must match graph and int64 grid.')
        self.lookup = np.full((len(self.units), len(self.units)), -1, dtype=np.int64)
        if len(self.pairs):
            dense = np.searchsorted(self.units, self.pairs)
            self.lookup[dense[:, 0], dense[:, 1]] = np.arange(len(self.pairs))
            self.lookup[dense[:, 1], dense[:, 0]] = np.arange(len(self.pairs))
        self.exclusion = _exclusion_sample_radius(exclusion_ms, grid.sample_rate)
        self.exclude_auto, self.exclude_cross = bool(exclude_auto), bool(exclude_cross)
        self.tail_ticks = self.tail_labels = np.empty(0, dtype=np.int64)
        self.last_tick = -1
        self.examined = self.kept = 0

    def _add(self, pair_ids, bins):
        indices = pair_ids * self.grid.n_bins + bins
        unique, counts = np.unique(indices, return_counts=True)
        flat = self.counts.reshape(-1)
        current = flat[unique]
        checked_add(current, counts)
        flat[unique] = current

    def feed(self, ticks, labels, cancel=None):
        ticks, labels = _ticks(ticks), np.asarray(labels)
        if labels.shape != ticks.shape or labels.dtype.kind not in 'iu':
            raise ValueError('Integer cluster labels must match timestamps.')
        if len(ticks) > self.batch_size:
            raise ValueError('Correlogram batch exceeds planned row budget.')
        if len(ticks) and (ticks[0] < self.last_tick or np.any(np.diff(ticks) < 0)):
            raise ValueError('Correlogram timestamps must be globally monotonic.')
        if not len(ticks):
            _check_cancel(cancel)
            return
        self.last_tick = int(ticks[-1])
        if not len(self.units):
            return
        dense = np.searchsorted(self.units, labels)
        selected = dense < len(self.units)
        selected[selected] &= self.units[dense[selected]] == labels[selected]
        ticks, dense = ticks[selected], dense[selected]
        tail_count = len(self.tail_ticks)
        times = np.concatenate((self.tail_ticks, ticks))
        clusters = np.concatenate((self.tail_labels, dense))
        _check_cancel(cancel)
        start = np.searchsorted(times, self.last_tick - self.grid.max_lag)
        if len(times) - start > self.max_tail:
            raise ValueError('Exact correlogram lag window exceeds row budget.')
        # A dense tied burst can fit in memory yet require quadratic work in a
        # single native call. Refuse before counting; smaller input batches
        # preserve every pair while keeping cancellation checkpoints bounded.
        first = np.searchsorted(times, times[tail_count:] - self.grid.max_lag)
        checks = np.arange(tail_count, len(times), dtype=np.int64) - first
        if np.any(checks > self.max_pair_checks) or checks.sum() > self.max_pair_checks:
            raise ValueError('Correlogram batch exceeds comparison budget; reduce batch_size.')
        if _native is not None and self.grid.denominator <= MAX_INT:
            examined, kept = _native.sweep(
                times,
                clusters,
                self.lookup,
                self.counts,
                tail_count,
                self.grid.max_lag,
                self.grid.numerator,
                self.grid.denominator,
                self.exclusion,
                self.exclude_auto,
                self.exclude_cross,
            )
            _check_cancel(cancel)
            self.examined += examined
            self.kept += kept
        else:
            self._feed_numpy(times, clusters, tail_count, cancel)
        self.tail_ticks, self.tail_labels = times[start:].copy(), clusters[start:].copy()

    def _feed_numpy(self, times, clusters, tail_count, cancel):
        center = self.grid.half_bins
        for shift in range(1, len(times)):
            _check_cancel(cancel)
            first = max(tail_count, shift)
            earlier, later = clusters[first - shift : -shift], clusters[first:]
            delays = times[first:] - times[first - shift : -shift]
            eligible = delays <= self.grid.max_lag
            if not eligible.any():
                break
            self.examined += int(eligible.sum())
            same = earlier == later
            excluded = (same & self.exclude_auto) | (~same & self.exclude_cross)
            eligible &= ~excluded | (delays > self.exclusion)
            pair_ids = self.lookup[earlier, later]
            eligible &= pair_ids >= 0
            if not eligible.any():
                continue
            pair_ids, delta = pair_ids[eligible], delays[eligible]
            offsets = self.grid.positive_bins(delta)
            direction = np.where(earlier[eligible] <= later[eligible], 1, -1)
            self._add(pair_ids, center + direction * offsets)
            auto = same[eligible] & (offsets > 0)
            self._add(pair_ids[auto], center - offsets[auto])
            self.kept += len(pair_ids)
        _check_cancel(cancel)

    def pair(self, left, right):
        dense = np.searchsorted(self.units, [left, right])
        if np.any(dense >= len(self.units)) or not np.array_equal(
            self.units[dense], [left, right]
        ):
            raise KeyError((left, right))
        index = self.lookup[tuple(dense)]
        if index < 0:
            raise KeyError((left, right))
        return self.counts[index, ::-1] if left > right else self.counts[index]


class DuplicateFilter:
    """Resolve complete amplitude-priority components before yielding ticks."""

    def __init__(self, sample_rate, max_component=1000000):
        if not np.isfinite(sample_rate) or sample_rate <= 0 or max_component <= 0:
            raise ValueError('Positive duplicate clock and component budget required.')
        self.radius = round(0.3 * sample_rate * 1e-3)
        self.max_component = max_component
        self.ticks = np.empty(0, dtype=np.int64)
        self.amplitudes = np.empty(0)
        self.last_tick = -1

    def feed(self, ticks, amplitudes, cancel=None, *, final=False):
        ticks, amplitudes = _ticks(ticks), np.asarray(amplitudes)
        if amplitudes.shape != ticks.shape or amplitudes.dtype.kind not in 'fiu':
            raise RefractoryUnavailable('Real scalar raw amplitudes required.')
        if not np.isfinite(amplitudes).all():
            raise RefractoryUnavailable('Nonfinite source amplitudes.')
        if len(ticks):
            if ticks[0] < self.last_tick or np.any(np.diff(ticks) < 0):
                raise ValueError('Duplicate timestamps must be globally monotonic.')
            self.last_tick = int(ticks[-1])
        times = np.concatenate((self.ticks, ticks))
        scores = np.concatenate((self.amplitudes, amplitudes))
        boundaries = np.r_[0, np.flatnonzero(np.diff(times) > self.radius) + 1, len(times)]
        if np.max(np.diff(boundaries), initial=0) > self.max_component:
            raise RefractoryUnavailable('Exact duplicate component exceeds memory budget.')
        stop = len(times) if final else int(boundaries[-2])
        keep = deduplicate(times[:stop], scores[:stop], self.radius, cancel)
        result = times[:stop][keep]
        self.ticks, self.amplitudes = times[stop:].copy(), scores[stop:].copy()
        return result


def merge_raw_acg(autos, crosses):
    """Compose disjoint raw memberships; each canonical cross appears once."""
    autos, crosses = list(autos), list(crosses)
    if not autos:
        raise ValueError('At least one raw autocorrelogram required.')
    result = np.zeros_like(autos[0], dtype=np.int64)
    for auto in autos:
        checked_add(result, auto)
    center = len(result) // 2
    for cross in crosses:
        checked_add(result, cross)
        reverse = np.asarray(cross)[::-1].copy()
        reverse[center] = 0
        checked_add(result, reverse)
    return result
