"""Exact centered-lag histograms with bounded chronological streaming state.

Each unordered cluster pair is stored once. Cross-pair central counts include
both temporal orientations; auto central counts count unordered pairs once.
All bins use rational clock arithmetic, including nonintegral sample widths.
"""

from fractions import Fraction

import numpy as np

from .preparation_resources import check_cancel as _check_cancel
from .preparation_resources import exclusion_radius as _exclusion_sample_radius
from .refractory import RefractoryUnavailable

try:
    from . import _correlograms as _native
except ImportError:
    _native = None

VERSION = 1
MAX_INT = np.iinfo(np.int64).max


class CorrelogramGrid:
    """Centered bins, outward half-bin ties and inclusive window endpoints."""

    def __init__(self, sample_rate, bin_size=0.0002, window_size=0.1):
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

    def positive_intervals(self):
        """Inclusive integer lag bounds, without enumerating the sample clock."""
        num, den = self.numerator, self.denominator
        low, high = [], []
        for k in range(self.half_bins + 1):
            low.append(min(self.max_lag + 1, max(0, -(-((2 * k - 1) * num) // (2 * den)))))
            high.append(min(self.max_lag, -(-((2 * k + 1) * num) // (2 * den)) - 1))
        return np.asarray(low, dtype=np.int64), np.asarray(high, dtype=np.int64)

    def display_weights(self):
        """Nominal/actual lattice widths; retain the raw folded-center convention."""
        low, high = self.positive_intervals()
        sizes = np.maximum(0, high - low + 1)
        occupancy = np.r_[sizes[:0:-1], 2 * sizes[0] - 1, sizes[1:]].astype(float)
        return np.divide(
            self.numerator / self.denominator,
            occupancy,
            out=np.zeros(self.n_bins),
            where=occupancy > 0,
        )

    @property
    def near_radius(self):
        return min(self.max_lag, _exclusion_sample_radius(0.3, self.sample_rate))

    @property
    def near_center(self):
        return int(self.positive_bins(np.int64(self.near_radius)))

    @property
    def near_bins(self):
        return 2 * self.near_center + 1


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
        self._identity_units = np.array_equal(self.units, np.arange(len(self.units)))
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
        self.adaptive_splits = self.kernel_calls = 0
        self.smallest_call_rows = None
        self.near_counts = None

    def _enable_near(self):
        self.near_counts = np.zeros((len(self.pairs), self.grid.near_bins), dtype=np.int64)

    def _add_near(self, pairs, bins):
        indices = pairs * self.grid.near_bins + bins
        unique, counts = np.unique(indices, return_counts=True)
        flat = self.near_counts.reshape(-1)
        current = flat[unique]
        checked_add(current, counts)
        flat[unique] = current

    def _dense_labels(self, labels):
        if self._identity_units:
            return labels.astype(np.int64, copy=False), (labels >= 0) & (labels < len(self.units))
        dense = np.searchsorted(self.units, labels)
        selected = dense < len(self.units)
        selected[selected] &= self.units[dense[selected]] == labels[selected]
        return dense, selected

    def seed_context(self, ticks, labels, cancel=None):
        """Reset temporal state without counting context or clearing totals.

        Context is earlier source rows, inclusive at the configured left lag.
        The caller owns global-row range selection, including equal-tick order.
        Admission and cancellation complete before any state changes.
        """
        ticks, labels = _ticks(ticks), np.asarray(labels)
        if labels.shape != ticks.shape or labels.dtype.kind not in 'iu':
            raise ValueError('Integer cluster labels must match timestamps.')
        if len(ticks) > self.max_tail:
            raise ValueError('Exact correlogram context exceeds row budget.')
        if len(ticks) and np.any(ticks[1:] < ticks[:-1]):
            raise ValueError('Context timestamps must be monotonic.')
        dense, selected = self._dense_labels(labels)
        if int(selected.sum()) > self.max_tail:
            raise ValueError('Exact correlogram context exceeds row budget.')
        new_ticks, new_labels = ticks[selected].copy(), dense[selected].copy()
        _check_cancel(cancel)
        self.tail_ticks, self.tail_labels = new_ticks, new_labels
        self.last_tick = int(ticks[-1]) if len(ticks) else -1

    begin_owned_range = seed_context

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
        end_tick = int(ticks[-1])
        _check_cancel(cancel)
        if not len(self.units):
            self.last_tick = end_tick
            return
        dense, selected = self._dense_labels(labels)
        ticks, dense = ticks[selected], dense[selected]
        tail_count = len(self.tail_ticks)
        times = np.concatenate((self.tail_ticks, ticks))
        clusters = np.concatenate((self.tail_labels, dense))
        prepared = getattr(self, '_prepared', None)
        flags = (
            np.concatenate((self._tail_keep, self._incoming_keep[selected]))
            if prepared is not None
            else None
        )
        final_start = int(np.searchsorted(times, end_tick - self.grid.max_lag))
        if len(times) - final_start > self.max_tail:
            raise ValueError('Exact correlogram lag window exceeds row budget.')
        # Admit the entire call before mutating counters or temporal state. Work
        # includes every preceding selected row in the lag window, even where
        # its unit pair is absent from the sparse output graph.
        first = np.searchsorted(times, times[tail_count:] - self.grid.max_lag)
        checks = np.arange(tail_count, len(times), dtype=np.int64) - first
        if np.any(checks > self.max_pair_checks):
            raise ValueError('One correlogram row exceeds comparison budget.')
        pieces = ()
        if len(ticks):
            if int(checks.sum()) <= self.max_pair_checks:
                pieces = (len(ticks),)
            else:
                cumulative = np.cumsum(checks, dtype=np.int64)
                ends = np.empty(len(ticks), dtype=np.int64)
                begin = n_pieces = 0
                while begin < len(ticks):
                    _check_cancel(cancel)
                    before = int(cumulative[begin - 1]) if begin else 0
                    remaining = int(cumulative[-1]) - before
                    end = (
                        len(ticks)
                        if remaining <= self.max_pair_checks
                        else int(
                            np.searchsorted(
                                cumulative, before + self.max_pair_checks, side='right'
                            )
                        )
                    )
                    if end <= begin:
                        raise ValueError('One correlogram row exceeds comparison budget.')
                    # Intermediate checkpoints need an exact retained window too.
                    # A distant unselected last row may purge the final tail.
                    retained = (
                        len(times) - final_start
                        if end == len(ticks)
                        else tail_count + end - int(first[end - 1])
                    )
                    if retained > self.max_tail:
                        raise ValueError('Exact correlogram lag window exceeds row budget.')
                    ends[n_pieces] = end
                    n_pieces += 1
                    begin = end
                pieces = ends[:n_pieces]
        begin = 0
        for end in pieces:
            end = int(end)
            _check_cancel(cancel)
            # Earlier rows outside the first owned row's lag cannot contribute.
            # Context remains a view of admitted input, never a counted prefix.
            left, right = int(first[begin]), tail_count + end
            owned = tail_count + begin - left
            piece_times, piece_clusters = times[left:right], clusters[left:right]
            if (
                _native is not None
                and self.grid.denominator <= MAX_INT
                and (
                    self.near_counts is None
                    or prepared is not None
                    or getattr(self, '_separate_near', False)
                )
            ):
                if prepared is not None:
                    examined, kept, dedup = _native._prepared_sweep(
                        prepared, piece_times, piece_clusters, flags[left:right], owned
                    )
                    self.dedup_examined += dedup
                else:
                    examined, kept = _native.sweep(
                        piece_times,
                        piece_clusters,
                        self.lookup,
                        self.counts,
                        owned,
                        self.grid.max_lag,
                        self.grid.numerator,
                        self.grid.denominator,
                        self.exclusion,
                        self.exclude_auto,
                        self.exclude_cross,
                    )
                    if getattr(self, '_separate_near', False):
                        # An older installed extension still provides the exact
                        # ordinary sweep. Its short-radius second pass preserves
                        # fast demand after git pull, without a required rebuild.
                        _check_cancel(cancel)
                        _native.sweep(
                            piece_times,
                            piece_clusters,
                            self.lookup,
                            self.near_counts,
                            owned,
                            self.grid.near_radius,
                            self.grid.numerator,
                            self.grid.denominator,
                            0,
                            False,
                            False,
                        )
                        self.kernel_calls += 1
                _check_cancel(cancel)
                self.examined += examined
                self.kept += kept
            else:
                self._feed_numpy(piece_times, piece_clusters, owned, cancel)
            self.kernel_calls += 1
            rows = end - begin
            self.smallest_call_rows = (
                rows if self.smallest_call_rows is None else min(self.smallest_call_rows, rows)
            )
            begin = end
        self.adaptive_splits += max(0, len(pieces) - 1)
        self.tail_ticks = times[final_start:].copy()
        self.tail_labels = clusters[final_start:].copy()
        if prepared is not None:
            self._tail_keep = flags[final_start:].copy()
        self.last_tick = end_tick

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
            if self.near_counts is not None:
                near = delta <= self.grid.near_radius
                self._add_near(
                    pair_ids[near], self.grid.near_center + direction[near] * offsets[near]
                )
                mirror = auto & near
                self._add_near(pair_ids[mirror], self.grid.near_center - offsets[mirror])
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


class _RawNearAccumulator(PairAccumulator):
    """Count raw and default-radius products in one admitted chronological sweep.

    Keep the NumPy fallback exact when the optional extension is absent or older.
    No unused deduplication table is allocated for demand products.
    """

    def __init__(self, grid, pairs, **kwargs):
        super().__init__(grid, pairs, **kwargs)
        required = (
            self.counts.nbytes
            + len(self.pairs) * grid.near_bins * 8
            + 2 * self.lookup.nbytes
            + (self.batch_size + self.max_tail) * 128
        )
        if required > kwargs.get('max_bytes', 536870912):
            raise ValueError('Raw/near tables and scratch exceed memory budget.')
        if self.exclude_auto or self.exclude_cross:
            raise ValueError('Raw/near products require unexcluded counting.')
        self._enable_near()
        factory = getattr(_native, '_prepare_raw_near', None)
        self._separate_near = _native is not None and factory is None
        self._prepared = (
            factory(
                self.lookup,
                self.counts,
                self.near_counts,
                grid.max_lag,
                grid.numerator,
                grid.denominator,
                grid.near_radius,
            )
            if factory is not None
            else None
        )
        self._tail_keep = np.empty(0, dtype=np.uint8)
        self._incoming_keep = None
        self.dedup_examined = 0

    def seed_context(self, ticks, labels, cancel=None):
        super().seed_context(ticks, labels, cancel)
        self._tail_keep = np.zeros(len(self.tail_ticks), dtype=np.uint8)

    begin_owned_range = seed_context

    def feed(self, ticks, labels, cancel=None):
        if len(ticks) > self.batch_size:
            raise ValueError('Correlogram batch exceeds planned row budget.')
        self._incoming_keep = np.zeros(len(ticks), dtype=np.uint8)
        try:
            super().feed(ticks, labels, cancel)
        finally:
            self._incoming_keep = None

    def near_pair(self, left, right):
        dense = np.searchsorted(self.units, [left, right])
        if np.any(dense >= len(self.units)) or not np.array_equal(
            self.units[dense], [left, right]
        ):
            raise KeyError((left, right))
        index = self.lookup[tuple(dense)]
        if index < 0:
            raise KeyError((left, right))
        return self.near_counts[index, ::-1] if left > right else self.near_counts[index]


class _PreparedPairAccumulator(PairAccumulator):
    """Private native worker counter over a certified, immutable keep bitmap.

    Uses the same whole-call admission, ownership and cancellation as the ordinary
    accumulator. The native state copies its checked graph and pins both output
    tables, then validates each input and every touched counter on each call.
    The resource plan reserves both lookup copies and retained flag scratch.
    """

    def __init__(self, grid, pairs, auto_counts, *, near=False, **kwargs):
        super().__init__(grid, pairs, **kwargs)
        if near:
            self._enable_near()
        required = (
            self.counts.nbytes
            + np.asarray(auto_counts).nbytes
            + 2 * self.lookup.nbytes
            + (self.batch_size + self.max_tail) * 128
            + (self.near_counts.nbytes if near else 0)
        )
        if required > kwargs.get('max_bytes', 536870912):
            raise ValueError('Prepared tables and scratch exceed memory budget.')
        if self.exclude_auto or self.exclude_cross:
            raise ValueError('Prepared worker requires unexcluded raw counting.')
        if near:
            self._prepared = _native._prepare_near(
                self.lookup,
                self.counts,
                auto_counts,
                self.near_counts,
                grid.max_lag,
                grid.numerator,
                grid.denominator,
                grid.near_radius,
            )
        else:
            self._prepared = _native._prepare(
                self.lookup,
                self.counts,
                auto_counts,
                grid.max_lag,
                grid.numerator,
                grid.denominator,
            )
        self._tail_keep = np.empty(0, dtype=np.uint8)
        self._incoming_keep = None
        self.dedup_examined = 0

    def _flags(self, keep, rows, limit):
        if rows > limit:
            raise ValueError('Prepared keep rows exceed planned row budget.')
        flags = np.asarray(keep)
        if (
            flags.shape != (rows,)
            or flags.dtype.kind not in 'bui'
            or np.any((flags < 0) | (flags > 1))
        ):
            raise ValueError('Prepared keep flags must be matching boolean bytes.')
        return flags.astype(np.uint8, copy=False)

    def seed_context(self, ticks, labels, keep, cancel=None):
        flags = self._flags(keep, len(ticks), self.max_tail)
        labels = np.asarray(labels)
        if labels.shape != (len(ticks),) or labels.dtype.kind not in 'iu':
            raise ValueError('Integer cluster labels must match timestamps.')
        new_flags = flags[np.isin(labels, self.units)].copy()
        super().seed_context(ticks, labels, cancel)
        self._tail_keep = new_flags

    begin_owned_range = seed_context

    def feed(self, ticks, labels, keep, cancel=None):
        self._incoming_keep = self._flags(keep, len(ticks), self.batch_size)
        try:
            super().feed(ticks, labels, cancel)
        finally:
            self._incoming_keep = None


class DuplicateFilter:
    """Compatibility timestamp wrapper over the shared row resolver."""

    def __init__(self, sample_rate, max_component=1000000):
        from .refractory import CompleteComponentResolver

        if not np.isfinite(sample_rate) or sample_rate <= 0:
            raise ValueError('Positive duplicate clock required.')
        self.resolver = CompleteComponentResolver(round(0.3 * sample_rate * 1e-3), max_component)
        self.radius, self.max_component = self.resolver.radius, max_component

    @property
    def ticks(self):
        return self.resolver.ticks

    @property
    def last_tick(self):
        return self.resolver.last_tick

    @property
    def amplitudes(self):
        return self.resolver.scores

    def feed(self, ticks, amplitudes, cancel=None, *, final=False):
        times, rows, keep = self.resolver.feed(ticks, amplitudes, cancel=cancel, final=final)
        return times[keep]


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
