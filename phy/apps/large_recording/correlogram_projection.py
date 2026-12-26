"""Exact histogram projection proved on inclusive integer sample-lag intervals."""

from fractions import Fraction

import numpy as np

from .correlograms import MAX_INT


def resolve_correlogram_crop(stored_grid, requested_grid):
    """Return a stored-grid projection target cropped inward near the request.

    The returned grid is either the exact request, or has the same sample rate
    and bin width with a window ending on a complete stored-bin boundary.
    ``None`` means that exact-demand computation is still required. Candidate
    enumeration is bounded by the stored bin count, never by sample lags;
    only distinct endpoints within one stored bin receive projection checks.
    """
    if (
        stored_grid.sample_rate != requested_grid.sample_rate
        or requested_grid.max_lag > stored_grid.max_lag
    ):
        return None
    if HistogramProjection.compatible(stored_grid, requested_grid) is not None:
        return requested_grid
    ratio = Fraction(str(requested_grid.bin_size)) / Fraction(str(stored_grid.bin_size))
    if ratio.denominator != 1 or ratio.numerator % 2 == 0:
        return None
    _, high = stored_grid.positive_intervals()
    requested_radius = requested_grid.max_lag
    source_width = Fraction(str(stored_grid.sample_rate)) * Fraction(str(stored_grid.bin_size))
    source_bin_samples = -(-source_width.numerator // source_width.denominator)
    # A coarse target edge may combine only part of its nominal bin, provided
    # every stored interval is complete. Projection and display weighting retain
    # its exact count and actual lattice occupancy.
    previous_radius = None
    start = min(stored_grid.half_bins, int(np.searchsorted(high, requested_radius)))
    for k in range(start, -1, -1):
        radius = min(requested_radius, int(high[k]))
        if requested_radius - radius > source_bin_samples:
            break
        if radius == previous_radius:
            continue
        previous_radius = radius
        if radius <= 0 or radius >= stored_grid.max_lag:
            continue
        # A quarter-sample margin protects ordinary float conversion. Verify
        # the endpoint explicitly because huge coordinates can lose that margin.
        window = float(Fraction(4 * radius + 1, 2) / Fraction(str(requested_grid.sample_rate)))
        if window > requested_grid.window_size:
            continue
        candidate = type(requested_grid)(
            requested_grid.sample_rate, requested_grid.bin_size, window
        )
        if candidate.max_lag != radius:
            continue
        if HistogramProjection.compatible(stored_grid, candidate) is not None:
            return candidate
    return None


def _groups(source, target, radius=None):
    """Partition each target positive interval into complete source intervals."""
    source_low, source_high = source.positive_intervals()
    target_low, target_high = target.positive_intervals()
    if radius is not None:
        source_high = np.minimum(source_high, radius)
        target_high = np.minimum(target_high, radius)
        source_low = source_low[: source.near_center + 1]
        source_high = source_high[: source.near_center + 1]
        target_low = target_low[: target.near_center + 1]
        target_high = target_high[: target.near_center + 1]
    intervals = [
        (k, int(a), int(b)) for k, (a, b) in enumerate(zip(source_low, source_high)) if a <= b
    ]
    groups, cursor = [], 0
    for a, b in zip(target_low, target_high):
        a, b = int(a), int(b)
        if a > b:
            groups.append(())
            continue
        indices, position = [], a
        while cursor < len(intervals) and intervals[cursor][2] < a:
            cursor += 1
        while cursor < len(intervals) and position <= b:
            k, low, high = intervals[cursor]
            if low != position or high > b:
                return None
            indices.append(k)
            position = high + 1
            cursor += 1
        if position != b + 1:
            return None
        groups.append(tuple(indices))
    return tuple(groups)


class HistogramProjection:
    """One bounded map per store, without expanding to individual sample lags.

    Cross centers combine both orientations. Auto centers combine each positive
    source lag once because the corresponding negative counts are mirrored.
    Raw counts stay unweighted; the view applies the target's display weights.
    """

    @classmethod
    def compatible(cls, source, target):
        if source.sample_rate != target.sample_rate or target.max_lag > source.max_lag:
            return None
        groups = _groups(source, target)
        if groups is None:
            return None
        return cls(source, target, groups)

    def __init__(self, source, target, groups):
        self.source, self.target, self.groups = source, target, groups
        self.near_groups = _groups(source, target, radius=target.near_radius)

    def project(self, counts, *, auto=False, near=False):
        groups = self.near_groups if near else self.groups
        source_center = self.source.near_center if near else self.source.half_bins
        target_center = self.target.near_center if near else self.target.half_bins
        if (
            counts.dtype != np.dtype('int64')
            or counts.shape != (2 * source_center + 1,)
            or np.any(counts < 0)
            or groups is None
        ):
            raise ValueError('Invalid histogram projection evidence.')
        if self.source.binding == self.target.binding:
            return counts
        result = np.zeros(2 * target_center + 1, dtype=np.int64)

        def total(indices):
            value = sum(int(counts[k]) for k in indices)
            if value > MAX_INT:
                raise OverflowError('Projected correlogram counts exceed int64.')
            return value

        center = groups[0]
        result[target_center] = total(
            [source_center + k for k in center]
            + ([] if auto else [source_center - k for k in center if k])
        )
        for k, group in enumerate(groups[1:], 1):
            result[target_center + k] = total(source_center + i for i in group)
            result[target_center - k] = total(source_center - i for i in group)
        result.flags.writeable = False
        return result
