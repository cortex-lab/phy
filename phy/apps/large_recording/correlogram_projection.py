"""Exact histogram projection proved on inclusive integer sample-lag intervals."""

import numpy as np

from .correlograms import MAX_INT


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
