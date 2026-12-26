"""Descriptive statistics restricted to retained contiguous observation windows."""

from bisect import bisect_left
from decimal import ROUND_FLOOR, Decimal

import numpy as np

from .correlograms import CorrelogramGrid, PairAccumulator


def window_isi(samples, windows, sample_rate):
    intervals = []
    for start, end in windows:
        first, last = np.searchsorted(samples, [start, end])
        intervals.append(np.diff(samples[first:last]) / sample_rate)
    return np.concatenate(intervals) if intervals else np.array([], dtype=np.float64)


def _window_chance_baseline(
    counts,
    n_samples,
    bin_samples,
    n_positive_bins,
    *,
    exclusion_samples=0,
    exclude_auto=False,
    exclude_cross=False,
):
    """Mean off-center bin expectation under uniform independent sample clocks.

    Condition on each unit's count in this observation window, and place its
    spikes independently with replacement on the ``n_samples`` integer clocks.
    At a positive delay d there are ``n_samples - d`` possible clock pairs.
    Average their probabilities over the displayed positive bins, including
    zero exposure where a bin extends beyond this window. Negative bins have
    the same expectation. Auto pairs use the factorial count n*(n-1), excluding
    self-pairs. The folded central bin has a different convention and is excluded.
    Optional pair exclusion also removes its clock exposure, while the mean's
    denominator remains the number of all displayed off-center bins.

    This is an exact mean of the off-center null expectations, not an exact
    null curve (which tapers with lag), a confidence bound, or a recording-wide
    firing rate. It assumes stationarity only within this evidence window.
    """
    counts = np.asarray(counts, dtype=np.float64)
    pairs = np.outer(counts, counts)
    pairs[np.diag_indices(len(counts))] -= counts
    if not n_positive_bins:
        return np.zeros_like(pairs)
    length = int(n_samples)
    first = int(bin_samples)
    last = min((int(n_positive_bins) + 1) * first - 1, length - 1)
    n_delays = max(0, last - first + 1)
    exposure = n_delays * (2 * length - first - last) / 2
    probability = exposure / length**2 / n_positive_bins
    if not (exclude_auto or exclude_cross):
        return pairs * probability
    # A cutoff can remove part of an off-center bin. Keep the denominator equal
    # to the number of displayed off-center bins, including fully masked bins.
    first = max(first, exclusion_samples + 1)
    n_delays = max(0, last - first + 1)
    exposure = n_delays * (2 * length - first - last) / 2
    filtered = exposure / length**2 / n_positive_bins
    probabilities = np.full(pairs.shape, filtered if exclude_cross else probability)
    np.fill_diagonal(probabilities, filtered if exclude_auto else probability)
    return pairs * probabilities


def _exclusion_sample_radius(exclusion_ms, sample_rate):
    """Floor a decimal millisecond radius without rounding an integer boundary down."""
    try:
        width = float(exclusion_ms)
    except (TypeError, ValueError) as error:
        raise ValueError('exclusion_ms must be finite and nonnegative.') from error
    if not np.isfinite(width) or width < 0:
        raise ValueError('exclusion_ms must be finite and nonnegative.')
    # Decimal input spellings preserve boundaries such as 0.3 ms * 30000 Hz = 9,
    # while genuinely fractional radii still exclude only integer delays below it.
    radius = Decimal(str(exclusion_ms)) * Decimal(str(sample_rate)) / 1000
    return min(int(radius.to_integral_value(rounding=ROUND_FLOOR)), 2**63 - 1)


def _excluded_positive_correlograms(
    ticks,
    labels,
    n_clusters,
    sample_rate,
    bin_size,
    window_size,
    exclusion_samples,
    exclude_auto,
    exclude_cross,
):
    """Count integer-lag pairs with a temporary exclusion mask before binning.

    Like phylib's shift kernel, use linear temporary storage and retire a source
    only when its partners exceed the maximum displayed lag. A short excluded
    pair must not retire that source: its later partners may have valid delays.
    """
    assert sample_rate > 0
    assert np.all(np.diff(ticks) >= 0), 'The spike times must be increasing.'
    bin_size = np.clip(bin_size, 1e-5, 1e5)
    bin_samples = int(sample_rate * bin_size)
    assert bin_samples >= 1
    window_size = np.clip(window_size, 1e-5, 1e5)
    n_positive_bins = int(0.5 * window_size / bin_size)
    result = np.zeros((n_clusters, n_clusters, n_positive_bins + 1), dtype=np.int64)
    active = np.ones(len(ticks), dtype=bool)
    shift = 1
    while active[:-shift].any():
        delays = ticks[shift:] - ticks[:-shift]
        active[:-shift][delays >= (n_positive_bins + 1) * bin_samples] = False
        keep = active[:-shift].copy()
        if exclude_auto and exclude_cross:
            keep &= delays > exclusion_samples
        else:
            same = labels[:-shift] == labels[shift:]
            eligible = same if exclude_auto else ~same
            keep &= ~eligible | (delays > exclusion_samples)
        indices = np.ravel_multi_index(
            (labels[:-shift][keep], labels[shift:][keep], delays[keep] // bin_samples),
            result.shape,
        )
        increments = np.bincount(indices)
        result.ravel()[: len(increments)] += increments
        shift += 1
    return result


def _centered_chance(counts, length, grid, radius, exclude_auto, exclude_cross, normalized):
    pairs = np.outer(counts, counts).astype(float)
    pairs[np.diag_indices(len(counts))] -= counts
    low, high = grid.positive_intervals()
    low, high = low[1:], np.minimum(high[1:], int(length) - 1)
    weights = (
        grid.display_weights()[grid.half_bins + 1 :] if normalized else np.ones(grid.half_bins)
    )

    def probability(cutoff):
        first = np.maximum(low, cutoff + 1).astype(float)
        last = high.astype(float)
        n = np.maximum(0, last - first + 1)
        return (
            np.sum(n * (2 * float(length) - first - last) / 2 * weights)
            / float(length) ** 2
            / max(1, grid.half_bins)
        )

    raw, filtered = probability(-1), probability(radius)
    probabilities = np.full(pairs.shape, filtered if exclude_cross else raw)
    np.fill_diagonal(probabilities, filtered if exclude_auto else raw)
    return pairs * probabilities


def window_correlograms(
    samples,
    clusters,
    windows,
    cluster_ids,
    sample_rate,
    bin_size,
    window_size,
    return_baseline=False,
    *,
    exclusion_ms=0.3,
    exclude_auto=False,
    exclude_cross=False,
    display_normalized=False,
    memory_bytes=67108864,
):
    """Exact window-local counts using the same centered grid as full evidence.

    Windows are independent: no pair crosses their boundaries. Self rows are
    excluded, auto center counts unordered pairs once, and cross center sums
    temporal orientations. The optional baseline is the finite-clock mean over
    off-center bins; ``display_normalized`` applies the same lattice weights as
    the view to that baseline. Returned histogram counts always stay raw int64.
    """
    radius = _exclusion_sample_radius(exclusion_ms, sample_rate)
    grid = CorrelogramGrid(sample_rate, bin_size, window_size)
    ids = np.asarray(cluster_ids)
    n = len(ids)
    if n == 0:
        empty = np.zeros((0, 0, grid.n_bins), dtype=np.int64)
        return (empty, np.zeros((0, 0))) if return_baseline else empty
    if len(np.unique(ids)) != n or len(samples) != len(clusters) or not len(windows):
        raise ValueError('Distinct units, aligned samples and observation windows required.')
    pair_count = n * (n + 1) // 2
    fixed = (3 * pair_count + n) * grid.n_bins * 8 + n * n * 16 + 1048576
    if fixed >= memory_bytes:
        raise ValueError('Sampled correlogram outputs exceed memory budget.')
    graph = [(a, b) for a in range(n) for b in range(a, n)]
    batch = min(4096, max(1, (memory_bytes - fixed) // 1024))
    tail = min(max(1, len(samples)), (memory_bytes - fixed) // 256 - batch)
    if tail <= 0:
        raise ValueError('Sampled correlogram outputs exceed memory budget.')
    accumulator = PairAccumulator(
        grid,
        graph,
        batch_size=batch,
        max_tail=tail,
        max_bytes=memory_bytes,
        exclusion_ms=exclusion_ms,
        exclude_auto=exclude_auto,
        exclude_cross=exclude_cross,
    )
    baseline = np.zeros((n, n), dtype=float)
    sorted_order = np.argsort(ids)
    sorted_ids = ids[sorted_order]
    for first_tick, last_tick in windows:
        start, end = int(first_tick), int(last_tick)
        if not 0 <= start < end:
            raise ValueError('Observation windows must have positive integer-clock exposure.')
        # Bisect in place: np.searchsorted with Python-int keys may cast every
        # sample to a common dtype (a full copy per window, float64 for uint64).
        first = bisect_left(samples, start)
        last = bisect_left(samples, end, first)
        if last - first > tail:
            raise ValueError('Sampled observation window exceeds row/scratch budget.')
        selected = np.isin(clusters[first:last], ids)
        ticks = np.asarray(samples[first:last][selected], dtype=np.int64) - start
        labels = sorted_order[np.searchsorted(sorted_ids, clusters[first:last][selected])]
        counts = np.bincount(labels, minlength=n)
        if np.any(counts > 46340):
            raise ValueError(
                'Evidence window has too many spikes for exact correlogram counts; prepare shorter windows.'
            )
        accumulator.seed_context(np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64))
        for i in range(0, len(ticks), batch):
            accumulator.feed(ticks[i : i + batch], labels[i : i + batch])
        if return_baseline:
            baseline += _centered_chance(
                counts, end - start, grid, radius, exclude_auto, exclude_cross, display_normalized
            )
    result = np.empty((n, n, grid.n_bins), dtype=np.int64)
    for a in range(n):
        for b in range(n):
            result[a, b] = accumulator.pair(a, b)
    return (result, baseline) if return_baseline else result
