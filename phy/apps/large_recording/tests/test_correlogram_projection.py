"""Integer-clock projection checked against independently enumerated lag pairs."""

from bisect import bisect_right
from fractions import Fraction
from itertools import combinations

import numpy as np
import pytest

from phy.apps.large_recording.correlogram_engine import CorrelogramEngine
from phy.apps.large_recording.correlogram_projection import (
    HistogramProjection,
    resolve_correlogram_crop,
)
from phy.apps.large_recording.correlogram_store import build_correlogram_store
from phy.apps.large_recording.correlograms import CorrelogramGrid
from phy.apps.large_recording.live_summaries import LiveSummaryEngine
from phy.apps.large_recording.tests.test_refractory_engine import make_package


def oracle(ticks, labels, grid, auto=False, near=False):
    """Use rational interval comparisons, independent of production bin arithmetic."""
    center = grid.near_center if near else grid.half_bins
    counts = np.zeros(2 * center + 1, dtype=np.int64)
    width = Fraction(str(grid.sample_rate)) * Fraction(str(grid.bin_size))
    window = Fraction(str(grid.sample_rate)) * Fraction(str(grid.window_size)) / 2
    edges = [Fraction(2 * k - 1, 2) * width for k in range(1, center + 1)]
    for i, j in combinations(range(len(ticks)), 2):
        if (labels[i] == labels[j]) != auto:
            continue
        delta = int(ticks[j]) - int(ticks[i])
        if delta > window or (near and delta > grid.near_radius):
            continue
        k = bisect_right(edges, Fraction(delta))
        sign = 1 if labels[i] <= labels[j] else -1
        counts[center + sign * k] += 1
        if auto and k:
            counts[center - sign * k] += 1
    return counts


@pytest.mark.parametrize('auto', [False, True])
@pytest.mark.parametrize('near', [False, True])
@pytest.mark.parametrize(
    'fs,width,window',
    [
        (30000, 0.001, 0.1),
        (30000, 0.0006, 0.1),
        (30000, 0.0002, 0.1),
        (20000, 0.001, 0.0497),
        (44100, 0.001, 0.1),
    ],
)
def test_exact_projection_matches_timestamp_oracle(fs, width, window, auto, near):
    source = CorrelogramGrid(fs, 0.0002, 0.1)
    target = CorrelogramGrid(fs, width, window)
    projection = HistogramProjection.compatible(source, target)
    assert projection is not None
    # Edge lags, half ties, both orientations and a reproducible spike train.
    ticks = np.unique(
        np.r_[
            0,
            1,
            2,
            3,
            8,
            9,
            14,
            15,
            747,
            750,
            751,
            752,
            source.max_lag - 1,
            source.max_lag,
            source.max_lag + 1,
            np.random.default_rng(42).integers(0, source.max_lag + 1, 70),
        ]
    ).astype(np.int64)
    labels = np.zeros(len(ticks), dtype=np.int64) if auto else np.arange(len(ticks)) % 2
    actual = projection.project(oracle(ticks, labels, source, auto, near), auto=auto, near=near)
    np.testing.assert_array_equal(actual, oracle(ticks, labels, target, auto, near))
    if not auto:
        reverse = projection.project(oracle(ticks, labels, source, auto, near)[::-1], near=near)
        np.testing.assert_array_equal(reverse, actual[::-1])


@pytest.mark.parametrize(
    'width,window',
    [
        (0.0004, 0.1),
        (0.001, 0.05),
        (0.0002, 0.05),
        (0.0002, 0.0498),
        (0.001, 0.1002),
    ],
)
def test_partial_source_intervals_require_exact_demand(width, window):
    source = CorrelogramGrid(30000, 0.0002, 0.1)
    target = CorrelogramGrid(30000, width, window)
    assert HistogramProjection.compatible(source, target) is None


def test_auto_center_is_folded_once_and_projection_checks_overflow():
    source = CorrelogramGrid(30000, 0.0002, 0.1)
    target = CorrelogramGrid(30000, 0.001, 0.1)
    projection = HistogramProjection.compatible(source, target)
    value = np.zeros(source.n_bins, dtype=np.int64)
    value[source.half_bins] = 2
    value[source.half_bins - 1] = value[source.half_bins + 1] = 3
    assert projection.project(value, auto=True)[target.half_bins] == 5
    assert projection.project(value)[target.half_bins] == 8
    value[source.half_bins] = np.iinfo(np.int64).max
    before = value.copy()
    with pytest.raises(OverflowError):
        projection.project(value, auto=True)
    np.testing.assert_array_equal(value, before)


@pytest.mark.parametrize(
    'width,window,compatible', [(0.001, 0.1, True), (0.0004, 0.1, False), (0.0002, 0.05, False)]
)
def test_store_projection_or_exact_demand_cached_without_second_scan(
    tmp_path, monkeypatch, width, window, compatible
):
    from phy.apps.large_recording import correlogram_engine

    full, package = make_package(tmp_path)
    ticks = np.load(full / 'spike_times.npy').reshape(-1)
    labels = np.load(full / 'spike_clusters.npy').reshape(-1)
    np.save(package / 'similar_templates.npy', np.ones((3, 3)))
    build_correlogram_store(package, batch_size=3)
    target = CorrelogramGrid(30000, width, window)
    calls = []
    original = correlogram_engine.source_batches

    def counted(*args, **kwargs):
        calls.append(True)
        yield from original(*args, **kwargs)

    monkeypatch.setattr(correlogram_engine, 'source_batches', counted)
    expressions = {0: {'kind': 'source', 'unit': 0}, 1: {'kind': 'source', 'unit': 1}}
    with LiveSummaryEngine(package, batch_size=3) as reader:
        engine = CorrelogramEngine(reader)
        result = engine.resolve(expressions, target, dedup=False)
        assert bool(calls) != compatible
        for pair, item in result.items():
            selected = np.isin(labels, pair)
            # Auto oracle counts only this unit; cross has both units.
            np.testing.assert_array_equal(
                item['counts'],
                oracle(ticks[selected], labels[selected], target, pair[0] == pair[1]),
            )
        calls.clear()
        for exclude in (True, False, True):
            result = engine.resolve(
                expressions, target, dedup=False, exclude_auto=exclude, exclude_cross=exclude
            )
            for pair, item in result.items():
                selected = np.isin(labels, pair)
                expected = oracle(ticks[selected], labels[selected], target, pair[0] == pair[1])
                if exclude:
                    near = oracle(
                        ticks[selected], labels[selected], target, pair[0] == pair[1], True
                    )
                    k = target.near_center
                    expected[target.half_bins - k : target.half_bins + k + 1] -= near
                np.testing.assert_array_equal(item['counts'], expected)
        assert not calls


def test_integer_clock_compatibility_can_admit_even_ratio_with_empty_bins():
    source = CorrelogramGrid(1000, 0.0002, 0.01)
    target = CorrelogramGrid(1000, 0.0004, 0.01)
    projection = HistogramProjection.compatible(source, target)
    assert projection is not None
    ticks = np.arange(7, dtype=np.int64)
    labels = ticks % 2
    np.testing.assert_array_equal(
        projection.project(oracle(ticks, labels, source)), oracle(ticks, labels, target)
    )
    assert HistogramProjection.compatible(source, CorrelogramGrid(2000, 0.0004, 0.01)) is None


@pytest.mark.parametrize('width', [0.0002, 0.0006, 0.001, 0.0014])
def test_crop_resolver_uses_only_complete_intervals_and_matches_brute_counts(width):
    source = CorrelogramGrid(30000, 0.0002, 0.1)
    requested = CorrelogramGrid(30000, width, 0.05)
    effective = resolve_correlogram_crop(source, requested)
    assert effective is not None
    assert effective is not requested
    assert effective.max_lag == 746  # Same stored edge for every supported odd rebin.
    assert requested.max_lag - effective.max_lag <= 6
    projection = HistogramProjection.compatible(source, effective)
    assert projection is not None
    ticks = np.array([0, 1, 745, 746, 747, 750, 752, 760, 1500], dtype=np.int64)
    labels = np.arange(len(ticks)) % 2
    source_counts = oracle(ticks, labels, source)
    np.testing.assert_array_equal(
        projection.project(source_counts), oracle(ticks, labels, effective)
    )
    # Check folded autos and near corrections at the same cropped endpoint.
    for auto in (False, True):
        for near in (False, True):
            np.testing.assert_array_equal(
                projection.project(
                    oracle(ticks, labels, source, auto, near), auto=auto, near=near
                ),
                oracle(ticks, labels, effective, auto, near),
            )
    assert effective.max_lag <= requested.max_lag <= source.max_lag
    assert effective.window_size < requested.window_size


def test_crop_resolver_preserves_exact_request_and_declines_unsupported_width():
    source = CorrelogramGrid(30000, 0.0002, 0.1)
    exact = CorrelogramGrid(30000, 0.001, 0.1)
    assert resolve_correlogram_crop(source, exact) is exact
    unsupported = CorrelogramGrid(30000, 0.0004, 0.05)
    assert resolve_correlogram_crop(source, unsupported) is None


def test_crop_resolver_never_shrinks_a_larger_request(monkeypatch):
    source = CorrelogramGrid(30000, 0.0002, 0.1)
    requested = CorrelogramGrid(30000, 0.0002, 0.1002)
    monkeypatch.setattr(
        HistogramProjection,
        'compatible',
        lambda *args: pytest.fail('A larger request must be rejected before projection'),
    )
    assert resolve_correlogram_crop(source, requested) is None


@pytest.mark.parametrize('width,window', [(0.0002, 20), (0.0000002, 0.01), (0.00000002, 0.002)])
def test_crop_resolver_bounds_failed_projection_attempts(monkeypatch, width, window):
    source = CorrelogramGrid(1000, width, 2 * window)
    requested = CorrelogramGrid(1000, width, window)
    attempts = []

    def incompatible(source, target):
        attempts.append(target.max_lag)
        return None

    monkeypatch.setattr(HistogramProjection, 'compatible', incompatible)
    assert resolve_correlogram_crop(source, requested) is None
    # One initial check plus at most two distinct nearby integer endpoints,
    # even with many empty bins or a large requested bin count.
    assert len(attempts) <= 3
    assert len(attempts[1:]) == len(set(attempts[1:]))
    assert all(requested.max_lag - radius <= 1 for radius in attempts)


def test_prepared_merged_auto_projects_before_target_center_fold(tmp_path):
    full, package = make_package(tmp_path)
    ticks = np.load(full / 'spike_times.npy').reshape(-1)
    labels = np.load(full / 'spike_clusters.npy').reshape(-1)
    np.save(package / 'similar_templates.npy', np.ones((3, 3)))
    build_correlogram_store(package, batch_size=3)
    target = CorrelogramGrid(30000, 0.001, 0.1)
    expressions = {
        9: {
            'kind': 'union',
            'parts': [{'kind': 'source', 'unit': 0}, {'kind': 'source', 'unit': 1}],
        }
    }
    selected = labels < 2
    with LiveSummaryEngine(package, batch_size=3) as reader:
        reader._open = lambda *a, **k: pytest.fail('Representable merged ACG must reuse store')
        engine = CorrelogramEngine(reader)
        for exclude in (False, True):
            item = engine.resolve(expressions, target, dedup=False, exclude_auto=exclude)[9, 9]
            expected = oracle(ticks[selected], np.zeros(selected.sum()), target, auto=True)
            if exclude:
                near = oracle(
                    ticks[selected], np.zeros(selected.sum()), target, auto=True, near=True
                )
                k = target.near_center
                expected[target.half_bins - k : target.half_bins + k + 1] -= near
            np.testing.assert_array_equal(item['counts'], expected)


def test_prepared_deduplicated_acg_projects_with_spacing_proof(tmp_path):
    from phy.apps.large_recording.tests.test_refractory import brute

    full, package = make_package(tmp_path)
    ticks = np.load(full / 'spike_times.npy').reshape(-1)
    amplitudes = np.load(full / 'amplitudes.npy').reshape(-1)
    labels = np.load(full / 'spike_clusters.npy').reshape(-1)
    build_correlogram_store(package, batch_size=3, neighbors=0)
    target = CorrelogramGrid(30000, 0.001, 0.1)
    selected = labels == 0
    kept = brute(ticks[selected], amplitudes[selected])
    dedup_ticks = ticks[selected][kept]
    expected = oracle(dedup_ticks, np.zeros(len(dedup_ticks)), target, auto=True)
    with LiveSummaryEngine(package, batch_size=3) as reader:
        reader._open = lambda *a, **k: pytest.fail('Representable dedup ACG must reuse store')
        engine = CorrelogramEngine(reader)
        for exclude in (False, True):
            item = engine.resolve(
                {0: {'kind': 'source', 'unit': 0}}, target, dedup=True, exclude_auto=exclude
            )[0, 0]
            np.testing.assert_array_equal(item['counts'], expected)
