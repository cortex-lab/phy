"""Exact jitter-adjusted contamination: weights, pairs, streaming and windows."""

import numpy as np
import pytest

from ..jitter import (
    MIN_EXPECTED,
    GroupedJitterAccumulator,
    JitterAccumulator,
    JitterUnavailable,
    integer_weights,
    pair_counts,
    parameters,
    summary_scalars,
    weights,
    window_curve,
)


def _reference_weights(censor, viol, jitter):
    # Direct law of the difference of two independent uniform offsets.
    m = 2 * jitter + 1
    reach = 2 * jitter + viol
    out = np.zeros(reach + 1)
    for dt in range(reach + 1):
        for a in range(-jitter, jitter + 1):
            for b in range(-jitter, jitter + 1):
                if censor <= abs(dt + a - b) <= viol:
                    out[dt] += 1 / (m * m)
    return out


def _brute(ticks, censor, viol, jitter, bin_samples, n_bins):
    # Literal pair loops: every pair once, counted in its earlier spike's bin.
    w = weights(censor, viol, jitter)
    observed, expected = np.zeros(n_bins, dtype=np.int64), np.zeros(n_bins)
    ticks = np.sort(np.asarray(ticks, dtype=np.int64))
    for i in range(len(ticks)):
        for j in range(i + 1, len(ticks)):
            dt = ticks[j] - ticks[i]
            if dt >= len(w):
                break
            expected[ticks[i] // bin_samples] += w[dt]
            observed[ticks[i] // bin_samples] += censor <= dt <= viol
    return observed, expected


def test_parameters_truncate_like_dartsort():
    assert parameters(30000) == (9, 30, 600)
    assert parameters(30000.0) == (9, 30, 600)
    assert parameters(25000) == (7, 25, 500)
    assert parameters(32000) == (9, 32, 640)
    with pytest.raises(JitterUnavailable):
        parameters(0)
    with pytest.raises(JitterUnavailable):
        parameters(float('nan'))


@pytest.mark.parametrize('censor,viol,jitter', [(2, 5, 4), (0, 3, 2), (1, 1, 3), (3, 7, 1)])
def test_weights_match_reference_and_integer_form(censor, viol, jitter):
    w = weights(censor, viol, jitter)
    assert len(w) == 2 * jitter + viol + 1
    np.testing.assert_allclose(w, _reference_weights(censor, viol, jitter), atol=1e-15)
    table, scale = integer_weights(censor, viol, jitter)
    assert table.dtype == np.int64 and scale == (2 * jitter + 1) ** 2
    np.testing.assert_allclose(table / scale, w, rtol=0, atol=1e-15)


def test_weights_at_30khz_reach_41_ms():
    censor, viol, jitter = parameters(30000)
    table, scale = integer_weights(censor, viol, jitter)
    assert len(table) == 1231
    np.testing.assert_allclose(table / scale, weights(censor, viol, jitter), atol=1e-15)
    assert table[-1] == 1 and np.all(table > 0)


def _train(rng, n, span, bursts=True):
    ticks = rng.integers(0, span, n)
    if bursts:
        # Bursts, double detections and exact ties.
        base = rng.choice(ticks, n // 5)
        ticks = np.r_[ticks, base + rng.integers(0, 40, len(base)), base[:5], base[:3] + 9]
    return np.sort(np.clip(ticks, 0, span - 1))


@pytest.mark.parametrize('seed', [0, 1, 2])
def test_pair_counts_equal_literal_loops(seed):
    rng = np.random.default_rng(seed)
    censor, viol, jitter, bin_samples, n_bins = 2, 6, 10, 500, 9
    ticks = _train(rng, 700, bin_samples * n_bins)
    table, scale = integer_weights(censor, viol, jitter)
    observed, expected = pair_counts(
        ticks, len(ticks), censor, viol, 2 * jitter + viol, table, bin_samples, n_bins
    )
    ref_observed, ref_expected = _brute(ticks, censor, viol, jitter, bin_samples, n_bins)
    np.testing.assert_array_equal(observed, ref_observed)
    np.testing.assert_allclose(expected / scale, ref_expected, rtol=1e-12)
    assert observed.sum() > 0


def test_streaming_is_chunk_invariant_and_exact(monkeypatch):
    from .. import jitter as module

    rng = np.random.default_rng(5)
    fs = 10000.0  # censor 3, viol 10, jitter 200, reach 410
    censor, viol, jitter = parameters(fs)
    bin_samples, n_bins = 20000, 6
    ticks = _train(rng, 1500, bin_samples * n_bins)
    whole = JitterAccumulator(fs, bin_samples, n_bins)
    whole.feed(ticks, final=True)
    ref_observed, ref_expected = _brute(ticks, censor, viol, jitter, bin_samples, n_bins)
    np.testing.assert_array_equal(whole.observed, ref_observed)
    np.testing.assert_allclose(whole.expected / whole.scale, ref_expected, rtol=1e-12)
    # Small vectorized blocks and arbitrary input chunks, including empty ones
    # and splits inside tied ticks, give identical integer counters.
    monkeypatch.setattr(module, 'BLOCK_SPIKES', 7)
    for split_seed in range(3):
        cuts = np.sort(np.random.default_rng(split_seed).integers(0, len(ticks), 25))
        acc = JitterAccumulator(fs, bin_samples, n_bins)
        for part in np.split(ticks, cuts):
            acc.feed(part)
        acc.feed(np.empty(0, dtype=np.int64), final=True)
        np.testing.assert_array_equal(acc.observed, whole.observed)
        np.testing.assert_array_equal(acc.expected, whole.expected)
        # Pending spikes never exceed those within the reach of the last tick.
        assert len(acc.pending) == 0


def test_streaming_pending_is_bounded_and_ordered():
    acc = JitterAccumulator(30000, 54000000, 1, max_pending=3)
    acc.feed(np.array([0, 10, 5000]))
    assert acc.pending.tolist() == [5000]
    with pytest.raises(JitterUnavailable, match='monotonic'):
        acc.feed(np.array([10]))
    acc = JitterAccumulator(30000, 54000000, 1, max_pending=3)
    with pytest.raises(JitterUnavailable, match='budget'):
        acc.feed(np.arange(4))


def test_windows_sum_bins_and_censor_low_expected():
    observed = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13])
    scale = 49
    expected = np.full(14, 2 * scale)  # 2 expected pairs per 30 min bin
    expected[:2] = 0
    centres, curve = window_curve(observed, expected, scale)
    assert centres.tolist() == [0, 1, 2, 3, 4, 5, 6, 7]
    # Window centred at 0 h holds bins 0..5: expected 8 >= 4.6.
    assert curve[0] == pytest.approx(observed[:6].sum() / 8)
    assert curve[3] == pytest.approx(observed[0:12].sum() / 20)
    assert curve[7] == pytest.approx(observed[8:].sum() / 12)
    expected = np.zeros(14, dtype=np.int64)
    expected[5] = int(4.5 * scale)
    _, curve = window_curve(observed, expected, scale)
    assert np.isnan(curve).all()
    expected[5] = int(MIN_EXPECTED * scale) + 1
    _, curve = window_curve(observed, expected, scale)
    assert np.isfinite(curve[:6]).all() and np.isnan(curve[6:]).all()


def test_summary_median_leaves_nan_windows_out():
    scale = 9
    observed = np.array([4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2])
    expected = np.zeros(21, dtype=np.int64)
    expected[0] = 8 * scale
    expected[-1] = 10 * scale
    values = summary_scalars(observed, expected, scale)
    _, curve = window_curve(observed, expected, scale)
    finite = curve[np.isfinite(curve)]
    assert len(finite) < len(curve)
    assert values['jitter_median'] == pytest.approx(np.median(finite))
    assert values['jitter_observed_total'] == 6
    assert values['jitter_expected_total'] == 18
    assert values['jitter_index'] == pytest.approx(6 / 18)
    empty = summary_scalars(np.zeros(3, dtype=np.int64), np.zeros(3, dtype=np.int64), scale)
    assert empty['jitter_median'] is None and empty['jitter_index'] is None


def test_poisson_with_foreign_spikes_reads_as_contamination():
    # A refractory unit scores 0 and independent Poisson firing about 1. Mixed
    # with a fraction f of independent spikes it scores about 1 - (1 - f) ** 2.
    rng = np.random.default_rng(11)
    fs, seconds = 30000, 4000
    span = fs * seconds
    isi = rng.exponential(fs / 20, 200000) + 2 * fs // 1000  # 2 ms refractory
    unit = np.cumsum(isi).astype(np.int64)
    unit = unit[unit < span]
    foreign = np.sort(rng.integers(0, span, len(unit) // 4))
    f = len(foreign) / (len(unit) + len(foreign))
    bin_samples = span
    clean = JitterAccumulator(fs, bin_samples, 1)
    clean.feed(unit, final=True)
    mixed = JitterAccumulator(fs, bin_samples, 1)
    mixed.feed(np.sort(np.r_[unit, foreign]), final=True)
    clean_value = summary_scalars(clean.observed, clean.expected, clean.scale)['jitter_index']
    mixed_value = summary_scalars(mixed.observed, mixed.expected, mixed.scale)['jitter_index']
    assert clean_value == 0
    assert mixed_value == pytest.approx(1 - (1 - f) ** 2, rel=0.15)
    poisson = JitterAccumulator(fs, bin_samples, 1)
    poisson.feed(np.sort(rng.integers(0, span, 80000)), final=True)
    value = summary_scalars(poisson.observed, poisson.expected, poisson.scale)['jitter_index']
    assert value == pytest.approx(1, rel=0.1)


@pytest.mark.parametrize('block', [3, 1 << 20])
def test_grouped_accumulator_equals_per_unit_trains(monkeypatch, block):
    from .. import jitter as module

    monkeypatch.setattr(module, 'BLOCK_SPIKES', block)
    rng = np.random.default_rng(3)
    fs, bin_samples, n_bins, n_units = 10000.0, 20000, 5, 4
    ticks = _train(rng, 1200, bin_samples * n_bins)
    units = rng.integers(0, n_units, len(ticks))
    units[: len(units) // 3] = 1  # Uneven units; ties across and within units.
    rng.shuffle(units)
    grouped = GroupedJitterAccumulator(fs, bin_samples, n_bins, n_units)
    for part, labels in zip(np.array_split(ticks, 13), np.array_split(units, 13)):
        grouped.feed(part, labels)
    observed, expected = grouped.finish()
    for unit in range(n_units):
        single = JitterAccumulator(fs, bin_samples, n_bins)
        single.feed(ticks[units == unit], final=True)
        np.testing.assert_array_equal(observed[unit], single.observed)
        np.testing.assert_array_equal(expected[unit], single.expected)
    assert observed.sum() > 0
    # Pending spikes span all units but only the reach of the last tick.
    grouped = GroupedJitterAccumulator(fs, bin_samples, n_bins, n_units, max_pending=2)
    grouped.feed(np.array([0, 5, 9000]), np.array([0, 1, 2]))
    assert grouped.pending_ticks.tolist() == [9000]
    with pytest.raises(JitterUnavailable, match='catalog'):
        grouped.feed(np.array([9001]), np.array([n_units]))
    with pytest.raises(JitterUnavailable, match='budget'):
        grouped.feed(np.array([9002, 9003]), np.array([0, 0]))


def test_refractory_accumulator_carries_jitter_of_the_raw_train():
    from ..refractory import RefractoryAccumulator

    rng = np.random.default_rng(8)
    fs = 30000
    bin_samples = 1800 * fs
    span = 3 * bin_samples
    ticks = _train(rng, 3000, span)
    amplitudes = rng.normal(size=len(ticks))
    rp = RefractoryAccumulator(fs, span, [[0, span]], max_component=100000)
    for part, amps in zip(np.array_split(ticks, 7), np.array_split(amplitudes, 7)):
        rp.feed(part, amps)
    result = rp.finish()
    reference = JitterAccumulator(fs, bin_samples, 3)
    reference.feed(ticks, final=True)
    # Raw ticks, not the RP de-duplicated train; the censor plays that role.
    assert result['duplicates_removed'] > 0
    np.testing.assert_array_equal(result['jitter_observed'], reference.observed)
    np.testing.assert_array_equal(result['jitter_expected'], reference.expected)
    centres, curve = window_curve(reference.observed, reference.expected, reference.scale)
    np.testing.assert_array_equal(result['window_centres_h'], centres)
    np.testing.assert_array_equal(result['jitter_contamination'], curve)
    assert not result['jitter_contamination'].flags.writeable
    scalars = summary_scalars(reference.observed, reference.expected, reference.scale)
    assert {k: result[k] for k in scalars} == scalars
    # RP stays available at rates too low for jitter windows.
    slow = RefractoryAccumulator(600, 600 * 7200, [[0, 600 * 7200]])
    slow.feed(np.array([0, 5, 9]), np.ones(3))
    result = slow.finish()
    assert result['status'] == 'ready' and result['jitter_status'] == 'unavailable'
    assert 'jitter_contamination' not in result
    # A burst beyond the jitter pending budget drops only the jitter counters.
    dense = RefractoryAccumulator(fs, span, [[0, span]], max_component=8)
    dense.feed(np.arange(0, 400, 20), np.ones(20))
    result = dense.finish()
    assert result['status'] == 'ready' and result['spikes'].sum() == 20
    assert result['jitter_status'] == 'unavailable'
    assert 'budget' in result['jitter_message']
