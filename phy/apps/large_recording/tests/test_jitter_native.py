"""Check the accelerated jitter sweep against direct enumeration."""

import numpy as np
import pytest


@pytest.fixture
def sweep():
    module = pytest.importorskip('phy.apps.large_recording._correlograms')
    if not hasattr(module, '_jitter_pairs'):
        pytest.skip('Rebuild the optional jitter sweep.')
    return module._jitter_pairs


@pytest.mark.parametrize('rate', [1000, 25000, 30000])
def test_native_owned_pairs(sweep, rate):
    rng = np.random.default_rng(rate)
    censor, viol, jitter = (int(ms * rate / 1000) for ms in (0.3, 1, 20))
    m = 2 * jitter + 1
    reach = 2 * jitter + viol
    # Directly enumerate the offset shifts that produce a violation.
    shifts = np.arange(-viol, viol + 1)
    shifts = shifts[np.abs(shifts) >= censor]
    table = np.maximum(0, m - abs(np.arange(reach + 1)[:, None] - shifts)).sum(axis=1, dtype='i8')
    ticks = np.sort(np.r_[rng.integers(0, 5000, 250), [0] * 40, censor, viol, reach, reach + 1])
    ticks += 50000
    for done in [0, 1, 21, 100, len(ticks)]:
        actual = np.frombuffer(
            sweep(ticks, done, table, censor, viol, 1000, 5), dtype=np.int64
        ).reshape(2, 5)
        expected = np.zeros((2, 5), dtype=np.int64)
        for i, t in enumerate(ticks[:done]):
            dt = ticks[i + 1 :] - t
            expected[0, t // 1000 - 50] += ((dt >= censor) & (dt <= viol)).sum()
            expected[1, t // 1000 - 50] += table[dt[dt <= reach]].sum()
        np.testing.assert_array_equal(actual, expected)


def test_native_sweep_validates_ranges_and_overflow(sweep):
    ticks = np.zeros(3, dtype=np.int64)
    table = np.ones(2, dtype=np.int64)
    for array in (ticks.astype('i4'), np.array([3, 1, 2], dtype='i8'), np.arange(3, dtype='i8')):
        with pytest.raises(ValueError):
            sweep(array, 3, table, 0, 1, 1, 1)
    with pytest.raises(ValueError):
        sweep(ticks, 4, table, 0, 1, 1, 1)
    with pytest.raises(OverflowError):
        sweep(ticks, 3, table * np.iinfo(np.int64).max, 0, 1, 1, 1)


def test_grouped_native_matches_separate_units(sweep):
    from phy.apps.large_recording._correlograms import _jitter_groups

    rng = np.random.default_rng(2026)
    ticks = np.sort(rng.integers(10000, 10400, 500, dtype='i8'))
    units = rng.integers(0, 7, len(ticks), dtype='i8')
    table = np.arange(60, 0, -1, dtype='i8')
    for done in (1, 150, 500):
        rows = _jitter_groups(ticks, units, done, table, 0, 9, 100, 4, 8)
        actual = np.frombuffer(rows, dtype='i8').reshape(2, 8, 4)
        for u in range(8):
            idx = units == u
            n = int(idx[:done].sum())
            expected = np.zeros((2, 4), dtype='i8')
            if n:
                offset = int(ticks[idx][0] // 100) - 100
                data = sweep(ticks[idx], n, table, 0, 9, 100, 4 - offset)
                expected[:, offset:] = np.frombuffer(data, dtype='i8').reshape(2, -1)
            np.testing.assert_array_equal(actual[:, u], expected)

    for invalid in (units[:-1], units - 8, units + 8):
        with pytest.raises(ValueError):
            _jitter_groups(ticks, invalid, 500, table, 0, 9, 100, 4, 8)


def test_grouped_and_single_native_match_numpy_across_chunks(sweep, monkeypatch):
    from phy.apps.large_recording import jitter

    rng = np.random.default_rng(42)
    ticks = np.sort(rng.integers(0, 100000, 9000, dtype=np.int64))
    units = rng.integers(0, 7, len(ticks), dtype=np.int64)

    def counters():
        grouped = jitter.GroupedJitterAccumulator(30000, 10000, 10, 7)
        singles = [jitter.JitterAccumulator(30000, 10000, 10) for _ in range(7)]
        for start in range(0, len(ticks), 279):
            t, u = ticks[start : start + 279], units[start : start + 279]
            grouped.feed(t, u)
            for i, counter in enumerate(singles):
                counter.feed(t[u == i])
        result = np.stack(grouped.finish())
        np.testing.assert_array_equal(result, np.stack([s.finish() for s in singles], axis=1))
        return result

    monkeypatch.setattr(jitter, 'BLOCK_SPIKES', 101)
    native = counters()
    monkeypatch.setattr(jitter, '_jitter_groups', None)
    monkeypatch.setattr(jitter, '_jitter_pairs', None)
    np.testing.assert_array_equal(native, counters())
