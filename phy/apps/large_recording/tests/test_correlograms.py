"""Independent timestamp-pair checks for exact full-recording histograms."""

from fractions import Fraction
from itertools import combinations_with_replacement

import numpy as np
import pytest

from phy.apps.large_recording.correlograms import (
    CorrelogramGrid,
    DuplicateFilter,
    PairAccumulator,
    checked_add,
    merge_raw_acg,
)
from phy.apps.large_recording.refractory import RefractoryUnavailable, deduplicate


@pytest.fixture(autouse=True, params=['numpy', 'native'])
def counting_backend(request, monkeypatch):
    from phy.apps.large_recording import correlograms

    if request.param == 'numpy':
        monkeypatch.setattr(correlograms, '_native', None)
    elif correlograms._native is None:
        pytest.skip('Optional native extension is not built.')


def _oracle(ticks, labels, pairs, fs, cutoff=None, auto=False, cross=False):
    result = {pair: np.zeros(401, dtype=np.int64) for pair in pairs}
    for left, right in __import__('itertools').combinations(range(len(ticks)), 2):
        delta = int(ticks[right]) - int(ticks[left])
        seconds = Fraction(delta, fs)
        if seconds > Fraction(1, 20):
            continue
        a, b = int(labels[left]), int(labels[right])
        key = tuple(sorted((a, b)))
        if key not in result:
            continue
        if cutoff is not None and delta <= cutoff and ((a == b and auto) or (a != b and cross)):
            continue
        # Enumerate rational bin intervals independently of the integer kernel.
        index = 0
        for k in range(1, 201):
            if seconds >= Fraction(2 * k - 1, 8000):
                index = k
        direction = 1 if a <= b else -1
        result[key][200 + direction * index] += 1
        if a == b and index:
            result[key][200 - index] += 1
    return result


@pytest.mark.parametrize('fs', [20000, 30000, 32000, 44100])
@pytest.mark.parametrize('chunk', [1, 3, 17, 100])
def test_streaming_matches_independent_pairs_at_late_clocks(fs, chunk):
    rng = np.random.default_rng(42)
    ticks = 10**15 + np.sort(rng.integers(0, 3000, 43))
    labels = rng.choice([7, 30, 2_000_000_000], len(ticks))
    pairs = list(combinations_with_replacement([7, 30, 2_000_000_000], 2))
    grid = CorrelogramGrid(fs, 0.00025)
    acc = PairAccumulator(grid, pairs, batch_size=100, max_tail=100, max_bytes=1000000)
    for first in range(0, len(ticks), chunk):
        acc.feed(ticks[first : first + chunk], labels[first : first + chunk])
    for (a, b), expected in _oracle(ticks, labels, pairs, fs).items():
        np.testing.assert_array_equal(acc.pair(a, b), expected)
        np.testing.assert_array_equal(acc.pair(b, a), expected[::-1])


def test_exact_edges_ties_central_merge_and_exclusion_inside_bin():
    fs = 32000  # 0.25 ms = 8 ticks, half-bin ties at +/-4 ticks.
    ticks = np.array([0, 0, 4, 8, 9, 10, 1600, 1601], dtype=np.int64)
    labels = np.array([7, 30, 7, 30, 7, 30, 30, 7])
    pairs = [(7, 7), (7, 30), (30, 30)]
    grid = CorrelogramGrid(fs, 0.00025)
    acc = PairAccumulator(grid, pairs)
    acc.feed(ticks, labels)
    merged = PairAccumulator(grid, [(7, 7)])
    merged.feed(ticks, np.full(len(ticks), 7))
    np.testing.assert_array_equal(
        merge_raw_acg([acc.pair(7, 7), acc.pair(30, 30)], [acc.pair(7, 30)]),
        merged.pair(7, 7),
    )
    assert grid.positive_bins(np.array([3, 4, 1599, 1600])).tolist() == [0, 1, 200, 200]
    for auto, cross in ((True, False), (False, True), (True, True)):
        filtered = PairAccumulator(grid, pairs, exclude_auto=auto, exclude_cross=cross)
        filtered.feed(ticks, labels)
        for (a, b), expected in _oracle(
            ticks, labels, pairs, fs, cutoff=9, auto=auto, cross=cross
        ).items():
            np.testing.assert_array_equal(filtered.pair(a, b), expected)


def test_central_merge_counts_cross_once():
    grid = CorrelogramGrid(30000, 0.00025)
    acc = PairAccumulator(grid, [(1, 1), (1, 2), (2, 2)])
    acc.feed(np.array([100, 101]), np.array([1, 2]))
    assert merge_raw_acg([acc.pair(1, 1), acc.pair(2, 2)], [acc.pair(1, 2)])[200] == 1


@pytest.mark.parametrize('chunk', [1, 2, 5, 50])
def test_duplicate_filter_retains_complete_chains_and_revived_spike(chunk):
    ticks = np.array([0, 8, 16, 25, 30, 31, 40, 100, 101], dtype=np.int64)
    amplitudes = np.array([6, 5, 4, -1, 0.5, 3, 3, 2, -2])
    filtered = DuplicateFilter(30000)
    pieces = []
    for first in range(0, len(ticks), chunk):
        pieces.append(
            filtered.feed(ticks[first : first + chunk], amplitudes[first : first + chunk])
        )
    pieces.append(filtered.feed(np.empty(0, dtype=np.int64), np.empty(0), final=True))
    actual = np.concatenate(pieces)
    np.testing.assert_array_equal(actual, ticks[deduplicate(ticks, amplitudes, 9)])
    assert 16 in actual and 8 not in actual


def test_budgets_overflow_missing_pairs_and_cancel_fail_explicitly():
    grid = CorrelogramGrid(30000, 0.00025)
    with pytest.raises(ValueError, match='memory budget'):
        PairAccumulator(grid, [(1, 1)], max_bytes=100)
    acc = PairAccumulator(grid, [(1, 1)], max_tail=1)
    with pytest.raises(ValueError, match='row budget'):
        acc.feed(np.array([0, 1]), np.array([1, 1]))
    with pytest.raises(KeyError):
        acc.pair(1, 2)
    target = np.array([np.iinfo(np.int64).max])
    with pytest.raises(OverflowError):
        checked_add(target, np.array([1]))
    assert target[0] == np.iinfo(np.int64).max
    with pytest.raises(RefractoryUnavailable, match='component'):
        DuplicateFilter(30000, max_component=1).feed(np.array([0, 1]), np.array([1.0, 2.0]))
    from concurrent.futures import CancelledError

    with pytest.raises(CancelledError):
        PairAccumulator(grid, [(1, 1)]).feed(np.array([0, 1]), np.array([1, 1]), lambda: True)


def test_unknown_units_and_empty_batches_do_not_create_pairs():
    grid = CorrelogramGrid(30000, 0.00025)
    acc = PairAccumulator(grid, [(7, 7)], batch_size=10, max_tail=10)
    acc.feed(np.array([], dtype=np.int64), np.array([], dtype=np.int64))
    acc.feed(np.array([0, 1, 2]), np.array([7, 99, 7]))
    acc.feed(np.array([3000]), np.array([99]))
    assert acc.pair(7, 7)[200] == 1
    assert len(acc.tail_ticks) == 0


def test_unrepresentable_grid_and_unsigned_counts_fail_before_mutation():
    with pytest.raises(ValueError, match='rational clock'):
        CorrelogramGrid(1e-50)
    counts = np.zeros(2, dtype=np.int64)
    with pytest.raises(OverflowError):
        checked_add(counts, np.array([0, 2**64 - 1], dtype=np.uint64))
    with pytest.raises(ValueError, match='Integer increments'):
        checked_add(counts, np.array([0.5, 1.0]))
    assert counts.tolist() == [0, 0]


def test_dense_compute_budget_subdivides_without_losing_simultaneous_pairs():
    grid = CorrelogramGrid(30000, 0.00025)
    ticks, labels = np.zeros(6, dtype=np.int64), np.ones(6, dtype=np.int64)
    acc = PairAccumulator(grid, [(1, 1)], max_pair_checks=10)
    acc.feed(ticks, labels)
    assert acc.pair(1, 1)[200] == 15
    assert acc.adaptive_splits == 1
    assert acc.kernel_calls == 2
    assert acc.smallest_call_rows == 1
    smaller = PairAccumulator(grid, [(1, 1)], max_pair_checks=10)
    for i in range(len(ticks)):
        smaller.feed(ticks[i : i + 1], labels[i : i + 1])
    np.testing.assert_array_equal(acc.counts, smaller.counts)


def test_single_row_and_intermediate_tail_refusal_do_not_mutate_admitted_state():
    acc = PairAccumulator(CorrelogramGrid(30000, 0.00025), [(1, 1)], max_pair_checks=2)
    acc.feed(np.array([0, 0, 0]), np.ones(3, dtype=np.int64))
    before = (acc.counts.copy(), acc.tail_ticks.copy(), acc.last_tick, acc.examined)
    with pytest.raises(ValueError, match='One correlogram row'):
        acc.feed(np.array([0]), np.array([1]))
    np.testing.assert_array_equal(acc.counts, before[0])
    np.testing.assert_array_equal(acc.tail_ticks, before[1])
    assert (acc.last_tick, acc.examined) == before[2:]
    limited = PairAccumulator(
        CorrelogramGrid(30000, 0.00025), [(1, 1)], max_tail=2, max_pair_checks=3
    )
    # The final distant event fits, but an intermediate split's tail does not.
    with pytest.raises(ValueError, match='lag window'):
        limited.feed(np.array([0, 0, 0, 0, 5000]), np.ones(5, dtype=np.int64))
    assert not limited.counts.any()
    assert limited.last_tick == -1


@pytest.mark.parametrize('excluded', [False, True])
def test_adaptive_work_with_existing_tail_sparse_graph_and_unknown_units(excluded):
    ticks = np.array([0, 0, 4, 8, 8, 9, 20, 21, 21, 40, 100, 2000, 2001])
    labels = np.array([1, 2, 1, 99, 2, 1, 2, 2, 1, 1, 2, 99, 1])
    pairs = [(1, 1), (1, 2)]
    acc = PairAccumulator(
        CorrelogramGrid(30000, 0.00025),
        pairs,
        max_pair_checks=12,
        exclude_auto=excluded,
        exclude_cross=excluded,
    )
    acc.feed(ticks[:3], labels[:3])
    acc.feed(ticks[3:], labels[3:])
    assert acc.adaptive_splits > 0
    expected = _oracle(ticks, labels, pairs, 30000, cutoff=9, auto=excluded, cross=excluded)
    for pair, value in expected.items():
        np.testing.assert_array_equal(acc.pair(*pair), value)


def test_invalid_late_input_does_not_consume_a_valid_prefix():
    acc = PairAccumulator(CorrelogramGrid(30000, 0.00025), [(1, 1)], max_pair_checks=3)
    with pytest.raises(ValueError, match='globally monotonic'):
        acc.feed(np.array([0, 0, 0, 10, 5]), np.ones(5, dtype=np.int64))
    assert acc.last_tick == -1
    assert acc.kernel_calls == 0
    assert not acc.counts.any()


def test_native_buffer_bounds_and_overflow():
    native = pytest.importorskip('phy.apps.large_recording._correlograms')
    ticks = np.array([0, 4], dtype=np.int64)
    labels = np.zeros(2, dtype=np.int64)
    lookup = np.zeros((1, 1), dtype=np.int64)
    counts = np.zeros((1, 401), dtype=np.int64)

    def call(
        t=ticks,
        labels=labels,
        lookup=lookup,
        counts=counts,
        owned=0,
        lag=1500,
        numerator=15,
        denominator=2,
    ):
        return native.sweep(
            t, labels, lookup, counts, owned, lag, numerator, denominator, 9, False, False
        )

    bad_counts = counts.copy()
    bad_counts.flags.writeable = False
    for kwargs in [
        {'t': ticks.astype(np.float64)},
        {'t': ticks[::-1]},
        {'t': ticks.astype('>i8')},
        {'t': np.array([1, 0])},
        {'t': np.array([-1, 0])},
        {'labels': np.array([0, 1])},
        {'labels': np.array([0])},
        {'lookup': np.array([[1]])},
        {'lookup': np.array([[-2]])},
        {'lookup': np.zeros((1, 2), dtype=np.int64)},
        {'counts': bad_counts},
        {'counts': np.zeros((1, 400), dtype=np.int64)},
        {'owned': -1},
        {'owned': 3},
        {'numerator': 0},
        {'denominator': 0},
        {'lag': 2**63 - 1},
        {'counts': -np.ones_like(counts)},
        {'counts': np.zeros((1, 1), dtype=np.int64)},
        {'t': np.ndarray((2,), dtype=np.int64, buffer=bytearray(17), offset=1)},
    ]:
        with pytest.raises((ValueError, BufferError)):
            call(**kwargs)
    counts[0, 201] = np.iinfo(np.int64).max
    with pytest.raises(OverflowError):
        call()
    assert counts[0, 201] == np.iinfo(np.int64).max
    assert counts[0, 199] == 0  # Overflow is checked before either symmetric increment.


def test_cancellation_after_bounded_native_call(monkeypatch):
    from concurrent.futures import CancelledError

    from phy.apps.large_recording import correlograms

    native = correlograms._native
    if native is None:
        pytest.skip('Native-specific cancellation boundary.')
    completed = []

    class Wrapped:
        @staticmethod
        def sweep(*args):
            value = native.sweep(*args)
            completed.append(True)
            return value

    monkeypatch.setattr(correlograms, '_native', Wrapped)
    acc = PairAccumulator(CorrelogramGrid(30000, 0.00025), [(1, 1)])
    with pytest.raises(CancelledError):
        acc.feed(np.array([0, 1]), np.array([1, 1]), lambda: bool(completed))
    assert completed == [True]


def test_native_nondefault_grid_batch_invariance():
    rng = np.random.default_rng(73)
    ticks = 10**15 + np.sort(rng.integers(0, 8000, 300))
    labels = rng.choice([1, 7, 99], len(ticks))
    grid = CorrelogramGrid(44100, bin_size=0.00017, window_size=0.02)
    pairs = [(1, 1), (1, 7), (7, 7)]
    from phy.apps.large_recording import correlograms

    native = correlograms._native
    results = []
    try:
        for backend, batch in [(None, 300), (native, 1), (native, 37), (native, 300)]:
            correlograms._native = backend
            acc = PairAccumulator(
                grid, pairs, batch_size=batch, exclude_auto=True, exclude_cross=True
            )
            for first in range(0, len(ticks), batch):
                acc.feed(ticks[first : first + batch], labels[first : first + batch])
            results.append((acc.counts.copy(), acc.examined, acc.kept))
        for counts, examined, kept in results[1:]:
            np.testing.assert_array_equal(counts, results[0][0])
            assert (examined, kept) == results[0][1:]
    finally:
        correlograms._native = native
