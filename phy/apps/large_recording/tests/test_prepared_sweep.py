"""Independent exact oracles and native-state boundaries for prepared workers."""

from concurrent.futures import CancelledError
from fractions import Fraction

import numpy as np
import pytest

from phy.apps.large_recording import correlograms
from phy.apps.large_recording.correlograms import (
    CorrelogramGrid,
    _PreparedPairAccumulator,
)


@pytest.fixture
def native():
    module = correlograms._native
    if module is None or not hasattr(module, '_prepare'):
        pytest.skip('Prepared native extension is not built.')
    return module


def literal(ticks, labels, keep, pairs, grid):
    units = np.unique(pairs)
    index = {tuple(p): i for i, p in enumerate(pairs.tolist())}
    raw = np.zeros((len(pairs), grid.n_bins), dtype=np.int64)
    auto = np.zeros((len(units), grid.n_bins), dtype=np.int64)
    width = Fraction(str(grid.sample_rate)) * Fraction(str(grid.bin_size))
    dedup = 0
    for j in range(len(ticks)):
        for i in range(j):
            delay = int(ticks[j]) - int(ticks[i])
            a, b = int(labels[i]), int(labels[j])
            if delay > grid.max_lag or a not in units or b not in units:
                continue
            offset = int(Fraction(delay) / width + Fraction(1, 2))
            p = index.get((min(a, b), max(a, b)))
            if p is not None:
                raw[p, grid.half_bins + (offset if a <= b else -offset)] += 1
                if a == b and offset:
                    raw[p, grid.half_bins - offset] += 1
            if a == b and keep[i] and keep[j]:
                u = int(np.searchsorted(units, a))
                auto[u, grid.half_bins + offset] += 1
                if offset:
                    auto[u, grid.half_bins - offset] += 1
                dedup += 1
    return raw, auto, dedup


@pytest.mark.parametrize(
    'rate,width', [(30000, 0.0002), (30000, 0.00025), (32000, 0.0002), (44100, 0.00037)]
)
@pytest.mark.parametrize('ids', [(0, 1, 2), (7, 1001, 50009)])
def test_fused_literal_adaptive_seeded_ranges(native, rate, width, ids):
    rng = np.random.default_rng(20261203)
    grid = CorrelogramGrid(rate, width)
    pairs = np.array(
        [(ids[0], ids[0]), (ids[0], ids[1]), (ids[1], ids[2]), (ids[2], ids[2])], dtype=np.int64
    )
    ticks = np.sort(
        np.r_[
            np.arange(21),
            grid.max_lag - 1,
            grid.max_lag,
            grid.max_lag + 1,
            rng.integers(0, grid.max_lag * 3, 80),
        ]
    )
    labels = rng.choice([*ids, 999999], size=len(ticks))
    keep = rng.integers(0, 2, len(ticks), dtype=np.uint8)
    expected = literal(ticks, labels, keep, pairs, grid)
    auto = np.zeros_like(expected[1])
    acc = _PreparedPairAccumulator(
        grid, pairs, auto, batch_size=13, max_tail=200, max_pair_checks=80
    )
    # Each new owned range resets context, including ties; context pairs never count.
    for start, stop in [(0, 47), (47, len(ticks))]:
        left = min(start, int(np.searchsorted(ticks, ticks[start] - grid.max_lag)))
        acc.seed_context(ticks[left:start], labels[left:start], keep[left:start])
        for i in range(start, stop, 13):
            acc.feed(
                ticks[i : min(i + 13, stop)],
                labels[i : min(i + 13, stop)],
                keep[i : min(i + 13, stop)],
            )
    np.testing.assert_array_equal(acc.counts, expected[0])
    np.testing.assert_array_equal(auto, expected[1])
    assert acc.dedup_examined == expected[2]
    assert acc.adaptive_splits > 0


def test_prepared_graph_copy_and_checked_outputs(native):
    grid = CorrelogramGrid(30000)
    auto = np.zeros((1, grid.n_bins), dtype=np.int64)
    acc = _PreparedPairAccumulator(grid, [(0, 0)], auto)
    # The private C graph is immutable even if its Python construction table changes.
    acc.lookup[:] = np.iinfo(np.int64).max
    acc.feed(np.array([0, 4]), np.array([0, 0]), np.array([1, 1], dtype=np.uint8))
    assert acc.counts.sum() == auto.sum() == 2
    for output, exception in [
        (acc.counts, OverflowError),
        (auto, OverflowError),
        (auto, ValueError),
    ]:
        acc.counts[:] = 0
        auto[:] = 0
        output[0, grid.half_bins + 1] = -1 if exception is ValueError else np.iinfo(np.int64).max
        before_raw, before_auto = acc.counts.copy(), auto.copy()
        with pytest.raises(exception):
            native._prepared_sweep(
                acc._prepared, np.array([0, 4]), np.array([0, 0]), np.ones(2, dtype=np.uint8), 0
            )
        np.testing.assert_array_equal(acc.counts, before_raw)
        np.testing.assert_array_equal(auto, before_auto)


def test_prepared_binding_and_input_validation(native):
    lookup = np.zeros((1, 1), dtype=np.int64)
    raw = np.zeros((1, 401), dtype=np.int64)
    auto = raw.copy()
    for l, r, a in [
        (lookup, raw, raw),
        (lookup, raw, auto[:, :400]),
        (lookup + 1, raw, auto),
        (lookup - 2, raw, auto),
        (lookup, raw - 1, auto),
        (lookup, raw.astype(np.float64), auto),
    ]:
        with pytest.raises((ValueError, BufferError)):
            native._prepare(l, r, a, 1500, 15, 2)
    state = native._prepare(lookup, raw, auto, 1500, 15, 2)
    ticks, labels, flags = np.array([0, 4]), np.array([0, 0]), np.ones(2, dtype=np.uint8)
    for t, u, k, owned in [
        (ticks, labels, flags[:-1], 0),
        (ticks, labels, flags.astype(bool), 0),
        (ticks, labels, flags + 1, 0),
        (ticks, labels + 1, flags, 0),
        (ticks[::-1].copy(), labels, flags, 0),
        (ticks, labels, flags, 3),
    ]:
        with pytest.raises((ValueError, BufferError)):
            native._prepared_sweep(state, t, u, k, owned)
    assert not raw.any() and not auto.any()


def test_prepared_whole_call_admission_and_cancel(native, monkeypatch):
    grid = CorrelogramGrid(30000, 0.00002, 0.0002)
    auto = np.zeros((1, grid.n_bins), dtype=np.int64)
    acc = _PreparedPairAccumulator(grid, [(0, 0)], auto, batch_size=20, max_pair_checks=3)
    ticks, labels, keep = (
        np.arange(10) * 2,
        np.zeros(10, dtype=np.int64),
        np.ones(10, dtype=np.uint8),
    )
    calls = []
    original = native._prepared_sweep

    def wrapped(*args):
        calls.append(True)
        return original(*args)

    monkeypatch.setattr(native, '_prepared_sweep', wrapped)
    with pytest.raises(ValueError, match='keep flags'):
        acc.feed(ticks, labels, keep + 1)
    with pytest.raises(ValueError, match='globally monotonic'):
        acc.feed(ticks[::-1].copy(), labels, keep)
    assert not calls and not acc.counts.any() and not auto.any()
    with pytest.raises(CancelledError):
        acc.feed(ticks, labels, keep, cancel=lambda: bool(calls))
    assert len(calls) == 1
    assert acc.last_tick == -1  # Discard partial counters after cancellation.


@pytest.mark.parametrize('compiled', [False, True])
def test_worker_native_and_numpy_same_literal(tmp_path, monkeypatch, compiled):
    import importlib
    import os

    from phy.apps.large_recording.preparation_worker import _bootstrap, _ccg, signature

    _bootstrap()
    numeric = importlib.import_module('_phy_preparation.correlograms')
    if compiled and (numeric._native is None or not hasattr(numeric._native, '_prepare')):
        pytest.skip('Native extension unavailable.')
    if not compiled:
        monkeypatch.setattr(numeric, '_native', None)
    grid = CorrelogramGrid(30000)
    ticks = np.array([0, 0, 4, 9, 10, 1500, 1500, 1501, 1510, 3000, 3001], dtype=np.int64)
    labels = np.array([0, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0], dtype=np.int64)
    keep = np.array([1, 1, 0, 1, 1, 0, 1, 1, 1, 1, 1], dtype=np.uint8)
    pairs = np.array([(0, 0), (0, 1), (1, 1)])
    desc = {}
    for name, value in [('spike_times.npy', ticks), ('spike_clusters.npy', labels)]:
        p = tmp_path / name
        np.save(p, value)
        a = np.load(p, mmap_mode='r')
        # Match production's separate descriptor/path authorities. Windows can
        # report different identity fields through fstat() and stat().
        with p.open('rb', buffering=0) as stream:
            descriptor_signature = signature(os.fstat(stream.fileno()))
        desc[name] = {
            'path': str(p),
            'signature': descriptor_signature,
            'path_signature': signature(p.stat()),
            'dtype': a.dtype.str,
            'offset': a.offset,
            'rows': len(a),
        }
    bitmap = tmp_path / 'keep.bin'
    bitmap.write_bytes(np.packbits(keep, bitorder='little').tobytes())
    config = {
        'descriptors': desc,
        'grid': {k: grid.binding[k] for k in ('sample_rate', 'bin_size', 'window_size')},
        'pairs': pairs.tolist(),
        'units': [0, 1],
        'ready_units': [0, 1],
        'batch_size': 3,
        'tail_rows': 20,
        'memory_bytes': 536870912,
        'bitmap': str(bitmap),
        'num_samples': 4000,
        'directory': str(tmp_path),
        'worker': 0,
    }
    tasks = iter([('range', 0, 0, 6), ('range', 1, 6, len(ticks)), ('finish',)])
    emitted = []
    _ccg(config, lambda: next(tasks), emitted.append)
    raw, auto, _ = literal(ticks, labels, keep, pairs, grid)
    payload = np.fromfile(tmp_path / 'ccg-0.bin', dtype='<i8')
    actual = payload[: 5 * grid.n_bins].reshape(5, grid.n_bins)
    np.testing.assert_array_equal(actual, np.vstack((raw, auto)))
    near_grid = CorrelogramGrid(grid.sample_rate, grid.bin_size, 0.0006)
    expected_near = literal(ticks, labels, keep, pairs, near_grid)[0]
    np.testing.assert_array_equal(
        payload[5 * grid.n_bins :].reshape(3, grid.near_bins), expected_near
    )
    assert emitted[-1][4]['fused'] == compiled


@pytest.mark.parametrize('rows,bins', [(0, 401), (1, 501), (4097, 401), (4097, 1)])
def test_histogram_transport_stays_within_admitted_scratch(rows, bins):
    import hashlib

    from phy.apps.large_recording.preparation_worker import histogram_blocks

    counts = np.arange(rows * bins, dtype=np.int64).reshape(rows, bins)
    size = counts.nbytes + 17 * bins * 8
    digest = hashlib.sha256()
    covered = 0
    for block in histogram_blocks(counts, size):
        assert np.shares_memory(block, counts) and block.flags.c_contiguous
        assert 4 * block.nbytes <= size // 8 + bins * 64
        digest.update(block.tobytes())
        covered += len(block)
    assert covered == rows
    assert digest.digest() == hashlib.sha256(counts.tobytes()).digest()
