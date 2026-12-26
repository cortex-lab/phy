"""Scientific products, lattice geometry and scan-free policy projections."""

from itertools import combinations, product

import numpy as np
import pytest

from phy.apps.large_recording import correlograms
from phy.apps.large_recording.correlogram_engine import CorrelogramEngine
from phy.apps.large_recording.correlogram_evidence import Capability, CellEvidence
from phy.apps.large_recording.correlogram_store import build_correlogram_store
from phy.apps.large_recording.correlograms import (
    CorrelogramGrid,
    PairAccumulator,
    _PreparedPairAccumulator,
)
from phy.apps.large_recording.live_summaries import LiveSummaryEngine
from phy.apps.large_recording.tests.test_correlogram_storage import assert_counts
from phy.apps.large_recording.tests.test_refractory_engine import make_package


@pytest.mark.parametrize(
    'rate,width,window',
    [
        (30000, 0.0002, 0.1),
        (30000, 0.00025, 0.1),
        (44100, 0.00017, 0.013),
        (1000, 0.0002, 0.01),
        (1000, 0.0029, 0.013),
    ],
)
def test_geometry_matches_enumerated_integer_lattice(rate, width, window):
    grid = CorrelogramGrid(rate, width, window)
    low, high = grid.positive_intervals()
    # Independent decimal rational bins, including outward half ties.
    from fractions import Fraction

    w = Fraction(str(rate)) * Fraction(str(width))
    expected = [[] for _ in low]
    for delay in range(grid.max_lag + 1):
        expected[int(Fraction(delay) / w + Fraction(1, 2))].append(delay)
    for k, clocks in enumerate(expected):
        assert list(range(int(low[k]), int(high[k]) + 1)) == clocks
    occupancy = np.array([len(x) for x in expected])
    signed = np.r_[occupancy[:0:-1], 2 * occupancy[0] - 1, occupancy[1:]]
    weights = grid.display_weights()
    np.testing.assert_allclose(weights[signed > 0] * signed[signed > 0], float(w))
    assert np.all(weights[signed == 0] == 0)


@pytest.mark.parametrize('native', [False, True])
@pytest.mark.parametrize('width', [0.0002, 0.00025, 0.00017])
def test_correction_is_same_pass_exact_cutoff_product(native, width, monkeypatch):
    module = correlograms._native
    if native and (module is None or not hasattr(module, '_prepare_near')):
        pytest.skip('Optional correction kernel unavailable')
    if not native:
        monkeypatch.setattr(correlograms, '_native', None)
    grid = CorrelogramGrid(30000, width)
    ticks = np.array([0, 0, 2, 3, 4, 8, 9, 10, 11, 1500, 1501], dtype=np.int64)
    labels = np.resize([0, 1, 0], len(ticks)).astype(np.int64)
    pairs = [(0, 0), (0, 1), (1, 1)]
    if native:
        acc = _PreparedPairAccumulator(
            grid, pairs, np.zeros((2, grid.n_bins), dtype=np.int64), near=True
        )
        acc.feed(ticks, labels, np.ones(len(ticks), dtype=np.uint8))
    else:
        acc = PairAccumulator(grid, pairs)
        acc._enable_near()
        for start in range(0, len(ticks), 3):
            acc.feed(ticks[start : start + 3], labels[start : start + 3])
    expected = np.zeros_like(acc.near_counts)
    from fractions import Fraction

    w = Fraction(30000) * Fraction(str(width))
    for i, j in combinations(range(len(ticks)), 2):
        lag = int(ticks[j] - ticks[i])
        if lag > 9:
            continue
        a, b = int(labels[i]), int(labels[j])
        p = pairs.index((min(a, b), max(a, b)))
        offset = int(Fraction(lag) / w + Fraction(1, 2))
        expected[p, grid.near_center + (offset if a <= b else -offset)] += 1
        if a == b and offset:
            expected[p, grid.near_center - offset] += 1
    np.testing.assert_array_equal(acc.near_counts, expected)
    if width == 0.0002:
        assert grid.near_bins == 5
    for p, pair in enumerate(pairs):
        evidence = CellEvidence(acc.counts[p], acc.near_counts[p], radius=9)
        value, capability, _ = evidence.project(grid, True, 9)
        direct = PairAccumulator(grid, pairs, exclude_auto=True, exclude_cross=True)
        direct.feed(ticks, labels)
        np.testing.assert_array_equal(value, direct.pair(*pair))
        assert capability is Capability.EXACT
        assert not value.flags.writeable


@pytest.mark.parametrize('width', [0.0002, 0.00025])
def test_prepared_switches_and_merged_raw_auto_read_no_spikes(tmp_path, width):
    source, package = make_package(tmp_path)
    ticks = np.load(source / 'spike_times.npy')
    labels = np.load(source / 'spike_clusters.npy')
    amp = np.load(source / 'amplitudes.npy')
    np.save(package / 'similar_templates.npy', np.eye(3))
    build_correlogram_store(package, bin_size=width, neighbors=100, batch_size=2)
    with LiveSummaryEngine(package) as reader:
        reader._open = lambda *a, **k: pytest.fail('Prepared policy must not open spike inputs')
        engine = CorrelogramEngine(reader)
        expressions = {u: {'kind': 'source', 'unit': u} for u in (0, 1)}
        masks = {u: labels == u for u in expressions}
        # assert_counts uses the new default; old grids are checked against direct
        # integer-lag streaming counts here instead of changing scientific identity.
        for auto, cross, dedup in product([False, True], repeat=3):
            policy = {'exclude_auto': auto, 'exclude_cross': cross}
            if width == 0.0002:
                assert_counts(engine, expressions, ticks, masks, amp, dedup, **policy)
            else:
                result = engine.resolve(
                    expressions,
                    CorrelogramGrid(30000, width),
                    dedup=dedup,
                    prepared_only=True,
                    **policy,
                )
                assert all(x['status'] == 'full' for x in result.values())
        merged = {'kind': 'union', 'parts': list(expressions.values())}
        result = engine.resolve(
            {99: merged},
            CorrelogramGrid(30000, width),
            dedup=False,
            exclude_auto=True,
            exclude_cross=False,
        )
        direct = PairAccumulator(CorrelogramGrid(30000, width), [(0, 0)], exclude_auto=True)
        direct.feed(
            ticks[np.isin(labels, [0, 1])], np.zeros(np.isin(labels, [0, 1]).sum(), dtype=np.int64)
        )
        np.testing.assert_array_equal(result[99, 99]['counts'], direct.pair(0, 0))
        assert engine.last_path is None
        assert engine.evidence


def test_missing_correction_radius_is_not_zero_and_projection_is_immutable():
    grid = CorrelogramGrid(30000)
    raw = np.ones(grid.n_bins, dtype=np.int64)
    evidence = CellEvidence(raw, np.ones(5, dtype=np.int64), radius=9)
    assert evidence.project(grid, True, 8)[1] is Capability.POLICY
    assert CellEvidence(raw).project(grid, True, 9)[1] is Capability.POLICY
    assert CellEvidence(raw, zero_through=9).project(grid, True, 9)[1] is Capability.PROVEN_ZERO
    assert CellEvidence(raw, zero_through=9).project(grid, True, 10)[1] is Capability.POLICY
    before = raw.tobytes()
    excluded = evidence.project(grid, True, 9)[0]
    assert excluded[grid.half_bins - 2 : grid.half_bins + 3].sum() == 0
    assert raw.tobytes() == before
    with pytest.raises(ValueError):
        excluded[0] = 2
    with pytest.raises(ValueError, match='exceeds'):
        CellEvidence(raw, np.full(5, 2, dtype=np.int64), radius=9).project(grid, True, 9)


def test_warm_metadata_no_catalog_rereads_and_tampering_is_rejected(tmp_path, monkeypatch):
    from pathlib import Path

    from phy.apps.large_recording.summary_store import StoreIntegrityError

    _, package = make_package(tmp_path)
    store = build_correlogram_store(package, neighbors=0, batch_size=2)
    with LiveSummaryEngine(package) as reader:
        engine = CorrelogramEngine(reader)
        expressions = {0: {'kind': 'source', 'unit': 0}}
        engine.resolve(expressions, dedup=False)
        original = Path.read_bytes
        reads = []

        def read(path):
            if path == store / 'index.json':
                reads.append(path)
            return original(path)

        monkeypatch.setattr(Path, 'read_bytes', read)
        for flag in (True, False, True):
            assert (
                engine.resolve(expressions, dedup=False, exclude_auto=flag)[0, 0]['status']
                == 'full'
            )
        assert not reads
        path = store / 'index.json'
        raw = original(path)
        path.write_bytes(bytes([raw[0] ^ 1]) + raw[1:])
        with pytest.raises((StoreIntegrityError, ValueError)):
            engine.resolve(expressions)
        assert len(reads) == 1


def test_merge_missing_first_record_stops_immediately():
    from phy.apps.large_recording.correlogram_store import CorrelogramStore

    store = object.__new__(CorrelogramStore)
    store.matching_grid = True
    store.grid = CorrelogramGrid(30000)
    store.stored_grid = store.grid
    from phy.apps.large_recording.correlogram_projection import HistogramProjection

    store.projection = HistogramProjection.compatible(store.grid, store.grid)
    calls = []
    store.record = lambda key, cancel: calls.append(key)
    merged = {'kind': 'union', 'parts': [{'kind': 'source', 'unit': u} for u in range(1000)]}
    assert store._compose(merged, merged, False, auto=True) is None
    assert calls == ['raw:0:0']


def test_demand_32_units_admits_528_cells_with_derived_feeds(tmp_path, monkeypatch):
    _, package = make_package(tmp_path)
    from phy.apps.large_recording import correlogram_engine

    def no_rows(*args, **kwargs):
        return iter(())

    monkeypatch.setattr(correlogram_engine, 'source_batches', no_rows)
    with LiveSummaryEngine(package) as reader:
        engine = CorrelogramEngine(reader)
        expressions = {u: {'kind': 'source', 'unit': u} for u in range(32)}
        values = engine.resolve(expressions, dedup=False)
        assert len(values) == 528
        assert all(v['status'] == 'full' for v in values.values())


def test_indexed_disjoint_cohorts_publish_only_authenticated_roots_once(tmp_path, monkeypatch):
    from phy.apps.large_recording.summary_store import SummaryStore, build_summary_store

    _, package = make_package(tmp_path)
    build_summary_store(package, tmp_path / 'timestamps', timestamps=True, batch_size=2)
    original = SummaryStore.batches
    reads = []

    def batches(store, unit, *args, **kwargs):
        reads.append(unit)
        yield from original(store, unit, *args, **kwargs)

    monkeypatch.setattr(SummaryStore, 'batches', batches)
    with LiveSummaryEngine(package, batch_size=2) as reader:
        engine = CorrelogramEngine(reader)
        cells = {
            (u, u): ({'kind': 'source', 'unit': u}, {'kind': 'source', 'unit': u}, False)
            for u in (0, 1)
        }
        deliveries = []
        values = engine._demand(
            cells,
            CorrelogramGrid(30000),
            None,
            None,
            {},
            deliver=lambda batch: deliveries.append((list(batch), list(reads))),
        )
        assert len(values) == 2
        assert deliveries == [([(0, 0)], [0]), ([(1, 1)], [0, 1])]
        assert reads == [0, 1]


def test_merged_composition_retains_only_constant_histogram_scratch():
    import weakref

    from phy.apps.large_recording.correlogram_store import CorrelogramStore

    store = object.__new__(CorrelogramStore)
    store.matching_grid = True
    store.grid = CorrelogramGrid(30000)
    store.stored_grid = store.grid
    from phy.apps.large_recording.correlogram_projection import HistogramProjection

    store.projection = HistogramProjection.compatible(store.grid, store.grid)
    refs, peak = [], [0]

    def record(key, cancel):
        value = np.ones(store.grid.n_bins, dtype=np.int64)
        refs[:] = [ref for ref in refs if ref() is not None]
        refs.append(weakref.ref(value))
        peak[0] = max(peak[0], len(refs))
        return value

    store.record = record
    n = 50
    merged = {'kind': 'union', 'parts': [{'kind': 'source', 'unit': u} for u in range(n)]}
    value = store._compose(merged, merged, False, auto=True)
    assert value[0] == n * n
    assert value[store.grid.half_bins] == n + n * (n - 1) // 2
    assert peak[0] <= 2


def test_legacy_attachment_and_unsupported_policy_do_not_schedule_scan(tmp_path):
    import json

    from phy.apps.large_recording.source import hash_json

    _, package = make_package(tmp_path)
    path = build_correlogram_store(package, bin_size=0.00025, neighbors=0, batch_size=2)
    index = json.loads((path / 'index.json').read_text())
    index.pop('schema_version')
    index.pop('near_zero')
    index['records'] = {k: v for k, v in index['records'].items() if not k.startswith('near:')}
    (path / 'index.json').write_text(json.dumps(index))
    ref = package / '.phy/correlograms.json'
    ref.write_text(json.dumps({'path': path.name, 'index_sha256': hash_json(index)}))
    with LiveSummaryEngine(package) as reader:
        reader._open = lambda *a, **k: pytest.fail('Legacy mismatch must not start a scan')
        engine = CorrelogramEngine(reader)
        expressions = {0: {'kind': 'source', 'unit': 0}}
        result = engine.resolve(expressions, dedup=False, allow_incompatible=False)
        assert result[0, 0]['status'] == 'unavailable'
        assert 'grid' in result[0, 0]['message']
        grid = CorrelogramGrid(30000, 0.00025)
        assert engine.resolve(expressions, grid, dedup=False)[0, 0]['status'] == 'full'
        result = engine.resolve(
            expressions, grid, dedup=False, exclude_auto=True, allow_incompatible=False
        )
        assert result[0, 0]['status'] == 'unavailable'
        assert 'correction' in result[0, 0]['message']
        # The compatible certified dedup spacing proof survives the old schema.
        assert (
            engine.resolve(
                expressions, grid, dedup=True, exclude_auto=True, allow_incompatible=False
            )[0, 0]['status']
            == 'full'
        )


def test_native_near_overflow_checks_all_buffers_before_increment():
    native = correlograms._native
    if native is None or not hasattr(native, '_prepare_near'):
        pytest.skip('Optional correction kernel unavailable')
    grid = CorrelogramGrid(30000)
    autos = np.zeros((1, grid.n_bins), dtype=np.int64)
    acc = _PreparedPairAccumulator(grid, [(0, 0)], autos, near=True)
    acc.near_counts[0, grid.near_center + 1] = np.iinfo(np.int64).max
    before = acc.near_counts.copy()
    with pytest.raises(OverflowError):
        native._prepared_sweep(
            acc._prepared, np.array([0, 4]), np.array([0, 0]), np.ones(2, dtype=np.uint8), 0
        )
    assert not autos.any() and not acc.counts.any()
    np.testing.assert_array_equal(acc.near_counts, before)


@pytest.mark.parametrize('failure', ['missing', 'corrupt'])
def test_invalid_optional_timestamp_store_uses_authenticated_source(tmp_path, failure):
    from phy.apps.large_recording.summary_store import build_summary_store

    source, package = make_package(tmp_path)
    store = build_summary_store(package, tmp_path / 'timestamps', timestamps=True, batch_size=2)
    if failure == 'missing':
        store.rename(tmp_path / 'offline-timestamps')
    else:
        (store / 'index.json').write_text('{}')
    with LiveSummaryEngine(package, batch_size=2) as reader:
        engine = CorrelogramEngine(reader)
        deliveries = []
        expression = {0: {'kind': 'source', 'unit': 0}}
        result = engine.resolve(
            expression, dedup=False, deliver=lambda batch, terminal: deliveries.append(batch)
        )
        assert result[0, 0]['status'] == 'full'
        assert engine.last_path == 'source'
        ticks = np.load(source / 'spike_times.npy')
        labels = np.load(source / 'spike_clusters.npy')
        direct = PairAccumulator(CorrelogramGrid(30000), [(0, 0)])
        direct.feed(ticks[labels == 0], labels[labels == 0].astype(np.int64))
        np.testing.assert_array_equal(result[0, 0]['counts'], direct.pair(0, 0))
        assert deliveries[-1][0, 0]['status'] == 'full'
