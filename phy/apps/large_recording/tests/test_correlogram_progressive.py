"""Authenticated cell delivery within one connected timestamp-root graph."""

from concurrent.futures import CancelledError
from itertools import product

import numpy as np
import pytest

from phy.apps.large_recording import correlogram_engine
from phy.apps.large_recording.correlogram_engine import CorrelogramEngine
from phy.apps.large_recording.live_summaries import LiveSummaryEngine
from phy.apps.large_recording.prepare import prepare_large
from phy.apps.large_recording.summary_store import SummaryStore, build_summary_store
from phy.apps.large_recording.tests.test_correlogram_storage import oracle
from phy.apps.large_recording.tests.test_refractory import brute
from phy.apps.large_recording.tests.test_source import make_sorting


@pytest.fixture
def recording(tmp_path):
    params = make_sorting(tmp_path / 'source')
    # Roots 0 and 1 end at a three-root tie. Root 2 continues much later.
    # The pending last component of each early unit must be flushed for dedup ACGs.
    ticks = np.array([0, 0, 4, 8, 8, 40, 40, 40, 41, 100, 150, 180], dtype=np.int64)
    labels = np.array([0, 1, 0, 0, 1, 0, 1, 2, 2, 2, 2, 99], dtype=np.int32)
    amplitudes = np.array([1, 1, 9, 2, 5, 3, 6, 1, 2, 3, 4, 1], dtype=np.float64)
    for name, values in (
        ('spike_times.npy', ticks),
        ('spike_clusters.npy', labels),
        ('amplitudes.npy', amplitudes),
    ):
        np.save(params.parent / name, values)
    params.write_text(
        params.read_text()
        .replace('sample_rate = 1.0', 'sample_rate = 30000.0')
        .replace('num_samples = 20', 'num_samples = 200')
    )
    groups = params.parent / 'cluster_group.tsv'
    groups.write_text(groups.read_text() + '3\tgood\n4\tgood\n')
    package = prepare_large(
        params,
        tmp_path / 'bounded',
        max_spikes=len(ticks),
        window_seconds=200 / 30000,
        stratum_seconds=200 / 30000,
        bin_seconds=200 / 30000,
    )
    build_summary_store(package, tmp_path / 'timestamps', timestamps=True, batch_size=2)
    return package, ticks, labels, amplitudes


def _expected(ticks, labels, amplitudes, pair, dedup, *, auto=False, cross=False):
    left, right = pair
    lm, rm = labels == left, labels == right
    if dedup and left == right:
        rows = np.flatnonzero(lm)
        keep = brute(ticks[rows], amplitudes[rows])
        lm = np.zeros(len(labels), dtype=bool)
        lm[rows[keep]] = True
        rm = lm
    cutoff = 9 if (auto if left == right else cross) else None
    return oracle(ticks, lm, rm, auto=left == right, cutoff=cutoff)


def _track_roots(monkeypatch, *, failure=None):
    original = SummaryStore.batches
    finished, reads = set(), []

    def batches(store, unit, *args, **kwargs):
        reads.append(unit)
        yield from original(store, unit, *args, **kwargs)
        if unit == 2 and failure:
            if failure == 'cancel':
                raise CancelledError()
            raise ValueError('Injected late root integrity failure')
        finished.add(unit)

    monkeypatch.setattr(SummaryStore, 'batches', batches)
    return finished, reads


@pytest.mark.parametrize('generic', [False, True])
@pytest.mark.parametrize('dedup', [False, True])
@pytest.mark.parametrize('batch_size', [2, 4096])
def test_connected_cells_publish_after_their_roots_before_late_root(
    recording, monkeypatch, generic, dedup, batch_size
):
    package, ticks, labels, amplitudes = recording
    if generic:
        monkeypatch.setattr(correlogram_engine, '_shared_units', lambda cells: None)
    finished, reads = _track_roots(monkeypatch)
    expressions = {unit: {'kind': 'source', 'unit': unit} for unit in (0, 1, 2)}
    deliveries, snapshots = {}, {}

    def deliver(values, terminal):
        for pair, value in values.items():
            assert pair not in deliveries, 'A finalized cell was delivered twice'
            assert set(pair) <= finished, 'Cell published before root authentication'
            assert value['status'] == 'full'
            assert not value['counts'].flags.writeable
            np.testing.assert_array_equal(
                value['counts'], _expected(ticks, labels, amplitudes, pair, dedup)
            )
            deliveries[pair] = frozenset(finished)
            snapshots[pair] = (value['counts'], value['counts'].copy())

    with LiveSummaryEngine(package, batch_size=batch_size) as reader:
        engine = CorrelogramEngine(reader)
        result = engine.resolve(expressions, dedup=dedup, deliver=deliver)
        assert reads == [0, 1, 2]
        assert result.keys() == deliveries.keys()
        for pair in ((0, 0), (1, 1), (0, 1)):
            assert 2 not in deliveries[pair], 'Independent early cells waited for the late root'
        for pair, (counts, before) in snapshots.items():
            np.testing.assert_array_equal(counts, before)
            np.testing.assert_array_equal(result[pair]['counts'], before)
        # A nonzero dedup ACG requires the last component at tick 40 to be emitted.
        assert result[0, 0]['counts'].sum() > 0
        assert result[1, 1]['counts'].sum() > 0

        def no_rows(*args, **kwargs):
            pytest.fail('A completed progressive cell reread timestamp/source rows')

        monkeypatch.setattr(correlogram_engine, 'source_batches', no_rows)
        monkeypatch.setattr(correlogram_engine, 'timestamp_batches', no_rows)
        for auto, cross in product((False, True), repeat=2):
            projected = engine.resolve(
                expressions, dedup=dedup, exclude_auto=auto, exclude_cross=cross
            )
            for pair, value in projected.items():
                np.testing.assert_array_equal(
                    value['counts'],
                    _expected(ticks, labels, amplitudes, pair, dedup, auto=auto, cross=cross),
                )


@pytest.mark.parametrize('units', [(3, 0, 2), (3, 4)])
def test_empty_roots_publish_only_after_authenticated_eof(recording, monkeypatch, units):
    package, ticks, labels, amplitudes = recording
    finished, reads = _track_roots(monkeypatch)
    expressions = {unit: {'kind': 'source', 'unit': unit} for unit in units}
    deliveries = {}

    def deliver(values, terminal):
        for pair, value in values.items():
            assert pair not in deliveries
            assert set(pair) <= finished
            assert value['status'] == 'full'
            np.testing.assert_array_equal(
                value['counts'], _expected(ticks, labels, amplitudes, pair, False)
            )
            deliveries[pair] = frozenset(finished)

    with LiveSummaryEngine(package, batch_size=2) as reader:
        result = CorrelogramEngine(reader).resolve(expressions, dedup=False, deliver=deliver)
    assert sorted(reads) == sorted(units)
    assert result.keys() == deliveries.keys()
    if 2 in units:
        assert 2 not in deliveries[3, 3]
    else:
        assert all(not value['counts'].any() for value in result.values())


@pytest.mark.parametrize('failure', ['cancel', 'integrity'])
def test_late_connected_root_failure_discards_early_candidates(recording, monkeypatch, failure):
    package, _, _, _ = recording
    finished, _ = _track_roots(monkeypatch, failure=failure)
    expressions = {unit: {'kind': 'source', 'unit': unit} for unit in (0, 1, 2)}
    deliveries = {}

    def deliver(values, terminal):
        for pair, value in values.items():
            assert pair not in deliveries
            assert set(pair) <= finished
            assert value['status'] == 'full'
            deliveries[pair] = value

    with LiveSummaryEngine(package, batch_size=2) as reader:
        engine = CorrelogramEngine(reader)
        with pytest.raises(CancelledError if failure == 'cancel' else ValueError):
            engine.resolve(expressions, dedup=True, deliver=deliver)
        assert {(0, 0), (1, 1), (0, 1)} <= deliveries.keys()
        assert all(2 not in pair for pair in deliveries)
        assert not engine.evidence and not engine.results and not engine.cache_order


def test_empty_root_failure_cannot_publish_zero(recording, monkeypatch):
    package, _, _, _ = recording
    original = SummaryStore.batches

    def fail_empty(store, unit, *args, **kwargs):
        yield from original(store, unit, *args, **kwargs)
        if unit == 3:
            raise ValueError('Injected empty root authentication failure')

    monkeypatch.setattr(SummaryStore, 'batches', fail_empty)
    deliveries = []
    with LiveSummaryEngine(package, batch_size=2) as reader:
        engine = CorrelogramEngine(reader)
        with pytest.raises(ValueError, match='empty root authentication'):
            engine.resolve(
                {unit: {'kind': 'source', 'unit': unit} for unit in (3, 4)},
                dedup=False,
                deliver=lambda values, terminal: deliveries.append(values),
            )
        assert not deliveries and not engine.evidence and not engine.results
