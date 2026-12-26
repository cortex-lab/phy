"""Demand evidence authority, deduplication and native boundary regressions."""

from concurrent.futures import CancelledError
from itertools import product

import numpy as np
import pytest

from phy.apps.large_recording import correlogram_engine, correlograms
from phy.apps.large_recording.correlogram_engine import CorrelogramEngine
from phy.apps.large_recording.correlogram_evidence import Capability, CellEvidence
from phy.apps.large_recording.correlogram_store import CorrelogramStore, build_correlogram_store
from phy.apps.large_recording.curation import BoundedSession, project_assignments
from phy.apps.large_recording.live_summaries import LiveSummaryEngine
from phy.apps.large_recording.summary_store import SummaryStore, build_summary_store
from phy.apps.large_recording.tests.test_correlogram_storage import assert_counts
from phy.apps.large_recording.tests.test_refractory_engine import make_package


@pytest.mark.parametrize('mode', ['source', 'timestamps', 'timestamps-offline'])
def test_warm_edited_dedup_policies_read_no_rows(tmp_path, monkeypatch, mode):
    source, package = make_package(tmp_path)
    ticks, labels, amplitudes = (
        np.load(source / name)
        for name in ('spike_times.npy', 'spike_clusters.npy', 'amplitudes.npy')
    )
    if mode != 'source':
        build_summary_store(package, tmp_path / 'timestamps', timestamps=True, batch_size=2)
    with BoundedSession(package) as session, LiveSummaryEngine(package, batch_size=2) as reader:
        session.record_merge([0, 1], 100)
        session.record_threshold_split(
            100,
            [101, 102],
            {
                'attribute': 'amplitudes.npy',
                'operator': '<',
                'threshold': 0,
                'nonfinite': 'keep',
            },
        )
        expressions = session.membership_snapshot([101, 102, 2])
        assignments = project_assignments(labels, session.events, {'amplitudes.npy': amplitudes})
        masks = {unit: assignments == unit for unit in expressions}
        engine = CorrelogramEngine(reader)
        assert_counts(engine, expressions, ticks, masks, amplitudes, dedup=True)
        assert engine.last_path == ('source' if mode == 'source' else 'timestamps')
        if mode == 'timestamps-offline':
            source.rename(tmp_path / 'offline-source')

        def no_rows(*args, **kwargs):
            pytest.fail('A warm deduplicated policy projection consumed recording rows')

        monkeypatch.setattr(correlogram_engine, 'source_batches', no_rows)
        monkeypatch.setattr(correlogram_engine, 'timestamp_batches', no_rows)
        monkeypatch.setattr(reader, '_open', no_rows)
        for auto, cross in product((False, True), repeat=2):
            assert_counts(
                engine,
                dict(reversed(list(expressions.items()))),
                ticks,
                masks,
                amplitudes,
                dedup=True,
                exclude_auto=auto,
                exclude_cross=cross,
            )


@pytest.fixture
def raw_near_native():
    native = correlograms._native
    if not hasattr(native, '_prepare_raw_near'):
        pytest.skip('Optional raw/near native kernel unavailable')
    return native


def test_native_raw_near_binding_rejects_malformed_and_aliased_outputs(raw_near_native):
    native = raw_near_native
    grid = correlograms.CorrelogramGrid(30000)
    lookup = np.zeros((1, 1), dtype=np.int64)
    raw = np.zeros((1, grid.n_bins), dtype=np.int64)
    near = np.zeros((1, grid.near_bins), dtype=np.int64)
    arguments = (grid.max_lag, grid.numerator, grid.denominator, grid.near_radius)
    for graph, counts, correction, radius in (
        (lookup + 1, raw, near, grid.near_radius),
        (lookup - 2, raw, near, grid.near_radius),
        (lookup, raw[:, :-1], near, grid.near_radius),
        (lookup, raw.astype(np.float64), near, grid.near_radius),
        (lookup, raw - 1, near, grid.near_radius),
        (lookup, raw, near[:, :-1], grid.near_radius),
        (lookup, raw, near - 1, grid.near_radius),
        (lookup, raw, near, grid.max_lag + 1),
        (lookup, raw, raw[:, : grid.near_bins], grid.near_radius),
    ):
        with pytest.raises((ValueError, BufferError)):
            native._prepare_raw_near(graph, counts, correction, *arguments[:-1], radius)
    assert not raw.any() and not near.any()

    state = native._prepare_raw_near(lookup, raw, near, *arguments)
    ticks = np.array([0, 4], dtype=np.int64)
    labels = np.zeros(2, dtype=np.int64)
    flags = np.zeros(2, dtype=np.uint8)
    for times, units, keep, owned in (
        (ticks, labels, flags[:-1], 0),
        (ticks, labels + 1, flags, 0),
        (ticks[::-1].copy(), labels, flags, 0),
        (ticks, labels, flags + 2, 0),
        (ticks, labels, flags, 3),
    ):
        with pytest.raises((ValueError, BufferError)):
            native._prepared_sweep(state, times, units, keep, owned)
    assert not raw.any() and not near.any()


@pytest.mark.parametrize('target', ['raw', 'near'])
@pytest.mark.parametrize('negative', [False, True])
def test_native_raw_near_checks_both_products_before_increment(raw_near_native, target, negative):
    native = raw_near_native
    grid = correlograms.CorrelogramGrid(30000)
    raw = np.zeros((1, grid.n_bins), dtype=np.int64)
    near = np.zeros((1, grid.near_bins), dtype=np.int64)
    state = native._prepare_raw_near(
        np.zeros((1, 1), dtype=np.int64),
        raw,
        near,
        grid.max_lag,
        grid.numerator,
        grid.denominator,
        grid.near_radius,
    )
    output = raw if target == 'raw' else near
    output[0, output.shape[1] // 2 + 1] = -1 if negative else np.iinfo(np.int64).max
    before_raw, before_near = raw.copy(), near.copy()
    with pytest.raises(ValueError if negative else OverflowError):
        native._prepared_sweep(
            state,
            np.array([0, 4], dtype=np.int64),
            np.zeros(2, dtype=np.int64),
            np.zeros(2, dtype=np.uint8),
            0,
        )
    np.testing.assert_array_equal(raw, before_raw)
    np.testing.assert_array_equal(near, before_near)


@pytest.mark.parametrize('failure', ['cancel', 'integrity'])
def test_late_cohort_failure_does_not_commit_earlier_evidence(tmp_path, monkeypatch, failure):
    _, package = make_package(tmp_path)
    np.save(package / 'similar_templates.npy', np.eye(3))
    build_correlogram_store(package, neighbors=100, batch_size=2)
    build_summary_store(package, tmp_path / 'timestamps', timestamps=True, batch_size=2)
    original_evidence = CorrelogramStore.evidence

    def missing_autos(store, left, right, dedup, *, auto=False, cancel=None):
        # A prepared cross keeps the two missing autos in independent root cohorts.
        if auto:
            return CellEvidence(capability=Capability.MISSING)
        return original_evidence(store, left, right, dedup, auto=auto, cancel=cancel)

    monkeypatch.setattr(CorrelogramStore, 'evidence', missing_autos)
    original_batches = SummaryStore.batches
    deliveries, roots = [], []

    def fail_late(store, unit, *args, **kwargs):
        roots.append(unit)
        yield from original_batches(store, unit, *args, **kwargs)
        if unit == 1:
            assert (0, 0) in deliveries
            if failure == 'cancel':
                raise CancelledError()
            raise ValueError('Injected late root integrity failure')

    monkeypatch.setattr(SummaryStore, 'batches', fail_late)
    expressions = {unit: {'kind': 'source', 'unit': unit} for unit in (0, 1)}
    with LiveSummaryEngine(package, batch_size=2) as reader:
        engine = CorrelogramEngine(reader)

        def deliver(values, terminal):
            assert all(value['status'] == 'full' for value in values.values())
            deliveries.extend(values)

        error = CancelledError if failure == 'cancel' else ValueError
        with pytest.raises(error):
            engine.resolve(expressions, dedup=False, deliver=deliver)
        assert roots == [0, 1]
        assert (0, 0) in deliveries and (1, 1) not in deliveries
        assert not engine.evidence and not engine.results and not engine.cache_order
