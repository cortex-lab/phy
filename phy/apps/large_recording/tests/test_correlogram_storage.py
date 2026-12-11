"""Independent pair oracle, atomic storage and current-membership demand checks."""

from concurrent.futures import CancelledError
from itertools import combinations
from pathlib import Path
from shutil import rmtree

import numpy as np
import pytest

from phy.apps.large_recording.correlogram_engine import CorrelogramEngine, CountState
from phy.apps.large_recording.correlogram_store import build_correlogram_store
from phy.apps.large_recording.correlograms import CorrelogramGrid
from phy.apps.large_recording.curation import BoundedSession, project_assignments
from phy.apps.large_recording.live_summaries import LiveSummaryEngine
from phy.apps.large_recording.prepare import prepare_large
from phy.apps.large_recording.source import hash_file
from phy.apps.large_recording.summary_store import build_summary_store
from phy.apps.large_recording.tests.test_refractory import brute
from phy.apps.large_recording.tests.test_refractory_engine import make_package
from phy.apps.large_recording.tests.test_source import make_sorting


def oracle(ticks, left, right, *, auto=False, cutoff=None, fs=30000):
    out = np.zeros(501, dtype=np.int64)
    if auto:
        pairs = combinations(np.flatnonzero(left), 2)
    else:
        pairs = ((i, j) for i in np.flatnonzero(left) for j in np.flatnonzero(right) if i != j)
    for i, j in pairs:
        delta = int(ticks[j]) - int(ticks[i])
        if abs(delta) * 20 > fs or (cutoff is not None and abs(delta) <= cutoff):
            continue
        # Rational nearest center, ties away from zero, independent of production.
        magnitude = (abs(delta) * 10000 + fs) // (2 * fs)
        signed = magnitude if delta >= 0 else -magnitude
        out[250 + signed] += 1
        if auto and magnitude:
            out[250 - signed] += 1
    return out


def assert_counts(engine, expressions, ticks, masks, amplitudes, dedup=True, **policy):
    actual = engine.resolve(expressions, dedup=dedup, **policy)
    for (a, b), value in actual.items():
        left, right = masks[a].copy(), masks[b].copy()
        if a == b and dedup:
            selected = np.flatnonzero(left)
            kept = brute(ticks[selected], amplitudes[selected])
            left[:] = False
            left[selected[kept]] = True
            right = left
        cutoff = 9 if policy.get('exclude_auto' if a == b else 'exclude_cross') else None
        assert value['status'] == 'full', value
        np.testing.assert_array_equal(
            value['counts'], oracle(ticks, left, right, auto=a == b, cutoff=cutoff)
        )
    return actual


@pytest.mark.parametrize('dedup', [False, True])
def test_inherited_restore_and_remerge_use_offline_token_timestamps(tmp_path, dedup):
    from phy.apps.large_recording.tests.test_parent_history import (
        first_round,
        prepare_with_history,
    )

    _, full, labels, amplitudes = first_round(tmp_path, split=True)
    ticks = np.load(full / 'spike_times.npy').reshape(-1)
    package = prepare_with_history(full / 'params.py', tmp_path / 'second')
    build_summary_store(package, tmp_path / 'timestamps', timestamps=True, batch_size=2)
    full.rename(tmp_path / 'offline-source')
    with BoundedSession(package) as session, LiveSummaryEngine(package, batch_size=2) as reader:
        session.record_restore_parents(103, [104, 105, 106], recursive=True)
        reader._open = lambda *a, **k: pytest.fail('Inherited CCGs must use capable offline rows')
        engine = CorrelogramEngine(reader)
        masks = {
            104: (labels == 0) & (amplitudes < 4),
            105: labels == 1,
            100: (labels == 0) & (amplitudes >= 4),
        }
        assert_counts(engine, session.membership_snapshot(masks), ticks, masks, amplitudes, dedup)
        assert engine.last_path == 'timestamps'
        session.record_merge([104, 105], 107)
        masks = {107: ((labels == 0) & (amplitudes < 4)) | (labels == 1), 106: labels == 2}
        assert_counts(engine, session.membership_snapshot(masks), ticks, masks, amplitudes, dedup)


@pytest.mark.parametrize('timestamps', [False, True])
@pytest.mark.parametrize('dedup', [False, True])
def test_source_timestamp_edit_memberships_and_readonly(tmp_path, timestamps, dedup):
    source, package = make_package(tmp_path)
    before = {p.name: (hash_file(p), p.stat().st_mtime_ns) for p in source.iterdir()}
    if timestamps:
        build_summary_store(package, tmp_path / 'timestamps', timestamps=True, batch_size=2)
    ticks = np.load(source / 'spike_times.npy')
    labels = np.load(source / 'spike_clusters.npy')
    amplitudes = np.load(source / 'amplitudes.npy')
    with BoundedSession(package) as session, LiveSummaryEngine(package, batch_size=2) as reader:
        if timestamps:
            reader._open = lambda *a, **k: pytest.fail('Timestamp demand opened source')
        engine = CorrelogramEngine(reader)
        for edit in range(3):
            if edit == 1:
                session.record_merge([0, 1], 100)
            if edit == 2:
                session.record_threshold_split(
                    100,
                    [101, 102],
                    {
                        'attribute': 'amplitudes.npy',
                        'operator': '>=',
                        'threshold': -1,
                        'nonfinite': 'keep',
                    },
                )
            expressions = session.membership_snapshot(session._runtime.active)
            projected = project_assignments(labels, session.events, {'amplitudes.npy': amplitudes})
            masks = {u: projected == u for u in expressions}
            assert_counts(engine, expressions, ticks, masks, amplitudes, dedup)
            assert_counts(
                engine,
                expressions,
                ticks,
                masks,
                amplitudes,
                dedup,
                exclude_auto=True,
                exclude_cross=True,
            )
    assert before == {p.name: (hash_file(p), p.stat().st_mtime_ns) for p in source.iterdir()}


def test_original_prepared_hits_offline_and_raw_merge_center(tmp_path):
    source, package = make_package(tmp_path)
    np.save(package / 'similar_templates.npy', np.eye(3))
    build_correlogram_store(package, neighbors=50, batch_size=2)
    ticks = np.load(source / 'spike_times.npy')
    labels = np.load(source / 'spike_clusters.npy')
    amp = np.load(source / 'amplitudes.npy')
    source.rename(tmp_path / 'offline')
    with LiveSummaryEngine(package, batch_size=2) as reader:
        reader._open = reader._unchanged = lambda *a, **k: pytest.fail(
            'Prepared hit touched source'
        )
        engine = CorrelogramEngine(reader)
        expressions = {u: {'kind': 'source', 'unit': u} for u in (0, 1, 2)}
        for dedup in (False, True):
            assert_counts(
                engine, expressions, ticks, {u: labels == u for u in expressions}, amp, dedup
            )
        merge = {'kind': 'union', 'parts': [expressions[0], expressions[1]]}
        assert_counts(engine, {100: merge}, ticks, {100: np.isin(labels, [0, 1])}, amp, False)


def test_missing_pair_and_dedup_merge_recompute_raw_timestamp_roots(tmp_path):
    source, package = make_package(tmp_path)
    build_correlogram_store(package, neighbors=0, batch_size=2)
    build_summary_store(package, tmp_path / 'timestamps', timestamps=True, batch_size=2)
    ticks, labels, amp = (
        np.load(source / n) for n in ('spike_times.npy', 'spike_clusters.npy', 'amplitudes.npy')
    )
    rmtree(source)
    expressions = {u: {'kind': 'source', 'unit': u} for u in (0, 1)}
    expressions[100] = {'kind': 'union', 'parts': list(expressions.values())}
    with LiveSummaryEngine(package, batch_size=1) as reader:
        reader._open = lambda *a, **k: pytest.fail('Timestamp path opened source')
        engine = CorrelogramEngine(reader)
        masks = {u: labels == u for u in (0, 1)}
        masks[100] = np.isin(labels, [0, 1])
        assert_counts(engine, expressions, ticks, masks, amp)
        assert engine.last_path == 'timestamps'


@pytest.mark.parametrize('target', ['data.bin', 'index.json'])
def test_hash_tamper_and_warm_timestamp_cache(tmp_path, target):
    _, package = make_package(tmp_path)
    store = build_summary_store(package, tmp_path / 'timestamps', timestamps=True, batch_size=2)
    with LiveSummaryEngine(package, batch_size=2) as reader:
        engine = CorrelogramEngine(reader)
        expression = {0: {'kind': 'source', 'unit': 0}}
        assert engine.resolve(expression)[0, 0]['status'] == 'full'
        path = Path(store) / target
        raw = path.read_bytes()
        path.write_bytes(bytes([raw[0] ^ 1]) + raw[1:])
        # A warm result cannot survive a changed payload/catalog stamp.
        # Failure opening optional metadata may use newly authenticated source;
        # failure during timestamp consumption must never publish partial counts.
        result = engine.resolve(expression)
        if target == 'index.json':
            assert result[0, 0]['status'] == 'full'
            assert engine.last_path == 'source'
        else:
            assert result[0, 0]['status'] == 'unavailable'


def test_prepared_record_tampering_rejected_offline(tmp_path):
    source, package = make_package(tmp_path)
    store = build_correlogram_store(package, neighbors=0, batch_size=2)
    rmtree(source)
    path = store / 'data.bin'
    raw = bytearray(path.read_bytes())
    raw[0] ^= 1
    path.write_bytes(raw)
    with LiveSummaryEngine(package) as reader, pytest.raises(ValueError, match='checksum'):
        CorrelogramEngine(reader).resolve({0: {'kind': 'source', 'unit': 0}}, dedup=False)


def test_prepared_store_uses_independent_descriptor_and_path_signatures(tmp_path):
    import os

    from phy.apps.large_recording.correlogram_store import CorrelogramStore
    from phy.apps.large_recording.summary_store import StoreIntegrityError

    _, package = make_package(tmp_path)
    path = build_correlogram_store(package, neighbors=0, batch_size=2)
    with LiveSummaryEngine(package) as reader:
        store = CorrelogramStore.optional(reader, CorrelogramGrid(30000))
        assert store is not None
        try:
            store.check()
            # A path metadata change is checked against its own initial stat,
            # independently from the still-open descriptor's fstat baseline.
            payload = path / 'data.bin'
            stat = payload.stat()
            os.utime(payload, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
            with pytest.raises(StoreIntegrityError, match='changed'):
                store.check()
        finally:
            store.close()

    with LiveSummaryEngine(package) as reader:
        store = CorrelogramStore.optional(reader, CorrelogramGrid(30000))
        assert store is not None
        try:
            payload = path / 'data.bin'
            with payload.open('r+b') as changed:
                changed.seek(-1, os.SEEK_END)
                last = changed.read(1)
                changed.seek(-1, os.SEEK_END)
                changed.write(bytes([last[0] ^ 1]))
            with pytest.raises(StoreIntegrityError, match='changed'):
                store.check()
        finally:
            store.close()


@pytest.mark.parametrize('failure', ['cancel', 'disk', 'memory', 'pairs'])
def test_atomic_admission_and_cancel_preserve_package(tmp_path, failure):
    _, package = make_package(tmp_path)
    manifest = (package / '_phy_curation_manifest.json').read_bytes()
    kwargs = {'neighbors': 0, 'batch_size': 2}
    if failure == 'cancel':
        calls = [0]

        def cancel():
            calls[0] += 1
            return calls[0] > 25

        kwargs['cancel'] = cancel
    else:
        kwargs[{'disk': 'disk_bytes', 'memory': 'memory_bytes', 'pairs': 'max_pairs'}[failure]] = 1
    with pytest.raises((ValueError, CancelledError)):
        build_correlogram_store(package, **kwargs)
    assert not (package / '.phy' / 'correlograms.json').exists()
    assert not (package / '.phy' / 'correlogram-store').exists()
    assert (package / '_phy_curation_manifest.json').read_bytes() == manifest


def test_global_budget_combines_unit_components_and_tails():
    state = CountState(
        CorrelogramGrid(30000),
        [(0, 0), (1, 1)],
        memory_bytes=1000000,
        batch_size=2,
        held_rows=12,
        dedup_units=(0, 1),
    )
    # Each chain is below the per-component limit, but their GLOBAL sum is not.
    ticks = np.arange(6, dtype=np.int64)
    state.filtered(0, ticks, np.ones(6))
    with pytest.raises(ValueError, match='Global'):
        state.filtered(1, ticks, np.ones(6))


@pytest.mark.parametrize('timestamps', [False, True])
def test_v1_store_falls_back_and_cancelled_demand_never_caches(tmp_path, timestamps):
    _, package = make_package(tmp_path)
    build_summary_store(package, tmp_path / 'timestamps', timestamps=timestamps, batch_size=2)
    with LiveSummaryEngine(package, batch_size=2) as reader:
        engine = CorrelogramEngine(reader)
        expression = {0: {'kind': 'source', 'unit': 0}}
        calls = [0]

        def cancel():
            calls[0] += 1
            return calls[0] > 12

        with pytest.raises(CancelledError):
            engine.resolve(expression, cancel=cancel)
        assert not engine.results
        assert engine.resolve(expression)[0, 0]['status'] == 'full'
        assert engine.last_path == ('timestamps' if timestamps else 'source')


def test_warm_oriented_pair_cache_and_source_signature_check(tmp_path):
    source, package = make_package(tmp_path)
    with LiveSummaryEngine(package, batch_size=2) as reader:
        engine = CorrelogramEngine(reader)
        a, b = {'kind': 'source', 'unit': 0}, {'kind': 'source', 'unit': 1}
        first = engine.resolve({0: a, 1: b}, dedup=False)
        size = len(engine.results)
        reverse = engine.resolve({77: b, 88: a}, dedup=False)
        assert len(engine.results) == size
        np.testing.assert_array_equal(reverse[77, 88]['counts'], first[0, 1]['counts'][::-1])
        with (source / 'spike_times.npy').open('ab') as stream:
            stream.write(b'changed')
        with pytest.raises(ValueError, match='source changed'):
            engine.resolve({0: a, 1: b}, dedup=False)


def test_new_grid_and_cutoff_recompute_instead_of_masking_prepared_bins(tmp_path):
    source, package = make_package(tmp_path)
    build_correlogram_store(package, neighbors=0, batch_size=2)
    ticks, labels, amp = (
        np.load(source / n) for n in ('spike_times.npy', 'spike_clusters.npy', 'amplitudes.npy')
    )
    with LiveSummaryEngine(package, batch_size=1) as reader:
        engine = CorrelogramEngine(reader)
        expressions = {0: {'kind': 'source', 'unit': 0}}
        assert_counts(engine, expressions, ticks, {0: labels == 0}, amp, False, exclude_auto=True)
        assert engine.last_path is None  # Default exclusion is served by prepared corrections.
        result = engine.resolve(expressions, CorrelogramGrid(30000, 0.0005, 0.1), dedup=False)
        assert result[0, 0]['counts'].shape == (201,)
        assert engine.last_path == 'source'


@pytest.mark.parametrize('amplitudes', ['missing', 'nonfinite'])
def test_invalid_amplitudes_leave_raw_counts_usable(tmp_path, amplitudes):
    params = make_sorting(tmp_path / 'source')
    params.write_text(params.read_text().replace('sample_rate = 1.0', 'sample_rate = 30000.0'))
    if amplitudes == 'missing':
        (params.parent / 'amplitudes.npy').unlink()
    else:
        values = np.ones(12)
        values[0] = np.nan
        np.save(params.parent / 'amplitudes.npy', values)
    package = prepare_large(
        params,
        tmp_path / 'bounded',
        max_spikes=8,
        window_seconds=0.0001,
        stratum_seconds=0.0002,
        bin_seconds=0.0002,
    )
    build_correlogram_store(package, neighbors=0, batch_size=2)
    build_summary_store(package, tmp_path / 'timestamps', timestamps=True, batch_size=2)
    rmtree(params.parent)
    with LiveSummaryEngine(package, batch_size=2) as reader:
        engine = CorrelogramEngine(reader)
        expressions = {0: {'kind': 'source', 'unit': 0}, 1: {'kind': 'source', 'unit': 1}}
        assert all(
            v['status'] == 'full' for v in engine.resolve(expressions, dedup=False).values()
        )
        results = engine.resolve(expressions)
        assert results[0, 0]['status'] == 'unavailable'
        assert results[0, 1]['status'] == 'full'


def test_late_unit_hash_failure_discards_all_candidates(tmp_path):
    _, package = make_package(tmp_path)
    store = build_summary_store(package, tmp_path / 'timestamps', timestamps=True, batch_size=1)
    with LiveSummaryEngine(package, batch_size=1) as reader:
        engine = CorrelogramEngine(reader)
        mutated = [False]

        def progress(*args):
            if not mutated[0]:
                mutated[0] = True
                with (store / 'data.bin').open('r+b') as stream:
                    stream.seek(-1, 2)
                    value = stream.read(1)
                    stream.seek(-1, 2)
                    stream.write(bytes([value[0] ^ 1]))

        expressions = {0: {'kind': 'source', 'unit': 0}, 99: {'kind': 'source', 'unit': 99}}
        # A final signature failure may raise instead of returning unavailable;
        # neither path may publish or cache candidates from a partial root read.
        with pytest.raises(ValueError, match='changed'):
            engine.resolve(expressions, progress=progress)
        assert not engine.results
