"""Tiny literal oracles for global-row decisions and persistent worker ranges."""

import hashlib
import json
import os
from concurrent.futures import CancelledError
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

from phy.apps.large_recording import correlograms
from phy.apps.large_recording.correlograms import CorrelogramGrid, PairAccumulator
from phy.apps.large_recording.jitter import JitterAccumulator, summary_scalars
from phy.apps.large_recording.parallel_preparation import KeepBitmap, PreparationContext
from phy.apps.large_recording.preparation_resources import plan_preparation
from phy.apps.large_recording.preparation_worker import signature
from phy.apps.large_recording.refractory import CompleteComponentResolver
from phy.apps.large_recording.refractory_resources import (
    DEFAULT_RP_MAX_BYTES,
    DEFAULT_RP_MEMORY_BYTES,
)


class Source:
    """Ordinary pinned NPY substrate, avoiding unrelated package/UI fixtures."""

    def __init__(self, path, ticks, labels, amplitudes, samples=None):
        self.path, self.opens = path, 0
        path.mkdir()
        arrays = {'spike_times.npy': np.asarray(ticks), 'spike_clusters.npy': np.asarray(labels)}
        if amplitudes is not None:
            arrays['amplitudes.npy'] = np.asarray(amplitudes)
        self.arrays, self.handles, self.identities = {}, {}, {}
        inventory = {}
        for name, value in arrays.items():
            np.save(path / name, value)
            self.arrays[name] = np.load(path / name, mmap_mode='r')
            self.handles[name] = (path / name).open('rb')
            self.identities[name] = signature((path / name).stat())
            inventory[name] = {
                'dtype': value.dtype.str,
                'sha256': hashlib.sha256((path / name).read_bytes()).hexdigest(),
            }
        units, counts = np.unique(labels, return_counts=True)
        # Include a zero-row unit, whose finalization is mandatory.
        self.manifest = {
            'sample_rate': 30000.0,
            'num_samples': samples or int(max(ticks)) + 100,
            'num_spikes': len(ticks),
            'unit_ids': units.tolist() + [999],
            'counts': counts.tolist() + [0],
            'source_array_inventory': inventory,
            'source': {'identity': 'synthetic', 'revision': 'one'},
            'valid_intervals': [[0, samples or int(max(ticks)) + 100]],
        }

    def _open(self, names, cancel=None, progress=None):
        self.opens += 1
        self._unchanged()

    def _unchanged(self):
        for name, expected in self.identities.items():
            if signature((self.path / name).stat()) != expected:
                raise ValueError('Synthetic source changed.')

    def close(self):
        for handle in self.handles.values():
            handle.close()
        for array in self.arrays.values():
            array._mmap.close()


@pytest.fixture
def sources():
    opened = []

    def make(*args, **kwargs):
        source = Source(*args, **kwargs)
        opened.append(source)
        return source

    yield make
    for source in opened:
        source.close()


def literal_keep(ticks, amplitudes, labels):
    keep = np.zeros(len(ticks), dtype=bool)
    for unit in np.unique(labels):
        rows = np.flatnonzero(labels == unit)
        blocked = set()
        for row in sorted(rows, key=lambda row: (-abs(float(amplitudes[row])), int(row))):
            if row in blocked:
                continue
            keep[row] = True
            blocked.update(
                int(other) for other in rows if abs(int(ticks[other]) - int(ticks[row])) <= 9
            )
    return keep


def literal_histogram(ticks, labels, a, b, keep=None):
    result = np.zeros(501, dtype=np.int64)
    for i, j in combinations(range(len(ticks)), 2):
        if keep is not None and not (keep[i] and keep[j]):
            continue
        if sorted([int(labels[i]), int(labels[j])]) != [a, b]:
            continue
        delta = int(ticks[j]) - int(ticks[i])
        if delta > 1500:
            continue
        offset = (delta * 10000 + 30000) // 60000
        direction = 1 if labels[i] <= labels[j] else -1
        result[250 + direction * offset] += 1
        if a == b and offset:
            result[250 - offset] += 1
    return result


@pytest.mark.parametrize('workers', [1, 2, 4])
def test_literal_decisions_rp_and_coarse_ccg(workers, tmp_path, sources):
    # A >50ms connected component, interleaved owners and ties. Later high
    # amplitude suppresses earlier rows after many input chunks/range borders.
    chain = np.arange(0, 1800, 9)
    extras = np.array([0, 0, 30, 1500, 1530, 1800, 1830, 54000000 - 10, 54000000, 54000000 + 20])
    ticks = np.r_[chain, chain[::3], extras]
    labels = np.r_[np.full(len(chain), 10), np.full(len(chain[::3]) + len(extras), 20)]
    order = np.argsort(ticks, kind='stable')
    ticks, labels = ticks[order], labels[order].astype(np.int32)
    amplitudes = np.ones(len(ticks))
    amplitudes[np.flatnonzero(labels == 10)[150]] = -99
    source = sources(tmp_path / 'source', ticks, labels, amplitudes, samples=108000100)
    source.manifest['valid_intervals'] = [[0, 54000030], [108000000, 108000100]]
    units = source.manifest['unit_ids']
    pairs = [(a, b) for a in units for b in units if a <= b]
    grid = CorrelogramGrid(30000)
    expected = literal_keep(ticks, amplitudes, labels)
    with PreparationContext(
        source,
        pairs,
        grid,
        workers=workers,
        batch_size=7,
        task_rows=17,
        component_rows=3000,
        tail_rows=3000,
    ) as context:
        directory = context.directory
        certificate = context.prepare_decisions()
        assert certificate['coverage'] == [0, len(ticks)]
        flags = np.unpackbits(
            np.frombuffer(context.bitmap.path.read_bytes(), dtype=np.uint8), bitorder='little'
        )
        np.testing.assert_array_equal(flags[: len(ticks)].astype(bool), expected)
        assert not flags[len(ticks) :].any()
        counters = dict(context.counters())
        assert counters[10]['largest_component'] >= 200
        for unit in units:
            selected = np.flatnonzero((labels == unit) & expected)
            spikes, violations = np.zeros(3, dtype=np.int64), np.zeros(3, dtype=np.int64)
            for i, row in enumerate(selected):
                spikes[ticks[row] // 54000000] += 1
                for other in selected[i + 1 :]:
                    if int(ticks[other]) - int(ticks[row]) <= 30:
                        violations[ticks[row] // 54000000] += 1
            np.testing.assert_array_equal(counters[unit]['spikes'], spikes)
            np.testing.assert_array_equal(counters[unit]['violations'], violations)
            # Worker jitter counters use the raw train of every owned unit.
            reference = JitterAccumulator(30000, 54000000, 3)
            reference.feed(ticks[labels == unit], final=True)
            np.testing.assert_array_equal(counters[unit]['jitter_observed'], reference.observed)
            np.testing.assert_array_equal(counters[unit]['jitter_expected'], reference.expected)
            scalars = summary_scalars(reference.observed, reference.expected, reference.scale)
            assert counters[unit]['jitter_median'] == scalars['jitter_median']
        assert any(counters[u]['jitter_observed'].sum() for u in units)
        state = context.count()
        for a, b in pairs:
            np.testing.assert_array_equal(
                state.raw.pair(a, b), literal_histogram(ticks, labels, a, b)
            )
        for unit in units:
            np.testing.assert_array_equal(
                state.autos[unit].pair(unit, unit),
                literal_histogram(ticks, labels, unit, unit, expected),
            )
        assert not any(item['qt_imported'] for item in state.stats['workers'])
        assert sum(item['dedup_examined'] for item in state.stats['workers']) < sum(
            item['raw_examined'] for item in state.stats['workers']
        )
        assert state.stats['worker_result_files'] == workers
        assert state.stats['max_inflight_ranges'] <= workers
        assert state.stats['ranges'] > workers
        assert not list(directory.glob('ccg-*.bin'))
        assert not list(directory.glob('rp-*.bin'))
        assert source.opens == 1
    assert not directory.exists()


@pytest.mark.parametrize('native', [False, True])
def test_seed_no_context_pairs_preserves_totals_and_exact_endpoints(native, monkeypatch):
    if native and correlograms._native is None:
        pytest.skip('Native extension unavailable.')
    if not native:
        monkeypatch.setattr(correlograms, '_native', None)
    grid = CorrelogramGrid(30000)
    acc = PairAccumulator(grid, [(0, 0)], max_pair_checks=4, max_tail=100)
    ticks = np.array([0, 0, 10, 1500, 1500, 1501, 3000], dtype=np.int64)
    for start, stop in [(0, 2), (2, 4), (4, 5), (5, 7)]:
        left = np.searchsorted(ticks[:start], max(0, int(ticks[start]) - 1500))
        acc.seed_context(ticks[left:start], np.zeros(start - left, dtype=int))
        acc.feed(ticks[start:stop], np.zeros(stop - start, dtype=int))
    np.testing.assert_array_equal(acc.pair(0, 0), literal_histogram(ticks, np.zeros(7), 0, 0))
    before = acc.counts.copy(), acc.tail_ticks.copy(), acc.last_tick
    with pytest.raises(ValueError):
        acc.seed_context(np.array([1, 0]), np.array([0, 0]))
    np.testing.assert_array_equal(acc.counts, before[0])
    np.testing.assert_array_equal(acc.tail_ticks, before[1])
    assert acc.last_tick == before[2]
    acc.seed_context(np.empty(0, dtype=int), np.empty(0, dtype=int))
    assert not len(acc.tail_ticks) and acc.last_tick == -1
    np.testing.assert_array_equal(acc.counts, before[0])


def test_uint64_row_identity_and_pre_mutation_admission():
    resolver = CompleteComponentResolver(9, max_component=4)
    rows = np.array([2**63 + 7, 2**63 + 9], dtype=np.uint64)
    resolver.feed(np.array([0, 0]), np.array([2.0, -2.0]), rows)
    with pytest.raises(ValueError):
        resolver.feed(
            np.array([1, 2, 3]),
            np.ones(3),
            np.array([2**63 + 10, 2**63 + 11, 2**63 + 12], dtype=np.uint64),
        )
    np.testing.assert_array_equal(resolver.rows, rows)
    times, actual_rows, keep = resolver.feed(np.empty(0, dtype=int), np.empty(0), final=True)
    np.testing.assert_array_equal(actual_rows, rows)
    np.testing.assert_array_equal(keep, [True, False])
    with pytest.raises(ValueError, match='twice'):
        resolver.feed(np.empty(0, dtype=int), np.empty(0), final=True)


@pytest.mark.parametrize(
    'amplitudes', [None, np.array([3.0, 1.0, 1.0, np.nan]), np.array([1j, 2j, 3j, 4j])]
)
def test_late_invalid_whole_unit_and_raw_continues(tmp_path, sources, amplitudes):
    ticks, labels = np.array([0, 9, 100, 200]), np.array([0, 0, 0, 0])
    source = sources(tmp_path / 'source', ticks, labels, amplitudes)
    with PreparationContext(
        source, [(0, 0), (999, 999)], CorrelogramGrid(30000), batch_size=1, task_rows=2
    ) as context:
        counters = dict(context.counters())
        assert counters[0]['status'] == 'unavailable'
        state = context.count()
        assert 0 not in state.autos
        np.testing.assert_array_equal(state.raw.pair(0, 0), literal_histogram(ticks, labels, 0, 0))


def test_bitmap_single_writer_same_byte_late_pages_and_padding(tmp_path):
    bitmap = KeepBitmap(tmp_path / 'bitmap', 35, page_bytes=2)
    try:
        for removed in ([0, 17], [1, 34], [2, 16], [7, 8]):
            bitmap.remove(np.array(removed, dtype=np.uint64))
        digest = bitmap.finish()
        flags = np.unpackbits(
            np.frombuffer(bitmap.path.read_bytes(), dtype=np.uint8), bitorder='little'
        )
        np.testing.assert_array_equal(
            np.flatnonzero(~flags[:35].astype(bool)), [0, 1, 2, 7, 8, 16, 17, 34]
        )
        assert not flags[35:].any()
        assert digest == hashlib.sha256(bitmap.path.read_bytes()).hexdigest()
    finally:
        bitmap.close()


def test_preflight_exact_total_memory_temp_boundaries(tmp_path, sources):
    source = sources(tmp_path / 'source', np.arange(10), np.zeros(10, dtype=int), np.ones(10))
    options = {'workers': 4, 'batch_size': 10, 'component_rows': 100, 'tail_rows': 100}
    grid, pairs = CorrelogramGrid(30000), [(0, 0), (999, 999)]
    plan = plan_preparation(source.manifest, pairs, grid, **options)
    exact = plan_preparation(
        source.manifest,
        pairs,
        grid,
        memory_bytes=plan.memory_bytes,
        temp_bytes=plan.temp_bytes,
        **options,
    )
    assert exact == plan
    for key, value in [
        ('memory_bytes', plan.memory_bytes - 1),
        ('temp_bytes', plan.temp_bytes - 1),
    ]:
        with pytest.raises(ValueError, match='PREFLIGHT needs'):
            PreparationContext(source, pairs, grid, **options, **{key: value})
    assert source.opens == 0
    assert not (source.path / '.phy').exists()


@pytest.mark.parametrize('failure', ['bitmap', 'header', 'source', 'edited', 'cancel', 'death'])
def test_certification_failure_and_cleanup(failure, tmp_path, sources, monkeypatch):
    source = sources(tmp_path / 'source', np.arange(30), np.zeros(30, dtype=int), np.ones(30))
    cancelled = [False]
    context = PreparationContext(
        source,
        [(0, 0), (999, 999)],
        CorrelogramGrid(30000),
        batch_size=3,
        task_rows=5,
        cancel=lambda: cancelled[0],
    )
    with pytest.raises((ValueError, RuntimeError, CancelledError)), context:
        directory = context.directory
        if failure == 'death':
            from phy.apps.large_recording.parallel_preparation import _Worker

            original = _Worker.send

            def kill(self, value):
                if isinstance(value, tuple) and value[0] == 'batch':
                    self.process.kill()
                    self.process.wait()
                return original(self, value)

            monkeypatch.setattr(_Worker, 'send', kill)
            context.prepare_decisions()
        else:
            context.prepare_decisions()
            if failure == 'bitmap':
                context.bitmap.path.write_bytes(bytes(context.bitmap.size))
            elif failure == 'header':
                context.header_path.write_text('{}')
            elif failure == 'source':
                os.utime(source.path / 'spike_times.npy', ns=(1, 1))
            elif failure == 'edited':
                context.check_certificate(
                    {'kind': 'union', 'parts': [{'kind': 'source', 'unit': 0}]}
                )
            else:
                cancelled[0] = True
            context.count()
    assert not context.workers
    assert not directory.exists()


@pytest.mark.parametrize('workers', [1, 2, 4])
def test_shared_owner_hooks_and_atomic_ccg_builder(workers, tmp_path):
    from phy.apps.large_recording.correlogram_graph import build_pair_graph
    from phy.apps.large_recording.correlogram_store import build_correlogram_store
    from phy.apps.large_recording.live_summaries import LiveSummaryEngine
    from phy.apps.large_recording.parallel_preparation import prepare_refractory_counters
    from phy.apps.large_recording.tests.test_refractory_engine import make_package

    full, package = make_package(tmp_path)
    snapshots = {
        name: (full / name).read_bytes()
        for name in ('spike_times.npy', 'spike_clusters.npy', 'amplitudes.npy')
    }
    pairs, _ = build_pair_graph(package, neighbors=0)
    with LiveSummaryEngine(package, batch_size=3) as source:
        calls = []
        original = source._open

        def opened(*args, **kwargs):
            calls.append(args[0])
            return original(*args, **kwargs)

        source._open = opened
        grid = CorrelogramGrid(source.manifest['sample_rate'])
        with PreparationContext(
            source, pairs, grid, workers=workers, batch_size=3, task_rows=4
        ) as context:
            counters = dict(prepare_refractory_counters(source, workers=workers, context=context))
            assert all(item['status'] == 'ready' for item in counters.values())
            output = build_correlogram_store(
                package, workers=workers, context=context, batch_size=3, neighbors=0
            )
            index = json.loads((output / 'index.json').read_text())
            assert index['execution']['worker_result_files'] == workers
            assert len(calls) == 1
    for name, before in snapshots.items():
        assert (full / name).read_bytes() == before
    with pytest.raises(ValueError, match='already exists'):
        build_correlogram_store(package, workers=workers)


@pytest.mark.parametrize('workers', [1, 2, 4])
def test_rp_standalone_hook_without_bitmap(workers, tmp_path, sources):
    from phy.apps.large_recording.parallel_preparation import prepare_refractory_counters
    from phy.apps.large_recording.refractory_resources import plan_parallel_refractory_summaries

    source = sources(
        tmp_path / 'source',
        np.array([0, 9, 30, 60]),
        np.array([0, 0, 0, 0]),
        np.array([1.0, 2.0, 3.0, 1.0]),
    )
    plan = plan_parallel_refractory_summaries(source.manifest, workers=workers, batch_size=1)
    assert plan.memory_bytes <= DEFAULT_RP_MEMORY_BYTES
    assert plan.temp_bytes <= DEFAULT_RP_MAX_BYTES
    counters = dict(prepare_refractory_counters(source, workers=workers, batch_size=1))
    assert counters[0]['spikes'].sum() == 3
    assert counters[0]['violations'].sum() == 2
    assert counters[0]['duplicates_removed'] == 1
    assert not list((source.path / '.phy').glob('.compute-*'))
    assert source.opens == 1


@pytest.mark.parametrize('failure', ['death', 'cancel', 'output_tamper'])
def test_ccg_ambiguous_accumulation_aborts_without_retry(failure, tmp_path, sources, monkeypatch):
    from phy.apps.large_recording.parallel_preparation import _Worker

    source = sources(tmp_path / 'source', np.arange(60), np.zeros(60, dtype=int), np.ones(60))
    cancelled = [False]
    context = PreparationContext(
        source,
        [(0, 0), (999, 999)],
        CorrelogramGrid(30000),
        workers=2,
        batch_size=3,
        task_rows=7,
        cancel=lambda: cancelled[0],
    )
    original_send, original_receive = _Worker.send, _Worker.receive
    ranges = []

    def sent(self, value):
        if isinstance(value, tuple) and value[0] == 'range':
            ranges.append(value[1])
        return original_send(self, value)

    def received(self):
        value = original_receive(self)
        if value[0] == 'ack' and len(value) == 4:
            if failure == 'death':
                self.process.kill()
                self.process.wait()
                raise RuntimeError('Synthetic death after ambiguous accumulation.')
            if failure == 'cancel':
                cancelled[0] = True
        if value[0] == 'final' and len(value) == 5 and failure == 'output_tamper':
            path = context.directory / f'ccg-{value[1]}.bin'
            with path.open('r+b') as stream:
                stream.write(b'\xff')
        return value

    monkeypatch.setattr(_Worker, 'send', sent)
    monkeypatch.setattr(_Worker, 'receive', received)
    with pytest.raises((ValueError, RuntimeError, CancelledError)), context:
        directory = context.directory
        context.count()
    assert len(ranges) == len(set(ranges))
    assert not directory.exists()
    assert not context.workers


def test_empty_producer_all_units_finalize_once(tmp_path, sources):
    # Source fixture normally infers duration from ticks; supply it explicitly.
    source = sources(
        tmp_path / 'source',
        np.empty(0, dtype=np.int64),
        np.empty(0, dtype=np.int32),
        np.empty(0),
        samples=100,
    )
    with PreparationContext(
        source, [(999, 999)], CorrelogramGrid(30000), workers=4, batch_size=2, task_rows=3
    ) as context:
        counters = dict(context.counters())
        assert list(counters) == [999]
        assert counters[999]['spikes'].sum() == 0
        state = context.count()
        assert not state.raw.counts.any()
        assert state.stats['ranges'] == 0


def test_rp_counter_overflow_invalidates_job():
    from phy.apps.large_recording.refractory import RefractoryAccumulator

    acc = RefractoryAccumulator(30000, 1000, [[0, 1000]])
    acc.spikes[0] = np.iinfo(np.int64).max
    with pytest.raises(OverflowError, match='discard job'):
        acc.feed(np.array([0, 100]), np.ones(2))


def test_extra_workers_rejected_before_source_or_temp_work(tmp_path, sources):
    source = sources(tmp_path / 'source', np.arange(10), np.zeros(10, dtype=int), np.ones(10))
    with pytest.raises(ValueError, match='PREFLIGHT needs.*64 workers'):
        PreparationContext(source, workers=64, batch_size=1, memory_bytes=3 * 1048576)
    assert source.opens == 0
    assert not (source.path / '.phy').exists()


def test_ready_status_and_source_revision_bound_to_certificate(tmp_path, sources):
    source = sources(tmp_path / 'source', np.arange(10), np.zeros(10, dtype=int), np.ones(10))
    with PreparationContext(source, batch_size=3) as context:
        context.prepare_decisions()
        original = context.statuses[0]['status']
        context.statuses[0]['status'] = 'unavailable'
        with pytest.raises(ValueError, match='certificate changed'):
            context.check_certificate()
        context.statuses[0]['status'] = original
        context.check_certificate({'kind': 'source', 'unit': 0})
        source.manifest['source']['revision'] = 'two'
        with pytest.raises(ValueError, match='certificate changed'):
            context.check_certificate()


def test_total_rp_plan_bounds_large_scientific_geometry_without_scan():
    from phy.apps.large_recording.refractory_resources import plan_parallel_refractory_summaries

    units, bins = 1055, 2342
    manifest = {
        'sample_rate': 30000.0,
        'num_samples': bins * 54000000,
        'num_spikes': units,
        'unit_ids': list(range(units)),
        'counts': [1] * units,
        'valid_intervals': [[0, bins * 54000000]],
    }
    for workers in (1, 2, 4):
        plan = plan_parallel_refractory_summaries(manifest, workers=workers)
        assert plan.workers == workers
        assert plan.memory_bytes <= DEFAULT_RP_MEMORY_BYTES
        assert plan.batch_size < 100000
        assert plan.component_rows >= units


def test_large_late_decision_output_is_split_into_bounded_frames(tmp_path, sources):
    ticks = np.arange(10000, dtype=np.int64) * 9
    source = sources(tmp_path / 'source', ticks, np.zeros(10000, dtype=np.int32), np.ones(10000))
    with PreparationContext(source, workers=2, batch_size=100, component_rows=20002) as context:
        result = dict(context.counters())[0]
        assert result['spikes'].sum() == 5000
        assert result['duplicates_removed'] == 5000
        assert result['largest_component'] == 10000
        flags = np.unpackbits(
            np.frombuffer(context.bitmap.path.read_bytes(), dtype=np.uint8), bitorder='little'
        )
        np.testing.assert_array_equal(flags[:10000].astype(bool), np.arange(10000) % 2 == 0)
        assert context.stats['decision_frame_bytes'] == 65536
        assert context.stats['transport_queue_frames_per_direction'] == 1
        with pytest.raises(ValueError, match='oversized'):
            context.bitmap.remove(np.arange(4097, dtype=np.uint64))


def test_exposure_geometry_computed_once_for_all_owners(tmp_path, sources, monkeypatch):
    from phy.apps.large_recording import refractory

    source = sources(tmp_path / 'source', np.arange(10), np.zeros(10, dtype=int), np.ones(10))
    original = refractory.RefractoryGeometry
    calls = []

    def geometry(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(refractory, 'RefractoryGeometry', geometry)
    with PreparationContext(source, workers=4, batch_size=3) as context:
        assert dict(context.counters())[0]['status'] == 'ready'
    assert len(calls) == 1


def test_default_memory_admits_large_graph_without_overlapping_reducer(tmp_path, sources):
    source = sources(tmp_path / 'source', np.arange(10), np.zeros(10, dtype=int), np.ones(10))
    manifest = dict(source.manifest)
    manifest.update(unit_ids=list(range(705)), counts=[10] + [0] * 704)
    pairs = np.array([(a, b) for a in range(705) for b in range(a, 705)][:48209])
    plan = plan_preparation(manifest, pairs, CorrelogramGrid(30000))
    assert plan.memory_bytes <= 512 * 1024**2
    assert plan.tail_rows > 0
    assert plan.histogram_bytes > 149 * 1024**2
