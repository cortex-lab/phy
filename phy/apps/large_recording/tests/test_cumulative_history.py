"""Independent original-label/raw-amplitude cumulative history oracles."""

import copy
import json
import shutil

import numpy as np
import pytest

from phy.apps.large_recording.curation import BoundedSession
from phy.apps.large_recording.history_frames import PACK, FrameWriter, HistoryReader
from phy.apps.large_recording.history_migration import migrate_parent_history
from phy.apps.large_recording.live_summaries import LiveSummaryEngine
from phy.apps.large_recording.parent_history import (
    TOKENS,
    LegacyHistoryWriter,
    representative_history_rows,
    validate_catalog,
)
from phy.apps.large_recording.refractory_store import _chronological
from phy.apps.large_recording.replay import apply_curation
from phy.apps.large_recording.source import Source, hash_file, hash_json
from phy.apps.large_recording.summary_store import SummaryStore, build_summary_store

from .test_parent_history import assert_membership, first_round, prepare_with_history


def predicate(threshold=4.0):
    return {
        'attribute': 'amplitudes.npy',
        'operator': '<',
        'threshold': threshold,
        'nonfinite': 'keep',
    }


@pytest.mark.parametrize('initial_split', [False, True])
def test_five_rounds_retired_nested_partitions_without_old_folders(tmp_path, initial_split):
    _, full, labels, amplitude = first_round(tmp_path, split=initial_split)
    old = [tmp_path / 'original', tmp_path / 'first']
    scope = (labels != 99) & (~((labels == 0) & (amplitude >= 4)) if initial_split else True)
    target = 103
    for round_number in range(2, 6):
        package = prepare_with_history(full / 'params.py', tmp_path / f'p{round_number}')
        with BoundedSession(package) as session:
            first = session.next_cluster_id
            if round_number in (2, 4):
                session.record_threshold_split(target, [first, first + 1], predicate(5.0))
                # A cut is uncertified even if samples happen to resemble an old merge.
                assert session.earlier_parent_partitions(first + 1) == []
                session.record_merge([first, first + 1], first + 2)
                # Complete complements prove reassembly structurally, before export.
                assert session.earlier_parent_partitions(first + 2)
                target = first + 2
            else:
                session.record_label('group', [99], 'good')
            session.save()
        successor = apply_curation(
            full / 'params.py',
            package,
            tmp_path / f'out{round_number}',
            batch_size=2,
            keep_parent_history=True,
        )
        old.extend([full, package])
        full = successor
    for folder in old:
        if folder.exists():
            shutil.rmtree(folder)
    package = prepare_with_history(full / 'params.py', tmp_path / 'final-package')
    with BoundedSession(package) as session:
        choices = session.earlier_parent_partitions(target)
        oldest = next(c for c in choices if [p['unit'] for p in c['parents']] == [102, 2])
        first = session.next_cluster_id
        snapshot = session.snapshot()
        session.record_restore_parents(target, [first, first + 1], origin_node=oldest['node'])
        expected = np.load(full / 'spike_clusters.npy').copy()
        expected[scope & (labels != 2)] = first
        expected[scope & (labels == 2)] = first + 1
        session.record_restore_parents(first, [first + 2, first + 3])
        expected[scope & (labels == 0)] = first + 2
        expected[labels == 1] = first + 3
        assert_membership(session, package, full, expected)
        assert session.metadata['group'][99] == 'good'
        assert session.metadata['group'][first + 2] is None
        after = session.snapshot()
        session.restore(snapshot)
        session.restore(after)
        session.save()
    with BoundedSession(package) as reopened:
        np.testing.assert_array_equal(reopened.assignments, expected)
    final = apply_curation(
        full / 'params.py', package, tmp_path / 'restored', batch_size=1, keep_parent_history=True
    )
    np.testing.assert_array_equal(np.load(final / 'spike_clusters.npy'), expected)
    # Check the final v6 restores through the independent file-contract oracle,
    # after five generations and deletion of all predecessor folders.
    from phy.apps.large_recording.history_memory import admission
    from tools.curation_output_contract import _assignment_oracle, _history, _history_tokens

    with Source(full / 'params.py') as before, Source(final / 'params.py') as after:
        assert admission(after.parent_history) < 67108864
        journal = json.loads((final / '_phy_curation_journal.json').read_text())
        _, _, _, _, records = _history(before, after, journal, None, {})
        independent_tokens = _history_tokens(before, 0, before.n_spikes)
        np.testing.assert_array_equal(independent_tokens, before.arrays[TOKENS][:])
        assert _assignment_oracle(before, after, records, 2)['verified']
        broken = copy.deepcopy(journal)
        broken[0]['parent_nodes'].reverse()
        with pytest.raises(ValueError, match='Journal details'):
            _history(before, after, broken, None, {})


def test_late_block_split_refinement_and_rescue(tmp_path):
    _, full, labels, amplitude = first_round(tmp_path, split=False)
    package = prepare_with_history(full / 'params.py', tmp_path / 'second')
    with BoundedSession(package) as s:
        s.record_threshold_split(103, [104, 105], predicate())
        s.record_merge([104, 105], 106)
        s.save()
    output = apply_curation(
        full / 'params.py', package, tmp_path / 'next', batch_size=1, keep_parent_history=True
    )
    with Source(output / 'params.py', batch_size=1) as source:
        catalog = source.parent_history
        tokens = source.arrays[TOKENS][:]
        # Every atom distinguishes original labels and the genuine erased cut.
        for token in np.unique(tokens):
            mask = tokens == token
            assert len(np.unique(labels[mask])) == 1
            if labels[mask][0] != 99:
                assert len(np.unique(amplitude[mask] < 4)) == 1
        assert all(not catalog['atoms'][a]['children'] for a in catalog['frontier'])
        rows = representative_history_rows(source)
        assert set(tokens[rows]) == set(np.unique(tokens))


def test_certification_never_uses_selected_evidence(tmp_path):
    _, full, _, _ = first_round(tmp_path, split=False)
    package = prepare_with_history(full / 'params.py', tmp_path / 'second')
    with BoundedSession(package) as s:
        old = s.earlier_parent_partitions(103)
        assert old
        s.record_threshold_split(103, [104, 105], predicate(1000))
        # The selected branch contains ALL retained rows, but is still a new cut.
        assert not np.count_nonzero(s.assignments == 104)
        assert s.earlier_parent_partitions(105) == []
        with pytest.raises(ValueError, match='certificate'):
            s.preflight_restore_parents(105, [106, 107], origin_node=old[0]['node'])
        s.record_merge([104, 105], 108)
        assert s.earlier_parent_partitions(108)


@pytest.mark.parametrize('damage', ['node-cycle', 'atom-cycle', 'round', 'count'])
def test_rehashed_graph_tampering_refused(tmp_path, damage):
    _, full, _, _ = first_round(tmp_path, split=False)
    with Source(full / 'params.py') as source:
        c = copy.deepcopy(source.parent_history)
        ref = c['roots']['103']
        if damage == 'node-cycle':
            c['nodes'][ref]['parts'][0] = ref
        elif damage == 'atom-cycle':
            a = c['frontier'][0]
            c['atoms'][a]['parent'] = a
            c['atoms'][a]['children'] = [a]
        elif damage == 'round':
            c['rounds'][0]['journal'][0]['target'] += 100
        else:
            c['counts'][0] += 1
        c.pop('binding')
        c['binding'] = hash_json(c)
        with pytest.raises(ValueError):
            validate_catalog(c, source.identity, source.revision, source.n_spikes)


@pytest.mark.parametrize('mode', ['dense', 'templates', 'baseline', 'constant'])
def test_frames_exact_sparse_high_ids_and_dense_fallback(tmp_path, mode):
    rng = np.random.default_rng(42)
    n = 2048
    values = rng.integers(0, 65535, n, dtype=np.uint32)
    anchors = {}
    if mode in ('templates', 'baseline'):
        name = 'spike_templates.npy' if mode == 'templates' else 'spike_clusters.npy'
        anchor = np.repeat(np.array([2**50, 2**55], dtype=np.int64), n // 2)
        values = np.repeat(np.array([0, 1], dtype=np.uint32), n // 2)
        values[500] = 2
        np.save(tmp_path / name, anchor)
        anchors[name] = anchor
    elif mode == 'constant':
        values[:] = 0
    (tmp_path / '_phy_parent_history').mkdir()
    writer = FrameWriter(
        tmp_path / PACK, max_bytes=1000000, metadata_reserve=0, memory_bytes=67108864
    )
    writer.write(values, anchors)
    writer.close()
    catalog = {
        'n_rows': n,
        'dtype': 'uint16',
        'frames': writer.frames,
        'frontier': list(range(int(values.max()) + 1)),
        'anchors': {name: hash_file(tmp_path / name) for name in anchors},
    }
    with_reader = HistoryReader(tmp_path, catalog, cache_bytes=4096)
    try:
        np.testing.assert_array_equal(with_reader.read(13, 1900), values[13:1900])
        rows = np.array([2047, 0, 17, 0, 1024])
        np.testing.assert_array_equal(with_reader.gather(rows), values[rows])
        assert with_reader.cached_bytes <= 4096
        from types import SimpleNamespace

        from tools.curation_output_contract import _history_tokens

        oracle_source = SimpleNamespace(
            path=tmp_path,
            n_spikes=n,
            parent_history={**catalog, 'version': 2},
            arrays={name: np.load(tmp_path / name, mmap_mode='r') for name in anchors},
        )
        np.testing.assert_array_equal(_history_tokens(oracle_source, 13, 1900), values[13:1900])
        assert (tmp_path / PACK).stat().st_size <= (
            n * max(1, int(values.max()).bit_length()) + 7
        ) // 8
    finally:
        with_reader.close()


def test_v4_offline_ties_preserve_raw_amplitude_tokens_and_global_rows(tmp_path):
    params, full, labels, amplitude = first_round(tmp_path, split=False)
    package = prepare_with_history(full / 'params.py', tmp_path / 'second')
    build_summary_store(package, tmp_path / 'store', timestamps=True, batch_size=1)
    expected_ticks = np.load(params.parent / 'spike_times.npy').reshape(-1)
    shutil.rmtree(full)
    with LiveSummaryEngine(package, batch_size=1) as source, SummaryStore(source) as store:
        batches = list(_chronological(store, source, source.manifest['unit_ids'], None))
        rows = np.concatenate([b['global_order'] for b in batches])
        ticks = np.concatenate([b['spike_times.npy'] for b in batches])
        amps = np.concatenate([b['amplitudes.npy'] for b in batches])
        np.testing.assert_array_equal(rows, np.arange(len(labels)))
        np.testing.assert_array_equal(ticks, expected_ticks)
        np.testing.assert_array_equal(amps, amplitude)
        assert all(TOKENS in b for b in batches)
        from phy.apps.large_recording.correlograms import CorrelogramGrid, PairAccumulator

        from .test_correlograms import _oracle

        with BoundedSession(package) as session:
            session.record_restore_parents(103, [104, 105, 106], recursive=True)
            expressions = session.membership_snapshot([104, 105, 106])
        pairs = [(104, 104), (104, 105), (104, 106), (105, 105), (105, 106), (106, 106)]
        # This oracle deliberately covers legacy 0.25 ms attachment geometry.
        counter = PairAccumulator(CorrelogramGrid(30000, 0.00025), pairs)
        for batch in batches:
            assignments = np.full(len(batch['spike_times.npy']), -1, dtype=np.int64)
            for unit, expression in expressions.items():
                assignments[source._mask(expression, batch, {})] = unit
            keep = assignments >= 0
            counter.feed(batch['spike_times.npy'][keep], assignments[keep])
        expected_labels = np.where(labels == 99, 99, labels + 104)
        for pair, expected in _oracle(expected_ticks, expected_labels, pairs, 30000).items():
            np.testing.assert_array_equal(counter.pair(*pair), expected)


def test_explicit_migration_backfills_available_v1_and_refuses_missing_chain(
    tmp_path, monkeypatch
):
    from phy.apps.large_recording import parent_history

    with monkeypatch.context() as patch:
        patch.setattr(parent_history, 'HistoryWriter', LegacyHistoryWriter)
        params, first, labels, _ = first_round(tmp_path, split=False)
        package = prepare_with_history(first / 'params.py', tmp_path / 'second')
        with BoundedSession(package) as s:
            s.record_merge([103, 99], 104)
            s.save()
        second = apply_curation(
            first / 'params.py',
            package,
            tmp_path / 'second-full',
            keep_parent_history=True,
            batch_size=2,
        )
    with pytest.raises(ValueError, match='revision chain'):
        migrate_parent_history([params, second / 'params.py'], tmp_path / 'bad')
    assert not (tmp_path / 'bad').exists()
    output = migrate_parent_history(
        [params, first / 'params.py', second / 'params.py'], tmp_path / 'migrated', batch_size=2
    )
    for path in [params.parent, first, second]:
        shutil.rmtree(path)
    package = prepare_with_history(output / 'params.py', tmp_path / 'final')
    with BoundedSession(package) as s:
        s.record_restore_parents(104, [105, 106])
        options = s.earlier_parent_partitions(105)
        origin = next(c['node'] for c in options if [p['unit'] for p in c['parents']] == [102, 2])
        s.record_restore_parents(105, [107, 108], origin_node=origin)
        s.record_restore_parents(107, [109, 110])
        expected = np.where(
            labels == 0, 109, np.where(labels == 1, 110, np.where(labels == 2, 108, 106))
        )
        np.testing.assert_array_equal(s.assignments, expected)


def test_v1_zero_is_separate_baseline_atoms_and_legacy_events_still_replay(tmp_path, monkeypatch):
    from phy.apps.large_recording import parent_history

    with monkeypatch.context() as patch:
        patch.setattr(parent_history, 'HistoryWriter', LegacyHistoryWriter)
        _, old, labels, amplitude = first_round(tmp_path, split=True)
    with Source(old / 'params.py') as source:
        assert source.parent_history['version'] == 1
        legacy_tokens = source.arrays[TOKENS][:]
        assert np.all(legacy_tokens[labels == 99] == 0)
        assert np.all(legacy_tokens[(labels == 0) & (amplitude >= 4)] == 0)
    package = prepare_with_history(old / 'params.py', tmp_path / 'second')
    with BoundedSession(package) as session:
        session.save()
    output = apply_curation(
        old / 'params.py', package, tmp_path / 'modern', keep_parent_history=True
    )
    with Source(output / 'params.py') as source:
        tokens = source.arrays[TOKENS][:]
        assert set(tokens[labels == 99]).isdisjoint(tokens[(labels == 0) & (amplitude >= 4)])
        assert source.parent_history['unknown_boundaries']


def test_same_round_v6_local_refs_and_forward_ref_refusal(tmp_path):
    from .test_source import make_sorting

    params = make_sorting(tmp_path / 'original')
    original = np.load(params.parent / 'spike_clusters.npy')
    package = prepare_with_history(params, tmp_path / 'prepared')
    with BoundedSession(package) as s:
        s.record_merge([0, 1], 100)
        s.record_merge([100, 2], 101)
        event = s.preflight_restore_parents(101, [102, 103])
        assert event['version'] == 6
        assert isinstance(event['origin_node'], dict)
        before = s.snapshot()
        bad = copy.deepcopy(event)
        bad['parent_nodes'][0]['event_ordinal'] = 9999
        with pytest.raises(ValueError, match='identit'):
            s._prepare_event(bad)
        np.testing.assert_array_equal(s.assignments, before['assignments'])
        s.record_restore_parents(101, [102, 103])
        s.record_merge([102, 103], 104)
        s.save()
    output = apply_curation(
        params, package, tmp_path / 'full', keep_parent_history=True, batch_size=1
    )
    np.testing.assert_array_equal(
        np.load(output / 'spike_clusters.npy'), np.where(original == 99, 99, 104)
    )
    with Source(output / 'params.py') as source:
        assert (
            source.parent_history['rounds'][0]['journal'][-2]['origin_node']['event_ordinal'] < 2
        )


def test_global_row_codec_compressed_and_raw_fallback(tmp_path):
    from phy.apps.large_recording.global_order import compact, read

    raw = tmp_path / 'order.raw'
    values = np.r_[np.arange(1000, dtype=np.uint64), np.uint64(2**63 + 37)]
    raw.write_bytes(values.astype('<u8').tobytes())
    destination = tmp_path / 'order.bin'
    index = compact(raw, destination, [1, 2], [0, 1000, 1001])
    assert index['1'][0]['codec'] == 'delta-zlib'
    assert index['2'][0]['codec'] == 'u64'
    with destination.open('rb') as stream:
        np.testing.assert_array_equal(read(stream, index['1'], 0, 1000), values[:1000])
        np.testing.assert_array_equal(read(stream, index['2'], 1000, 1001), values[1000:])


def test_v4_snapshot_reads_writer_checkpoints_above_65536_rows(tmp_path):
    from .test_source import make_sorting

    params = make_sorting(tmp_path / 'original')
    rows = 65537
    for name in (
        'spike_clusters.npy',
        'spike_templates.npy',
        'amplitudes.npy',
        'spike_positions.npy',
        'spike_depths.npy',
        'pc_features.npy',
    ):
        path = params.parent / name
        values = np.load(path)
        np.save(path, np.resize(values, (rows,) + values.shape[1:]))
    np.save(params.parent / 'spike_times.npy', np.arange(rows, dtype=np.int64))
    params.write_text(params.read_text() + f'\nnum_samples = {rows}\n')
    options = {
        'batch_size': 10000,
        'max_spikes': 1000,
        'window_seconds': 20,
        'stratum_seconds': rows,
        'bin_seconds': rows,
    }
    package = prepare_with_history(params, tmp_path / 'first', **options)
    with BoundedSession(package) as session:
        session.record_merge([0, 1, 2, 99], 103)
        session.save()
    full = apply_curation(
        params, package, tmp_path / 'full', keep_parent_history=True, batch_size=10000
    )
    package = prepare_with_history(full / 'params.py', tmp_path / 'second', **options)
    build_summary_store(package, tmp_path / 'store', timestamps=True, batch_size=10000)
    shutil.rmtree(full)
    with LiveSummaryEngine(package) as engine, SummaryStore(engine) as store:
        assert store.index['global_order']['103'][0]['count'] == rows
        batches = list(_chronological(store, engine, [103], None))
        np.testing.assert_array_equal(
            np.concatenate([batch['global_order'] for batch in batches]), np.arange(rows)
        )


def test_metadata_page_failure_is_atomic(tmp_path, monkeypatch):
    from phy.apps.large_recording import history_tables

    params, full, _, _ = first_round(tmp_path, split=False)
    before = hash_file(full / 'spike_clusters.npy')
    package = prepare_with_history(full / 'params.py', tmp_path / 'second')
    with BoundedSession(package) as session:
        session.save()
    persist = history_tables.persist

    def limited_persist(path, catalog, **kwargs):
        kwargs['metadata_bytes'] = 128
        return persist(path, catalog, **kwargs)

    monkeypatch.setattr(history_tables, 'persist', limited_persist)
    with pytest.raises(ValueError, match='metadata'):
        apply_curation(full / 'params.py', package, tmp_path / 'failed', keep_parent_history=True)
    assert not (tmp_path / 'failed').exists()
    assert not list(tmp_path.glob('.failed.apply-*'))
    assert hash_file(full / 'spike_clusters.npy') == before


def test_ordinary_supervisor_immediate_restore_and_explicit_recursive(tmp_path):
    from types import SimpleNamespace

    from phy.apps._parent_review import ParentLineage
    from phy.cluster.supervisor import Supervisor

    original = np.repeat(np.arange(4), 2)
    supervisor = Supervisor(spike_clusters=original.copy())
    supervisor._workflow_context = dict  # No native tables in this headless fixture.
    controller = SimpleNamespace(
        dir_path=tmp_path,
        supervisor=supervisor,
        model=SimpleNamespace(spike_times=np.arange(len(original))),
    )
    lineage = ParentLineage(controller)
    supervisor.parent_lineage = lineage
    try:
        left = supervisor.clustering.merge([0, 1]).added[0]
        target = supervisor.clustering.merge([left, 2]).added[0]
        before = supervisor.clustering.spike_clusters.copy()
        restored = supervisor.restore_parents(target)
        assert set(restored.parent_restore_origins.values()) == {left, 2}
        supervisor.clustering.undo()
        np.testing.assert_array_equal(supervisor.clustering.spike_clusters, before)
        supervisor.selection.cancel_merge_mode()
        recursive = supervisor.restore_parents_recursive(target)
        assert set(recursive.parent_restore_origins.values()) == {0, 1, 2}
        for child, parent in recursive.parent_restore_origins.items():
            np.testing.assert_array_equal(
                supervisor.clustering.spikes_per_cluster[child], np.flatnonzero(original == parent)
            )
    finally:
        lineage.close()


def test_backfill_retains_existing_v2_node_and_atom_identities(tmp_path):
    params, first, labels, _ = first_round(tmp_path, split=False)
    with Source(first / 'params.py') as source:
        node_ids = set(source.parent_history['nodes'])
        atom_ids = set(source.parent_history['atoms'])
    output = migrate_parent_history(
        [params, first / 'params.py'], tmp_path / 'backfilled', batch_size=2
    )
    with Source(output / 'params.py') as source:
        assert node_ids <= set(source.parent_history['nodes'])
        assert atom_ids <= set(source.parent_history['atoms'])
        np.testing.assert_array_equal(
            source.arrays['spike_clusters.npy'], np.where(labels == 99, 99, 103)
        )


def test_legacy_v3_offline_snapshot_keeps_original_membership_counts(tmp_path, monkeypatch):
    from phy.apps.large_recording import parent_history
    from phy.apps.large_recording.refractory_engine import RefractoryEngine

    with monkeypatch.context() as patch:
        patch.setattr(parent_history, 'HistoryWriter', LegacyHistoryWriter)
        _, full, labels, _ = first_round(tmp_path, split=False)
    package = prepare_with_history(full / 'params.py', tmp_path / 'legacy-package')
    with BoundedSession(package) as session:
        session.record_restore_parents(103, [104, 105, 106], recursive=True)
        expressions = session.membership_snapshot([104, 105, 106])
    build_summary_store(package, tmp_path / 'legacy-store', timestamps=True, batch_size=1)
    shutil.rmtree(full)
    with LiveSummaryEngine(package) as source, SummaryStore(source) as store:
        assert store.index['binding']['version'] == 3
        assert store.parent_tokens and not store.global_row_order
        results = RefractoryEngine(source).resolve(expressions)
        for child, original in zip([104, 105, 106], [0, 1, 2], strict=True):
            assert results[child]['spikes'].sum() + results[child][
                'duplicates_removed'
            ] == np.count_nonzero(labels == original)


def test_rehashed_split_branch_provenance_tampering_refused(tmp_path):
    _, full, _, _ = first_round(tmp_path, split=True)
    with Source(full / 'params.py') as source:
        catalog = copy.deepcopy(source.parent_history)
        atom = next(a for a in catalog['atoms'].values() if a.get('decision'))
        atom['decision']['branch'] ^= 1
        catalog.pop('binding')
        catalog['binding'] = hash_json(catalog)
        with pytest.raises(ValueError, match='provenance'):
            validate_catalog(catalog, source.identity, source.revision, source.n_spikes)


def test_v4_heap_orders_cross_unit_ties_across_one_row_chunks(tmp_path):
    from .test_source import make_sorting

    params = make_sorting(tmp_path / 'original')
    ticks = np.load(params.parent / 'spike_times.npy')
    amplitude = np.load(params.parent / 'amplitudes.npy')
    package = prepare_with_history(params, tmp_path / 'first')
    with BoundedSession(package) as session:
        session.record_merge([0, 1], 100)
        session.save()
    full = apply_curation(params, package, tmp_path / 'full', keep_parent_history=True)
    package = prepare_with_history(full / 'params.py', tmp_path / 'second')
    build_summary_store(package, tmp_path / 'store', timestamps=True, batch_size=1)
    shutil.rmtree(full)
    with LiveSummaryEngine(package, batch_size=1) as source, SummaryStore(source) as store:
        batches = list(_chronological(store, source, source.manifest['unit_ids'], None))
        np.testing.assert_array_equal(
            np.concatenate([b['global_order'] for b in batches]), np.arange(len(ticks))
        )
        np.testing.assert_array_equal(
            np.concatenate([b['spike_times.npy'] for b in batches]), ticks
        )
        np.testing.assert_array_equal(
            np.concatenate([b['amplitudes.npy'] for b in batches]), amplitude
        )


def test_apply_refuses_a_too_small_history_budget_before_reading_the_source(tmp_path, monkeypatch):
    from phy.apps.large_recording import replay

    _, full, _, _ = first_round(tmp_path, split=False)
    package = prepare_with_history(full / 'params.py', tmp_path / 'second')
    with BoundedSession(package) as s:
        s.record_threshold_split(103, [104, 105], predicate())
        s.save()

    def no_source(*args, **kwargs):
        raise AssertionError('the source was opened before the history budget was checked')

    monkeypatch.setattr(replay, 'Source', no_source)
    with pytest.raises(ValueError, match='admission budget exceeded: this step needs'):
        apply_curation(
            full / 'params.py',
            package,
            tmp_path / 'refused',
            batch_size=1,
            keep_parent_history=True,
            parent_history_memory_bytes=16 * 1024**2 + 4096,
        )
    assert not (tmp_path / 'refused').exists()
