"""Independent original-label/amplitude all-row oracles across one round."""

import copy
import json
import shutil

import numpy as np
import pytest

from phy.apps.large_recording.curation import BoundedSession, project_assignments
from phy.apps.large_recording.live_summaries import LiveSummaryEngine, membership_expressions
from phy.apps.large_recording.parent_history import (
    CATALOG,
    TOKENS,
    prepare_parent_history,
    unit_trees,
    validate_catalog,
)
from phy.apps.large_recording.prepare import prepare_large
from phy.apps.large_recording.refractory_engine import RefractoryEngine
from phy.apps.large_recording.replay import apply_curation
from phy.apps.large_recording.replay_program import AssignmentProgram
from phy.apps.large_recording.source import Source, hash_file, hash_json
from phy.apps.large_recording.summary_store import SummaryStore, build_summary_store
from phy.apps.large_recording.tests.test_source import make_sorting


def prepare_with_history(params, output, **kwargs):
    """Exercise normal preparation, including automatic history inheritance."""
    with Source(params, batch_size=2) as source:
        fs = source.sample_rate
    options = {
        'window_seconds': 20 / fs,
        'stratum_seconds': 20 / fs,
        'bin_seconds': 5 / fs,
        'batch_size': 2,
    }
    options.update(kwargs)
    return prepare_large(params, output, **options)


def first_round(tmp_path, split=True):
    params = make_sorting(tmp_path / 'original')
    params.write_text(params.read_text().replace('sample_rate = 1.0', 'sample_rate = 30000.0'))
    original = np.load(params.parent / 'spike_clusters.npy')
    amplitude = np.load(params.parent / 'amplitudes.npy')
    bounded = prepare_with_history(params, tmp_path / 'first')
    with BoundedSession(bounded) as s:
        if split:
            s.record_threshold_split(
                0,
                [100, 101],
                {
                    'attribute': 'amplitudes.npy',
                    'operator': '<',
                    'threshold': 4.0,
                    'nonfinite': 'keep',
                },
            )
            s.record_merge([101, 1], 102)
            s.record_merge([102, 2], 103)
        else:
            s.record_merge([0, 1], 102)
            s.record_merge([102, 2], 103)
        s.save()
    output = apply_curation(
        params, bounded, tmp_path / 'applied', batch_size=2, keep_parent_history=True
    )
    return params, output, original, amplitude


def assert_membership(session, package, full, expected):
    expressions = session.membership_snapshot()
    for unit, count in session.membership_counts().items():
        if count is not None:
            assert count == np.count_nonzero(expected == unit)
    assert expressions == membership_expressions(
        session.unit_ids, session.events, parent_history=session.parent_history
    )
    with Source(full / 'params.py', batch_size=2) as source:
        attrs = {k: v for k, v in source.arrays.items() if k.endswith('.npy')}
        projected = project_assignments(
            source.arrays['spike_clusters.npy'], session.events, attrs, session.parent_history
        )
        np.testing.assert_array_equal(projected, expected)
        program = AssignmentProgram(session.unit_ids, session.events, session.parent_history)
        for b in source.iter_batches():
            np.testing.assert_array_equal(
                program.project(b['spike_clusters.npy'], b), expected[b['start'] : b['stop']]
            )
    with LiveSummaryEngine(package, batch_size=2) as reader:
        summaries = reader.resolve(expressions)
        for unit, result in summaries.items():
            assert result['counts'].sum() == np.count_nonzero(expected == unit)
        rp = RefractoryEngine(reader).resolve(expressions)
        for unit, result in rp.items():
            assert result['spikes'].sum() + result['duplicates_removed'] == np.count_nonzero(
                expected == unit
            )


@pytest.mark.parametrize('split', [False, True])
def test_two_round_nested_restore_oracle_reopen_undo_later_edits(tmp_path, split):
    params, full, labels, amplitude = first_round(tmp_path, split)
    original_hashes = {p.name: hash_file(p) for p in params.parent.iterdir()}
    with Source(params) as old, Source(full / 'params.py') as new:
        assert old.identity == new.identity
        catalog = new.parent_history
        root = unit_trees(catalog)['103']
        assert root['count'] == (8 if split else 10)
        assert len(root['tokens']) == 3
        assert len(root['parts'][0]['tokens']) == 2
        assert TOKENS not in new.identity['arrays']
    package = prepare_with_history(full / 'params.py', tmp_path / 'second')
    expected = labels.astype(np.int64).copy()
    if split:
        expected[(labels == 0) & (amplitude >= 4)] = 100
        expected[(labels == 0) & (amplitude < 4)] = 106
    else:
        expected[labels == 0] = 106
    expected[labels == 1] = 107
    expected[labels == 2] = 105
    with BoundedSession(package) as s:
        before = s.snapshot()
        assert s.restore_parent_counts(103) == {102: (5 if split else 7), 2: 3}
        s.record_label('group', [99], 'good')
        s.record_restore_parents(103, [104, 105])
        assert s.restore_parent_counts(104) == {101 if split else 0: (2 if split else 4), 1: 3}
        s.record_restore_parents(104, [106, 107])
        assert s.restored_parent_ids == {105: 2, 106: 101 if split else 0, 107: 1}
        assert s.metadata['group'][99] == 'good'
        assert s.metadata['group'][106] is None
        np.testing.assert_array_equal(s.assignments, expected)
        after = s.snapshot()
        s.restore(before)
        assert s.restore_parent_counts(103)[2] == 3
        s.restore(after)
        assert_membership(s, package, full, expected)
        # Exclude an old parent, add an unrelated unit, then merge and recursively restore.
        s.record_merge([106, 99], 108)
        s.record_merge([108, 107], 109)
        s.record_restore_parents(109, [110, 111, 112], recursive=True)
        expected[expected == 106] = 110
        expected[expected == 99] = 111
        expected[expected == 107] = 112
        assert_membership(s, package, full, expected)
        s.save()
    with BoundedSession(package) as s:
        np.testing.assert_array_equal(s.assignments, expected)
        assert_membership(s, package, full, expected)
    final = apply_curation(full / 'params.py', package, tmp_path / 'final', batch_size=2)
    np.testing.assert_array_equal(np.load(final / 'spike_clusters.npy'), expected)
    assert original_hashes == {p.name: hash_file(p) for p in params.parent.iterdir()}
    preserved = apply_curation(
        full / 'params.py',
        package,
        tmp_path / 'next-round',
        batch_size=2,
        keep_parent_history=True,
    )
    with Source(preserved / 'params.py') as next_round:
        assert next_round.parent_history is not None
        assert len(next_round.parent_history['nodes']) >= len(catalog['nodes'])
        assert all(t['parts'] is None for t in unit_trees(next_round.parent_history).values())


def test_timestamp_v3_offline_tokens_and_v2_fallback(tmp_path):
    _, full, labels, _ = first_round(tmp_path, split=False)
    package = prepare_with_history(full / 'params.py', tmp_path / 'second')
    with BoundedSession(package) as s:
        s.record_restore_parents(103, [104, 105, 106], recursive=True)
        expressions = s.membership_snapshot([104, 105, 106])
    store = build_summary_store(package, tmp_path / 'store', timestamps=True, batch_size=2)
    with LiveSummaryEngine(package) as reader, SummaryStore(reader) as snapshot:
        assert snapshot.timestamps and snapshot.parent_tokens
        assert snapshot.index['binding']['version'] == 4
        assert snapshot.index['binding']['partition_binding'] == s.parent_history['binding']
    shutil.move(full, tmp_path / 'hidden')
    with LiveSummaryEngine(package) as reader:
        summaries = reader.resolve(expressions)
        rp = RefractoryEngine(reader).resolve(expressions)
        for child, parent in zip([104, 105, 106], [0, 1, 2], strict=True):
            count = np.count_nonzero(labels == parent)
            assert summaries[child]['counts'].sum() == count
            assert rp[child]['spikes'].sum() + rp[child]['duplicates_removed'] == count
    assert store.exists()


def test_attachment_relocation_and_legacy_optout(tmp_path):
    _, full, _, _ = first_round(tmp_path, split=False)
    package = prepare_with_history(full / 'params.py', tmp_path / 'second')
    container = tmp_path / 'moved'
    container.mkdir()
    shutil.move(full, container / full.name)
    shutil.move(package, container / package.name)
    full, package = container / full.name, container / package.name
    with BoundedSession(package) as s, LiveSummaryEngine(package) as reader:
        s.record_restore_parents(103, [104, 105, 106], recursive=True)
        summaries = reader.resolve(s.membership_snapshot([104, 105, 106]))
        assert [int(summaries[u]['counts'].sum()) for u in [104, 105, 106]] == [4, 3, 3]
    legacy = prepare_large(
        full / 'params.py',
        tmp_path / 'legacy',
        window_seconds=20,
        stratum_seconds=20,
        inherit_parent_history=False,
    )
    with BoundedSession(legacy) as s:
        assert s.parent_history is None
        with pytest.raises(ValueError, match='No recoverable'):
            s.restore_parent_groups(103)


def test_selected_history_budget_refused_before_publication(tmp_path):
    _, full, _, _ = first_round(tmp_path, split=False)
    output = tmp_path / 'too-small'
    with pytest.raises(ValueError, match='Selected parent history exceeds package budget'):
        prepare_with_history(full / 'params.py', output, selected_parent_history_max_bytes=1)
    assert not output.exists()
    assert not list(tmp_path.glob('.too-small.prepare-*'))


@pytest.mark.parametrize(
    'damage',
    [
        'missing',
        'digest',
        'binding',
        'revision',
        'predecessor',
        'prefix',
        'roworder',
        'badtoken',
        'overlap',
    ],
)
def test_corrupt_attachment_refused(tmp_path, damage):
    _, full, _, _ = first_round(tmp_path, split=False)
    catalog_path = full / CATALOG
    from phy.apps.large_recording.history_tables import hydrate

    catalog = hydrate(catalog_path.parent, json.loads(catalog_path.read_text()))
    if damage == 'missing':
        (full / '_phy_parent_history/frames.bin').unlink()
    elif damage in ('digest', 'roworder', 'badtoken'):
        path = full / '_phy_parent_history/frames.bin'
        payload = bytearray(path.read_bytes())
        if damage == 'roworder':
            payload.reverse()
        else:
            payload[0] ^= 255
        path.write_bytes(payload)
    else:
        field = {
            'binding': 'binding',
            'revision': 'revision',
            'predecessor': 'predecessor_revision',
            'prefix': 'journal_sha256',
        }.get(damage)
        if field:
            catalog[field] = 'wrong'
        else:
            catalog['frontier'][0] = 'missing-atom'
        catalog_path.write_text(json.dumps(catalog))
    with pytest.raises((ValueError, FileNotFoundError)):
        Source(full / 'params.py')


def test_catalog_structural_validation_after_rehash(tmp_path):
    _, full, _, _ = first_round(tmp_path, split=False)
    with Source(full / 'params.py') as source:
        for damage in ('topology', 'tokens', 'count'):
            catalog = copy.deepcopy(source.parent_history)
            if damage == 'topology':
                catalog['nodes'][catalog['roots']['103']]['parts'][0] = catalog['roots']['103']
            elif damage == 'tokens':
                catalog['frontier'][0] = 'missing-atom'
            else:
                catalog['nodes'][catalog['roots']['103']]['count'] += 1
            catalog.pop('binding')
            catalog['binding'] = hash_json(catalog)
            with pytest.raises(ValueError):
                validate_catalog(catalog, source.identity, source.revision, source.n_spikes)


@pytest.mark.parametrize(
    'budget',
    ['parent_history_max_bytes', 'parent_history_max_atoms', 'parent_history_memory_bytes'],
)
def test_apply_history_budget_is_atomic(tmp_path, budget):
    params = make_sorting(tmp_path / 'source')
    package = prepare_with_history(params, tmp_path / 'first')
    with BoundedSession(package) as s:
        s.record_merge([0, 1], 100)
        s.save()
    before = {p.name: hash_file(p) for p in params.parent.iterdir()}
    with pytest.raises(ValueError, match='budget'):
        apply_curation(
            params,
            package,
            tmp_path / 'refused',
            batch_size=2,
            keep_parent_history=True,
            **{budget: 1},
        )
    assert not (tmp_path / 'refused').exists()
    assert before == {p.name: hash_file(p) for p in params.parent.iterdir()}


def test_missing_evidence_parent_rejected_before_publication(tmp_path):
    _, full, _, _ = first_round(tmp_path, split=False)
    before = {p.name: hash_file(p) for p in full.iterdir() if p.is_file()}
    with pytest.raises(ValueError, match='Historical parent evidence exceeds'):
        prepare_with_history(
            full / 'params.py', tmp_path / 'second', max_spikes=1, window_seconds=1 / 30000
        )
    assert not (tmp_path / 'second').exists()
    assert before == {p.name: hash_file(p) for p in full.iterdir() if p.is_file()}
    package = prepare_with_history(
        full / 'params.py', tmp_path / 'covered', max_spikes=8, window_seconds=1 / 30000
    )
    with BoundedSession(package) as session:
        assert session.restore_parent_counts(103, recursive=True) == {0: 4, 1: 3, 2: 3}
        session.record_restore_parents(103, [104, 105, 106], recursive=True)
        assert set(session.assignments) >= {104, 105, 106}


def test_normal_merge_mode_restore_one_undo_redo_and_metadata(tmp_path):
    from phy.apps.large_recording.supervisor import BoundedSupervisor

    _, full, original, _ = first_round(tmp_path, split=False)
    package = prepare_with_history(full / 'params.py', tmp_path / 'second')
    with BoundedSession(package) as s:
        supervisor = BoundedSupervisor(
            spike_clusters=s.assignments.copy(), session=s, cluster_labels=s.metadata
        )
        before = s.snapshot()
        restored = supervisor.restore_parents(103)
        assert restored.added == [104, 105]
        assert supervisor.selected_merge == restored.added
        assert supervisor.parent_origins == {104: 102, 105: 2}
        assert len(s.events) == len(before['events']) + 1
        assert s.events[-1]['version'] == 6
        supervisor.undo()
        assert s.events == before['events']
        np.testing.assert_array_equal(supervisor.clustering.spike_clusters, before['assignments'])
        supervisor.redo()
        assert supervisor.selected_merge == restored.added
        expected = np.where(np.isin(original, [0, 1]), 104, np.where(original == 2, 105, original))
        np.testing.assert_array_equal(s.assignments, expected)


@pytest.mark.parametrize('damage', ['binding', 'reference', 'prefix', 'revision', 'version'])
def test_inherited_event_preflight_is_atomic(tmp_path, damage):
    _, full, _, _ = first_round(tmp_path, split=False)
    package = prepare_with_history(full / 'params.py', tmp_path / 'second')
    with BoundedSession(package) as s:
        event = s.preflight_restore_parents(103, [104, 105, 106], recursive=True)
        if damage == 'binding':
            event['partition_binding'] = 'wrong'
        elif damage == 'reference':
            event['parent_references'][0]['unit'] = 999
        elif damage == 'prefix':
            event['merge_prefix_sha256'] = 'wrong'
        elif damage == 'revision':
            event['source_revision'] = 'wrong'
        else:
            event['version'] = 4
            event.pop('partition_binding')
            event.pop('recursive')
        before = s.snapshot()
        with pytest.raises(ValueError):
            s._append(event)
        assert s.events == before['events']
        np.testing.assert_array_equal(s.assignments, before['assignments'])


def test_v2_timestamp_store_cannot_answer_inherited_membership(tmp_path):
    _, full, _, _ = first_round(tmp_path, split=False)
    # Build an ordinary v2 snapshot before enabling the preparation capability.
    package = prepare_large(
        full / 'params.py',
        tmp_path / 'second',
        window_seconds=20 / 30000,
        stratum_seconds=20 / 30000,
        bin_seconds=5 / 30000,
        inherit_parent_history=False,
    )
    build_summary_store(package, tmp_path / 'v2', timestamps=True, batch_size=2)
    manifest_path = package / '_phy_curation_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    with Source(full / 'params.py') as source:
        prepare_parent_history(
            source,
            package,
            manifest,
            np.load(package / manifest['global_spike_ids_file']),
            enabled=True,
        )
    manifest.pop('preparation_identity')
    manifest['preparation_identity'] = hash_json(manifest)
    manifest_path.write_text(json.dumps(manifest))
    with BoundedSession(package) as s:
        s.record_restore_parents(103, [104, 105, 106], recursive=True)
        expressions = s.membership_snapshot([104, 105, 106])
    with LiveSummaryEngine(package) as reader, SummaryStore(reader) as store:
        assert store.timestamps and not store.parent_tokens
        assert store.index['binding']['version'] == 2
        assert reader.resolve(expressions)[104]['counts'].sum() == 4
        assert reader.last_resolution_path == 'source'
        rp = RefractoryEngine(reader)
        rp.resolve(expressions)
        assert rp.last_path == 'source scan'
    shutil.move(full, tmp_path / 'hidden')
    with LiveSummaryEngine(package) as reader, pytest.raises((OSError, ValueError)):
        RefractoryEngine(reader).resolve(expressions)


@pytest.mark.parametrize('damage', ['token', 'roworder', 'catalog'])
def test_selected_history_corruption_refused(tmp_path, damage):
    _, full, _, _ = first_round(tmp_path, split=False)
    package = prepare_with_history(full / 'params.py', tmp_path / 'second')
    manifest_path = package / '_phy_curation_manifest.json'
    if damage == 'catalog':
        manifest = json.loads(manifest_path.read_text())
        manifest['parent_history']['catalog']['predecessor_revision'] = 'wrong'
        manifest.pop('preparation_identity')
        manifest['preparation_identity'] = hash_json(manifest)
        manifest_path.write_text(json.dumps(manifest))
    else:
        name = TOKENS if damage == 'token' else '_phy_spike_global_ids.npy'
        values = np.load(package / name).copy()
        values[0] = 255
        np.save(package / name, values)
    with pytest.raises(ValueError):
        BoundedSession(package)


def test_two_independent_inherited_roots_and_partial_source_batches(tmp_path):
    params = make_sorting(tmp_path / 'original')
    original = np.load(params.parent / 'spike_clusters.npy')
    package = prepare_with_history(params, tmp_path / 'first')
    with BoundedSession(package) as s:
        s.record_merge([0, 1], 100)
        s.record_merge([2, 99], 101)
        s.save()
    full = apply_curation(
        params, package, tmp_path / 'full', batch_size=1, keep_parent_history=True
    )
    second = prepare_with_history(full / 'params.py', tmp_path / 'second')
    with BoundedSession(second) as s, Source(full / 'params.py', batch_size=1) as source:
        s.record_restore_parents(100, [102, 103])
        expected = np.where(original == 0, 102, np.where(original == 1, 103, 101))
        for batch in source.iter_batches():
            np.testing.assert_array_equal(
                project_assignments(
                    batch['spike_clusters.npy'], s.events, batch, s.parent_history
                ),
                expected[batch['start'] : batch['stop']],
            )
        s.save()
    output = apply_curation(full / 'params.py', second, tmp_path / 'final', batch_size=1)
    np.testing.assert_array_equal(np.load(output / 'spike_clusters.npy'), expected)


def test_inherited_reassembly_canonical_membership_and_provenance(tmp_path):
    from phy.apps.large_recording.live_summaries import _membership_contains, _union
    from phy.apps.large_recording.parent_history import validate_expression

    _, full, _, _ = first_round(tmp_path, split=False)
    package = prepare_with_history(full / 'params.py', tmp_path / 'second')
    with BoundedSession(package) as s:
        original = s.membership_snapshot()[103]
        _, _, parts = s.restore_parent_plan(103, recursive=True)
        a, b, c = parts
        ab = _union([a, b], parent_history=s.parent_history)
        ac = _union([a, c], parent_history=s.parent_history)
        validate_expression(ac, s.parent_history)
        assert _membership_contains(original, ab)
        assert _membership_contains(ab, a)
        assert not _membership_contains(ab, c)
        assert _union([ab, c], parent_history=s.parent_history) == original
        s.record_restore_parents(103, [104, 105, 106], recursive=True)
        s.record_merge([104, 105, 106], 107)
        assert s.membership_snapshot()[107] == original
        assert s.membership_snapshot() == membership_expressions(
            s.unit_ids, s.events, parent_history=s.parent_history
        )
        s.record_restore_parents(107, [108, 109, 110], recursive=True)
        s.record_merge([108, 110], 111)
        assert s.membership_snapshot()[111] == ac


@pytest.mark.parametrize('restore_older', [False, True])
def test_each_successive_round_preserves_cumulative_history(tmp_path, restore_older):
    _, first, original, _ = first_round(tmp_path, split=False)
    second = prepare_with_history(first / 'params.py', tmp_path / 'second')
    with BoundedSession(second) as session:
        if restore_older:
            session.record_restore_parents(103, [104, 105, 106], recursive=True)
            session.record_merge([104, 106], 107)
            target, parents = 107, {0: original == 0, 2: original == 2}
        else:
            session.record_merge([103, 99], 104)
            target, parents = 104, {103: original != 99, 99: original == 99}
        session.save()
    full = apply_curation(
        first / 'params.py',
        second,
        tmp_path / 'round-two-output',
        keep_parent_history=True,
        batch_size=2,
    )
    third = prepare_with_history(full / 'params.py', tmp_path / 'third')
    with BoundedSession(third) as session:
        assert session.restore_parent_counts(target) == {
            parent: int(mask.sum()) for parent, mask in parents.items()
        }
        fresh = list(range(session.next_cluster_id, session.next_cluster_id + 2))
        session.record_restore_parents(target, fresh)
        expected = np.load(full / 'spike_clusters.npy').reshape(-1).copy()
        for parent, child in zip(parents, fresh):
            expected[parents[parent]] = child
        session.save()
        assert_membership(session, third, full, expected)
        if not restore_older:
            assert session.restore_parent_counts(fresh[0]) == {102: 7, 2: 3}
        else:
            for child in fresh:
                with pytest.raises(ValueError, match='No recoverable'):
                    session.restore_parent_groups(child)
    output = apply_curation(
        full / 'params.py', third, tmp_path / 'round-three-output', batch_size=2
    )
    np.testing.assert_array_equal(np.load(output / 'spike_clusters.npy').reshape(-1), expected)


def test_local_nested_merge_survives_partial_restore_and_round_boundary(tmp_path):
    _, first, original, _ = first_round(tmp_path, split=False)
    second = prepare_with_history(first / 'params.py', tmp_path / 'second')
    with BoundedSession(second) as session:
        session.record_restore_parents(103, [104, 105, 106], recursive=True)
        session.record_merge([104, 105], 107)
        session.record_merge([107, 106], 108)
        session.record_restore_parents(108, [109, 110])
        session.save()
    full = apply_curation(
        first / 'params.py', second, tmp_path / 'full', keep_parent_history=True, batch_size=2
    )
    third = prepare_with_history(full / 'params.py', tmp_path / 'third')
    with BoundedSession(third) as session:
        assert sorted(session.restore_parent_counts(109).values()) == [3, 4]
        session.record_restore_parents(109, [111, 112])
        session.save()
    output = apply_curation(full / 'params.py', third, tmp_path / 'final', batch_size=2)
    expected = np.where(original == 0, 111, np.where(original == 1, 112, 110))
    expected[original == 99] = 99
    np.testing.assert_array_equal(np.load(output / 'spike_clusters.npy').reshape(-1), expected)
