"""Opt-in compact (journal + projection digest) checkpoint generations."""

import json

import numpy as np
import pytest

from phy.apps.large_recording import curation
from phy.apps.large_recording.curation import BoundedSession, _digest
from phy.apps.large_recording.replay import apply_curation
from phy.apps.large_recording.source import hash_file

from .test_curation import make_session

PREDICATE = {
    'attribute': 'amplitudes.npy',
    'operator': '<',
    'threshold': 15.0,
    'nonfinite': 'keep',
}


@pytest.fixture
def compact(monkeypatch):
    monkeypatch.setenv('PHY_COMPACT_CHECKPOINTS', '1')


def _descriptor(generation):
    return json.loads((generation / 'checkpoint.json').read_text())


def _resign(session, generation, descriptor):
    """Rewrite a descriptor with a valid commit pointer (hash-consistent tampering)."""
    (generation / 'checkpoint.json').write_text(json.dumps(descriptor))
    pointer = {'generation': generation.name, 'sha256': _digest(descriptor)}
    (session.path / '.phy-curation' / 'current.json').write_text(json.dumps(pointer))


def _generations(session):
    return sorted(
        p.name
        for p in (session.path / '.phy-curation' / 'generations').iterdir()
        if not p.name.startswith('.')
    )


def _curate(session):
    session.record_split(2, 100, 101, PREDICATE, {'group': {100: 'noise', 101: 'good'}})
    session.record_merge([0, 1], 102, {'group': 'good'})
    session.record_label('custom', [99, 102], 'reviewed')


def test_compact_save_omits_assignments_and_reopens_exactly(tmp_path, compact):
    source, session = make_session(tmp_path)
    try:
        _curate(session)
        expected = session.assignments.copy()
        session.save(extra_documents={'supplemental.json': {'accepted': [102]}})
        generation = session.checkpoint_path
        descriptor = _descriptor(generation)
        assert descriptor['version'] == 2
        assert not (generation / 'spike_clusters.npy').exists()
        assert 'spike_clusters.npy' not in descriptor['files']
        record = descriptor['assignments']
        assert record['encoding'] == 'journal_projection'
        assert record['dtype'] == '<i8'
        assert record['shape'] == [len(expected)]
        canonical = expected.astype('<i8').tobytes()
        import hashlib

        assert record['sha256'] == hashlib.sha256(canonical).hexdigest()
        with BoundedSession(session.path) as reopened:
            np.testing.assert_array_equal(reopened.assignments, expected)
            assert reopened.assignments.dtype == np.int64
            assert reopened.events == session.events
            assert reopened.metadata == session.metadata
            assert reopened.next_cluster_id == session.next_cluster_id == 103
            assert reopened.extra_documents == {'supplemental.json': {'accepted': [102]}}
            assert reopened.checkpoint_path == generation
            # The reopened compact session can append and save again.
            reopened.record_label('group', [100], 'mua')
            reopened.save()
        with BoundedSession(session.path) as again:
            assert again.metadata['group'][100] == 'mua'
            np.testing.assert_array_equal(again.assignments, expected)
    finally:
        session.close()
        source.close()


def test_projection_is_computed_once_on_compact_load(tmp_path, compact, monkeypatch):
    source, session = make_session(tmp_path)
    try:
        _curate(session)
        session.save()
        calls = []
        original = curation.project_assignments

        def counting(*args, **kwargs):
            calls.append(1)
            return original(*args, **kwargs)

        monkeypatch.setattr(curation, 'project_assignments', counting)
        with BoundedSession(session.path):
            pass
        assert len(calls) == 1
    finally:
        session.close()
        source.close()


@pytest.mark.parametrize('value', ['', '0', 'true', 'yes'])
def test_default_and_non_opt_in_values_keep_version_one(tmp_path, monkeypatch, value):
    if value:
        monkeypatch.setenv('PHY_COMPACT_CHECKPOINTS', value)
    else:
        monkeypatch.delenv('PHY_COMPACT_CHECKPOINTS', raising=False)
    source, session = make_session(tmp_path)
    try:
        _curate(session)
        session.save()
        descriptor = _descriptor(session.checkpoint_path)
        assert descriptor['version'] == 1
        assert 'assignments' not in descriptor
        np.testing.assert_array_equal(
            np.load(session.checkpoint_path / 'spike_clusters.npy'), session.assignments
        )
        with BoundedSession(session.path) as reopened:
            np.testing.assert_array_equal(reopened.assignments, session.assignments)
    finally:
        session.close()
        source.close()


def test_mixed_saves_alternate_versions_and_keep_every_generation(tmp_path, monkeypatch):
    source, session = make_session(tmp_path)
    try:
        versions = []
        steps = [
            lambda: session.record_merge([0, 1], 100, {'group': 'good'}),
            lambda: session.record_label('group', [100], 'mua'),
            lambda: session.record_split(2, 101, 102, PREDICATE),
            lambda: session.record_merge([101, 99], 103),
        ]
        for index, step in enumerate(steps):
            if index % 2:
                monkeypatch.setenv('PHY_COMPACT_CHECKPOINTS', '1')
            else:
                monkeypatch.delenv('PHY_COMPACT_CHECKPOINTS', raising=False)
            step()
            session.save()
            versions.append(_descriptor(session.checkpoint_path)['version'])
            # Every reader setting opens every published version.
            for setting in ('1', '0'):
                monkeypatch.setenv('PHY_COMPACT_CHECKPOINTS', setting)
                with BoundedSession(session.path) as reopened:
                    np.testing.assert_array_equal(reopened.assignments, session.assignments)
                    assert reopened.events == session.events
                    assert reopened.metadata == session.metadata
        assert versions == [1, 2, 1, 2]
        # No pruning: all four immutable generations remain.
        assert len(_generations(session)) == 4
    finally:
        session.close()
        source.close()


def test_compact_and_full_checkpoints_apply_identically(tmp_path, monkeypatch):
    source, session = make_session(tmp_path)
    params = source.params_path
    try:
        _curate(session)
        monkeypatch.setenv('PHY_COMPACT_CHECKPOINTS', '1')
        session.save()
        compact_out = apply_curation(params, session.path, tmp_path / 'out-compact', batch_size=2)
        monkeypatch.setenv('PHY_COMPACT_CHECKPOINTS', '0')
        session.save()
        assert _descriptor(session.checkpoint_path)['version'] == 1
        full_out = apply_curation(params, session.path, tmp_path / 'out-full', batch_size=2)
    finally:
        session.close()
        source.close()
    np.testing.assert_array_equal(
        np.load(compact_out / 'spike_clusters.npy'), np.load(full_out / 'spike_clusters.npy')
    )
    assert (compact_out / 'cluster_group.tsv').read_text() == (
        full_out / 'cluster_group.tsv'
    ).read_text()


def test_apply_refuses_corrupt_compact_checkpoint(tmp_path, compact):
    source, session = make_session(tmp_path)
    params = source.params_path
    try:
        _curate(session)
        session.save()
        generation = session.checkpoint_path
        descriptor = _descriptor(generation)
        descriptor['assignments']['sha256'] = '0' * 64
        _resign(session, generation, descriptor)
        with pytest.raises(ValueError, match='digest disagrees'):
            apply_curation(params, session.path, tmp_path / 'out-corrupt', batch_size=2)
        assert not (tmp_path / 'out-corrupt').exists()
    finally:
        session.close()
        source.close()


def _tamper_journal_target(session, generation, descriptor):
    journal = json.loads((generation / 'journal.json').read_text())
    journal[1]['target'] = 101  # collides with the split's second child
    (generation / 'journal.json').write_text(json.dumps(journal))
    descriptor['files']['journal.json'] = hash_file(generation / 'journal.json')


def _tamper_metadata_policy(session, generation, descriptor):
    del descriptor['metadata_policy']


def _tamper_inventory(session, generation, descriptor):
    np.save(generation / 'spike_clusters.npy', session.assignments)
    descriptor['files']['spike_clusters.npy'] = hash_file(generation / 'spike_clusters.npy')


@pytest.mark.parametrize(
    'tamper, match',
    [
        (lambda s, g, d: d['assignments'].update(sha256='f' * 64), 'digest disagrees'),
        (lambda s, g, d: d['assignments'].update(sha256='F' * 64), 'Invalid SHA-256'),
        (lambda s, g, d: d['assignments'].update(shape=[1]), 'assignment record'),
        (lambda s, g, d: d['assignments'].update(dtype='<i4'), 'assignment record'),
        (lambda s, g, d: d['assignments'].update(encoding='delta'), 'assignment record'),
        (lambda s, g, d: d['assignments'].update(extra=1), 'assignment record'),
        (lambda s, g, d: d.pop('assignments'), 'assignment record'),
        (lambda s, g, d: d.update(version=3), 'Unsupported checkpoint descriptor'),
        (lambda s, g, d: d.update(version=True), 'Unsupported checkpoint descriptor'),
        (lambda s, g, d: d.update(version=2.0), 'Unsupported checkpoint descriptor'),
        (lambda s, g, d: d['files'].pop('metadata.json'), 'Incomplete'),
        (lambda s, g, d: d.update(files=[]), 'Incomplete'),
        (_tamper_metadata_policy, 'policy/schema/provenance'),
        (_tamper_inventory, 'must not inventory'),
        (_tamper_journal_target, 'colliding|digest disagrees'),
    ],
)
def test_compact_checkpoint_corruption_fails_closed(tmp_path, compact, tamper, match):
    source, session = make_session(tmp_path)
    try:
        _curate(session)
        session.save()
        generation = session.checkpoint_path
        descriptor = _descriptor(generation)
        tamper(session, generation, descriptor)
        _resign(session, generation, descriptor)
        with pytest.raises(ValueError, match=match):
            BoundedSession(session.path)
    finally:
        session.close()
        source.close()


def test_projection_mismatch_with_valid_journal_is_rejected(tmp_path, compact):
    """A hash-consistent journal whose projection changed must not reopen."""
    source, session = make_session(tmp_path)
    try:
        session.record_split(2, 100, 101, PREDICATE)
        session.save()
        generation = session.checkpoint_path
        descriptor = _descriptor(generation)
        journal = json.loads((generation / 'journal.json').read_text())
        journal[0]['predicate']['threshold'] = -1e9  # still a valid event
        (generation / 'journal.json').write_text(json.dumps(journal))
        descriptor['files']['journal.json'] = hash_file(generation / 'journal.json')
        _resign(session, generation, descriptor)
        with pytest.raises(ValueError, match='digest disagrees'):
            BoundedSession(session.path)
    finally:
        session.close()
        source.close()


def test_compact_file_corruption_and_unsigned_descriptor_rejected(tmp_path, compact):
    source, session = make_session(tmp_path)
    try:
        _curate(session)
        session.save()
        generation = session.checkpoint_path
        (generation / 'metadata.json').write_text('{}\n')
        with pytest.raises(ValueError, match='corruption'):
            BoundedSession(session.path)
        descriptor = _descriptor(generation)
        descriptor['next_cluster_id'] = 500
        (generation / 'checkpoint.json').write_text(json.dumps(descriptor))
        with pytest.raises(ValueError, match='pointer digest'):
            BoundedSession(session.path)
    finally:
        session.close()
        source.close()


def test_version_one_reader_check_rejects_compact_descriptor(tmp_path, compact):
    """Readers predating v2 accept only ``version == 1``; v2 must never equal it."""
    source, session = make_session(tmp_path)
    try:
        session.record_merge([0, 1], 100)
        session.save()
        descriptor = _descriptor(session.checkpoint_path)
        assert descriptor.get('version') != 1
        # A v1-era reader would then look for this file and fail closed too.
        assert 'spike_clusters.npy' not in descriptor['files']
    finally:
        session.close()
        source.close()


@pytest.mark.parametrize('fail_at', ['journal.json', 'checkpoint.json', 'pointer'])
def test_interrupted_compact_save_recovers_previous_generation(
    tmp_path, compact, monkeypatch, fail_at
):
    source, session = make_session(tmp_path)
    try:
        session.record_merge([0, 1], 100, {'group': 'good'})
        session.save()
        previous = session.snapshot()
        before = _generations(session)
        session.record_label('group', [100], 'mua')
        original = curation._write_json

        def fail(path, value):
            if path.name == fail_at or (
                fail_at == 'pointer' and path.name.startswith('.current-')
            ):
                raise OSError('injected interrupted write')
            return original(path, value)

        monkeypatch.setattr(curation, '_write_json', fail)
        with pytest.raises(OSError, match='interrupted'):
            session.save()
        monkeypatch.setattr(curation, '_write_json', original)
        with BoundedSession(session.path) as reopened:
            assert reopened.events == previous['events']
            assert reopened.metadata == previous['metadata']
            np.testing.assert_array_equal(reopened.assignments, previous['assignments'])
        # No staging directory is left behind; the earlier generation is kept.
        staged = [
            p
            for p in (session.path / '.phy-curation' / 'generations').iterdir()
            if p.name.startswith('.')
        ]
        assert staged == []
        assert set(before) <= set(_generations(session))
        # The live session still holds the edit and can publish it afterwards.
        session.save()
        with BoundedSession(session.path) as reopened:
            assert reopened.metadata['group'][100] == 'mua'
    finally:
        session.close()
        source.close()


@pytest.mark.parametrize('boundary', ['generation', 'pointer'])
def test_compact_atomic_publication_failure_keeps_full_commit(tmp_path, monkeypatch, boundary):
    source, session = make_session(tmp_path)
    try:
        session.record_merge([0, 1], 100, {'group': 'good'})
        session.save()  # Version 1 commit.
        monkeypatch.setenv('PHY_COMPACT_CHECKPOINTS', '1')
        session.record_label('group', [100], 'mua')
        original = curation.os.replace

        def fail(src, destination):
            if (boundary == 'generation' and destination.parent.name == 'generations') or (
                boundary == 'pointer' and destination.name == 'current.json'
            ):
                raise OSError('injected atomic publication failure')
            return original(src, destination)

        monkeypatch.setattr(curation.os, 'replace', fail)
        with pytest.raises(OSError, match='publication'):
            session.save()
        monkeypatch.setattr(curation.os, 'replace', original)
        with BoundedSession(session.path) as reopened:
            assert _descriptor(reopened.checkpoint_path)['version'] == 1
            assert reopened.metadata['group'][100] == 'good'
    finally:
        session.close()
        source.close()


def test_stale_session_cannot_overwrite_compact_commit(tmp_path, compact):
    source, session = make_session(tmp_path)
    try:
        other = BoundedSession(session.path)
        try:
            session.record_merge([0, 1], 100)
            session.save()
            other.record_merge([1, 2], 100)
            with pytest.raises(ValueError, match='another session'):
                other.save()
        finally:
            other.close()
        with BoundedSession(session.path) as reopened:
            assert reopened.events == session.events
    finally:
        session.close()
        source.close()


@pytest.mark.parametrize(
    'convert',
    [
        lambda a: a.astype('>i8'),
        lambda a: a.astype(np.int32),
        lambda a: a.astype(np.uint16),
        lambda a: np.repeat(a, 2)[::2],
    ],
)
def test_assignment_digest_is_canonical_across_layouts(convert):
    import hashlib

    values = (np.arange(3 * (1 << 20) + 7, dtype=np.int64) % 997).astype(np.int64)
    expected = hashlib.sha256(values.astype('<i8').tobytes()).hexdigest()
    assert BoundedSession._assignments_sha256(values) == expected
    assert BoundedSession._assignments_sha256(convert(values)) == expected


def test_assignment_digest_rejects_non_assignment_arrays():
    with pytest.raises(ValueError):
        BoundedSession._assignments_sha256(np.zeros((2, 2), dtype=np.int64))
    with pytest.raises(ValueError):
        BoundedSession._assignments_sha256(np.zeros(3, dtype=np.float64))
    with pytest.raises(ValueError, match='int64 range'):
        BoundedSession._assignments_sha256(np.array([2**63], dtype=np.uint64))


def test_compact_checkpoint_with_parent_history_restore(tmp_path, monkeypatch):
    from .test_parent_history import first_round, prepare_with_history

    _, full, _, _ = first_round(tmp_path, split=False)
    package = prepare_with_history(full / 'params.py', tmp_path / 'second')
    monkeypatch.setenv('PHY_COMPACT_CHECKPOINTS', '1')
    with BoundedSession(package) as session:
        first = session.next_cluster_id
        session.record_restore_parents(103, [first, first + 1])
        session.record_merge([first, 99], first + 2)
        expected = session.assignments.copy()
        session.save()
        assert _descriptor(session.checkpoint_path)['version'] == 2
    with BoundedSession(package) as reopened:
        np.testing.assert_array_equal(reopened.assignments, expected)
        assert reopened.restored_parent_ids
    compact_out = apply_curation(
        full / 'params.py', package, tmp_path / 'compact', batch_size=2, keep_parent_history=True
    )
    monkeypatch.setenv('PHY_COMPACT_CHECKPOINTS', '0')
    with BoundedSession(package) as session:
        session.save()
        assert _descriptor(session.checkpoint_path)['version'] == 1
    full_out = apply_curation(
        full / 'params.py', package, tmp_path / 'full', batch_size=2, keep_parent_history=True
    )
    np.testing.assert_array_equal(
        np.load(compact_out / 'spike_clusters.npy'), np.load(full_out / 'spike_clusters.npy')
    )
