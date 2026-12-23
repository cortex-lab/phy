"""Full assignment oracle, revision binding and atomic publication regressions."""

import json
from contextlib import closing

import numpy as np
import pytest

from phy.apps.large_recording.jitter import SIDECAR, read_sidecar
from phy.apps.large_recording.replay import apply_curation
from phy.apps.large_recording.source import Source, hash_file
from phy.apps.large_recording.tests.test_curation import make_session


@pytest.mark.parametrize('workers', [1, 3])
def test_full_replay_chains_preserve_unseen_units_and_immutable_bytes(tmp_path, workers):
    source, session = make_session(tmp_path)
    original_hashes = {name: hash_file(source.path / name) for name in source.arrays}
    original = source.arrays['spike_clusters.npy'].copy()
    session.record_merge([0, 1], 100, {'group': 'good', 'confidence': 0.8})
    session.record_label('group', [100], 'mua')
    session.record_merge([100, 2], 101, {'group': 'good', 'confidence': None})
    session.record_label('custom', [99, 101], 'verified')
    session.save()
    output = apply_curation(
        source.params_path, session.path, tmp_path / 'curated', batch_size=3, workers=workers
    )
    expected = np.where(np.isin(original, [0, 1, 2]), 101, original)
    assert np.array_equal(np.load(output / 'spike_clusters.npy'), expected)
    assert expected[-1] == 99
    curated = Source(output / 'params.py')
    assert curated.metadata == session.metadata
    # Derived jitter medians cover every final unit, outside the metadata.
    jitter = read_sidecar(
        output, curated.sample_rate, curated.revision, curated.identity['sha256']
    )
    assert set(jitter) == set(np.unique(expected).tolist())
    assert curated.identity == source.identity
    assert curated.revision != source.revision
    lineage = json.loads((output / '_phy_curation_lineage.json').read_text())
    assert lineage['parent_revision'] == source.revision
    assert lineage['revision'] == curated.revision
    for name, digest in original_hashes.items():
        assert hash_file(source.path / name) == digest
        if name != 'spike_clusters.npy':
            assert hash_file(output / name) == digest
    with pytest.raises(ValueError, match='revision'):
        apply_curation(output / 'params.py', session.path, tmp_path / 'twice')
    assert not (tmp_path / 'twice').exists()
    second = apply_curation(source.params_path, session.path, tmp_path / 'second', batch_size=7)
    assert hash_file(second / 'spike_clusters.npy') == hash_file(output / 'spike_clusters.npy')
    # Exact integer counters: the medians do not depend on batching.
    assert (second / SIDECAR).read_bytes() == (output / SIDECAR).read_bytes()
    assert (
        read_sidecar(second, curated.sample_rate, curated.revision, curated.identity['sha256'])
        == jitter
    )
    # A sidecar bound to another revision is ignored.
    assert (
        read_sidecar(second, curated.sample_rate, source.revision, source.identity['sha256'])
        is None
    )
    third = apply_curation(
        source.params_path, session.path, tmp_path / 'third', jitter_contamination=False
    )
    assert not (third / SIDECAR).exists()
    assert hash_file(third / 'spike_clusters.npy') == hash_file(output / 'spike_clusters.npy')


def test_source_revision_and_feature_identity_are_independently_bound(tmp_path):
    source, session = make_session(tmp_path)
    session.save()
    clusters = source.arrays['spike_clusters.npy'].copy()
    amplitudes = source.arrays['amplitudes.npy'].copy()
    source.close()
    clusters[0] = 2
    np.save(source.path / 'spike_clusters.npy', clusters)
    with pytest.raises(ValueError, match='revision'):
        apply_curation(source.params_path, session.path, tmp_path / 'wrong_revision')
    amplitudes[0] += 1
    np.save(source.path / 'amplitudes.npy', amplitudes)
    with pytest.raises(ValueError, match='identity'):
        apply_curation(source.params_path, session.path, tmp_path / 'wrong_feature')
    assert not (tmp_path / 'wrong_revision').exists()
    assert not (tmp_path / 'wrong_feature').exists()


@pytest.mark.parametrize('workers', [1, 3])
def test_full_threshold_split_matches_scalar_oracle(tmp_path, workers):
    source, session = make_session(tmp_path)
    original = source.arrays['spike_clusters.npy'].copy()
    amplitudes = source.arrays['amplitudes.npy'].copy()
    predicate = {
        'attribute': 'amplitudes.npy',
        'operator': '<',
        'threshold': 15.0,
        'nonfinite': 'keep',
    }
    session.record_split(2, 100, 101, predicate, {'group': {100: 'noise', 101: 'good'}})
    session.record_merge([0, 100], 102, {'group': 'mua'})
    session.save()
    expected = original.astype(np.int64)
    expected[(original == 2) & (amplitudes < 15)] = 100
    expected[(original == 2) & ~(amplitudes < 15)] = 101
    expected[np.isin(expected, [0, 100])] = 102
    output = apply_curation(
        source.params_path, session.path, tmp_path / 'split', batch_size=4, workers=workers
    )
    assert np.array_equal(np.load(output / 'spike_clusters.npy'), expected)
    curated = Source(output / 'params.py')
    assert curated.metadata == session.metadata
    values = read_sidecar(
        output, curated.sample_rate, curated.revision, curated.identity['sha256']
    )
    assert set(values) == set(np.unique(expected).tolist())


def test_failed_replay_does_not_publish_output(tmp_path, monkeypatch):
    from phy.apps.large_recording import replay

    source, session = make_session(tmp_path)
    session.save()
    original = replay._write_json

    def fail(path, value):
        if path.name == '_phy_curation_lineage.json':
            raise OSError('injected replay interruption')
        return original(path, value)

    monkeypatch.setattr(replay, '_write_json', fail)
    with pytest.raises(OSError, match='interruption'):
        apply_curation(source.params_path, session.path, tmp_path / 'interrupted')
    assert not (tmp_path / 'interrupted').exists()
    assert not list(tmp_path.glob('.interrupted-*'))


def test_replay_requires_committed_checkpoint_and_new_output(tmp_path):
    source, session = make_session(tmp_path)
    with pytest.raises(ValueError, match='Save'):
        apply_curation(source.params_path, session.path, tmp_path / 'unsaved')
    session.save()
    with pytest.raises(FileExistsError):
        apply_curation(source.params_path, session.path, source.path)


def test_replay_preserves_empty_split_children_and_allocator_lineage(tmp_path):
    source, session = make_session(tmp_path)
    session.record_split(
        2,
        100,
        101,
        {
            'attribute': 'amplitudes.npy',
            'operator': '<',
            'threshold': 100.0,
            'nonfinite': 'keep',
        },
    )
    session.save()
    output = apply_curation(source.params_path, session.path, tmp_path / 'empty_child')
    curated = Source(output / 'params.py')
    assert 101 in curated.unit_ids
    assert curated.counts[curated.unit_ids.tolist().index(101)] == 0
    assert curated.next_cluster_id == 102


def test_bounded_threshold_attribute_must_match_exact_source_rows(tmp_path):
    source, session = make_session(tmp_path)
    session.save()
    session.close()
    # Even a manifest that does not hash this optional attribute must not allow
    # evidence values different from those used by the full-data predicate.
    values = np.load(session.path / 'amplitudes.npy')
    values[0] += 1
    np.save(session.path / 'amplitudes.npy', values)
    with pytest.raises(ValueError, match='does not match source rows'):
        apply_curation(source.params_path, session.path, tmp_path / 'bad_evidence')
    assert not (tmp_path / 'bad_evidence').exists()


@pytest.mark.parametrize('kind', ['acquisition_samples', 'elapsed_ticks'])
def test_replay_preserves_explicit_clock_metadata_and_timestamp_bytes(tmp_path, kind):
    source, session = make_session(tmp_path)
    params = source.params_path
    intervals = source.valid_intervals.tolist()
    rate = source.sample_rate
    source.close()
    session.close()
    contract = {'kind': kind, 'ticks_per_second': rate}
    params.write_text(
        params.read_text()
        + f'\ntime_base = {contract!r}\nvalid_intervals = {intervals!r}\ndat_path = "None"\n'
    )
    timestamps = params.parent / 'timestamps.json'
    timestamps.write_bytes(b'{"producer": "clock mapping", "gaps": [4, 8]}\n')
    upstream_path = params.parent / '_phy_spikes_subset.manifest.json'
    upstream = json.loads(upstream_path.read_text())
    upstream['recording'].update(
        {
            'time_base': contract,
            'frame_coordinates': kind,
            'window_bounds_coordinates': kind,
            'sample_index_coordinates': kind,
        }
    )
    upstream_path.write_text(json.dumps(upstream))
    source = Source(params)
    manifest_path = session.path / '_phy_curation_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['source']['identity'] = source.identity
    manifest['time_base'] = contract
    manifest_path.write_text(json.dumps(manifest))
    from phy.apps.large_recording.curation import BoundedSession

    session = BoundedSession(session.path)
    session.record_merge([0, 1], 100)
    session.save()
    output = apply_curation(params, session.path, tmp_path / 'curated')
    assert (output / 'timestamps.json').read_bytes() == timestamps.read_bytes()
    with Source(output / 'params.py') as curated:
        assert curated.identity == source.identity
        assert curated.time_base == contract
        assert curated.params['dat_path'] is None
    session.close()
    source.close()


def test_parallel_replay_cancel_cleans_stage(tmp_path):
    from concurrent.futures import CancelledError

    source, session = make_session(tmp_path)
    session.record_merge([0, 1], 100)
    session.save()
    cancelled = False

    def progress(stage, done, total):
        nonlocal cancelled
        if stage == 'replaying assignments':
            cancelled = True

    with pytest.raises(CancelledError):
        apply_curation(
            source.params_path,
            session.path,
            tmp_path / 'cancelled',
            batch_size=3,
            workers=3,
            cancel=lambda: cancelled,
            progress=progress,
        )
    assert not (tmp_path / 'cancelled').exists()
    assert not list(tmp_path.glob('.cancelled-*'))


def test_parallel_sparse_split_ties_nonfinite_and_metadata(tmp_path):
    from phy.apps.large_recording.curation import BoundedSession
    from phy.apps.large_recording.prepare import prepare_large
    from phy.apps.large_recording.tests.test_source import make_sorting

    params = make_sorting(tmp_path / 'full')
    assignments = np.load(params.parent / 'spike_clusters.npy')
    assignments[assignments == 99] = 1000000000
    np.save(params.parent / 'spike_clusters.npy', assignments)
    amplitude = np.load(params.parent / 'amplitudes.npy')
    amplitude[[2, 5, 8]] = [np.nan, 15, 14]
    np.save(params.parent / 'amplitudes.npy', amplitude)
    bounded = prepare_large(params, tmp_path / 'bounded', bin_seconds=5)
    with closing(BoundedSession(bounded)) as session:
        session.record_split(
            2,
            1000000001,
            1000000002,
            {
                'attribute': 'amplitudes.npy',
                'operator': '<',
                'threshold': 15,
                'nonfinite': 'keep',
            },
        )
        session.record_merge([0, 1000000001], 1000000003)
        session.record_label('group', [1000000000, 1000000003], 'good')
        session.save()
        output = apply_curation(params, bounded, tmp_path / 'curated', workers=3, batch_size=6)
        expected = assignments.astype(np.int64)
        expected[(assignments == 2) & (amplitude < 15)] = 1000000001
        expected[(assignments == 2) & ~(amplitude < 15)] = 1000000002
        expected[np.isin(expected, [0, 1000000001])] = 1000000003
        np.testing.assert_array_equal(np.load(output / 'spike_clusters.npy'), expected)
        with Source(output / 'params.py', workers=3) as curated:
            assert curated.metadata == session.metadata
    np.testing.assert_array_equal(np.load(params.parent / 'spike_clusters.npy'), assignments)


def test_replay_detects_corrupt_clone_and_cleans(tmp_path, monkeypatch):
    from phy.apps.large_recording import replay

    source, session = make_session(tmp_path)
    session.save()
    copy = replay.copy_source_file

    def corrupt(src, dst, reserve_bytes):
        result = copy(src, dst, reserve_bytes)
        if src.name == 'amplitudes.npy':
            values = np.load(dst)
            values[0] += 1
            np.save(dst, values)
        return result

    monkeypatch.setattr(replay, 'copy_source_file', corrupt)
    original = hash_file(source.path / 'amplitudes.npy')
    with pytest.raises(ValueError, match='immutable source coordinates'):
        apply_curation(source.params_path, session.path, tmp_path / 'corrupt', workers=3)
    assert not (tmp_path / 'corrupt').exists()
    assert not list(tmp_path.glob('.corrupt-*'))
    assert hash_file(source.path / 'amplitudes.npy') == original
