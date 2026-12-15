"""Archived membership certification must survive an omitted-row counterexample."""

import shutil

import numpy as np
import pytest

from phy.apps.large_recording.curation import BoundedSession
from phy.apps.large_recording.replay import apply_curation
from phy.apps.large_recording.tests.test_parent_history import first_round, prepare_with_history


@pytest.mark.parametrize('exact', [False, True])
def test_sample_lookalike_requires_exact_offline_certification(tmp_path, monkeypatch, exact):
    from phy.apps.large_recording.tests import test_parent_history as fixtures

    if exact:
        make_sorting = fixtures.make_sorting

        def amplitudes_separate_old_partition(path, *args, **kwargs):
            params = make_sorting(path, *args, **kwargs)
            labels = np.load(path / 'spike_clusters.npy')
            amplitudes = np.load(path / 'amplitudes.npy')
            amplitudes[labels == 2] = 100
            np.save(path / 'amplitudes.npy', amplitudes)
            return params

        monkeypatch.setattr(fixtures, 'make_sorting', amplitudes_separate_old_partition)
    threshold = 10 if exact else 2
    _, full, labels, amplitudes = first_round(tmp_path, split=False)
    package = prepare_with_history(
        full / 'params.py',
        tmp_path / 'partial',
        max_spikes=5,
        window_seconds=1 / 30000,
    )
    historical_a = np.isin(labels, [0, 1])
    full_cut = (labels != 99) & (amplitudes < threshold)
    ids = np.load(package / '_phy_spike_global_ids.npy')
    np.testing.assert_array_equal(full_cut[ids], historical_a[ids])
    if not exact:
        assert np.any(historical_a & ~full_cut)
        assert not np.isin(np.flatnonzero(historical_a & ~full_cut), ids).any()
    else:
        np.testing.assert_array_equal(full_cut, historical_a)
    with BoundedSession(package) as session:
        old = next(
            ref
            for ref, node in session.parent_history['nodes'].items()
            if node['unit'] == 102 and node['parts']
        )
        session.record_threshold_split(
            103,
            [104, 105],
            {
                'attribute': 'amplitudes.npy',
                'operator': '<',
                'threshold': threshold,
                'nonfinite': 'keep',
            },
        )
        assert session.earlier_parent_partitions(105) == []
        snapshot = session.snapshot()
        with pytest.raises(ValueError, match='certificate'):
            session.record_restore_parents(105, [106, 107], origin_node=old)
        assert session.events == snapshot['events']
        np.testing.assert_array_equal(session.assignments, snapshot['assignments'])
        session.save()
    exported = apply_curation(
        full / 'params.py',
        package,
        tmp_path / 'refined',
        keep_parent_history=True,
        batch_size=2,
    )
    certified = prepare_with_history(exported / 'params.py', tmp_path / 'certified')
    for path in (tmp_path / 'original', tmp_path / 'first', full, package):
        shutil.rmtree(path)
    with BoundedSession(certified) as session:
        choices = session.earlier_parent_partitions(105)
        assert (old in {choice['node'] for choice in choices}) is exact
        if exact:
            session.record_restore_parents(105, [106, 107], origin_node=old)
            ids = np.load(certified / '_phy_spike_global_ids.npy')
            expected = np.where(labels == 99, 99, 104)
            expected[labels == 0], expected[labels == 1] = 106, 107
            np.testing.assert_array_equal(session.assignments, expected[ids])
        else:
            with pytest.raises(ValueError, match='certificate'):
                session.record_restore_parents(105, [106, 107], origin_node=old)


def test_unchanged_1055_unit_migration_has_linear_refinement(tmp_path):
    from phy.apps.large_recording.history_migration import migrate_parent_history
    from phy.apps.large_recording.prepare import prepare_large
    from phy.apps.large_recording.source import Source

    original = tmp_path / 'original'
    original.mkdir()
    count = 1055
    arrays = {
        'spike_times.npy': np.arange(count, dtype=np.int64),
        'spike_clusters.npy': np.arange(count, dtype=np.int32),
        'spike_templates.npy': np.arange(count, dtype=np.int32) % 3,
        'amplitudes.npy': np.arange(count, dtype=np.float32),
        'templates.npy': np.ones((3, 8, 3), dtype=np.float32),
        'channel_map.npy': np.arange(3, dtype=np.int32),
        'channel_positions.npy': np.array([[0, 0], [0, 10], [0, 20]]),
    }
    for name, array in arrays.items():
        np.save(original / name, array)
    params = original / 'params.py'
    params.write_text(f'sample_rate=30000.0\nnum_samples={count}\ndat_path=None\n')
    package = prepare_large(
        params,
        tmp_path / 'bounded',
        max_spikes=count,
        window_seconds=count / 30000,
        stratum_seconds=count / 30000,
        bin_seconds=1,
    )
    with BoundedSession(package) as session:
        session.save()
    latest = apply_curation(params, package, tmp_path / 'latest')
    output = migrate_parent_history([params, latest / 'params.py'], tmp_path / 'migrated')
    with Source(output / 'params.py') as source:
        catalog = source.parent_history
        assert len(catalog['frontier']) == count
        assert len(catalog['atoms']) == 2 * count
        assert len(catalog['nodes']) == 2 * count
        np.testing.assert_array_equal(source.arrays['spike_clusters.npy'], np.arange(count))
        assert catalog['counts'] == [1] * count

    from copy import deepcopy

    from phy.apps.large_recording.parent_history import validate_catalog
    from phy.apps.large_recording.source import hash_json

    forged = deepcopy(catalog)
    atom = forged['atoms'][forged['frontier'][0]]
    atom['decision']['evidence_memberships'][0] = 1
    forged['binding'] = hash_json({k: v for k, v in forged.items() if k != 'binding'})
    with pytest.raises(ValueError, match='joint refinement'):
        validate_catalog(forged, forged['coordinate_identity'], forged['revision'], count)

    target = None
    retired = []
    for round_number in range(1, 5):
        package = prepare_large(
            output / 'params.py',
            tmp_path / f'p{round_number}',
            max_spikes=count,
            window_seconds=count / 30000,
            stratum_seconds=count / 30000,
            bin_seconds=1,
        )
        with BoundedSession(package) as session:
            first = session.next_cluster_id
            if round_number == 1:
                session.record_merge([0, 1], first)
                target = first
            elif round_number == 2:
                session.record_threshold_split(
                    target,
                    [first, first + 1],
                    {
                        'attribute': 'amplitudes.npy',
                        'operator': '<',
                        'threshold': 0.5,
                        'nonfinite': 'keep',
                    },
                )
                session.record_merge([first, first + 1], first + 2)
                target = first + 2
            elif round_number == 3:
                session.record_restore_parents(target, [first, first + 1])
                session.record_merge([first, first + 1], first + 2)
                target = first + 2
            else:
                session.record_label('group', [count - 1], 'good')
            session.save()
        successor = apply_curation(
            output / 'params.py',
            package,
            tmp_path / f'out{round_number}',
            keep_parent_history=True,
        )
        retired.extend([output, package])
        output = successor
    final = prepare_large(
        output / 'params.py',
        tmp_path / 'final',
        max_spikes=count,
        window_seconds=count / 30000,
        stratum_seconds=count / 30000,
        bin_seconds=1,
    )
    for folder in retired:
        shutil.rmtree(folder)
    from phy.apps.large_recording.history_frames import FRAME_ROWS, index_heap_bytes
    from phy.apps.large_recording.history_memory import admission, encoded_size

    with BoundedSession(final) as session:
        frame_count = (8_963_543_371 + FRAME_ROWS - 1) // FRAME_ROWS
        # Tables and header fit the metadata cap; the frame index is not charged to it.
        assert encoded_size(session.parent_history) < 16 * 1024**2
        assert frame_count * 96 > 12 * 1024**2
        assert (
            admission(
                session.parent_history,
                reserved=index_heap_bytes(frame_count)
                + 8 * 1024**2
                + FRAME_ROWS * 280
                + 2 * 1024**2,
            )
            <= 64 * 1024**2
        )
        assert any(
            [p['unit'] for p in c['parents']] == [0, 1]
            for c in session.earlier_parent_partitions(target)
        )
