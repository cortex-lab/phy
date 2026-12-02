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
