"""Preparing a later round from producer windows when the history has parents."""

import numpy as np
import pytest

from phy.apps.large_recording.curation import BoundedSession
from phy.apps.large_recording.replay import apply_curation
from phy.apps.large_recording.tests.test_parent_history import prepare_with_history
from phy.apps.large_recording.tests.test_source import make_sorting


def _round_one(tmp_path):
    params = make_sorting(tmp_path / 'original')
    params.write_text(params.read_text().replace('sample_rate = 1.0', 'sample_rate = 30000.0'))
    # Producer windows cover samples 10-19 only; every unit's first spike lies before.
    np.save(
        params.parent / '_phy_spikes_subset.window_bounds.npy',
        np.array([[10, 20]], dtype=np.int64),
    )
    stem = params.parent / '_phy_spikes_subset.'
    keep = np.load(f'{stem}spikes.npy') >= 6  # stored waveforms inside the window only
    for suffix in ('spikes', 'channels', 'waveforms'):
        np.save(f'{stem}{suffix}.npy', np.load(f'{stem}{suffix}.npy')[keep])
    bounded = prepare_with_history(params, tmp_path / 'first')
    with BoundedSession(bounded) as session:
        session.record_merge([0, 1], 100)
        session.save()
    return apply_curation(
        params, bounded, tmp_path / 'applied', batch_size=2, keep_parent_history=True
    )


def test_auto_policy_rescues_historical_parents_outside_producer_windows(tmp_path):
    applied = _round_one(tmp_path)
    bounded = prepare_with_history(applied / 'params.py', tmp_path / 'second')
    with BoundedSession(bounded) as session:
        assert session.parent_history is not None
        session.record_restore_parents(100, [101, 102])
        session.save()
    replayed = apply_curation(applied / 'params.py', bounded, tmp_path / 'replay', batch_size=2)
    original = np.load(tmp_path / 'original' / 'spike_clusters.npy')
    result = np.load(replayed / 'spike_clusters.npy')
    np.testing.assert_array_equal(result[original == 0], 101)
    np.testing.assert_array_equal(result[original == 1], 102)


def test_explicit_producer_policy_names_the_uncovered_parent(tmp_path):
    applied = _round_one(tmp_path)
    with pytest.raises(ValueError, match='Producer windows omit historical parent evidence'):
        prepare_with_history(applied / 'params.py', tmp_path / 'second', window_policy='producer')
