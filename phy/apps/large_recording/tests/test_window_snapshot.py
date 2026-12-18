"""Window correlograms from membership snapshots: exact, window-local and bounded."""

import tracemalloc
from concurrent.futures import CancelledError

import numpy as np
import pytest

from phy.apps.large_recording import view_worker
from phy.apps.large_recording.correlograms import CorrelogramGrid
from phy.apps.large_recording.statistics import window_correlograms
from phy.apps.large_recording.view_worker import (
    WindowClusters,
    membership_rows,
    snapshot_window_correlograms,
    verify_sorted_rows,
)
from phy.cluster.clustering import Clustering

KWARGS = {'sample_rate': 30000.0, 'bin_size': 0.001, 'window_size': 0.05, 'return_baseline': True}


def _recording(seed=0, n=6000, units=(3, 7, 11, 2_000_000_001, 40, 41, 42)):
    rng = np.random.default_rng(seed)
    samples = np.sort(rng.integers(0, 400000, n)).astype(np.int64)
    # Equal-time ties inside and across units, including at window edges.
    samples[100:120] = samples[100]
    samples[3500:3504] = samples[3500]
    clusters = rng.choice(np.asarray(units, dtype=np.int64), n)
    tie = int(samples[100])
    assert 0 < tie < 160000 < 200000 < samples[3500] < 300000
    # The first window ends just before a tie group, the second starts on it;
    # the third ends just after another tie group.
    windows = np.array(
        [[0, tie], [tie, 160000], [200000, int(samples[3500]) + 1], [300000, 400001]],
        dtype=np.int64,
    )
    return samples, clusters, windows


def _rows(clusters, selected):
    rows = []
    for c in selected:
        r = np.flatnonzero(clusters == c)
        r.flags.writeable = False
        rows.append(r)
    return tuple(rows)


def _assert_same(actual, expected):
    np.testing.assert_array_equal(actual[0], expected[0])
    np.testing.assert_allclose(actual[1], expected[1], rtol=0, atol=0)


class Spy:
    """Record what ``window_correlograms`` receives and each label slice it reads."""

    def __init__(self):
        self.inputs = []
        self.slices = []

    def __call__(self, samples, clusters, windows, cluster_ids, **kwargs):
        self.inputs.append((samples, clusters))
        traced = _Traced(clusters, self.slices)
        return window_correlograms(samples, traced, windows, cluster_ids, **kwargs)


class _Traced:
    def __init__(self, clusters, slices):
        self._clusters, self._slices = clusters, slices

    def __len__(self):
        return len(self._clusters)

    def __getitem__(self, key):
        out = self._clusters[key]
        self._slices.append((key.start, key.stop, len(out)))
        return out


@pytest.mark.parametrize(
    'options',
    [
        {},
        {'display_normalized': True},
        {'exclusion_ms': 0.3, 'exclude_auto': True},
        {'exclusion_ms': 1.0, 'exclude_auto': True, 'exclude_cross': True},
    ],
)
@pytest.mark.parametrize(
    'selected',
    [
        [11, 3, 2_000_000_001],  # Unsorted, int32-overflowing IDs.
        [42],  # Sparse: one unit out of seven.
        [7, 41],
        [3, 7, 11, 2_000_000_001, 40, 41, 42],  # Every row selected.
    ],
)
def test_snapshot_equals_live_assignment_including_ties(selected, options):
    samples, clusters, windows = _recording()
    kwargs = dict(KWARGS, **options)
    expected = window_correlograms(samples, clusters, windows, selected, **kwargs)
    spy = Spy()
    job = snapshot_window_correlograms(
        spy, samples, windows, _rows(clusters, selected), selected, **kwargs
    )
    _assert_same(job(lambda: None), expected)
    # The original samples go through untouched, with a lazy label provider.
    ((passed_samples, provider),) = spy.inputs
    assert passed_samples is samples
    assert isinstance(provider, WindowClusters) and len(provider) == len(samples)
    # One fill per window (repeat slices of the same window are reused), each
    # exactly that window's row range: nothing proportional to the selection.
    bounds = [tuple(np.searchsorted(samples, w)) for w in windows]
    assert provider.fills == len(windows)
    assert {(a, b) for a, b, _ in spy.slices} == {(int(a), int(b)) for a, b in bounds}
    assert all(n == b - a for a, b, n in spy.slices)


def test_window_labels_equal_live_assignment_slice_with_sentinel():
    samples, clusters, _ = _recording()
    selected = [41, 3]
    provider = WindowClusters(len(samples), _rows(clusters, selected), selected)
    assert provider.sentinel == -1
    live = np.where(np.isin(clusters, selected), clusters, -1)
    for start, stop in [(0, 0), (0, 1), (95, 130), (3499, 3510), (5990, 6000), (0, 6000)]:
        out = provider[start:stop]
        np.testing.assert_array_equal(out, live[start:stop])
        assert out.dtype == np.int64 and not out.flags.writeable
    # Negative and open slices follow Python semantics, like the live array.
    np.testing.assert_array_equal(provider[-10:], live[-10:])
    with pytest.raises(TypeError, match='contiguous'):
        provider[::2]
    with pytest.raises(TypeError, match='contiguous'):
        provider[5]


def test_sentinel_avoids_a_selected_unit_id():
    samples = np.arange(10, dtype=np.int64) * 100
    clusters = np.array([-1, 0, -1, 5, 0, -1, 5, 5, 0, -1], dtype=np.int64)
    selected = [-1, 5]
    provider = WindowClusters(len(samples), _rows(clusters, selected), selected)
    assert provider.sentinel not in selected
    out = provider[0:10]
    np.testing.assert_array_equal(out == -1, clusters == -1)
    np.testing.assert_array_equal(out == 5, clusters == 5)
    windows = np.array([[0, 1000]], dtype=np.int64)
    kwargs = dict(KWARGS, window_size=0.01)
    expected = window_correlograms(samples, clusters, windows, selected, **kwargs)
    job = snapshot_window_correlograms(
        window_correlograms, samples, windows, _rows(clusters, selected), selected, **kwargs
    )
    _assert_same(job(lambda: None), expected)


def test_empty_and_absent_units():
    samples, clusters, windows = _recording()
    selected = [3, 999]  # 999 has no rows at all.
    rows = (_rows(clusters, [3])[0], np.empty(0, dtype=np.int64))
    expected = window_correlograms(samples, clusters, windows, selected, **KWARGS)
    job = snapshot_window_correlograms(
        window_correlograms, samples, windows, rows, selected, **KWARGS
    )
    _assert_same(job(lambda: None), expected)
    empty = snapshot_window_correlograms(window_correlograms, samples, windows, (), [], **KWARGS)
    assert empty(lambda: None)[0].shape[:2] == (0, 0)


def test_snapshot_survives_later_membership_changes():
    samples, clusters, windows = _recording(seed=3)
    clustering = Clustering(clusters.copy())
    selected = [3, 7, 40]
    rows, _ = membership_rows(clustering, selected)
    expected = window_correlograms(samples, clusters.copy(), windows, selected, **KWARGS)
    job = snapshot_window_correlograms(
        window_correlograms, samples, windows, rows, selected, **KWARGS
    )
    # Merge, split and undo after capture: the captured job keeps its answer.
    merged = clustering.merge([3, 7]).added[0]
    some = clustering.spikes_per_cluster[40][::3]
    clustering.split(some)
    clustering.undo()
    _assert_same(job(lambda: None), expected)
    # A fresh capture of the edited memberships equals the edited live array.
    now = [merged, 11]
    live = clustering.spike_clusters.copy()
    rows, _ = membership_rows(clustering, now)
    job = snapshot_window_correlograms(window_correlograms, samples, windows, rows, now, **KWARGS)
    _assert_same(job(lambda: None), window_correlograms(samples, live, windows, now, **KWARGS))
    # A split's children, captured after a split, also match the live array.
    split = clustering.split(clustering.spikes_per_cluster[merged][::2]).added
    live = clustering.spike_clusters.copy()
    rows, _ = membership_rows(clustering, split)
    job = snapshot_window_correlograms(
        window_correlograms, samples, windows, rows, split, **KWARGS
    )
    _assert_same(job(lambda: None), window_correlograms(samples, live, windows, split, **KWARGS))


def test_row_budget_is_checked_before_any_window_allocation():
    samples, clusters, windows = _recording()
    selected = [3, 7]
    # Mirror window_correlograms' fixed reservation, leaving a ~58-row tail:
    # the first window holds ~100 rows, so the guard must refuse it.
    n_bins = CorrelogramGrid(
        KWARGS['sample_rate'], KWARGS['bin_size'], KWARGS['window_size']
    ).n_bins
    fixed = (3 * 3 + 2) * n_bins * 8 + 2 * 2 * 16 + 1048576
    first = np.searchsorted(samples, windows[0])
    assert first[1] - first[0] > 80
    spy = Spy()
    job = snapshot_window_correlograms(
        spy,
        samples,
        windows,
        _rows(clusters, selected),
        selected,
        memory_bytes=fixed + 20000,
        **KWARGS,
    )
    with pytest.raises(ValueError, match='row/scratch budget'):
        job(lambda: None)
    # Refused before the provider allocated (or even sliced) any window.
    assert spy.slices == [] and spy.inputs[0][1].fills == 0


def test_cancellation_between_windows_stops_before_the_next_fill():
    samples, clusters, windows = _recording()
    selected = [3, 7]
    spy = Spy()
    job = snapshot_window_correlograms(
        spy, samples, windows, _rows(clusters, selected), selected, **KWARGS
    )
    state = {'cancel': False}

    def check():
        if state['cancel']:
            raise CancelledError()

    original = WindowClusters.__getitem__

    def cancel_after_first(self, key):
        out = original(self, key)
        state['cancel'] = True
        return out

    WindowClusters.__getitem__ = cancel_after_first
    try:
        with pytest.raises(CancelledError):
            job(check)
    finally:
        WindowClusters.__getitem__ = original
    assert spy.inputs[0][1].fills == 1
    assert {(a, b) for a, b, _ in spy.slices} == {
        tuple(map(int, np.searchsorted(samples, windows[0])))
    }


def test_cancellation_during_sortedness_scan(monkeypatch):
    monkeypatch.setattr(view_worker, '_SORTED_CHUNK', 16)
    calls = []

    def check():
        calls.append(1)
        if len(calls) > 3:
            raise CancelledError()

    with pytest.raises(CancelledError):
        verify_sorted_rows((np.arange(1000),), 1000, check)
    assert len(calls) == 4


@pytest.mark.parametrize(
    'rows, match',
    [
        ((np.array([1, 5, 4, 9]),), 'strictly increasing'),
        ((np.array([1, 5, 5, 9]),), 'strictly increasing'),
        ((np.array([-1, 2]),), 'outside'),
        ((np.array([2, 100]),), 'outside'),
        ((np.array([[1, 2]]),), 'one-dimensional'),
        ((np.array([1.0, 2.0]),), 'integer'),
    ],
)
def test_invalid_snapshots_are_refused(rows, match):
    samples = np.arange(100, dtype=np.int64)
    job = snapshot_window_correlograms(
        window_correlograms, samples, np.array([[0, 100]]), rows, [1], **KWARGS
    )
    with pytest.raises(ValueError, match=match):
        job(lambda: None)


def test_unsorted_rows_across_chunk_boundary_are_refused(monkeypatch):
    monkeypatch.setattr(view_worker, '_SORTED_CHUNK', 4)
    rows = np.array([0, 1, 2, 3, 9, 5, 6, 7, 8])  # Decrease straddles a chunk edge.
    with pytest.raises(ValueError, match='strictly increasing'):
        verify_sorted_rows((rows,), 10)
    verify_sorted_rows((np.arange(9),), 10)


def test_overlapping_units_are_refused():
    rows = (np.array([1, 2, 3]), np.array([3, 4]))
    provider = WindowClusters(10, rows, [1, 2])
    with pytest.raises(ValueError, match='share spike rows'):
        provider[0:10]
    provider[0:3]  # Disjoint within this window.


def test_memory_is_window_local_not_selection_wide():
    # Two million selected rows, short windows: the old path allocated and
    # sorted every selected row (~64 MB here); only windows are touched now.
    n = 2_000_000
    samples = np.arange(n, dtype=np.int64) * 15
    clusters = (np.arange(n) % 2).astype(np.int64)
    rows = _rows(clusters, [0, 1])
    windows = np.array([[0, 30000], [15_000_000, 15_030000]], dtype=np.int64)
    kwargs = dict(KWARGS, return_baseline=False)
    expected = window_correlograms(samples, clusters, windows, [0, 1], **kwargs)
    job = snapshot_window_correlograms(
        window_correlograms, samples, windows, rows, [0, 1], **kwargs
    )
    tracemalloc.start()
    try:
        result = job(lambda: None)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    np.testing.assert_array_equal(result, expected)
    assert peak < 8 * 1024 * 1024, peak
