"""Authenticated global row ordering through both production merge routes."""

from types import SimpleNamespace

import numpy as np
import pytest

from phy.apps.large_recording import chronological_merge
from phy.apps.large_recording.refractory_store import _chronological


@pytest.mark.parametrize(
    'roots,batch_size,array_merge',
    [(3, 1, False), (3, 512, True), (65, 512, True), (65, 256, False), (130, 512, False)],
)
def test_production_merge_preserves_global_ties_and_bounded_dispatch(
    monkeypatch, roots, batch_size, array_merge
):
    size = roots * 400
    source = SimpleNamespace(
        edges=np.array([0, size], dtype=np.int64),
        bins=1,
        batch_size=batch_size,
        max_bytes=536870912,
    )
    finished, reads, calls = set(), [], []

    class Store:
        global_row_order = True
        index_memory_bytes = 0

        def batches(self, root, chunk, cancel):
            reads.append(root)
            orders = np.arange(root, size, roots, dtype=np.uint64)
            for start in range(0, len(orders), chunk):
                values = orders[start : start + chunk]
                rows = np.zeros(
                    len(values),
                    dtype=[
                        ('bin', 'u1'),
                        ('tick_offset', '<u8'),
                        ('amplitude', '<f8'),
                        ('global_order', '<u8'),
                    ],
                )
                rows['tick_offset'] = values // 7
                rows['amplitude'] = values
                rows['global_order'] = values
                yield rows
            finished.add(root)

    original = chronological_merge.merge_chunks

    def merge(*args, **kwargs):
        calls.append(True)
        yield from original(*args, **kwargs)

    monkeypatch.setattr(chronological_merge, 'merge_chunks', merge)
    batches = list(_chronological(Store(), source, range(roots), None))
    assert bool(calls) is array_merge
    assert reads == list(range(roots)) and finished == set(range(roots))
    assert all(0 < len(batch['global_order']) <= batch_size for batch in batches)
    expected = np.arange(size, dtype=np.uint64)
    np.testing.assert_array_equal(
        np.concatenate([batch['global_order'] for batch in batches]), expected
    )
    np.testing.assert_array_equal(
        np.concatenate([batch['spike_times.npy'] for batch in batches]), expected // 7
    )
    np.testing.assert_array_equal(
        np.concatenate([batch['spike_clusters.npy'] for batch in batches]), expected % roots
    )
