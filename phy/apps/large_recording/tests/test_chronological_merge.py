"""Independent ordered-row oracle and bounded watermark merge lifetimes."""

from concurrent.futures import CancelledError

import numpy as np
import pytest

from phy.apps.large_recording.chronological_merge import merge_chunks


class CheckedChunks:
    """EOF represents a successful final checksum; close alone never certifies it."""

    def __init__(self, root, chunks, finished, closed, failure=False):
        self.root, self.chunks = root, list(chunks)
        self.finished, self.closed, self.failure = finished, closed, failure
        self.position = 0

    def __iter__(self):
        return self

    def __next__(self):
        if self.position < len(self.chunks):
            chunk = self.chunks[self.position]
            self.position += 1
            return chunk
        if self.failure:
            raise ValueError('Injected final checksum failure')
        self.finished.add(self.root)
        raise StopIteration

    def close(self):
        self.closed.add(self.root)


def _chunks(rows, root, sizes, ordered):
    result, start = [], 0
    for size in sizes:
        stop = min(start + size, len(rows))
        part = rows[start:stop]
        chunk = {
            'spike_times.npy': np.array([row[0] for row in part], dtype=np.int64),
            'spike_clusters.npy': np.full(len(part), root, dtype=np.int64),
            'amplitudes.npy': np.array([row[2] for row in part], dtype=np.float64),
        }
        if ordered:
            chunk['global_order'] = np.array([row[1] for row in part], dtype=np.uint64)
        result.append(chunk)
        start = stop
    assert start == len(rows)
    return result


@pytest.mark.parametrize('ordered', [False, True])
def test_ties_chunk_boundaries_and_unequal_rates_match_flattened_oracle(ordered):
    # Global-row keys cross chunk boundaries and include cross-root ties. Legacy
    # rows instead follow root index at equal ticks, then retain within-root order.
    offset = 2**63 + 13
    rows = [
        [
            (0, offset, 10),
            (0, offset + 2, 11),
            (2, offset + 7, 12),
            (2, offset + 9, 13),
            (2, offset + 12, 14),
            (9, offset + 20, 15),
        ],
        [
            (0, offset + 1, 20),
            (1, offset + 3, 21),
            (2, offset + 7, 22),
            (2, offset + 8, 23),
            (8, offset + 19, 24),
        ],
        [],
        [(0, offset + 1, 30), (0, offset + 4, 31), (2, offset + 10, 32), (10, offset + 21, 33)],
    ]
    sizes = [(2, 1, 3), (1, 3, 1), (0,), (0, 3, 1)]
    finished, closed = set(), set()
    streams = [
        CheckedChunks(root, _chunks(values, root, size, ordered), finished, closed)
        for root, (values, size) in enumerate(zip(rows, sizes, strict=True))
    ]
    expected = [
        (row[0], row[1], root, position, row[2])
        for root, values in enumerate(rows)
        for position, row in enumerate(values)
    ]
    expected.sort(
        key=lambda row: (row[0], row[1], row[2], row[3]) if ordered else (row[0], row[2], row[3])
    )
    consumed = [0] * len(rows)
    actual, snapshots = [], []
    for batch in merge_chunks(streams, batch_size=3):
        assert 0 < len(batch['spike_times.npy']) <= 3
        # A naturally exhausted iterator cannot announce rows still in this output.
        assert all(consumed[root] == len(rows[root]) for root in finished)
        snapshots.append((batch, {name: values.copy() for name, values in batch.items()}))
        for index, (tick, root, amplitude) in enumerate(
            zip(
                batch['spike_times.npy'],
                batch['spike_clusters.npy'],
                batch['amplitudes.npy'],
                strict=True,
            )
        ):
            order = int(batch['global_order'][index]) if ordered else None
            actual.append((int(tick), order, int(root), int(amplitude)))
            consumed[int(root)] += 1
    assert actual == [
        (tick, order if ordered else None, root, amp) for tick, order, root, _, amp in expected
    ]
    assert finished == closed == set(range(len(rows)))
    for batch, before in snapshots:
        for name in batch:
            np.testing.assert_array_equal(batch[name], before[name])


@pytest.mark.parametrize('ordered', [False, True])
def test_same_tick_continues_in_following_root_chunk(ordered):
    rows = [
        [(7, 0, 10), (7, 1, 11), (7, 2, 12), (7, 4, 13)],
        [(7, 2, 20), (7, 3, 21), (7, 5, 22)],
    ]
    finished, closed = set(), set()
    streams = [
        CheckedChunks(root, _chunks(values, root, (2, len(values) - 2), ordered), finished, closed)
        for root, values in enumerate(rows)
    ]
    batches = list(merge_chunks(streams, 2))
    amplitudes = np.concatenate([batch['amplitudes.npy'] for batch in batches]).tolist()
    assert amplitudes == (
        [10, 11, 12, 20, 21, 13, 22] if ordered else [10, 11, 12, 13, 20, 21, 22]
    )
    assert finished == closed == {0, 1}


@pytest.mark.parametrize('roots', [0, 1, 4])
def test_all_empty_roots_authenticate_and_close(roots):
    finished, closed = set(), set()
    streams = [CheckedChunks(root, [], finished, closed) for root in range(roots)]
    assert list(merge_chunks(streams, 2)) == []
    assert finished == closed == set(range(roots))


def test_eof_waits_for_the_final_sorted_output_batch():
    finished, closed = set(), set()
    rows = [[(0, 0, 10), (3, 3, 11)], [(1, 1, 20), (10, 10, 21)]]
    streams = [
        CheckedChunks(root, _chunks(values, root, (2,), True), finished, closed)
        for root, values in enumerate(rows)
    ]
    merged = merge_chunks(streams, 2)
    assert next(merged)['amplitudes.npy'].tolist() == [10, 20]
    assert not finished
    assert next(merged)['amplitudes.npy'].tolist() == [11]
    assert not finished
    assert next(merged)['amplitudes.npy'].tolist() == [21]
    assert finished == {0}
    with pytest.raises(StopIteration):
        next(merged)
    assert finished == closed == {0, 1}


@pytest.mark.parametrize('failure', ['cancel', 'checksum', 'abandon'])
def test_partial_merge_closes_all_streams_without_false_completion(failure):
    finished, closed = set(), set()
    rows = [[(0, 0, 10), (3, 3, 11)], [(1, 1, 20), (10, 10, 21)]]
    streams = [
        CheckedChunks(
            root,
            _chunks(values, root, (2,), True),
            finished,
            closed,
            failure=failure == 'checksum' and root == 0,
        )
        for root, values in enumerate(rows)
    ]
    cancelled = False
    merged = merge_chunks(streams, 2, cancel=lambda: cancelled)
    next(merged)
    if failure == 'cancel':
        cancelled = True
        with pytest.raises(CancelledError):
            next(merged)
    elif failure == 'checksum':
        next(merged)
        with pytest.raises(ValueError, match='checksum'):
            next(merged)
    else:
        merged.close()
    assert not finished
    assert closed == {0, 1}


def test_cancellation_before_first_read_still_closes_all_streams():
    finished, closed = set(), set()
    streams = [CheckedChunks(root, [], finished, closed) for root in range(3)]
    with pytest.raises(CancelledError):
        next(merge_chunks(streams, 2, cancel=lambda: True))
    assert not finished and closed == {0, 1, 2}


def test_oversized_input_chunk_refused_and_streams_closed():
    finished, closed = set(), set()
    chunk = _chunks([(0, 0, 1), (1, 1, 2), (2, 2, 3)], 0, (3,), False)
    streams = [CheckedChunks(0, chunk, finished, closed), CheckedChunks(1, [], finished, closed)]
    with pytest.raises(ValueError, match='row budget'):
        next(merge_chunks(streams, 2))
    assert not finished and closed == {0, 1}


def test_array_merge_policy_and_parity_beyond_64_roots(monkeypatch):
    """Merged units may span >64 roots; the array path must match the heap exactly."""
    from types import SimpleNamespace

    from phy.apps.large_recording import refractory_store as rs

    assert rs._use_array_merge(4096, 64) and rs._use_array_merge(1024, 128)
    assert not rs._use_array_merge(512, 256)  # Measured slower than the heap.
    assert not rs._use_array_merge(255, 2)  # Tiny chunks keep the heap.
    rng = np.random.default_rng(3)
    data = []
    for root in range(130):
        n = int(rng.integers(1, 400))
        ticks = np.sort(rng.integers(0, 5000, n))  # Many ties across roots.
        data.append(
            {
                'spike_times.npy': ticks,
                'spike_clusters.npy': np.full(n, root, dtype=np.int64),
                'amplitudes.npy': rng.random(n),
            }
        )

    def unit_batches(store, source, root, batch, cancel):
        for i in range(0, len(data[root]['spike_times.npy']), batch):
            yield {k: v[i : i + batch] for k, v in data[root].items()}

    monkeypatch.setattr(rs, '_unit_batches', unit_batches)
    store = SimpleNamespace(global_row_order=False, index_memory_bytes=0)
    source = SimpleNamespace(batch_size=4096, max_bytes=64 * 1024**2)
    outputs = {}
    for array in (False, True):
        monkeypatch.setattr(rs, '_use_array_merge', lambda batch, roots, array=array: array)
        batches = list(rs._chronological(store, source, range(130), None))
        outputs[array] = {k: np.concatenate([b[k] for b in batches]) for k in data[0]}
    for key in data[0]:
        np.testing.assert_array_equal(outputs[False][key], outputs[True][key])
