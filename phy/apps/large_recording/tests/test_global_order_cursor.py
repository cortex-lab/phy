"""Bounded v4 replay, checked against independently generated source row IDs."""

import hashlib
import os
import tracemalloc
import zlib
from types import SimpleNamespace

import numpy as np
import pytest

from phy.apps.large_recording import global_order
from phy.apps.large_recording.refractory import RefractoryUnavailable
from phy.apps.large_recording.refractory_store import _chronological
from phy.apps.large_recording.summary_store import SummaryStore


def encoded_block(path, values, codec='delta-zlib'):
    values = np.asarray(values, dtype='<u8')
    if codec == 'delta-zlib':
        deltas = np.r_[values[:1], values[1:] - values[:-1]].astype('<u8')
        payload = zlib.compress(deltas.tobytes(), 1)
    else:
        payload = values.tobytes()
    path.write_bytes(payload)
    return [
        {
            'start': 0,
            'count': len(values),
            'offset': 0,
            'size': len(payload),
            'codec': codec,
            'sha256': hashlib.sha256(payload).hexdigest(),
        }
    ]


@pytest.mark.parametrize('chunk', [1, 124])
@pytest.mark.parametrize('codec', ['delta-zlib', 'u64'])
def test_full_checkpoint_linear_actual_traffic(tmp_path, monkeypatch, chunk, codec):
    monkeypatch.setattr(global_order, 'ROWS', 65537)
    expected = np.arange(global_order.ROWS, dtype=np.uint64) * 7 + 11
    path = tmp_path / 'order.bin'
    blocks = encoded_block(path, expected, codec)
    actual = {'read': 0, 'decoded': 0, 'decoders': 0}
    decompressor = zlib.decompressobj

    class MeteredDecoder:
        def __init__(self):
            actual['decoders'] += 1
            self.decoder = decompressor()

        def decompress(self, *args):
            result = self.decoder.decompress(*args)
            actual['decoded'] += len(result)
            return result

        def __getattr__(self, name):
            return getattr(self.decoder, name)

    monkeypatch.setattr(zlib, 'decompressobj', MeteredDecoder)
    with path.open('rb') as stream:

        class MeteredStream:
            def read(self, size):
                result = stream.read(size)
                actual['read'] += len(result)
                assert size <= global_order.IO_BYTES
                return result

            def __getattr__(self, name):
                return getattr(stream, name)

        cursor = global_order.Cursor(MeteredStream(), blocks)
        for start in range(0, len(expected), chunk):
            stop = min(start + chunk, len(expected))
            np.testing.assert_array_equal(cursor.read(start, stop), expected[start:stop])
        cursor.finish()
        assert cursor.blocks_decoded == 1
        assert cursor.read_bytes == actual['read'] == path.stat().st_size
        assert cursor.decoded_bytes == expected.nbytes
        assert actual['decoders'] == (codec == 'delta-zlib')
        assert actual['decoded'] == (expected.nbytes if codec == 'delta-zlib' else 0)
        cursor.close()
        assert cursor.decoder is None and not cursor.pending


def test_checkpoint_transition_and_indexed_partial_compatibility(tmp_path, monkeypatch):
    monkeypatch.setattr(global_order, 'ROWS', 65537)
    expected = np.arange(global_order.ROWS * 2 + 23, dtype=np.uint64) * 3
    raw, path = tmp_path / 'raw', tmp_path / 'order.bin'
    raw.write_bytes(expected.astype('<u8').tobytes())
    blocks = global_order.compact(raw, path, [7], [0, len(expected)])['7']
    with path.open('rb') as stream:
        cursor = global_order.Cursor(stream, blocks)
        for start in range(0, len(expected), 124):
            stop = min(start + 124, len(expected))
            np.testing.assert_array_equal(cursor.read(start, stop), expected[start:stop])
        assert cursor.blocks_decoded == 3
        assert cursor.decoded_bytes == expected.nbytes
        assert cursor.read_bytes == path.stat().st_size
        cursor.close()
        # An invalid preceding block must never be scanned or decoded.
        indexed = [dict(blocks[0], codec='invalid'), *blocks[1:]]
        start = global_order.ROWS + 9
        np.testing.assert_array_equal(
            global_order.read(stream, indexed, start, start + 1), expected[start : start + 1]
        )


@pytest.mark.parametrize(
    'damage', ['hash', 'truncated', 'extra', 'short', 'overflow', 'duplicate']
)
def test_invalid_checkpoint_never_completes(tmp_path, damage):
    path = tmp_path / 'order.bin'
    blocks = encoded_block(path, np.arange(1024, dtype=np.uint64))
    if damage == 'hash':
        blocks[0]['sha256'] = '0' * 64
    elif damage == 'truncated':
        path.write_bytes(path.read_bytes()[:-1])
    elif damage == 'extra':
        blocks[0]['count'] -= 1
    elif damage == 'short':
        blocks[0]['count'] += 1
    else:
        deltas = np.ones(1024, dtype='<u8')
        deltas[:2] = [2**64 - 2, 4] if damage == 'overflow' else [1, 0]
        payload = zlib.compress(deltas.tobytes())
        path.write_bytes(payload)
        blocks = [
            {
                'start': 0,
                'count': len(deltas),
                'offset': 0,
                'size': len(payload),
                'codec': 'delta-zlib',
                'sha256': hashlib.sha256(payload).hexdigest(),
            }
        ]
    with path.open('rb') as stream, pytest.raises(ValueError):
        cursor = global_order.Cursor(stream, blocks)
        try:
            for i in range(blocks[0]['count']):
                cursor.read(i, i + 1)
        finally:
            cursor.close()


@pytest.mark.parametrize('replacement', [False, True])
def test_source_change_and_partial_read_authentication(tmp_path, replacement):
    path = tmp_path / 'order.bin'
    blocks = encoded_block(path, np.arange(8192, dtype=np.uint64), 'u64')
    with path.open('rb', buffering=128) as stream:
        cursor = global_order.Cursor(stream, blocks)
        cursor.read(0, 1)
        # Keep the changed suffix outside Python's buffer. A small whole file
        # can otherwise remain a valid prefetched snapshot on coarse clocks.
        assert stream.raw.tell() < path.stat().st_size
        if replacement:
            if os.name == 'nt':
                pytest.skip('Windows does not permit replacing an open file handle.')
            new = tmp_path / 'new'
            new.write_bytes(path.read_bytes())
            new.replace(path)
        else:
            with path.open('r+b') as changed:
                changed.seek(-1, 2)
                changed.write(b'\xff')
        # A partial raw read does not authenticate the checkpoint's suffix.
        # Finish the checkpoint to force its stored digest to be checked.
        with pytest.raises(ValueError, match='changed|checksum'):
            cursor.finish()
        cursor.close()
    # The compatibility read authenticates even an unrequested suffix.
    blocks[0]['sha256'] = '0' * 64
    with path.open('rb') as stream, pytest.raises(ValueError, match='checksum'):
        global_order.read(stream, blocks, 0, 1)


def test_unread_suffix_checksum_is_independent_of_metadata_ticks(tmp_path, monkeypatch):
    path = tmp_path / 'order.bin'
    blocks = encoded_block(path, np.arange(8192, dtype=np.uint64), 'u64')
    with path.open('rb', buffering=128) as stream:
        cursor = global_order.Cursor(stream, blocks)
        try:
            cursor.read(0, 1)
            assert stream.raw.tell() < path.stat().st_size
            # Model metadata with no observable clock tick; payload validation
            # must independently reject bytes not read before the mutation.
            monkeypatch.setattr(cursor, '_signature', lambda: cursor.signature)
            monkeypatch.setattr(cursor, '_path_signature', lambda: cursor.path_signature)
            with path.open('r+b') as changed:
                changed.seek(-1, 2)
                changed.write(b'\xff')
            with pytest.raises(ValueError, match='checksum'):
                cursor.finish()
            assert cursor.read_bytes == path.stat().st_size
        finally:
            cursor.close()


def timestamp_store(tmp_path, units, per_unit):
    """Construct only the on-disk scalar and row streams; no preparation machinery."""
    store = SummaryStore.__new__(SummaryStore)
    store.path = tmp_path
    store.global_row_order = True
    store.global_count = units * per_unit
    store.dtype = np.dtype(
        [('bin', '<u4'), ('tick_offset', '<u8'), ('amplitude', '<f4'), ('parent_token', '<u8')]
    )
    rows = np.zeros(store.global_count, dtype=store.dtype)
    order = np.arange(store.global_count, dtype=np.uint64).reshape(per_unit, units).T.copy()
    rows['amplitude'] = order.reshape(-1)
    rows['parent_token'] = order.reshape(-1) + 77
    raw, path = tmp_path / 'raw', tmp_path / 'global-order.bin'
    raw.write_bytes(order.astype('<u8').tobytes())
    offsets = np.arange(units + 1) * per_unit
    index = global_order.compact(raw, path, range(units), offsets)
    (tmp_path / 'data.bin').write_bytes(rows.tobytes())
    store.index = {
        'global_order': index,
        'units': {
            str(unit): {
                'start': unit * per_unit,
                'count': per_unit,
                'sha256': hashlib.sha256(
                    rows[unit * per_unit : (unit + 1) * per_unit]
                ).hexdigest(),
            }
            for unit in range(units)
        },
    }
    store.order_stream = path.open('rb')
    store.stream = (tmp_path / 'data.bin').open('rb')
    store.signature = os.fstat(store.stream.fileno())
    store.path_signature = (tmp_path / 'data.bin').stat()
    source = SimpleNamespace(
        max_bytes=64 * 1024**2, batch_size=100000, edges=np.array([0, 1]), bins=1
    )
    return store, source


def test_1055_unit_tied_replay_bounded_and_exact(tmp_path, monkeypatch):
    from phy.apps.large_recording.parent_history import TOKENS

    units, per_unit = 1055, 65
    store, source = timestamp_store(tmp_path, units, per_unit)
    original_cursor = global_order.Cursor
    cursors = []

    def tracked(*args):
        cursor = original_cursor(*args)
        cursors.append(cursor)
        return cursor

    monkeypatch.setattr(global_order, 'Cursor', tracked)
    tracemalloc.start()
    try:
        position = 0
        with store:
            for batch in _chronological(store, source, range(units), None):
                stop = position + len(batch['global_order'])
                expected = np.arange(position, stop, dtype=np.uint64)
                np.testing.assert_array_equal(batch['global_order'], expected)
                np.testing.assert_array_equal(batch['amplitudes.npy'], expected)
                np.testing.assert_array_equal(batch[TOKENS], expected + 77)
                np.testing.assert_array_equal(batch['spike_times.npy'], np.zeros(len(expected)))
                assert len(expected) <= 28  # State is reserved BEFORE choosing active chunks.
                position = stop
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
        store.close()
    assert position == units * per_unit
    assert peak < source.max_bytes
    print(f'1055-unit replay: peak={peak} bytes, chunk<=28, rows={position}')
    assert len(cursors) == units
    assert all(c.closed and c.decoder is None and not c.pending for c in cursors)
    assert sum(c.decoded_bytes for c in cursors) == units * per_unit * 8
    assert sum(c.read_bytes for c in cursors) == (tmp_path / 'global-order.bin').stat().st_size
    assert not store._order_cursors


def test_state_preflight_and_abandoned_replay_cleanup(tmp_path):
    store, source = timestamp_store(tmp_path, 3, 300)
    with store:
        source.max_bytes = 3 * global_order.CURSOR_BYTES
        with pytest.raises(RefractoryUnavailable, match='memory budget'):
            next(_chronological(store, source, range(3), None))
        assert not hasattr(store, '_order_cursors')
        source.max_bytes = 64 * 1024**2
        source.batch_size = 1
        replay = _chronological(store, source, range(3), None)
        next(replay)
        cursors = list(store._order_cursors)
        assert len(cursors) == 3
        replay.close()
        assert not store._order_cursors
        assert all(c.closed and c.decoder is None and not c.pending for c in cursors)
        replay = _chronological(store, source, range(3), None)
        next(replay)
        cursors = list(store._order_cursors)
        store.close()
        assert all(c.closed and c.decoder is None for c in cursors)
        replay.close()


def test_cancelled_replay_releases_all_decoders(tmp_path):
    from concurrent.futures import CancelledError

    store, source = timestamp_store(tmp_path, 3, 300)
    source.batch_size = 1
    cancelled = False
    with store:
        replay = _chronological(store, source, range(3), lambda: cancelled)
        next(replay)
        cursors = list(store._order_cursors)
        cancelled = True
        with pytest.raises(CancelledError):
            next(replay)
        assert not store._order_cursors
        assert all(c.closed and c.decoder is None and not c.pending for c in cursors)


def test_one_row_scratch_does_not_decode_checkpoint(tmp_path):
    path = tmp_path / 'order.bin'
    blocks = encoded_block(path, np.arange(global_order.ROWS, dtype=np.uint64))
    with path.open('rb') as stream:
        tracemalloc.start()
        try:
            cursor = global_order.Cursor(stream, blocks)
            np.testing.assert_array_equal(cursor.read(0, 1), [0])
            _, peak = tracemalloc.get_traced_memory()
            assert cursor.decoded_bytes == 8
            assert cursor.read_bytes <= global_order.IO_BYTES
            assert peak < 128 * 1024
            cursor.close()
        finally:
            tracemalloc.stop()
        print(f'one-row cursor: peak={peak} bytes, decoded=8 bytes')


def test_carl_geometry_checkpoint_metadata_fits_existing_cap(monkeypatch):
    import json

    rows, units = 8_963_543_371, 1055
    per_unit, remainder = divmod(rows, units)
    index = {}
    start = offset = 0
    for unit in range(units):
        stop = start + per_unit + (unit < remainder)
        blocks = []
        for first in range(start, stop, global_order.ROWS):
            count = min(global_order.ROWS, stop - first)
            blocks.append(
                {
                    'start': first,
                    'count': count,
                    'offset': offset,
                    'size': count * 8,
                    'codec': 'delta-zlib',
                    'sha256': '0' * 64,
                }
            )
            offset += count * 8
        index[str(unit)] = blocks
        start = stop
    assert start == rows
    assert len(json.dumps(index).encode()) < 16 * 1024**2
    from phy.apps.large_recording.history_memory import WORKING_BYTES, decode_json

    # Reserve 40 MiB for cumulative history and other catalog fields. The index
    # must fit the decoder's allocation admission, not only its wire-size cap.
    assert decode_json(json.dumps(index).encode(), reserved=40 * 1024**2) == index
    assert global_order.ROWS * 8 * 3 < WORKING_BYTES
    from phy.apps.large_recording import refractory_store

    # Retained index, all per-unit decoders and an 8 MiB history allowance must
    # also pass the actual chronological replay preflight without scanning 9B rows.
    store = SimpleNamespace(global_row_order=True, index={'global_order': index})
    source = SimpleNamespace(max_bytes=WORKING_BYTES - 8 * 1024**2, batch_size=100000)
    monkeypatch.setattr(refractory_store, '_unit_batches', lambda *args: (row for row in ()))
    assert next(_chronological(store, source, range(units), None), None) is None
