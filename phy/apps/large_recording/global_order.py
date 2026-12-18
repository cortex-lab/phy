"""Exact unit-contiguous source row order, compressed with a raw-u64 fallback."""

import hashlib
import os
import zlib
from bisect import bisect_right
from pathlib import Path

import numpy as np

# Streaming decoders do not retain a whole checkpoint. Coarser checkpoints
# keep the metadata index below 16MiB for Carl's nine-billion-row geometry.
ROWS = 2097152


def compact(raw_path, path, units, offsets, *, max_metadata=16777216, max_bytes=None):
    """Write the per-unit compressed row order; ``max_bytes`` caps its real size.

    The cap is checked before every block is written, so an incompressible
    order fails as soon as it would exceed the store budget.
    """
    import json

    if max_bytes is not None and max_bytes < 0:
        raise ValueError('Summary store exceeds max_bytes before its global row order.')

    raw = np.memmap(raw_path, dtype='<u8', mode='r')
    index = {}
    try:
        with path.open('wb') as stream:
            for i, unit in enumerate(units):
                blocks = []
                for start in range(int(offsets[i]), int(offsets[i + 1]), ROWS):
                    stop = min(start + ROWS, int(offsets[i + 1]))
                    values = raw[start:stop]
                    if len(values) > 1 and np.any(values[1:] <= values[:-1]):
                        raise ValueError('Global source row order must be strictly increasing.')
                    delta = np.empty(len(values), dtype='<u8')
                    delta[0] = values[0]
                    np.subtract(values[1:], values[:-1], out=delta[1:])
                    encoded = zlib.compress(memoryview(delta), 1)
                    codec, payload = (
                        ('delta-zlib', encoded)
                        if len(encoded) < values.nbytes
                        else ('u64', memoryview(values).cast('B'))
                    )
                    if max_bytes is not None and stream.tell() + len(payload) > max_bytes:
                        raise ValueError(
                            'Summary store exceeds max_bytes while writing its global row '
                            f'order ({stream.tell() + len(payload):,} bytes of row order '
                            f'at store row {start:,}, {max_bytes:,} available); '
                            'increase max_bytes.'
                        )
                    blocks.append(
                        {
                            'start': start,
                            'count': len(values),
                            'offset': stream.tell(),
                            'size': len(payload),
                            'codec': codec,
                            'sha256': hashlib.sha256(payload).hexdigest(),
                        }
                    )
                    stream.write(payload)
                index[str(int(unit))] = blocks
                if len(json.dumps(index)) > max_metadata:
                    raise ValueError('Global row index exceeds metadata budget.')
    finally:
        raw._mmap.close()
    return index


# Includes zlib's 32 KiB history window, capped compressed input, hash and cursor
# objects. Requested result arrays are accounted separately by the replay planner.
CURSOR_BYTES = 48 * 1024
IO_BYTES = 4096


class Cursor:
    """Sequential v4 reader with one decoder, shared-handle absolute reads.

    Rows are provisional until their block checksum has been verified. Exhausting
    the stream (or calling finish for a partial read) authenticates the result;
    closing an abandoned cursor only releases resources.
    """

    def __init__(self, stream, blocks):
        self.stream, self.blocks = stream, blocks
        self.position = None
        self.block_index = None
        self.decoder = None
        self.pending = b''
        self.closed = False
        self.previous = None
        self.read_bytes = self.decoded_bytes = self.blocks_decoded = 0
        self.signature = self._signature()
        self.path = Path(stream.name) if isinstance(getattr(stream, 'name', None), str) else None
        self.path_signature = self._path_signature()

    def _signature(self):
        try:
            stat = os.fstat(self.stream.fileno())
        except (AttributeError, OSError):
            return None
        return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)

    def _path_signature(self):
        if self.path is None:
            return None
        stat = self.path.stat()
        return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)

    def _check_source(self):
        if self._signature() != self.signature or self._path_signature() != self.path_signature:
            raise ValueError('Global row stream changed while reading.')

    def _open_block(self, index):
        if index < 0 or index >= len(self.blocks):
            raise ValueError('Global row stream coverage mismatch.')
        block = self.blocks[index]
        if (
            block['codec'] not in ('u64', 'delta-zlib')
            or not 0 < block['count'] <= ROWS
            or not 0 < block['size'] <= block['count'] * 8
            or block['offset'] < 0
            or (block['codec'] == 'u64' and block['size'] != block['count'] * 8)
        ):
            raise ValueError('Invalid global row stream encoding.')
        if self.position is not None and block['start'] != self.position:
            raise ValueError('Global row stream coverage mismatch.')
        self.block_index, self.block = index, block
        self.position = block['start']
        self.remaining = block['count']
        self.file_position = block['offset']
        self.encoded_remaining = block['size']
        self.digest = hashlib.sha256()
        self.decoder = zlib.decompressobj() if block['codec'] == 'delta-zlib' else None
        self.pending = b''
        self.base = None
        self.blocks_decoded += 1

    def _input(self):
        size = min(IO_BYTES, self.encoded_remaining)
        self.stream.seek(self.file_position)
        payload = self.stream.read(size)
        self.read_bytes += len(payload)
        if len(payload) != size:
            raise ValueError('Truncated global row stream.')
        self.file_position += size
        self.encoded_remaining -= size
        self.digest.update(payload)
        return payload

    def _decode(self, count):
        size = count * 8
        if self.decoder is None:
            # Raw reads use the same capped scratch as compressed reads.
            payload = self._input_raw(size)
        else:
            parts, length = [], 0
            while length < size:
                if not self.pending and self.encoded_remaining:
                    self.pending = self._input()
                try:
                    part = self.decoder.decompress(self.pending, size - length)
                except zlib.error as error:
                    raise ValueError('Invalid global row stream compression.') from error
                self.pending = self.decoder.unconsumed_tail
                parts.append(part)
                length += len(part)
                if not part and not self.pending and not self.encoded_remaining:
                    raise ValueError('Global row stream decompression bound mismatch.')
                if self.decoder.eof and length < size:
                    raise ValueError('Global row stream decompression bound mismatch.')
            payload = b''.join(parts)
        self.decoded_bytes += len(payload)
        values = np.frombuffer(payload, dtype='<u8').copy()
        if self.decoder is not None:
            np.cumsum(values, dtype=np.uint64, out=values)
            if self.base is not None:
                values += np.uint64(self.base)
        if (
            (self.base is not None and int(values[0]) <= self.base)
            or np.any(values[1:] <= values[:-1])
            or (
                self.base is None and self.previous is not None and int(values[0]) <= self.previous
            )
        ):
            raise ValueError('Global row order overflow or non-increasing rows.')
        self.base = self.previous = int(values[-1])
        self.remaining -= count
        self.position += count
        if not self.remaining:
            self._verify_block()
        return values

    def _input_raw(self, size):
        self.stream.seek(self.file_position)
        payload = self.stream.read(size)
        self.read_bytes += len(payload)
        if len(payload) != size:
            raise ValueError('Truncated global row stream.')
        self.file_position += size
        self.encoded_remaining -= size
        self.digest.update(payload)
        return payload

    def _verify_block(self):
        if self.decoder is not None:
            # Consume the trailer without allowing an undeclared extra decoded row.
            while not self.decoder.eof:
                if not self.pending and self.encoded_remaining:
                    self.pending = self._input()
                try:
                    extra = self.decoder.decompress(self.pending, 1)
                except zlib.error as error:
                    raise ValueError('Invalid global row stream compression.') from error
                self.pending = self.decoder.unconsumed_tail
                self.decoded_bytes += len(extra)
                if extra or (
                    not self.decoder.eof and not self.pending and not self.encoded_remaining
                ):
                    raise ValueError('Global row stream decompression bound mismatch.')
            if self.decoder.unused_data or self.pending:
                raise ValueError('Global row stream decompression bound mismatch.')
        if self.encoded_remaining or self.digest.hexdigest() != self.block['sha256']:
            raise ValueError('Global row stream checksum mismatch.')
        self._check_source()
        self.decoder = None
        self.pending = b''

    def read(self, start, stop):
        if self.closed or stop < start:
            raise ValueError('Invalid global row cursor read.')
        self._check_source()
        result = np.empty(stop - start, dtype=np.uint64)
        if start == stop:
            return result
        if self.position is None:
            # Index lookup does not walk preceding checkpoints or copy their metadata.
            index = bisect_right(self.blocks, start, key=lambda block: block['start']) - 1
            self._open_block(index)
            if start >= self.position + self.remaining:
                raise ValueError('Global row stream coverage mismatch.')
            while self.position < start:
                self._decode(min(start - self.position, IO_BYTES // 8))
        if start != self.position:
            raise ValueError('Global row cursor requires sequential reads.')
        while self.position < stop:
            if not self.remaining:
                self._open_block(self.block_index + 1)
            count = min(stop - self.position, self.remaining, IO_BYTES // 8)
            offset = self.position - start
            result[offset : offset + count] = self._decode(count)
        self._check_source()
        return result

    def finish(self):
        """Authenticate the remainder of the current checkpoint using capped scratch."""
        while self.position is not None and self.remaining:
            self._decode(min(self.remaining, IO_BYTES // 8))
        self._check_source()

    def close(self):
        self.decoder = None
        self.pending = b''
        self.closed = True


def read(stream, blocks, start, stop):
    """Compatibility random read; sequential consumers should retain a Cursor."""
    cursor = Cursor(stream, blocks)
    try:
        result = cursor.read(start, stop)
        cursor.finish()
        return result
    finally:
        cursor.close()
