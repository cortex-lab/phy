"""Exact unit-contiguous source row order, compressed with a raw-u64 fallback."""

import hashlib
import zlib

import numpy as np

ROWS = 65536


def compact(raw_path, path, units, offsets, *, max_metadata=16777216):
    import json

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
                    delta[1:] = np.diff(values)
                    encoded = zlib.compress(delta.tobytes(), 1)
                    literal = values.tobytes()
                    codec, payload = (
                        ('delta-zlib', encoded)
                        if len(encoded) < len(literal)
                        else ('u64', literal)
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


def read(stream, blocks, start, stop):
    result = np.empty(stop - start, dtype=np.uint64)
    covered = 0
    for block in blocks:
        a, b = max(start, block['start']), min(stop, block['start'] + block['count'])
        if a >= b:
            continue
        stream.seek(block['offset'])
        payload = stream.read(block['size'])
        if hashlib.sha256(payload).hexdigest() != block['sha256']:
            raise ValueError('Global row stream checksum mismatch.')
        if block['codec'] == 'delta-zlib':
            decoder = zlib.decompressobj()
            payload = decoder.decompress(payload, block['count'] * 8 + 1)
            if not decoder.eof or decoder.unused_data or len(payload) != block['count'] * 8:
                raise ValueError('Global row stream decompression bound mismatch.')
            values = np.cumsum(np.frombuffer(payload, dtype='<u8'), dtype=np.uint64)
        elif block['codec'] == 'u64' and len(payload) == block['count'] * 8:
            values = np.frombuffer(payload, dtype='<u8')
        else:
            raise ValueError('Invalid global row stream encoding.')
        if np.any(values[1:] <= values[:-1]):
            raise ValueError('Global row order is not strictly increasing.')
        result[a - start : b - start] = values[a - block['start'] : b - block['start']]
        covered += b - a
    if covered != stop - start:
        raise ValueError('Global row stream coverage mismatch.')
    return result
