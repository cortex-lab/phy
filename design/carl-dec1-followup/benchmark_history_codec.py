"""Bounded codec prototype, not a production history implementation.

Uses real template/unit ordering with synthetic merges/splits. Reports total
payload+32-byte block headers; excludes a production catalog and authentication.
No extrapolation to Carl's full history size is justified.
"""

import argparse
import hashlib
import json
import resource
import zlib
from pathlib import Path
from time import perf_counter

import numpy as np


def digest(x):
    return hashlib.sha256(memoryview(np.ascontiguousarray(x)).cast('B')).hexdigest()


def stat(p):
    s = p.stat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def encode(anchor, tokens):
    keys = np.unique(anchor).astype('<u4')
    dtype = np.dtype('<u2' if tokens.max(initial=0) <= 65535 else '<u4')
    defaults = np.asarray([np.bincount(tokens[anchor == k]).argmax() for k in keys], dtype=dtype)
    reconstructed = defaults[np.searchsorted(keys, anchor)]
    positions = np.flatnonzero(reconstructed != tokens)
    offset_dtype = np.dtype('<u2' if len(tokens) <= 65536 else '<u4')
    offsets = positions.astype(offset_dtype)
    values = tokens[positions].astype(dtype)
    raw = keys.tobytes() + defaults.tobytes() + offsets.tobytes() + values.tobytes()
    dense = tokens.astype(dtype).tobytes()
    options = {
        'exceptions': raw,
        'exceptions-zlib1': zlib.compress(raw, 1),
        'dense': dense,
        'dense-zlib1': zlib.compress(dense, 1),
    }
    mode = min(options, key=lambda k: len(options[k]))
    return mode, options[mode], len(keys), len(positions), dtype, offset_dtype


def decode(anchor, item):
    mode, payload, nkeys, nexceptions, dtype, offset_dtype = item
    if mode.endswith('zlib1'):
        payload = zlib.decompress(payload)
    if mode.startswith('dense'):
        return np.frombuffer(payload, dtype=dtype).copy()
    keys = np.frombuffer(payload, dtype='<u4', count=nkeys)
    offset = nkeys * 4
    defaults = np.frombuffer(payload, dtype=dtype, count=nkeys, offset=offset)
    offset += nkeys * dtype.itemsize
    offsets = np.frombuffer(payload, dtype=offset_dtype, count=nexceptions, offset=offset)
    offset += nexceptions * offset_dtype.itemsize
    values = np.frombuffer(payload, dtype=dtype, count=nexceptions, offset=offset)
    out = defaults[np.searchsorted(keys, anchor)].copy()
    out[offsets] = values
    return out


def main(args):
    if not 0 < args.rows <= 500000 or args.start < 0:
        raise ValueError('This prototype admits at most 500,000 rows.')
    paths = [
        args.source / name
        for name in ('spike_clusters.npy', 'spike_templates.npy', 'amplitudes.npy')
    ]
    before = {str(p): stat(p) for p in paths}
    arrays = [np.load(p, mmap_mode='r', allow_pickle=False).reshape(-1) for p in paths]
    if any(args.start + args.rows > len(a) for a in arrays):
        raise ValueError('Slice exceeds source rows.')
    units, templates, amps = [np.asarray(a[args.start : args.start + args.rows]) for a in arrays]
    if max(units.max(), templates.max()) > 100000:
        raise ValueError(
            'Prototype bounds dense bincount scratch; sparse high IDs need production handling.'
        )
    report = {
        'limitation': __doc__,
        'range': [args.start, args.start + args.rows],
        'source_stats_before': before,
        'slice_sha256': {p.name: digest(a) for p, a in zip(paths, (units, templates, amps))},
        'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'runs': [],
    }
    for fraction in (0.0, 0.01, 0.5):
        selected = (
            (amps < np.quantile(amps[np.isfinite(amps)], fraction))
            if fraction
            else np.zeros(len(units), bool)
        )
        tokens = units.astype(np.uint32) * 2 + selected
        for anchor_name, anchor in [
            ('templates', templates),
            ('merged-current-units', units // 8),
        ]:
            for block in (65536, 262144):
                started = perf_counter()
                encoded = [
                    encode(anchor[i : i + block], tokens[i : i + block])
                    for i in range(0, len(units), block)
                ]
                encode_seconds = perf_counter() - started
                started = perf_counter()
                for i, item in zip(range(0, len(units), block), encoded):
                    actual = decode(anchor[i : i + block], item)
                    np.testing.assert_array_equal(actual, tokens[i : i + block])
                report['runs'].append(
                    {
                        'synthetic_split_fraction': fraction,
                        'anchor': anchor_name,
                        'block_rows': block,
                        'rows': len(units),
                        'dense_token_bytes': len(tokens) * (2 if tokens.max() <= 65535 else 4),
                        'encoded_bytes': sum(len(item[1]) + 32 for item in encoded),
                        'modes': [item[0] for item in encoded],
                        'encode_seconds': encode_seconds,
                        'decode_seconds': perf_counter() - started,
                        'exact': True,
                    }
                )
    report['source_stats_after'] = {str(p): stat(p) for p in paths}
    report['source_unchanged'] = before == report['source_stats_after']
    report['peak_rss_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    assert report['source_unchanged']
    print(
        json.dumps(
            {
                'runs': len(report['runs']),
                'source_unchanged': True,
                'peak_rss_bytes': report['peak_rss_bytes'],
            }
        )
    )


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--start', type=int, default=100000000)
    p.add_argument('--rows', type=int, default=500000)
    main(p.parse_args())
