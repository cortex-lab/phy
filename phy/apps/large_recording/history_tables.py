"""Authenticated bounded pages for history metadata, independent of row frames."""

import hashlib
import json
from pathlib import Path

from .history_memory import (
    BASE_BYTES,
    decode_json,
    encoded_size,
    history_memory_budget,
    require,
)
from .source import hash_json

PAGE_BYTES = 65536
FIELDS = (
    'atoms',
    'nodes',
    'rounds',
    'frames',
    'frontier',
    'counts',
    'representatives',
    'equivalence',
)
MAX_BYTES = 16777216


def persist(path, catalog, *, memory_bytes=None, metadata_bytes=MAX_BYTES):
    """Finalize page hashes before binding the attachment; return its full view.

    ``metadata_bytes`` bounds the tables and header. The frame index
    (``frames.idx``) is not charged to it: it grows with the recording, one
    96-byte record per frame, and is bounded by the row count instead. The
    returned size, for disk accounting, includes the index.
    """
    from .history_memory import admission

    memory_bytes = history_memory_budget(memory_bytes)
    admission(catalog, memory_bytes)
    path = Path(path)
    pages = {}
    charged = 0
    for field in FIELDS:
        if field not in catalog:
            continue
        raw = json.dumps(catalog[field], sort_keys=True, separators=(',', ':')).encode()
        entries = []
        for start in range(0, len(raw), PAGE_BYTES):
            chunk = raw[start : start + PAGE_BYTES]
            name = f'{field}-{len(entries):06d}.bin'
            (path / name).write_bytes(chunk)
            charged += len(chunk)
            if charged > metadata_bytes:
                raise ValueError('History metadata page budget exceeded.')
            entries.append(
                {'file': name, 'size': len(chunk), 'sha256': hashlib.sha256(chunk).hexdigest()}
            )
        pages[field] = entries
    catalog['_tables'] = pages
    catalog.pop('binding', None)
    catalog['binding'] = hash_json(catalog)
    header = {k: v for k, v in catalog.items() if k not in pages}
    raw = json.dumps(header, sort_keys=True, separators=(',', ':')).encode() + b'\n'
    if charged + len(raw) > metadata_bytes:
        raise ValueError('History metadata page/header budget exceeded.')
    (path / 'catalog.json').write_bytes(raw)
    index = path / 'frames.idx'
    return charged + len(raw) + (index.stat().st_size if index.exists() else 0)


def hydrate(path, header, *, memory_bytes=None, metadata_bytes=MAX_BYTES):
    memory_bytes = history_memory_budget(memory_bytes)
    path = Path(path)
    # Preflight ALL pages before opening the first; retaining earlier decoded
    # tables while joining/decoding later tables is covered by this reservation.
    total = input_size(header)
    if total > metadata_bytes:
        raise ValueError('History metadata input budget exceeded.')
    require(BASE_BYTES + total * 2, memory_bytes)
    charged = 0
    if set(header['_tables']) - set(FIELDS):
        raise ValueError('Unknown history metadata table.')
    if set(header['_tables']).intersection(header):
        raise ValueError('History metadata table appears in both header and pages.')
    for field, entries in header['_tables'].items():
        chunks = []
        for i, entry in enumerate(entries):
            name = f'{field}-{i:06d}.bin'
            if entry['file'] != name or not 0 < entry['size'] <= PAGE_BYTES:
                raise ValueError('Invalid history metadata page descriptor.')
            charged += entry['size']
            if charged > metadata_bytes:
                raise ValueError('History metadata input budget exceeded.')
            with (path / name).open('rb') as stream:
                raw = stream.read(entry['size'] + 1)
            if len(raw) != entry['size'] or hashlib.sha256(raw).hexdigest() != entry['sha256']:
                raise ValueError('History metadata page checksum mismatch.')
            chunks.append(raw)
        from ._immutable import retained_bytes

        header[field] = decode_json(
            b''.join(chunks),
            memory_bytes,
            reserved=retained_bytes(header) * 4 + total * 2,
        )
    return header


def input_size(header):
    """Validate every descriptor and count wire bytes without opening pages."""
    total = encoded_size(header)
    if set(header['_tables']) - set(FIELDS):
        raise ValueError('Unknown history metadata table.')
    for field, entries in header['_tables'].items():
        for i, entry in enumerate(entries):
            if (
                entry['file'] != f'{field}-{i:06d}.bin'
                or type(entry['size']) is not int
                or not 0 < entry['size'] <= PAGE_BYTES
            ):
                raise ValueError('Invalid history metadata page descriptor.')
            total += entry['size']
    return total
