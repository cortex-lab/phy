"""Bounded, session-owned spill of already authenticated scientific products.

Checksums protect this process's immutable cached bytes, not source authority.
Callers must revalidate source signatures and artifact stamps before publication.
No cache data is reused by another session and no pickle objects are accepted.
"""

import errno
import hashlib
import json
import os
import re
import struct
import tempfile
from contextlib import contextmanager
from pathlib import Path
from threading import RLock

import numpy as np

from ._immutable import freeze
from .correlogram_evidence import Capability, CellEvidence
from .preparation_resources import check_cancel

_HEADER = struct.Struct('<Q')
_MAX_METADATA = 256 * 1024
_MAX_BINS = 1000001
_MAX_INTEGER = 2**63 - 1
_MAX_STAT_BITS = 128
_KEY = re.compile(r'[0-9a-f]{64}\Z')


def _integer(value, optional=False):
    if optional and value is None:
        return
    if type(value) is not int or not 0 <= value <= _MAX_INTEGER:
        raise ValueError('Invalid session evidence integer.')


def _signatures(value):
    if not isinstance(value, (tuple, list)) or len(value) > 4096:
        raise ValueError('Invalid session evidence signatures.')
    result = []
    names = set()
    for item in value:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            raise ValueError('Invalid session evidence signature record.')
        name, signature = item
        if not isinstance(name, str) or not name or len(name) > 4096 or name in names:
            raise ValueError('Invalid session evidence signature name.')
        if not isinstance(signature, (tuple, list)) or len(signature) != 5:
            raise ValueError('Invalid session evidence file signature.')
        # File identities can exceed signed int64 on Windows; timestamps may
        # predate the Unix epoch. These are provenance, not scientific counts.
        for index, number in enumerate(signature):
            if (
                type(number) is not int
                or number.bit_length() > _MAX_STAT_BITS
                or (index < 3 and number < 0)
            ):
                raise ValueError('Invalid session evidence file signature integer.')
        names.add(name)
        result.append((name, tuple(signature)))
    return tuple(result)


def _validate(document):
    if (
        not isinstance(document, dict)
        or set(document)
        != {
            'version',
            'key',
            'raw',
            'correction',
            'radius',
            'zero_through',
            'capability',
            'message',
            'populations',
            'path',
            'signatures',
            'metadata',
        }
        or type(document['version']) is not int
        or document['version'] != 1
    ):
        raise ValueError('Invalid session evidence metadata.')
    _key(document['key'])
    for name in ('raw', 'correction'):
        n = document[name]
        if n is not None and (type(n) is not int or n <= 0 or n > _MAX_BINS or n % 2 != 1):
            raise ValueError('Invalid session evidence vector length.')
    raw, correction = document['raw'], document['correction']
    if correction is not None and (raw is None or correction > raw):
        raise ValueError('Invalid session evidence correction shape.')
    for name in ('radius', 'zero_through'):
        _integer(document[name], optional=True)
    Capability(document['capability'])
    if not isinstance(document['message'], str) or len(document['message']) > 16384:
        raise ValueError('Invalid session evidence message.')
    if document['path'] not in ('source', 'prepared', 'timestamps'):
        raise ValueError('Invalid session evidence source path.')
    populations = document['populations']
    if populations is not None:
        if not isinstance(populations, (tuple, list)) or len(populations) != 2:
            raise ValueError('Invalid session evidence populations.')
        for number in populations:
            _integer(number)
    signatures = _signatures(document['signatures'])
    metadata = document['metadata']
    if metadata is not None:
        if not isinstance(metadata, dict):
            raise ValueError('Invalid session evidence source metadata.')
        metadata = dict(_signatures(list(metadata.items())))
    return signatures, metadata


def _key(key):
    if not isinstance(key, str) or _KEY.fullmatch(key) is None:
        raise ValueError('Session evidence key must be an exact SHA256 hex string.')


def _epoch(stat):
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


class SessionEvidenceCache:
    """Immutable disk entries, with a finite byte quota and no eviction.

    ``root`` is an optional parent for a newly allocated temporary directory.
    A refused admission latches ``full``; previously admitted keys stay usable.
    All methods, including cleanup, serialize through the same thread lock.
    """

    def __init__(self, root=None, max_bytes=512 * 1024**2, max_entries=100000):
        if type(max_bytes) is not int or max_bytes < 0:
            raise ValueError('Session evidence disk quota must be a nonnegative integer.')
        if type(max_entries) is not int or max_entries <= 0:
            raise ValueError('Session evidence entry quota must be a positive integer.')
        self.max_bytes = max_bytes
        self.max_entries = max_entries
        self._lock = RLock()
        self._temporary = tempfile.TemporaryDirectory(prefix='phy-correlograms-', dir=root)
        self.path = Path(self._temporary.name)
        self._entries = {}
        self._admissions = []
        self._used_bytes = 0
        self._full = max_bytes == 0
        self._closed = False

    @property
    def used_bytes(self):
        with self._lock:
            return self._used_bytes

    @property
    def full(self):
        with self._lock:
            return self._full

    @contextmanager
    def admission(self, cancel=None):
        """Admit a request atomically, retaining only earlier entries on failure.

        The lock also prevents another worker from observing uncommitted entries
        or having its own admissions removed by this request's rollback.
        """
        with self._lock:
            check_cancel(cancel)
            journal = []
            self._admissions.append(journal)
            used_bytes, full = self._used_bytes, self._full
            try:
                yield self
                check_cancel(cancel)
                if len(self._admissions) > 1:
                    self._admissions[-2].extend(journal)
            except BaseException:
                for key in journal:
                    (self.path / (key + '.bin')).unlink(missing_ok=True)
                    self._entries.pop(key, None)
                self._used_bytes, self._full = used_bytes, full
                raise
            finally:
                self._admissions.pop()

    def put(self, key, entry, cancel=None):
        _key(key)
        with self._lock:
            check_cancel(cancel)
            if self._closed or (self._full and key not in self._entries):
                return False
            if key not in self._entries and len(self._entries) >= self.max_entries:
                self._full = True
                return False
            product = entry.product
            document = {
                'version': 1,
                'key': key,
                'raw': None if product.raw is None else len(product.raw),
                'correction': None if product.correction is None else len(product.correction),
                'radius': product.radius,
                'zero_through': product.zero_through,
                'capability': product.capability.value,
                'message': product.message,
                'populations': product.populations,
                'path': entry.path,
                'signatures': entry.signatures,
                'metadata': entry.metadata,
            }
            _validate(document)
            arrays = []
            for value in (product.raw, product.correction):
                if value is not None:
                    if (
                        not isinstance(value, np.ndarray)
                        or value.ndim != 1
                        or value.dtype != np.dtype('int64')
                        or np.any(value < 0)
                    ):
                        raise ValueError('Invalid session evidence int64 vector.')
                    arrays.append(value)
            if product.correction is not None:
                offset = (len(product.raw) - len(product.correction)) // 2
                if np.any(
                    product.correction > product.raw[offset : offset + len(product.correction)]
                ):
                    raise ValueError('Session evidence correction exceeds raw counts.')
            check_cancel(cancel)
            header = json.dumps(
                document, sort_keys=True, separators=(',', ':'), allow_nan=False
            ).encode()
            if len(header) > _MAX_METADATA:
                raise ValueError('Session evidence metadata exceeds bounded size.')
            size = _HEADER.size + len(header) + sum(value.nbytes for value in arrays)
            if size > self.max_bytes - self._used_bytes and key not in self._entries:
                self._full = True
                return False
            check_cancel(cancel)
            payload = (
                _HEADER.pack(len(header))
                + header
                + b''.join(value.astype('<i8', copy=False).tobytes() for value in arrays)
            )
            digest = hashlib.sha256(payload).hexdigest()
            check_cancel(cancel)
            if key in self._entries:
                if self._entries[key][1] != digest:
                    raise ValueError('Session evidence key already owns different immutable data.')
                return True
            destination = self.path / (key + '.bin')
            pending = self.path / (key + '.tmp')
            try:
                check_cancel(cancel)
                with pending.open('xb') as stream:
                    if stream.write(payload) != len(payload):
                        raise OSError('Incomplete session evidence write.')
                    stream.flush()
                # This directory belongs only to the live process. Flush and
                # atomic replacement suffice; cross-session durability does not
                # justify an fsync for every small scientific product.
                check_cancel(cancel)
                os.replace(pending, destination)
                self._entries[key] = (size, digest, _epoch(destination.stat()))
                if self._admissions:
                    self._admissions[-1].append(key)
                self._used_bytes += size
                self._full |= (
                    self._used_bytes >= self.max_bytes or len(self._entries) >= self.max_entries
                )
            except OSError as error:
                if error.errno not in (errno.ENOSPC, getattr(errno, 'EDQUOT', errno.ENOSPC)):
                    raise
                # Optional retention must not invalidate a verified foreground
                # histogram when the temporary filesystem runs out of space.
                self._full = True
                return False
            finally:
                pending.unlink(missing_ok=True)
                if key not in self._entries:
                    destination.unlink(missing_ok=True)
            return True

    def get(self, key):
        _key(key)
        with self._lock:
            if self._closed or key not in self._entries:
                return None
            size, digest, expected = self._entries[key]
            path = self.path / (key + '.bin')
            try:
                if _epoch(path.stat()) != expected:
                    raise ValueError('Session evidence file changed.')
                with path.open('rb') as stream:
                    before = _epoch(os.fstat(stream.fileno()))
                    payload = stream.read(size + 1)
                    after = _epoch(os.fstat(stream.fileno()))
                if (
                    before != after
                    or _epoch(path.stat()) != expected
                    or len(payload) != size
                    or hashlib.sha256(payload).hexdigest() != digest
                ):
                    raise ValueError('Session evidence checksum or file epoch changed.')
            except FileNotFoundError:
                return None
            if len(payload) < _HEADER.size:
                raise ValueError('Truncated session evidence header.')
            header_size = _HEADER.unpack_from(payload)[0]
            if header_size > _MAX_METADATA or _HEADER.size + header_size > size:
                raise ValueError('Invalid session evidence header length.')
            try:
                document = json.loads(payload[_HEADER.size : _HEADER.size + header_size])
                signatures, metadata = _validate(document)
            except (TypeError, KeyError, UnicodeError, RecursionError) as error:
                raise ValueError('Invalid session evidence metadata.') from error
            if document['key'] != key:
                raise ValueError('Session evidence key mismatch.')
            offset = _HEADER.size + header_size
            arrays = []
            for name in ('raw', 'correction'):
                count = document[name]
                if count is None:
                    arrays.append(None)
                    continue
                if count * 8 > size - offset:
                    raise ValueError('Truncated session evidence counts.')
                value = np.frombuffer(payload, dtype='<i8', count=count, offset=offset)
                offset += count * 8
                if np.any(value < 0):
                    raise ValueError('Negative session evidence counts.')
                arrays.append(value)
            if offset != size:
                raise ValueError('Unexpected session evidence trailing bytes.')
            raw, correction = arrays
            if correction is not None:
                start = (len(raw) - len(correction)) // 2
                if np.any(correction > raw[start : start + len(correction)]):
                    raise ValueError('Session evidence correction exceeds raw counts.')
            product = CellEvidence(
                raw,
                correction,
                radius=document['radius'],
                zero_through=document['zero_through'],
                capability=Capability(document['capability']),
                message=document['message'],
                populations=None
                if document['populations'] is None
                else tuple(document['populations']),
            )
            from .correlogram_engine import _EvidenceEntry

            return _EvidenceEntry(product, document['path'], signatures, freeze(metadata))

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._temporary.cleanup()
            self._entries.clear()
            self._used_bytes = 0
            self._closed = True
