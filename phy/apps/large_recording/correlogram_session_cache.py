"""Bounded spills of already authenticated scientific correlogram products.

``SessionEvidenceCache`` is session-owned: checksums protect this process's
immutable cached bytes, not source authority. Callers must revalidate source
signatures and artifact stamps before publication; its data is never reused by
another session.

``PersistentEvidenceCache`` lives next to the round (``.phy/correlogram-cache``)
and is reused across sessions. Its keys bind the content-authenticated source
binding, each side's exact membership expression and the scientific grid, so a
product is found only while the unit is unchanged. Every file is self-verifying
and strictly parsed; a damaged file is a miss. No pickle objects are accepted.
"""

import errno
import hashlib
import json
import os
import re
import shutil
import stat as stat_module
import struct
import tempfile
import time
from contextlib import contextmanager, suppress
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
PERSISTED = 'persisted'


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
    if document['path'] not in ('source', 'prepared', 'timestamps', PERSISTED):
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


def _decode(key, payload):
    """Strictly parse one serialized product; never evaluates stored objects."""
    size = len(payload)
    if size < _HEADER.size:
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
        populations=None if document['populations'] is None else tuple(document['populations']),
    )
    from .correlogram_engine import _EvidenceEntry

    return _EvidenceEntry(product, document['path'], signatures, freeze(metadata))


def _encode(key, product, path):
    """Serialize a validated product with no file provenance (bytes are bound by key)."""
    document = {
        'version': 1,
        'key': key,
        'raw': None if product.raw is None else len(product.raw),
        'correction': None if product.correction is None else len(product.correction),
        'radius': product.radius,
        'zero_through': product.zero_through,
        'capability': product.capability.value,
        'message': product.message,
        'populations': None if product.populations is None else list(product.populations),
        'path': path,
        'signatures': [],
        'metadata': None,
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
        if np.any(product.correction > product.raw[offset : offset + len(product.correction)]):
            raise ValueError('Session evidence correction exceeds raw counts.')
    header = json.dumps(document, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    if len(header) > _MAX_METADATA:
        raise ValueError('Session evidence metadata exceeds bounded size.')
    return (
        _HEADER.pack(len(header))
        + header
        + b''.join(value.astype('<i8', copy=False).tobytes() for value in arrays)
    )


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
            return _decode(key, payload)

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._temporary.cleanup()
            self._entries.clear()
            self._used_bytes = 0
            self._closed = True


CACHE_DIRECTORY = 'correlogram-cache'
DEFAULT_PERSISTENT_BYTES = 1024**3
MAX_PERSISTENT_BYTES = 64 * 1024**3
_MAGIC = b'PHYCCG1\n'
_DIGEST = 32
_SUFFIX = '.ccg'
_BUDGET = 'budget.json'
_STALE_TEMPORARY_NS = 3600 * 10**9


class PersistentEvidenceCache:
    """Cross-session, self-verifying products under ``.phy/correlogram-cache``.

    Keys must bind everything a product depends on (the engine derives them
    from the source binding, membership expressions and grid). Files are written
    atomically (temporary file, then rename); a torn or altered file fails its
    digest or strict parse and is deleted as a miss. Entries read or written by
    this process are never evicted by it; older entries are evicted least
    recently used first when the byte or entry quota requires it. The directory
    is created lazily by the first admission and is disposable.
    """

    def __init__(self, package_path, max_bytes=None, max_entries=200000, max_entry_bytes=2**26):
        default = DEFAULT_PERSISTENT_BYTES if max_bytes is None else max_bytes
        if type(default) is not int or not 0 <= default <= MAX_PERSISTENT_BYTES:
            raise ValueError('Persistent correlogram quota must be a bounded nonnegative integer.')
        if type(max_entries) is not int or max_entries <= 0:
            raise ValueError('Persistent correlogram entry quota must be a positive integer.')
        if type(max_entry_bytes) is not int or max_entry_bytes <= 0:
            raise ValueError('Persistent correlogram entry size must be a positive integer.')
        self.path = Path(package_path) / '.phy' / CACHE_DIRECTORY
        self.default_bytes = default
        self.max_entries, self.max_entry_bytes = max_entries, max_entry_bytes
        self._max_bytes = default
        self._lock = RLock()
        self._index = None  # key -> size; loaded lazily, by the first worker access.
        self._evictable = []  # Earlier sessions' keys, least recently used last.
        self._protected = set()
        self._used_bytes = 0
        self._full = False
        self._closed = False

    @property
    def max_bytes(self):
        with self._lock:
            self._load()
            return self._max_bytes

    @property
    def used_bytes(self):
        with self._lock:
            self._load()
            return self._used_bytes

    @property
    def full(self):
        with self._lock:
            return self._full

    def _read_budget(self):
        try:
            path = self.path / _BUDGET
            if os.lstat(path).st_size > 4096:
                return None
            document = json.loads(path.read_bytes())
            value = document['max_bytes']
            if document.get('version') != 1 or type(value) is not int:
                return None
            return min(max(value, 0), MAX_PERSISTENT_BYTES)
        except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError):
            return None

    def _load(self):
        if self._index is not None or self._closed:
            return
        self._index = {}
        stored = self._read_budget()
        if stored is not None:
            self._max_bytes = max(self.default_bytes, stored)
        records = []
        now = time.time_ns()
        try:
            with os.scandir(self.path) as entries:
                for item in entries:
                    name = item.name
                    try:
                        stat = item.stat(follow_symlinks=False)
                    except OSError:
                        continue
                    if name.endswith('.tmp'):
                        # Another writer's in-flight file is recent; old ones are torn.
                        if now - stat.st_mtime_ns > _STALE_TEMPORARY_NS:
                            with suppress(OSError):
                                os.unlink(item.path)
                        continue
                    key = name[: -len(_SUFFIX)]
                    if not name.endswith(_SUFFIX) or _KEY.fullmatch(key) is None:
                        continue
                    if (
                        not stat_module.S_ISREG(stat.st_mode)
                        or stat.st_size > self.max_entry_bytes
                        or len(records) >= self.max_entries
                    ):
                        with suppress(OSError):
                            os.unlink(item.path)
                        continue
                    records.append((stat.st_mtime_ns, key, stat.st_size))
        except OSError:
            return  # Absent or unreadable optional cache: empty.
        records.sort(reverse=True)
        for _, key, size in records:
            self._index[key] = size
            self._used_bytes += size
        self._evictable = [key for _, key, _ in records]

    def _discard(self, key):
        with suppress(OSError):
            os.unlink(self.path / (key + _SUFFIX))
        size = self._index.pop(key, None)
        if size is not None:
            self._used_bytes -= size
        self._protected.discard(key)

    def _evict_one(self):
        while self._evictable:
            key = self._evictable.pop()
            if key in self._index and key not in self._protected:
                self._discard(key)
                return True
        return False

    def _make_room(self, size):
        while self._used_bytes + size > self._max_bytes or len(self._index) >= self.max_entries:
            if not self._evict_one():
                return False
        return True

    def contains(self, key):
        _key(key)
        with self._lock:
            if self._closed:
                return False
            self._load()
            return key in self._index

    def get(self, key):
        _key(key)
        with self._lock:
            if self._closed:
                return None
            self._load()
            if key not in self._index:
                # Lanes and the precompute of this process share this index, so a
                # miss costs no system call on the interactive fast lane.
                return None
            path = self.path / (key + _SUFFIX)
            flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_BINARY', 0)
            try:
                descriptor = os.open(path, flags)
            except FileNotFoundError:
                self._discard(key)
                return None
            except OSError:
                self._discard(key)  # Includes a symbolic link refused by O_NOFOLLOW.
                return None
            try:
                with os.fdopen(descriptor, 'rb') as stream:
                    stat = os.fstat(stream.fileno())
                    if (
                        not stat_module.S_ISREG(stat.st_mode)
                        or stat.st_size > self.max_entry_bytes
                    ):
                        raise ValueError('Invalid persistent correlogram file.')
                    data = stream.read(self.max_entry_bytes + 1)
                if (
                    len(data) > self.max_entry_bytes
                    or len(data) < len(_MAGIC) + _DIGEST
                    or data[: len(_MAGIC)] != _MAGIC
                ):
                    raise ValueError('Invalid persistent correlogram header.')
                payload = data[len(_MAGIC) + _DIGEST :]
                if hashlib.sha256(payload).digest() != data[len(_MAGIC) : len(_MAGIC) + _DIGEST]:
                    raise ValueError('Persistent correlogram checksum mismatch.')
                entry = _decode(key, payload)
                if entry.path != PERSISTED or entry.signatures or entry.metadata is not None:
                    raise ValueError('Persistent correlogram provenance mismatch.')
            except (OSError, ValueError):
                self._discard(key)
                return None
            self._protected.add(key)
            with suppress(OSError):
                os.utime(path)  # Least-recently-used order for later sessions.
            return entry

    def put(self, key, entry):
        """Admit one product; ``False`` when optional retention is unavailable."""
        _key(key)
        payload = _encode(key, entry.product, PERSISTED)
        data = _MAGIC + hashlib.sha256(payload).digest() + payload
        with self._lock:
            if self._closed:
                return False
            self._load()
            if key in self._index:
                # Keys bind every scientific input: an existing file is the same product.
                self._protected.add(key)
                return True
            if len(data) > self.max_entry_bytes or not self._make_room(len(data)):
                self._full = True
                return False
            pending = None
            try:
                self.path.mkdir(parents=True, exist_ok=True)
                descriptor, name = tempfile.mkstemp(
                    prefix=f'.{key[:16]}-', suffix='.tmp', dir=self.path
                )
                pending = Path(name)
                with os.fdopen(descriptor, 'wb') as stream:
                    if stream.write(data) != len(data):
                        raise OSError('Incomplete persistent correlogram write.')
                    stream.flush()
                # Readers verify each file's digest, so a file torn by a crash
                # is a miss: no per-product fsync on the interactive path.
                os.replace(pending, self.path / (key + _SUFFIX))
                pending = None
            except OSError as error:
                if error.errno in (errno.ENOSPC, getattr(errno, 'EDQUOT', errno.ENOSPC)):
                    self._full = True
                return False  # Derived cache availability must not affect curation.
            finally:
                if pending is not None:
                    with suppress(OSError):
                        pending.unlink()
            self._index[key] = len(data)
            self._used_bytes += len(data)
            self._protected.add(key)
            return True

    def reserve(self, nbytes):
        """Size the quota for ``nbytes`` of new products beside this session's own.

        Raises ``ValueError`` before any computation when the products cannot
        fit the hard cap or the free disk space. A raised quota is persisted.
        """
        if type(nbytes) is not int or nbytes < 0:
            raise ValueError('Persistent correlogram reservation must be a nonnegative integer.')
        with self._lock:
            if self._closed:
                raise ValueError('The persistent correlogram cache is closed.')
            self._load()
            protected = sum(self._index.get(key, 0) for key in self._protected)
            needed = protected + nbytes
            if needed > MAX_PERSISTENT_BYTES:
                raise ValueError(
                    f'Precomputed correlograms need {needed / 1e9:.2f} GB, more than the '
                    f'{MAX_PERSISTENT_BYTES / 1e9:.0f} GB correlogram cache limit.'
                )
            parent = self.path
            while not parent.exists() and parent != parent.parent:
                parent = parent.parent
            reclaimable = max(0, self._used_bytes - protected)
            free = shutil.disk_usage(parent).free
            if nbytes > free + reclaimable:
                raise ValueError(
                    'Insufficient disk space for precomputed correlograms: '
                    f'{nbytes / 1e9:.2f} GB needed, {free / 1e9:.2f} GB free.'
                )
            if needed > self._max_bytes:
                self._max_bytes = -(-needed // 1048576) * 1048576
                self._write_budget()
            self._full = False
            return self._max_bytes

    def _write_budget(self):
        pending = None
        try:
            self.path.mkdir(parents=True, exist_ok=True)
            descriptor, name = tempfile.mkstemp(prefix='.budget-', suffix='.tmp', dir=self.path)
            pending = Path(name)
            with os.fdopen(descriptor, 'w') as stream:
                json.dump({'version': 1, 'max_bytes': self._max_bytes}, stream)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(pending, self.path / _BUDGET)
            pending = None
        except OSError:
            pass  # This session keeps the raised quota.
        finally:
            if pending is not None:
                with suppress(OSError):
                    pending.unlink()

    def close(self):
        with self._lock:
            self._closed = True
            self._index = {}
            self._evictable = []
            self._protected.clear()
            self._used_bytes = 0
