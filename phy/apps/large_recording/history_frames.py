"""Bounded, independently authenticated refinement frames (history format 2)."""

import hashlib
import zlib
from collections import OrderedDict
from pathlib import Path

import numpy as np

from .history_memory import admission, require
from .source import hash_file

PACK = '_phy_parent_history/frames.bin'
FRAME_ROWS = 65536
# Python and ndarray overhead of one decoded-frame cache entry, charged with its data.
CACHE_ENTRY_BYTES = 256

INDEX = '_phy_parent_history/frames.idx'
INDEX_DTYPE = np.dtype(
    [
        ('start', '<u8'),
        ('count', '<u4'),
        ('offset', '<u8'),
        ('size', '<u4'),
        ('kind', 'u1'),
        ('width', 'u1'),
        ('compressed', 'u1'),
        ('sha256', 'V32'),
        ('padding', 'V37'),
    ]
)
KINDS = ('dense', 'spike_templates.npy', 'spike_clusters.npy')


def index_heap_bytes(count):
    # The 96-byte records are read-only mmap pages, outside the working-heap
    # budget. Only the int64 search endpoints and one transient record are owned.
    return int(count) * 8 + 8192


class FrameIndex:
    def __init__(self, path, descriptor, rows, payload_bytes):
        if descriptor['record_bytes'] != 96 or descriptor['file'] != INDEX:
            raise ValueError('History fixed frame index format mismatch.')
        path = Path(path) / INDEX
        if (
            path.stat().st_size != descriptor['count'] * 96
            or hash_file(path) != descriptor['sha256']
        ):
            raise ValueError('History frame index digest/size mismatch.')
        self.array = (
            np.memmap(path, mode='r', dtype=INDEX_DTYPE)
            if descriptor['count']
            else np.empty(0, dtype=INDEX_DTYPE)
        )
        row = offset = 0
        for i in range(len(self)):
            f = self[i]
            if (
                f['start'] != row
                or f['offset'] != offset
                or not 0 < f['count'] <= FRAME_ROWS
                or not 0 <= f['size'] <= f['count'] * 24 + 16
                or not 0 <= f['width'] <= 16
            ):
                self.close()
                raise ValueError('History frame index coverage mismatch.')
            row += f['count']
            offset += f['size']
        if row != rows or offset != payload_bytes:
            self.close()
            raise ValueError('History frame index total mismatch.')

    def __len__(self):
        return len(self.array)

    def __getitem__(self, i):
        row = self.array[i]
        if int(row['kind']) >= len(KINDS) or int(row['compressed']) not in (0, 1):
            raise ValueError('History frame codec is invalid.')
        return {
            'start': int(row['start']),
            'count': int(row['count']),
            'offset': int(row['offset']),
            'size': int(row['size']),
            'width': int(row['width']),
            'kind': KINDS[int(row['kind'])],
            'compressed': bool(row['compressed']),
            'sha256': bytes(row['sha256']).hex(),
        }

    def close(self):
        mapping = getattr(self.array, '_mmap', None)
        if mapping is not None and not mapping.closed:
            mapping.close()


def _packed(values, width):
    bits = ((values[:, None].astype(np.uint32) >> np.arange(width, dtype=np.uint32)) & 1).astype(
        np.uint8
    )
    return np.packbits(bits.reshape(-1), bitorder='little').tobytes()


def _unpacked(raw, count, width):
    if len(raw) != (count * width + 7) // 8:
        raise ValueError('History frame packed length mismatch.')
    bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder='little')[: count * width]
    return (bits.reshape(count, width).astype(np.uint32) << np.arange(width, dtype=np.uint32)).sum(
        axis=1, dtype=np.uint32
    )


def encode(values, anchors):
    """Choose an exact dense or anchored representation, including all exceptions."""
    values = np.asarray(values, dtype=np.uint32)
    width = int(values.max(initial=0)).bit_length()
    candidates = [('dense', width, _packed(values, width))]
    for name, anchor in anchors.items():
        keys, inverse = np.unique(anchor, return_inverse=True)
        # (anchor, slot) pairs packed in one integer sort exactly as the pairs do.
        packed = (inverse.reshape(-1).astype(np.uint64) << np.uint64(32)) | values.astype(
            np.uint64
        )
        distinct, counts = np.unique(packed, return_counts=True)
        anchor = (distinct >> np.uint64(32)).astype(np.uint32)
        slot = (distinct & np.uint64(0xFFFFFFFF)).astype(np.uint32)
        rank = np.lexsort((slot, -counts, anchor))
        ranked_anchor, ranked_slot = anchor[rank], slot[rank]
        first = np.r_[True, ranked_anchor[1:] != ranked_anchor[:-1]]
        defaults = ranked_slot[first]
        rows = np.flatnonzero(values != defaults[inverse]).astype('<u4')
        raw = (
            np.asarray([len(keys)], dtype='<u4').tobytes()
            + keys.astype('<i8').tobytes()
            + defaults.astype('<u4').tobytes()
            + np.asarray([len(rows)], dtype='<u4').tobytes()
            + rows.tobytes()
            + values[rows].astype('<u4').tobytes()
        )
        candidates.append((name, width, raw))
    encoded = []
    for kind, width, raw in candidates:
        compressed = zlib.compress(raw, 1)
        encoded.append((kind, width, False, raw))
        encoded.append((kind, width, True, compressed))
    return min(encoded, key=lambda x: len(x[3]))


class FrameWriter:
    def __init__(self, path, *, max_bytes, metadata_reserve, memory_bytes):
        self.path = Path(path)
        self.stream = self.path.open('wb')
        self.index = (self.path.parent / 'frames.idx').open('wb')
        self.frame_count = 0
        self.payload_bytes = 0
        self.max_bytes = max_bytes
        self.reserve = metadata_reserve
        self.memory_bytes = memory_bytes
        self.rows = 0

    def write(self, values, anchors):
        # Codec candidates, inverse dictionaries and bit scratch share this bound.
        if len(values) * 256 + self.reserve > self.memory_bytes:
            raise ValueError('History frame working memory budget exceeded.')
        kind, width, compressed, raw = encode(values, anchors)
        offset = self.stream.tell()
        if offset + len(raw) + self.reserve + (self.frame_count + 1) * 512 > self.max_bytes:
            raise ValueError('Parent history disk budget exceeded.')
        self.stream.write(raw)
        record = np.zeros(1, dtype=INDEX_DTYPE)
        record['start'], record['count'] = self.rows, len(values)
        record['offset'], record['size'] = offset, len(raw)
        record['kind'], record['width'], record['compressed'] = (
            KINDS.index(kind),
            width,
            compressed,
        )
        record['sha256'] = np.void(hashlib.sha256(raw).digest())
        self.index.write(record.tobytes())
        self.frame_count += 1
        self.payload_bytes += len(raw)
        # The index grows with the recording (96 bytes per frame of up to
        # FRAME_ROWS rows): it is bounded by the row count and charged to disk
        # above and to memory through index_heap_bytes, not to the metadata cap.
        self.rows += len(values)

    @property
    def frames(self):
        if not self.index.closed:
            self.index.flush()
        return {
            'file': INDEX,
            'record_bytes': 96,
            'count': self.frame_count,
            'sha256': hash_file(self.path.parent / 'frames.idx'),
            'rows': self.rows,
            'payload_bytes': self.payload_bytes,
        }

    def close(self):
        self.stream.close()
        self.index.close()


class HistoryReader:
    """Storage-neutral contiguous/gather reads with a byte-capped decoded LRU.

    Anchors are immutable arrays in this output, never predecessor paths. Full
    ndarray conversion is allowed only within the same explicit memory bound.
    """

    def __init__(self, path, catalog, *, cache_bytes=8388608, memory_bytes=None, reserved_bytes=0):
        import threading

        from .history_memory import history_memory_budget

        memory_bytes = history_memory_budget(memory_bytes)

        frame_count = (
            catalog['frames']['count']
            if isinstance(catalog['frames'], dict)
            else len(catalog['frames'])
        )
        if (
            catalog['dtype'] != 'uint16'
            or type(catalog['n_rows']) is not int
            or catalog['n_rows'] < 0
        ):
            raise ValueError('History row dtype/shape mismatch.')
        if memory_bytes <= 0 or cache_bytes < 0 or reserved_bytes < 0:
            raise ValueError('Invalid history working/cache budget.')
        # Reserve codec scratch and compressed input before opening resources or
        # allocating the frame-end index. No frame is decoded during admission.
        self.fixed_bytes = admission(
            catalog,
            memory_bytes,
            reserved=cache_bytes + index_heap_bytes(frame_count) + reserved_bytes,
        )
        require(self.fixed_bytes + min(catalog['n_rows'], FRAME_ROWS) * 280 + 16, memory_bytes)
        self.lock = threading.RLock()
        self.path, self.catalog = Path(path), catalog
        self.shape = (catalog['n_rows'],)
        self.ndim = 1
        self.dtype = np.dtype(catalog['dtype'])
        self.nbytes = self.shape[0] * self.dtype.itemsize
        self.cache_bytes, self.memory_bytes = cache_bytes, memory_bytes
        self.cache = OrderedDict()
        self.cached_bytes = 0
        self.anchors = {}
        self.stream = (self.path / PACK).open('rb')
        try:
            for name, digest in catalog['anchors'].items():
                if hash_file(self.path / name) != digest:
                    self.close()
                    raise ValueError('History anchor binding mismatch.')
                self.anchors[name] = np.load(self.path / name, mmap_mode='r').reshape(-1)
            self.frames = (
                FrameIndex(
                    self.path,
                    catalog['frames'],
                    len(self),
                    catalog.get('payload_bytes', catalog['frames'].get('payload_bytes')),
                )
                if isinstance(catalog['frames'], dict)
                else catalog['frames']
            )
            self.ends = np.fromiter(
                (f['start'] + f['count'] for f in self.frames),
                dtype=np.int64,
                count=len(self.frames),
            )
            self.frame_work = max((f['count'] for f in self.frames), default=0) * 280 + 16
            paths = {PACK, INDEX, *catalog['anchors']}
            self.signatures = {
                name: self._signature((self.path / name).stat())
                for name in paths
                if (self.path / name).exists()
            }
        except BaseException:
            self.close()
            raise

    @staticmethod
    def _signature(stat):
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns

    def check_unchanged(self):
        for name, signature in self.signatures.items():
            if self._signature((self.path / name).stat()) != signature:
                raise ValueError('History source changed during reading.')

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __len__(self):
        return self.shape[0]

    def close(self):
        from .source import close_array

        self.stream.close()
        for array in self.anchors.values():
            close_array(array)
        if hasattr(getattr(self, 'frames', None), 'close'):
            self.frames.close()
        self.anchors.clear()
        self.cache.clear()
        self.cached_bytes = 0

    def block(self, index):
        with self.lock:
            return self._block(index)

    def _block(self, index):
        self.check_unchanged()
        if index in self.cache:
            self.cache.move_to_end(index)
            return self.cache[index]
        f = self.frames[index]
        if f['count'] * 256 + f['size'] + self.fixed_bytes > self.memory_bytes:
            raise ValueError('History decode working memory budget exceeded.')
        self.stream.seek(f['offset'])
        raw = self.stream.read(f['size'])
        if hashlib.sha256(raw).hexdigest() != f['sha256']:
            raise ValueError('History frame checksum mismatch.')
        maximum = f['count'] * 24 + 16
        if f['compressed']:
            decoder = zlib.decompressobj()
            raw = decoder.decompress(raw, maximum + 1)
            if len(raw) > maximum or not decoder.eof or decoder.unused_data:
                raise ValueError('History frame decompression exceeds declared bound.')
        if f['kind'] == 'dense':
            values = _unpacked(raw, f['count'], f['width'])
        else:
            n = int(np.frombuffer(raw[:4], dtype='<u4')[0])
            if n > f['count'] or len(raw) < 8 + n * 12:
                raise ValueError('Malformed history anchor dictionary.')
            keys = np.frombuffer(raw[4 : 4 + n * 8], dtype='<i8')
            defaults = np.frombuffer(raw[4 + n * 8 : 4 + n * 12], dtype='<u4')
            p = 4 + n * 12
            m = int(np.frombuffer(raw[p : p + 4], dtype='<u4')[0])
            if m > f['count'] or len(raw) != p + 4 + m * 8:
                raise ValueError('Malformed history exceptions.')
            rows = np.frombuffer(raw[p + 4 : p + 4 + m * 4], dtype='<u4')
            exceptions = np.frombuffer(raw[p + 4 + m * 4 :], dtype='<u4')
            anchor = self.anchors[f['kind']][f['start'] : f['start'] + f['count']]
            pos = np.searchsorted(keys, anchor)
            if np.any(pos >= n) or not np.array_equal(keys[pos], anchor):
                raise ValueError('History frame anchor dictionary mismatch.')
            if len(rows) and (rows[-1] >= f['count'] or np.any(np.diff(rows.astype('i8')) <= 0)):
                raise ValueError('History exceptions must be sorted distinct rows.')
            values = defaults[pos].copy()
            values[rows] = exceptions
        if np.any(values >= len(self.catalog['frontier'])):
            raise ValueError('History frame has invalid frontier slot.')
        values = values.astype(self.dtype)
        values.flags.writeable = False
        # Charge each entry's array and dictionary overhead, so that many tiny
        # frames cannot hold more memory than the cache budget.
        charge = values.nbytes + CACHE_ENTRY_BYTES
        while self.cache and self.cached_bytes + charge > self.cache_bytes:
            _, old = self.cache.popitem(last=False)
            self.cached_bytes -= old.nbytes + CACHE_ENTRY_BYTES
        if charge <= self.cache_bytes:
            self.cache[index] = values
            self.cached_bytes += charge
        return values

    def read(self, start, stop):
        if not 0 <= start <= stop <= len(self):
            raise ValueError('History read outside source rows.')
        if (stop - start) * 8 + self.fixed_bytes + self.frame_work > self.memory_bytes:
            raise ValueError('History read exceeds working budget.')
        result = np.empty(stop - start, dtype=self.dtype)
        first = int(np.searchsorted(self.ends, start, side='right'))
        for i in range(first, len(self.frames)):
            f = self.frames[i]
            a, b = max(start, f['start']), min(stop, f['start'] + f['count'])
            if a >= b:
                break
            result[a - start : b - start] = self.block(i)[a - f['start'] : b - f['start']]
        return result

    def gather(self, rows):
        # Check before list conversion or a dtype conversion can allocate.
        require(len(rows) * 64 + self.fixed_bytes + self.frame_work, self.memory_bytes)
        rows = np.asarray(rows, dtype=np.int64)
        if rows.ndim != 1 or np.any(rows < 0) or np.any(rows >= len(self)):
            raise ValueError('Invalid history gather rows.')
        if rows.nbytes * 8 + self.fixed_bytes + self.frame_work > self.memory_bytes:
            raise ValueError('History gather exceeds working budget.')
        result = np.empty(len(rows), dtype=self.dtype)
        frames = np.searchsorted(self.ends, rows, side='right')
        for i in np.unique(frames):
            selected = frames == i
            result[selected] = self.block(int(i))[rows[selected] - self.frames[i]['start']]
        return result

    def __getitem__(self, rows):
        if isinstance(rows, slice):
            start, stop, step = rows.indices(len(self))
            if step == 1:
                return self.read(start, stop)
            require(
                len(range(start, stop, step)) * 64 + self.fixed_bytes + self.frame_work,
                self.memory_bytes,
            )
            return self.gather(np.arange(start, stop, step))
        if np.isscalar(rows):
            return self.gather([rows])[0]
        return self.gather(rows)

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self.read(0, len(self)), dtype=dtype)


class BufferedFrames:
    """Coalesce source feeds into full frames without retaining original input rows."""

    buffer_bytes = FRAME_ROWS * 20

    def __init__(self, writer, frame_rows=FRAME_ROWS):
        self.writer = writer
        self.capacity = min(FRAME_ROWS, max(1, int(frame_rows)))
        self.values = np.empty(self.capacity, dtype=np.uint32)
        self.anchors = {
            name: np.empty(self.capacity, dtype=np.int64)
            for name in ('spike_clusters.npy', 'spike_templates.npy')
        }
        self.used = 0

    def write(self, values, anchors):
        if set(anchors) != set(self.anchors):
            raise ValueError('History frame anchors changed.')
        offset = 0
        while offset < len(values):
            count = min(self.capacity - self.used, len(values) - offset)
            target = slice(self.used, self.used + count)
            source = slice(offset, offset + count)
            self.values[target] = values[source]
            for name, array in self.anchors.items():
                array[target] = anchors[name][source]
            self.used += count
            offset += count
            if self.used == self.capacity:
                self._flush()

    def _flush(self):
        if self.used:
            self.writer.write(
                self.values[: self.used],
                {k: v[: self.used] for k, v in self.anchors.items()},
            )
            self.used = 0

    def finish(self):
        self._flush()
        self.close()

    def close(self):
        # Failure cleanup must not encode/publish abandoned input.
        self.writer.close()
        self.values = None
        self.anchors.clear()
        self.used = 0

    @property
    def frames(self):
        return self.writer.frames
