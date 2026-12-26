"""Optional, independently budgeted unit-contiguous summary snapshot storage."""

import errno
import hashlib
import json
import os
import shutil
import tempfile
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from time import sleep

import numpy as np

from .curation import _commit_lock, _fsync_directory, _safe_file
from .source import hash_json, publish_directory
from .streaming import UnitRows, bounded_map, worker_count

VERSION = 1
REFERENCE = 'live-summary-store.json'


def binding(engine, version=VERSION):
    """Bind a store to the same exact source snapshot and native grid as summaries."""
    result = {'version': version, 'summary_binding': engine.binding}
    if version in (2, 3, 4):
        from .refractory_store import refractory_binding

        result['refractory_binding'] = refractory_binding(engine)
    if version in (3, 4):
        result['partition_binding'] = engine.manifest['parent_history']['catalog']['binding']
    return result


def _atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(json.dumps(value, sort_keys=True).encode())
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _bin_dtype(bins):
    for dtype in ('uint8', 'uint16', 'uint32', 'uint64'):
        if bins - 1 <= np.iinfo(dtype).max:
            return np.dtype(dtype)
    raise ValueError('Too many native summary bins.')


# Fixed metadata reserves for index.json; the history-bearing catalog is capped
# at 16 MiB when it is written.
METADATA_BYTES = 65536
HISTORY_METADATA_BYTES = 16777216
UNIT_METADATA_BYTES = 512


@dataclass(frozen=True)
class StoreEstimate:
    """Disk sizes of one row store, separating final bytes from build scratch.

    ``estimated_bytes`` is the worst-case published size. Its
    ``compressible_bytes`` part (the global row order of history-bearing
    timestamp stores) is usually much smaller once compressed. The builder
    refuses up front only when ``required_bytes`` exceeds the budget and
    enforces the budget on the real bytes as they are written.
    ``scratch_bytes`` is temporary disk released before publication: it needs
    free space but is never charged to the store budget.
    """

    payload_bytes: int
    estimated_bytes: int
    source_spikes: int
    record_bytes: int
    source_path: str
    compressible_bytes: int = 0
    scratch_bytes: int = 0

    @property
    def required_bytes(self):
        """Published bytes that cannot shrink: payload and metadata reserve."""
        return self.estimated_bytes - self.compressible_bytes

    @property
    def peak_bytes(self):
        """Free disk needed while building, including temporary scratch."""
        return self.estimated_bytes + self.scratch_bytes


class SummaryStorePublishedError(OSError):
    """A completed artifact remains available after finalization/attachment failed."""

    def __init__(self, path, message):
        self.path = Path(path)
        super().__init__(message)


def _layout(engine, timestamps=False, parent_tokens=None):
    inventory = engine.manifest['source_array_inventory']
    names = {'spike_times.npy', 'spike_clusters.npy'}
    specs = [('bin', _bin_dtype(engine.bins))]
    scalar_names = {}
    for field in engine.fields:
        name = 'amplitudes.npy' if field == 'amplitude' else 'spike_depths.npy'
        if name not in inventory and field == 'depth':
            name = 'spike_positions.npy'
        names.add(name)
        scalar_names[field] = name
        specs.append((field, np.dtype(inventory[name]['dtype'])))
    if timestamps:
        span = int(np.max(np.diff(engine.edges)))
        specs.append(('tick_offset', _bin_dtype(span)))
    if parent_tokens is None:
        parent_tokens = timestamps and 'parent_history' in engine.manifest
    if parent_tokens:
        from .parent_history import TOKENS

        names.add(TOKENS)
        specs.append(('parent_token', np.dtype(inventory[TOKENS]['dtype'])))
    return np.dtype(specs), names, scalar_names


def _cumulative(manifest, timestamps):
    return bool(timestamps) and (
        manifest.get('parent_history', {}).get('catalog', {}).get('version') == 2
    )


def _estimate(engine, timestamps, source_path):
    """The single disk calculation shared by estimates, preflights and the builder."""
    dtype, _, _ = _layout(engine, timestamps)
    count = int(engine.manifest['num_spikes'])
    cumulative = _cumulative(engine.manifest, timestamps)
    payload = count * dtype.itemsize
    metadata = (HISTORY_METADATA_BYTES if cumulative else METADATA_BYTES) + (
        UNIT_METADATA_BYTES * len(engine.manifest['unit_ids'])
    )
    # global-order.bin keeps each block as compressed deltas, or raw u64 rows
    # when compression does not help: never more than 8 bytes per spike. The
    # uncompressed u64 file it is compacted from is scratch, removed before
    # publication.
    order = 8 * count if cumulative else 0
    return StoreEstimate(
        payload,
        payload + order + metadata,
        count,
        dtype.itemsize,
        str(source_path),
        compressible_bytes=order,
        scratch_bytes=order,
    )


def estimate_summary_store(package_path, source_dir=None, timestamps=False):
    """Read package metadata only; use exactly the builder's disk calculation."""
    from .live_summaries import LiveSummaryEngine

    with LiveSummaryEngine(package_path, source_dir=source_dir) as engine:
        return _estimate(engine, timestamps, engine.source_dir)


def source_store_view(source, bin_seconds=3600, inherit_parent_history=True):
    """The package metadata a source will produce, for budgets before preparation.

    It mirrors the manifest fields read by ``_layout`` and the range-index
    estimate, so store budgets can be reported before the package is built.
    """
    from types import SimpleNamespace

    from .summaries import scalar_attributes, summary_size

    _, step, bins = summary_size(source, bin_seconds)
    manifest = {
        'num_spikes': int(source.n_spikes),
        'num_samples': int(source.num_samples),
        'unit_ids': [int(unit) for unit in source.unit_ids],
        'counts': [int(count) for count in source.counts],
        'source_array_inventory': {
            name: {'dtype': str(array.dtype)} for name, array in source.arrays.items()
        },
    }
    history = getattr(source, 'parent_history', None)
    if inherit_parent_history and history is not None:
        from .parent_history import TOKENS

        manifest['parent_history'] = {'catalog': history}
        manifest['source_array_inventory'][TOKENS] = {'dtype': str(np.dtype(history['dtype']))}
    # Native edges are multiples of step; only the last bin is truncated.
    span = step if bins > 1 else int(source.num_samples)
    return SimpleNamespace(
        manifest=manifest,
        fields=sorted(scalar_attributes(source)),
        bins=int(bins),
        edges=np.array([0, span], dtype=np.int64),
        source_dir=Path(source.path),
    )


def describe_store_budget(estimate, max_bytes, extra_bytes=0, label='Summary store'):
    """One line reporting the final size range, temporary scratch and budget."""
    final = estimate.estimated_bytes + extra_bytes
    required = estimate.required_bytes + extra_bytes
    message = f'{label}: final size '
    if estimate.compressible_bytes:
        message += (
            f'at least {required:,} and at most {final:,} bytes (its global row order, '
            f'up to {estimate.compressible_bytes:,} bytes, is compressed and checked '
            'against the budget as it is written)'
        )
    else:
        message += f'about {final:,} bytes'
    if estimate.scratch_bytes:
        message += (
            f'; temporary scratch {estimate.scratch_bytes:,} bytes, not charged to the budget'
        )
    return message + f'; budget {int(max_bytes):,} bytes.'


def build_summary_store(
    package_path,
    output_dir,
    source_dir=None,
    max_bytes=68719476736,
    batch_size=1000000,
    buffer_bytes=33554432,
    cancel=None,
    progress=None,
    attach=True,
    before_publish=None,
    return_reference=False,
    workers=1,
    timestamps=False,
):
    """Build an exact prepared-snapshot asset without modifying saved curation.

    The caller selects a new directory outside the bounded package. Source
    validation is mandatory. Unit ranges preserve original row order. Bounded
    batches and a globally capped write buffer avoid a recording-sized sort or
    permutation. Publication never replaces an existing store.
    """
    from .live_summaries import LiveSummaryEngine, _check_cancel

    worker_count(workers)
    package_path, output_dir = Path(package_path).resolve(), Path(output_dir).resolve()
    if output_dir == package_path or package_path in output_dir.parents:
        raise ValueError('Summary store must be outside the bounded package.')
    if output_dir.exists():
        raise ValueError(f'Summary store already exists: {output_dir}.')
    if min(max_bytes, batch_size, buffer_bytes) <= 0:
        raise ValueError('Summary store budgets must be positive.')
    temporary = None
    initial_reference = summary_store_reference(package_path, allow_invalid=True)
    published_reference = None
    with LiveSummaryEngine(package_path, source_dir=source_dir, batch_size=batch_size) as engine:
        source_path = engine.source_dir.resolve()
        if output_dir == source_path or source_path in output_dir.parents:
            raise ValueError('Summary store must be outside the original source.')
        dtype, names, scalar_names = _layout(engine, timestamps)
        count = int(engine.manifest['num_spikes'])
        cumulative = _cumulative(engine.manifest, timestamps)
        # Includes the small catalog and headers, independently of bounded budgets.
        estimate = _estimate(engine, timestamps, source_path)
        payload_bytes = estimate.payload_bytes
        if estimate.required_bytes > max_bytes:
            if estimate.compressible_bytes:
                raise ValueError(
                    f'Summary store needs at least {estimate.required_bytes:,} bytes before '
                    f'its global row order (up to {estimate.estimated_bytes:,} bytes in '
                    'total); increase max_bytes.'
                )
            raise ValueError(
                f'Summary store needs approximately {estimate.estimated_bytes:,} bytes; '
                'increase max_bytes.'
            )
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(output_dir.parent).free < estimate.peak_bytes:
            raise OSError(
                f'Insufficient free space for summary store: need {estimate.peak_bytes:,} '
                f'bytes, {estimate.scratch_bytes:,} of them temporary.'
            )
        engine._open(names, cancel, progress=progress)
        units = np.asarray(engine.manifest['unit_ids'], dtype=np.int64)
        counts = np.asarray(engine.manifest['counts'], dtype=np.int64)
        if np.any(counts < 0) or sum(map(int, counts)) != count:
            raise ValueError('Invalid source unit counts.')
        offsets = np.zeros(len(units) + 1, dtype=np.int64)
        np.cumsum(counts, out=offsets[1:])
        lookup = UnitRows(units)
        cursors = offsets[:-1].copy()
        pending = np.zeros(len(units), dtype=np.int64)
        digests = [hashlib.sha256() for _ in units]
        buffers, buffered = OrderedDict(), 0
        # Divide the existing buffer allowance between packing work/results and
        # buffered writes. More workers never multiply the scratch allowance.
        packing_bytes = max(1, buffer_bytes // 2)
        buffer_bytes = max(1, buffer_bytes - packing_bytes)
        batch_size = min(
            batch_size, max(1, packing_bytes // ((workers + 1) * (4 * dtype.itemsize + 96)))
        )
        read_lock = Lock()
        temporary = Path(
            tempfile.mkdtemp(prefix=f'.{output_dir.name}.building-', dir=output_dir.parent)
        )
        try:
            with (temporary / 'data.bin').open('w+b') as stream:
                stream.truncate(payload_bytes)

                def flush(unit):
                    nonlocal buffered
                    chunks = buffers.pop(unit)
                    stream.seek(int(cursors[unit]) * dtype.itemsize)
                    for chunk in chunks:
                        stream.write(chunk)
                        digests[unit].update(chunk)
                        cursors[unit] += len(chunk) // dtype.itemsize
                        buffered -= len(chunk)
                        pending[unit] -= len(chunk) // dtype.itemsize

                def read_rows(name, start, stop, axis=None):
                    from .parent_history import TOKENS

                    if name == TOKENS and cumulative:
                        with read_lock:
                            return engine._read_batch({name}, start, stop)[name]
                    array = engine.arrays[name]
                    width = int(np.prod(array.shape[1:]))
                    handle = engine.handles[name]
                    column = axis is not None and array.flags.f_contiguous
                    offset = (
                        array.offset
                        + ((axis * len(array) + start) if column else start * width)
                        * array.dtype.itemsize
                    )
                    size = (stop - start) * (1 if column else width) * array.dtype.itemsize
                    if hasattr(os, 'pread'):
                        raw = os.pread(handle.fileno(), size, offset)
                    else:
                        # Shared authenticated handles must never race seek/read.
                        with read_lock:
                            handle.seek(offset)
                            raw = handle.read(size)
                    if len(raw) != size:
                        raise ValueError('Source truncated during store construction.')
                    values = np.frombuffer(raw, dtype=array.dtype)
                    if column:
                        return values
                    values = values.reshape((stop - start, *array.shape[1:]))
                    return values[:, axis] if axis is not None else values

                def pack(start):
                    _check_cancel(cancel)
                    stop = min(count, start + batch_size)
                    times = read_rows('spike_times.npy', start, stop).reshape(-1)
                    if np.any(times < 0) or np.any(times >= engine.manifest['num_samples']):
                        raise ValueError('Source spike times outside recording bounds.')
                    assignments = read_rows('spike_clusters.npy', start, stop).reshape(-1)
                    rows = lookup(assignments)
                    # NumPy uses its native stable integer sort here. A Python
                    # counting scatter would add a loop over every source spike.
                    order = np.argsort(rows, kind='stable')
                    sorted_rows = rows[order]
                    data = np.empty(stop - start, dtype=dtype)
                    data['bin'] = np.searchsorted(engine.edges, times, side='right') - 1
                    if timestamps:
                        if times.dtype.kind not in 'iu' or np.any(times > np.iinfo(np.int64).max):
                            raise ValueError('Exact timestamps require signed int64 ticks.')
                        data['tick_offset'] = times.astype(np.int64) - engine.edges[data['bin']]
                    if 'parent_token' in dtype.names:
                        from .parent_history import TOKENS

                        data['parent_token'] = read_rows(TOKENS, start, stop).reshape(-1)
                    for field, name in scalar_names.items():
                        axis = (
                            engine.manifest['source']['identity']['acquisition']['depth_axis']
                            if name == 'spike_positions.npy'
                            else None
                        )
                        data[field] = read_rows(name, start, stop, axis=axis).reshape(-1)
                    return (
                        stop,
                        sorted_rows,
                        data[order],
                        (np.arange(start, stop, dtype=np.uint64)[order] if cumulative else None),
                    )

                order_rows = (
                    np.memmap(
                        temporary / 'global-order.raw', mode='w+', dtype='<u8', shape=(count,)
                    )
                    if cumulative
                    else None
                )
                for stop, sorted_rows, data, global_rows in bounded_map(
                    pack, range(0, count, batch_size), workers
                ):
                    _check_cancel(cancel)
                    boundaries = np.r_[0, np.flatnonzero(np.diff(sorted_rows)) + 1, len(data)]
                    for first, last in zip(boundaries[:-1], boundaries[1:]):
                        unit = int(sorted_rows[first])
                        if cursors[unit] + pending[unit] + last - first > offsets[unit + 1]:
                            raise ValueError('Source unit count mismatch.')
                        if cumulative:
                            position = int(cursors[unit] + pending[unit])
                            order_rows[position : position + last - first] = global_rows[
                                first:last
                            ]
                        chunk = data[first:last].tobytes()
                        if len(chunk) >= buffer_bytes:
                            if unit in buffers:
                                flush(unit)
                            stream.seek(int(cursors[unit]) * dtype.itemsize)
                            stream.write(chunk)
                            digests[unit].update(chunk)
                            cursors[unit] += last - first
                            continue
                        while buffers and buffered + len(chunk) > buffer_bytes:
                            flush(next(iter(buffers)))
                        buffers.setdefault(unit, []).append(chunk)
                        buffered += len(chunk)
                        pending[unit] += last - first
                        if buffered >= buffer_bytes:
                            flush(unit)
                    if progress:
                        progress('building summary store', stop, count)
                if progress:
                    progress('finalizing summary store', 0, 0)
                while buffers:
                    _check_cancel(cancel)
                    flush(next(iter(buffers)))
                if not np.array_equal(cursors, offsets[1:]):
                    raise ValueError('Source unit counts changed.')
                stream.flush()
                os.fsync(stream.fileno())
            order_index = None
            if cumulative:
                from .global_order import compact

                order_rows.flush()
                order_rows._mmap.close()
                # Its compressed size is known only as it is written: charge
                # it to the budget block by block, not as 8 bytes per row.
                order_index = compact(
                    temporary / 'global-order.raw',
                    temporary / 'global-order.bin',
                    units,
                    offsets,
                    max_bytes=max_bytes - payload_bytes,
                )
                (temporary / 'global-order.raw').unlink()
            engine._unchanged()
            catalog = {
                'binding': binding(
                    engine,
                    (4 if cumulative else 3)
                    if timestamps and 'parent_history' in engine.manifest
                    else (2 if timestamps else VERSION),
                ),
                'capabilities': (
                    ['timestamps', 'parent_tokens']
                    if timestamps and 'parent_history' in engine.manifest
                    else (['timestamps'] if timestamps else [])
                ),
                'dtype': dtype.descr,
                'payload_bytes': payload_bytes,
                'units': {
                    str(int(unit)): {
                        'start': int(offsets[i]),
                        'count': int(counts[i]),
                        'sha256': digests[i].hexdigest(),
                    }
                    for i, unit in enumerate(units)
                },
            }
            if cumulative:
                catalog['capabilities'] += ['global_row_order', 'history_v2']
                catalog['global_order'] = order_index
                catalog['history'] = engine.manifest['parent_history']['catalog']
            if len(json.dumps(catalog)) > 16777216:
                raise ValueError('Summary store catalog exceeds metadata budget.')
            _atomic_json(temporary / 'index.json', catalog)
            actual_bytes = sum(p.stat().st_size for p in temporary.iterdir())
            if actual_bytes > max_bytes:
                raise ValueError(
                    f'Summary store exceeds max_bytes: {actual_bytes:,} bytes; increase max_bytes.'
                )
            _check_cancel(cancel)
            # A GUI task may enter its noncancellable publication boundary here.
            if before_publish is not None:
                before_publish()
            publish_directory(temporary, output_dir)
            temporary = None
            try:
                _fsync_directory(output_dir.parent)
                if attach:
                    if progress:
                        progress('attaching summary store', 0, 0)
                    _, published_reference = attach_summary_store(
                        package_path,
                        output_dir,
                        expected_reference=initial_reference,
                        check_cancel=lambda: _check_cancel(cancel),
                        return_reference=True,
                    )
            except (OSError, ValueError) as error:
                raise SummaryStorePublishedError(output_dir, str(error)) from error
            return (output_dir, published_reference) if return_reference else output_dir
        finally:
            if temporary is not None:
                shutil.rmtree(temporary)


class StoreIntegrityError(ValueError):
    """Disposable acceleration data failed its integrity contract."""


class SummaryStore:
    """Read and verify only requested units from a prepared source snapshot.

    This certifies the indexed snapshot, not the current contents of original
    source files. Every consumed unit is hashed before its results can publish.
    """

    def __init__(self, engine, path=None):
        reference = (
            json.loads(summary_store_reference(engine.path))
            if path is None
            else {'path': str(path)}
        )
        self.path = Path(reference['path'])
        index_path = self.path / 'index.json'
        if index_path.stat().st_size > 16777216:
            raise StoreIntegrityError('Summary store catalog exceeds limit.')
        from ._immutable import retained_bytes
        from .history_memory import read_json

        self.index = read_json(
            index_path, memory_bytes=max(64 * 1024**2, getattr(engine, 'max_bytes', 64 * 1024**2))
        )
        self.index_memory_bytes = retained_bytes(self.index)
        version = self.index['binding']['version']
        if version not in (1, 2, 3, 4):
            raise StoreIntegrityError('Unsupported summary store version.')
        if (
            'index_sha256' in reference and hash_json(self.index) != reference['index_sha256']
        ) or self.index['binding'] != binding(engine, version):
            raise StoreIntegrityError('Summary store binding mismatch.')
        self.dtype = np.dtype([tuple(s) for s in self.index['dtype']])
        self.parent_tokens = version in (3, 4)
        self.global_row_order = version == 4
        expected_caps = ['timestamps', 'parent_tokens'] if version in (3, 4) else ['timestamps']
        if version == 4:
            expected_caps += ['global_row_order', 'history_v2']
            if self.index.get('history') != engine.manifest['parent_history']['catalog']:
                raise StoreIntegrityError('Snapshot history dictionary mismatch.')
        self.timestamps = version in (2, 3, 4) and self.index.get('capabilities') == expected_caps
        if version in (2, 3, 4) and not self.timestamps:
            raise StoreIntegrityError('Invalid timestamp capability.')
        expected, _, _ = _layout(engine, self.timestamps, parent_tokens=self.parent_tokens)
        if self.dtype.hasobject or self.dtype != expected:
            raise StoreIntegrityError('Summary store scalar dtype mismatch.')
        end = 0
        for unit, count in zip(engine.manifest['unit_ids'], engine.manifest['counts']):
            item = self.index['units'][str(unit)]
            if item['start'] != end or item['count'] != count:
                raise StoreIntegrityError('Summary store unit ranges mismatch.')
            end += int(count)
        if (
            set(self.index['units']) != set(map(str, engine.manifest['unit_ids']))
            or end * self.dtype.itemsize != self.index['payload_bytes']
        ):
            raise StoreIntegrityError('Summary store payload mismatch.')
        self.order_stream = (
            (self.path / 'global-order.bin').open('rb') if self.global_row_order else None
        )
        if self.global_row_order:
            from .global_order import ROWS

            offset = 0
            for unit in engine.manifest['unit_ids']:
                item = self.index['units'][str(unit)]
                row = item['start']
                for block in self.index['global_order'][str(unit)]:
                    if (
                        block['start'] != row
                        or block['offset'] != offset
                        or not 0 < block['count'] <= ROWS
                        or not 0 < block['size'] <= block['count'] * 8
                    ):
                        self.order_stream.close()
                        raise StoreIntegrityError('Global row index coverage mismatch.')
                    row += block['count']
                    offset += block['size']
                if row != item['start'] + item['count']:
                    self.order_stream.close()
                    raise StoreIntegrityError('Global row unit range mismatch.')
            if offset != (self.path / 'global-order.bin').stat().st_size:
                self.order_stream.close()
                raise StoreIntegrityError('Global row payload size mismatch.')
            self.global_count = sum(engine.manifest['counts'])
        self.stream = (self.path / 'data.bin').open('rb')
        try:
            self.signature = os.fstat(self.stream.fileno())
            self.path_signature = (self.path / 'data.bin').stat()
            if self.signature.st_size != self.index['payload_bytes']:
                raise StoreIntegrityError('Summary store payload size mismatch.')
        except BaseException:
            self.close()
            raise

    def disk_bytes(self):
        """Actual published row-store bytes, charged to a combined budget."""
        names = ['data.bin', 'index.json']
        if self.global_row_order:
            names.append('global-order.bin')
        return sum((self.path / name).stat().st_size for name in names)

    def close(self):
        for cursor in getattr(self, '_order_cursors', ()):
            cursor.close()
        self.stream.close()
        if self.order_stream is not None:
            self.order_stream.close()

    def batches(self, unit, batch_size, cancel=None):
        from .live_summaries import _check_cancel, _signature

        item = self.index['units'][str(unit)]
        digest = hashlib.sha256()
        cursor = None
        if self.global_row_order:
            from .global_order import Cursor

            cursor = Cursor(self.order_stream, self.index['global_order'][str(unit)])
            stamp = (cursor.signature, cursor.path_signature)
            if getattr(self, '_order_signature', stamp) != stamp:
                cursor.close()
                raise StoreIntegrityError('Global row stream changed while reading.')
            self._order_signature = stamp
            if not hasattr(self, '_order_cursors'):
                self._order_cursors = set()
            self._order_cursors.add(cursor)
        try:
            for start in range(0, item['count'], batch_size):
                _check_cancel(cancel)
                size = min(batch_size, item['count'] - start) * self.dtype.itemsize
                self.stream.seek((item['start'] + start) * self.dtype.itemsize)
                raw = self.stream.read(size)
                if len(raw) != size:
                    raise StoreIntegrityError('Truncated summary store.')
                digest.update(raw)
                data = np.frombuffer(raw, dtype=self.dtype)
                if self.global_row_order:
                    position = item['start'] + start
                    global_rows = cursor.read(
                        position,
                        position + len(data),
                    )
                    if np.any(global_rows >= self.global_count):
                        raise StoreIntegrityError('Global source row outside recording.')
                    combined = np.empty(
                        len(data), dtype=self.dtype.descr + [('global_order', '<u8')]
                    )
                    for name in self.dtype.names:
                        combined[name] = data[name]
                    combined['global_order'] = global_rows
                    data = combined
                yield data
            if digest.hexdigest() != item['sha256']:
                raise StoreIntegrityError('Summary store unit checksum mismatch.')
            if _signature(os.fstat(self.stream.fileno())) != _signature(
                self.signature
            ) or _signature((self.path / 'data.bin').stat()) != _signature(self.path_signature):
                raise StoreIntegrityError('Summary store changed while reading.')
        finally:
            if cursor is not None:
                cursor.close()
                self._order_cursors.discard(cursor)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


@contextmanager
def _attachment_lock(path, check_cancel=None):
    if check_cancel is None:
        with _commit_lock(path):
            yield
        return
    with _safe_file(path, 'commit.lock').open('a+b') as stream:
        if os.name == 'nt':
            import msvcrt

            stream.seek(0, os.SEEK_END)
            if stream.tell() == 0:
                stream.write(b'\0')
                stream.flush()

            def acquire():
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)

            def release():
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            def acquire():
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

            def release():
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)

        while True:
            check_cancel()
            try:
                acquire()
                break
            except OSError as error:
                if error.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                    raise
                sleep(0.05)
        try:
            check_cancel()
            yield
        finally:
            release()


_ANY_REFERENCE = object()


@dataclass(frozen=True)
class ReferenceStamp:
    signature: tuple


def summary_store_reference(package_path, allow_invalid=False):
    path = Path(package_path) / '.phy' / REFERENCE
    try:
        stat = path.stat()
        if stat.st_size > 65536:
            if allow_invalid:
                return ReferenceStamp(
                    (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
                )
            raise ValueError('Summary store reference exceeds limit.')
        return path.read_bytes()
    except FileNotFoundError:
        return None


def attach_summary_store(
    package_path,
    store_path,
    expected_reference=_ANY_REFERENCE,
    before_attach=None,
    check_cancel=None,
    return_reference=False,
):
    """Attach a snapshot under a short cross-process reference lock.

    An optional expected reference prevents overwriting a newer user choice.
    Payload integrity checks remain selective during use.
    """
    from .live_summaries import LiveSummaryEngine

    with LiveSummaryEngine(package_path) as engine, SummaryStore(engine, path=store_path) as store:
        lock_path = engine.path / '.phy' / 'summary-store-attachment'
        lock_path.mkdir(parents=True, exist_ok=True)
        with _attachment_lock(lock_path, check_cancel):
            if (
                expected_reference is not _ANY_REFERENCE
                and summary_store_reference(engine.path, allow_invalid=True) != expected_reference
            ):
                raise ValueError(
                    'The attached summary store changed while this build was running; attach the completed store manually.'
                )
            if before_attach is not None:
                before_attach()
            reference = {
                'path': str(store.path.resolve()),
                'index_sha256': hash_json(store.index),
            }
            _atomic_json(engine.path / '.phy' / REFERENCE, reference)
    if return_reference:
        return Path(store_path), json.dumps(reference, sort_keys=True).encode()
    return Path(store_path)
