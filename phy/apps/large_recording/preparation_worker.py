"""Private bounded process protocol; executable without importing phy.apps/Qt.

Only this coordinator-created process reads pickle frames. Never use this
protocol for untrusted input. Source descriptors are readonly and stat-pinned.
"""

import hashlib
import json
import os
import pickle
import struct
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def signature(stat):
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def histogram_blocks(counts, histogram_bytes):
    """Views for bounded serialization/reduction, within existing scratch admission.

    Even four simultaneous block-sized temporaries fit H/8 plus the reserved
    per-grid row scratch. Never make a full histogram transport copy.
    """
    row_bytes = counts.shape[1] * counts.dtype.itemsize
    rows = max(1, min(1048576, histogram_bytes // 64) // row_bytes)
    for start in range(0, len(counts), rows):
        yield counts[start : start + rows]


def send(stream, value):
    raw = pickle.dumps(value, protocol=5)
    stream.write(struct.pack('<Q', len(raw)))
    stream.write(raw)
    stream.flush()


def receive(stream, limit):
    def exact(size):
        result = bytearray()
        while len(result) < size:
            raw = stream.read(min(size - len(result), 65536))
            if not raw:
                raise EOFError('Truncated/disconnected preparation frame.')
            result.extend(raw)
        return result

    size = struct.unpack('<Q', exact(8))[0]
    if size > limit:
        raise ValueError('Preparation frame exceeds admitted transport bytes.')
    return pickle.loads(exact(size))


def digest_file(path, cancel=None):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(65536), b''):
            if cancel is not None and cancel():
                from concurrent.futures import CancelledError

                raise CancelledError()
            digest.update(chunk)
    return digest.hexdigest()


def process_usage():
    """Measured baseline/peak evidence, separate from allocation enforcement."""
    result = {'pid': os.getpid()}
    try:
        import resource

        result['peak_rss_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
            1 if sys.platform == 'darwin' else 1024
        )
    except ImportError:
        pass
    path = Path('/proc/self/smaps_rollup')
    if path.exists():
        for line in path.read_text().splitlines():
            if line.startswith(('Pss:', 'Rss:')):
                name, value, _ = line.split()
                result[name[:-1].lower() + '_bytes'] = int(value) * 1024
    return result


class PinnedArrays:
    def __init__(self, descriptors):
        self.descriptors = descriptors
        self.bytes_read = 0
        self.handles = {}
        try:
            for name, item in descriptors.items():
                self.handles[name] = open(item['path'], 'rb', buffering=0)  # noqa: SIM115
            self.check()
        except BaseException:
            self.close()
            raise

    def check(self):
        for name, item in self.descriptors.items():
            if signature(os.fstat(self.handles[name].fileno())) != tuple(
                item['signature']
            ) or signature(os.stat(item['path'])) != tuple(item['path_signature']):
                raise ValueError('Pinned preparation source changed.')

    def read(self, name, start, stop):
        item = self.descriptors[name]
        if not 0 <= start <= stop <= item['rows']:
            raise ValueError('Preparation source range outside descriptor.')
        dtype = np.dtype(item['dtype'])
        size = (stop - start) * dtype.itemsize
        handle = self.handles[name]
        handle.seek(item['offset'] + start * dtype.itemsize)
        raw = handle.read(size)
        self.bytes_read += len(raw)
        if len(raw) != size:
            raise ValueError('Truncated pinned preparation source.')
        return np.frombuffer(raw, dtype=dtype)

    def close(self):
        for handle in self.handles.values():
            handle.close()


def _bootstrap():
    # A private namespace loads the actual numeric modules, without executing
    # phy/__init__ or phy/apps/__init__ (which imports the GUI).
    name = '_phy_preparation'
    module = types.ModuleType(name)
    module.__path__ = [str(Path(__file__).parent)]
    sys.modules[name] = module
    return name


def _rp(config, receive_task, emit):
    from _phy_preparation.jitter import summary_scalars
    from _phy_preparation.refractory import (
        RefractoryAccumulator,
        RefractoryUnavailable,
    )

    arrays = PinnedArrays(config['descriptors'])
    m = config['manifest']
    geometry = SimpleNamespace(**config['geometry'])
    accumulators = {
        u: RefractoryAccumulator(
            m['sample_rate'],
            m['num_samples'],
            m['valid_intervals'],
            config['component_per_unit'],
            geometry=geometry,
        )
        for u in config['units']
    }
    statuses, processed = {}, dict.fromkeys(config['units'], 0)

    def decisions(unit, result):
        if not config['emit_decisions']:
            return
        ticks, rows, keep = result
        removed = rows[~keep]
        for start in range(0, len(removed), 4096):
            emit(('decisions', unit, removed[start : start + 4096]))

    while True:
        task = receive_task()
        if task[0] == 'finish':
            break
        kind, batch_id, packed = task
        if kind != 'batch' or len(packed) > config['batch_size']:
            raise ValueError('Invalid RP owner task.')
        labels = packed['unit']
        order = np.argsort(labels, kind='stable')
        edges = np.r_[0, np.flatnonzero(np.diff(labels[order])) + 1, len(order)]
        for a, b in zip(edges[:-1], edges[1:]):
            if a == b:
                continue
            indices = order[a:b]
            unit = int(labels[indices[0]])
            if unit not in processed:
                raise ValueError('RP unit routed to wrong owner.')
            processed[unit] += len(indices)
            if unit in statuses:
                continue
            data = packed[indices]
            try:
                decisions(
                    unit,
                    accumulators[unit].feed(data['tick'], data['amplitude'], rows=data['row']),
                )
            except RefractoryUnavailable as error:
                if 'budget' in str(error) or 'component' in str(error):
                    raise
                statuses[unit] = {'status': 'unavailable', 'message': str(error)}
                del accumulators[unit]
        emit(('ack', batch_id, len(packed)))
    records = {}
    path = Path(config['directory']) / f'rp-{config["worker"]}.bin'
    with path.open('wb') as stream:
        for unit in config['units']:
            if unit in statuses:
                records[str(unit)] = statuses[unit] | {'processed': processed[unit]}
                continue
            acc = accumulators.pop(unit)
            decisions(unit, acc.feed(np.empty(0, dtype=np.int64), np.empty(0), final=True))
            records[str(unit)] = {
                'status': 'ready',
                'processed': processed[unit],
                'offset': stream.tell(),
                'duplicates_removed': acc.removed,
                'largest_component': acc.largest_component,
            }
            jitter = acc.jitter
            if jitter is None:
                # Fixed record layout; the owner drops these zero counters.
                observed = expected = np.zeros_like(acc.spikes)
                records[str(unit)].update(
                    jitter_status='unavailable', jitter_message=acc.jitter_message
                )
            else:
                observed, expected = jitter.observed, jitter.expected
                records[str(unit)].update(summary_scalars(observed, expected, jitter.scale))
            for counter in (acc.spikes, acc.violations, observed, expected):
                stream.write(counter.astype('<i8', copy=False).tobytes())
        stream.flush()
        os.fsync(stream.fileno())
    arrays.check()
    arrays.close()
    result = {
        'records': records,
        'sha256': digest_file(path),
        'bytes': path.stat().st_size,
        'usage': process_usage(),
    }
    catalog = path.with_suffix('.json')
    with catalog.open('w') as stream:
        stream.write(json.dumps(result, sort_keys=True))
        stream.flush()
        os.fsync(stream.fileno())
    emit(('final', config['worker'], digest_file(catalog)))


def _ccg(config, receive_task, emit):
    from _phy_preparation.correlograms import (
        CorrelogramGrid,
        PairAccumulator,
        _native,
        _PreparedPairAccumulator,
    )

    arrays = PinnedArrays(config['descriptors'])
    grid = CorrelogramGrid(**config['grid'])
    units = np.asarray(config['units'], dtype=np.int64)
    auto_counts = np.zeros((len(units), grid.n_bins), dtype=np.int64)
    fused = (
        _native is not None
        and hasattr(_native, '_prepare_near')
        and np.array_equal(np.unique(config['pairs']), units)
    )
    raw_class = _PreparedPairAccumulator if fused else PairAccumulator
    raw = raw_class(
        grid,
        config['pairs'],
        batch_size=config['batch_size'],
        max_tail=config['tail_rows'],
        max_bytes=config['memory_bytes'],
        **({'auto_counts': auto_counts, 'near': True} if fused else {}),
    )
    if not fused:
        raw._enable_near()
    # One cumulative dedup table; unit accumulators are views into its rows.
    # Grouping avoids comparing kept spikes from unrelated original units.
    autos = {
        int(unit): PairAccumulator(
            grid,
            [(int(unit), int(unit))],
            counts=auto_counts[index : index + 1],
            batch_size=config['batch_size'],
            max_tail=config['tail_rows'],
            max_bytes=config['memory_bytes'],
        )
        for index, unit in enumerate(units)
        if not fused and int(unit) in config['ready_units']
    }
    empty = np.empty(0, dtype=np.int64)

    def grouped(ticks, labels, seed=False):
        if seed:
            for accumulator in autos.values():
                accumulator.seed_context(empty, empty)
        order = np.argsort(labels, kind='stable')
        sorted_labels = labels[order]
        edges = np.r_[0, np.flatnonzero(np.diff(sorted_labels)) + 1, len(order)]
        for left, right in zip(edges[:-1], edges[1:]):
            if left == right:
                continue
            indices = order[left:right]
            accumulator = autos[int(sorted_labels[left])]
            if seed:
                accumulator.seed_context(ticks[indices], labels[indices])
            else:
                accumulator.feed(ticks[indices], labels[indices])

    def expire(tick):
        held = 0
        for accumulator in autos.values():
            first = np.searchsorted(accumulator.tail_ticks, max(0, tick - grid.max_lag))
            if first:
                accumulator.tail_ticks = accumulator.tail_ticks[first:].copy()
                accumulator.tail_labels = accumulator.tail_labels[first:].copy()
            held += len(accumulator.tail_ticks)
        if held > config['tail_rows']:
            raise ValueError('Grouped dedup lag tails exceed GLOBAL row budget.')

    bitmap = open(config['bitmap'], 'rb', buffering=0)  # noqa: SIM115
    bitmap_signature = signature(os.fstat(bitmap.fileno()))
    bitmap_path_signature = signature(os.stat(config['bitmap']))

    def kept(start, stop, labels):
        bitmap.seek(start // 8)
        bits = bitmap.read((stop + 7) // 8 - start // 8)
        if len(bits) != (stop + 7) // 8 - start // 8:
            raise ValueError('Truncated certified bitmap.')
        flags = np.unpackbits(np.frombuffer(bits, dtype=np.uint8), bitorder='little')
        return flags[start % 8 : start % 8 + stop - start].astype(bool) & np.isin(
            labels, config['ready_units']
        )

    last = -1
    while True:
        task = receive_task()
        if task[0] == 'finish':
            break
        kind, task_id, start, stop = task
        if kind != 'range' or not start < stop or task_id <= last:
            raise ValueError('Repeated or invalid CCG owned range.')
        arrays.check()
        first = int(arrays.read('spike_times.npy', start, start + 1)[0])
        # Inclusive left context, stopping at owned start so future ties never
        # leak into the seed. Binary search reads O(log N) scalar descriptors.
        lo, hi = 0, start
        threshold = max(0, first - grid.max_lag)
        while lo < hi:
            mid = (lo + hi) // 2
            if int(arrays.read('spike_times.npy', mid, mid + 1)[0]) < threshold:
                lo = mid + 1
            else:
                hi = mid
        if start - lo > config['tail_rows']:
            raise ValueError('Exact CCG context exceeds admitted row budget.')
        ticks = arrays.read('spike_times.npy', lo, start).astype(np.int64, copy=False)
        labels = arrays.read('spike_clusters.npy', lo, start)
        mask = kept(lo, start, labels)
        if fused:
            raw.seed_context(ticks, labels, mask)
        else:
            raw.seed_context(ticks, labels)
            grouped(ticks[mask], labels[mask], seed=True)
        previous = first
        digest = hashlib.sha256()
        for a in range(start, stop, config['batch_size']):
            b = min(a + config['batch_size'], stop)
            ticks = arrays.read('spike_times.npy', a, b)
            labels = arrays.read('spike_clusters.npy', a, b)
            if (
                ticks.dtype.kind not in 'iu'
                or int(ticks[0]) < previous
                or int(ticks[-1]) >= config['num_samples']
                or np.any(ticks[1:] < ticks[:-1])
            ):
                raise ValueError('Invalid chronological CCG source.')
            previous = int(ticks[-1])
            mask = kept(a, b, labels)
            if fused:
                raw.feed(ticks, labels, mask)
            else:
                raw.feed(ticks, labels)
                expire(int(ticks[0]))
                grouped(ticks[mask], labels[mask])
                expire(previous)
            digest.update(ticks.tobytes())
            digest.update(labels.tobytes())
        arrays.check()
        last = task_id
        emit(('ack', task_id, stop - start, digest.hexdigest()))
    arrays.check()
    if (
        signature(os.fstat(bitmap.fileno())) != bitmap_signature
        or signature(os.stat(config['bitmap'])) != bitmap_path_signature
    ):
        raise ValueError('Certified bitmap changed during counting.')
    path = Path(config['directory']) / f'ccg-{config["worker"]}.bin'
    with path.open('wb') as stream:
        histogram_bytes = raw.counts.nbytes + auto_counts.nbytes + raw.near_counts.nbytes
        for counts in (raw.counts, auto_counts, raw.near_counts):
            for block in histogram_blocks(counts, histogram_bytes):
                if np.any(block < 0):
                    raise ValueError('Negative CCG counts before publication.')
                stream.write(block.astype('<i8', copy=False).tobytes())
        stream.flush()
        os.fsync(stream.fileno())
    emit(
        (
            'final',
            config['worker'],
            digest_file(path),
            path.stat().st_size,
            {
                'adaptive_splits': raw.adaptive_splits
                + sum(a.adaptive_splits for a in autos.values()),
                'kernel_calls': raw.kernel_calls + sum(a.kernel_calls for a in autos.values()),
                'raw_examined': raw.examined,
                'dedup_examined': (
                    raw.dedup_examined if fused else sum(a.examined for a in autos.values())
                ),
                'fused': fused,
                'smallest_call_rows': raw.smallest_call_rows,
                'usage': process_usage(),
                'source_bytes_read': arrays.bytes_read,
                'qt_imported': any(
                    name.startswith(('PyQt', 'PySide', 'qtpy', 'phy.gui')) for name in sys.modules
                ),
            },
        )
    )
    bitmap.close()
    arrays.close()


def main():
    _bootstrap()
    config = receive(sys.stdin.buffer, 16 * 1024**2)
    receive_task = lambda: receive(sys.stdin.buffer, config['frame_bytes'])
    emit = lambda value: send(sys.stdout.buffer, value)
    if config['phase'] == 'curated':
        from _phy_preparation.curated_counter import count

        count(config, emit)
    elif config['phase'] == 'rp':
        _rp(config, receive_task, emit)
    else:
        _ccg(config, receive_task, emit)


if __name__ == '__main__':
    main()
