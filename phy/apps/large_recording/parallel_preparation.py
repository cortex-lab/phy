"""Coordinator-owned bounded RP decisions and persistent-process CCG preparation.

This module accepts an already constructed LiveSummaryEngine, authenticates the
ordinary source arrays once, and never modifies them. Context lifetime can span
RP publication and CCG preparation. It is intentionally original-partition only.
"""

import hashlib
import json
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
from dataclasses import replace
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Thread
from types import SimpleNamespace

import numpy as np

from .correlograms import PairAccumulator, checked_add
from .preparation_resources import check_cancel, plan_preparation
from .preparation_worker import (
    PinnedArrays,
    digest_file,
    histogram_blocks,
    process_usage,
    receive,
    signature,
)

PACKED = np.dtype([('tick', '<i8'), ('unit', '<i8'), ('amplitude', '<f8'), ('row', '<u8')])
ALGORITHM = 'amplitude-priority-complete-components-round-0.3ms-v1'


class KeepBitmap:
    """One writer, one bounded dirty page, little bit order; padding is zero."""

    def __init__(self, path, rows, page_bytes=65536, cancel=None):
        self.path, self.rows = Path(path), int(rows)
        self.size, self.page_bytes = (self.rows + 7) // 8, int(page_bytes)
        self.stream = self.path.open('w+b', buffering=0)
        self.page, self.offset, self.dirty = None, -1, False
        self.bytes_read, self.bytes_written = 0, self.size
        try:
            block = bytes([255]) * self.page_bytes
            for start in range(0, self.size, self.page_bytes):
                check_cancel(cancel)
                self.stream.write(block[: min(self.page_bytes, self.size - start)])
            if self.rows % 8:
                self.stream.seek(self.size - 1)
                self.stream.write(bytes([(1 << (self.rows % 8)) - 1]))
        except BaseException:
            self.stream.close()
            raise

    def flush(self):
        if self.dirty:
            self.stream.seek(self.offset)
            self.stream.write(self.page.tobytes())
            self.bytes_written += self.page.nbytes
            self.dirty = False

    def remove(self, rows):
        rows = np.asarray(rows)
        if rows.dtype != np.dtype('uint64') or rows.ndim != 1 or len(rows) > 4096:
            raise ValueError('Invalid or oversized bitmap decision frame.')
        if len(rows) and int(rows.max()) >= self.rows:
            raise ValueError('Bitmap decision outside original source rows.')
        for row in rows:
            byte, bit = divmod(int(row), 8)
            offset = byte // self.page_bytes * self.page_bytes
            if offset != self.offset:
                self.flush()
                self.stream.seek(offset)
                raw = self.stream.read(min(self.page_bytes, self.size - offset))
                self.bytes_read += len(raw)
                self.page = np.frombuffer(raw, dtype=np.uint8).copy()
                self.offset = offset
            self.page[byte - offset] &= np.uint8(255 ^ (1 << bit))
            self.dirty = True

    def finish(self, cancel=None):
        self.flush()
        self.stream.flush()
        os.fsync(self.stream.fileno())
        return digest_file(self.path, cancel)

    def close(self):
        self.stream.close()


class _Worker:
    def __init__(self, config, cancel):
        self.cancel, self.input_limit = cancel, config['frame_bytes']
        self.limit = 65536
        env = os.environ.copy()
        for name in (
            'OMP_NUM_THREADS',
            'OPENBLAS_NUM_THREADS',
            'MKL_NUM_THREADS',
            'NUMEXPR_NUM_THREADS',
            'VECLIB_MAXIMUM_THREADS',
        ):
            env[name] = '1'
        self.process = subprocess.Popen(
            [sys.executable, str(Path(__file__).with_name('preparation_worker.py'))],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            bufsize=0,
        )
        # Dedicated transport threads do no numeric work. One bounded frame per
        # direction provides backpressure and portable pipe cancellation on
        # Windows as well as POSIX, without importing a GUI in spawned children.
        self.outgoing, self.incoming = Queue(maxsize=1), Queue(maxsize=1)
        self.stopped = Event()
        self.reader = Thread(target=self._read, daemon=True)
        self.writer = Thread(target=self._write, daemon=True)
        self.reader.start()
        self.writer.start()
        try:
            self.send(config)
        except BaseException:
            self.close()
            raise

    def _put(self, queue, value):
        while not self.stopped.is_set():
            try:
                queue.put(value, timeout=0.1)
                return
            except Full:
                continue

    def _read(self):
        try:
            while not self.stopped.is_set():
                value = receive(self.process.stdout, self.limit)
                self._put(self.incoming, value)
        except BaseException as error:
            self._put(self.incoming, error)

    def _write(self):
        while not self.stopped.is_set():
            try:
                raw, completed, errors = self.outgoing.get(timeout=0.1)
            except Empty:
                continue
            try:
                data = memoryview(raw)
                while data:
                    count = self.process.stdin.write(data)
                    if not count:
                        raise EOFError('Preparation worker disconnected.')
                    data = data[count:]
            except BaseException as error:
                errors.append(error)
            finally:
                completed.set()

    def send(self, value):
        import struct

        check_cancel(self.cancel)
        raw = pickle.dumps(value, protocol=5)
        limit = 16 * 1024**2 if isinstance(value, dict) else self.input_limit
        if len(raw) > limit:
            raise ValueError('Preparation descriptor exceeds admitted transport bytes.')
        completed, errors = Event(), []
        self._put(self.outgoing, (struct.pack('<Q', len(raw)) + raw, completed, errors))
        while not completed.wait(0.1):
            check_cancel(self.cancel)
            if self.process.poll() is not None:
                raise RuntimeError('Preparation worker died; whole job aborted.')
        if errors:
            raise RuntimeError('Preparation worker input failed; whole job aborted.') from errors[
                0
            ]

    def receive(self):
        while True:
            check_cancel(self.cancel)
            try:
                result = self.incoming.get(timeout=0.1)
            except Empty:
                continue
            if isinstance(result, BaseException):
                if self.process.poll() is None:
                    self.process.terminate()
                    self.process.wait(timeout=2)
                message = self.process.stderr.read(8192).decode(errors='replace')
                raise RuntimeError(
                    f'Preparation worker failed; job aborted: {message}'
                ) from result
            return result

    def close(self):
        self.stopped.set()
        process = self.process
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        for thread in (self.reader, self.writer):
            thread.join(timeout=2)
        for stream in (process.stdin, process.stdout, process.stderr):
            stream.close()


class PreparationContext:
    """One total plan, authentication and temporary lifecycle for RP and CCG.

    Owner hook: ``with PreparationContext(source, pairs, grid, workers=...) as c``;
    ``c.prepare_decisions(bitmap=True)``; ``c.counters()`` yields the existing
    refractory_store builder's (unit, result) protocol. Then ``c.count()`` returns
    raw/autos/unavailable for the existing CCG publisher. No publication here.
    Counter files are released before CCG allocation; an RP artifact is separate
    from the temporary certified decisions and cannot substitute for them.
    """

    def __init__(
        self,
        source,
        pairs=(),
        grid=None,
        *,
        workers=1,
        memory_bytes=536870912,
        temp_bytes=2 * 1024**3,
        batch_size=100000,
        component_rows=None,
        tail_rows=None,
        bitmap=True,
        task_rows=5000000,
        temporary_parent=None,
        cancel=None,
        progress=None,
        geometry=None,
        rp_memory_bytes=None,
    ):
        self.geometry = geometry
        self.source, self.pairs, self.grid = source, pairs, grid
        self.cancel, self.progress = cancel, progress
        self.task_rows, self.want_bitmap = int(task_rows), bool(bitmap)
        self.plan = plan_preparation(
            source.manifest,
            pairs,
            grid,
            workers=workers,
            memory_bytes=memory_bytes,
            temp_bytes=temp_bytes,
            batch_size=batch_size,
            component_rows=component_rows,
            tail_rows=tail_rows,
            bitmap=bitmap,
            task_rows=task_rows,
            resident_bytes=sum(
                getattr(source, name, np.empty(0)).nbytes for name in ('edges', 'exposure')
            ),
        )
        self.rp_batch_size = self.plan.batch_size
        self.rp_component_rows = self.plan.component_rows
        if rp_memory_bytes is not None:
            from .preparation_resources import graph_resident_bytes
            from .refractory_resources import plan_parallel_refractory_summaries

            rp = plan_parallel_refractory_summaries(
                source.manifest,
                workers=workers,
                memory_bytes=rp_memory_bytes,
                temp_bytes=temp_bytes,
                batch_size=batch_size,
                bitmap=bitmap,
                resident_bytes=sum(
                    getattr(source, name, np.empty(0)).nbytes for name in ('edges', 'exposure')
                )
                + graph_resident_bytes(pairs),
            )
            self.rp_batch_size, self.rp_component_rows = rp.batch_size, rp.component_rows
            self.plan = replace(self.plan, rp_peak=rp.rp_peak)
        self.memory_bytes = memory_bytes
        self.temporary_parent = temporary_parent
        self.directory, self.arrays, self.bitmap = None, None, None
        self.workers, self.catalogs, self.statuses = [], [], {}
        self.certified = None
        self.failed = False
        self.counted = False
        self.stats = {
            'execution_plan': self.plan.dictionary(),
            'ranges': 0,
            'worker_result_files': 0,
            'max_inflight_ranges': 0,
        }

    def __enter__(self):
        if self.progress:
            self.progress(
                f'Preparation plan: {self.plan.dictionary()}',
                0,
                self.source.manifest['num_spikes'],
            )
        check_cancel(self.cancel)
        parent = self.temporary_parent or self.source.path / '.phy'
        Path(parent).mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(parent).free < self.plan.temp_bytes:
            raise ValueError(
                f'Preparation needs {self.plan.temp_bytes} free temporary disk bytes.'
            )
        self.directory = Path(tempfile.mkdtemp(prefix='.compute-', dir=parent))
        return self

    def close(self):
        self._stop_workers()
        if self.bitmap:
            self.bitmap.close()
            self.bitmap = None
        if self.arrays:
            self.arrays.close()
            self.arrays = None
        if self.directory:
            shutil.rmtree(self.directory)
            self.directory = None

    def __exit__(self, *exc):
        self.close()

    def _stop_workers(self):
        for worker in self.workers:
            worker.close()
        self.workers.clear()

    def _authenticate(self):
        if self.arrays:
            self.arrays.check()
            self.source._unchanged()
            return
        names = {'spike_times.npy', 'spike_clusters.npy'}
        if 'amplitudes.npy' in self.source.manifest['source_array_inventory']:
            names.add('amplitudes.npy')
        self.source._open(names, self.cancel, self.progress)
        rows = self.source.manifest['num_spikes']
        self.descriptors = {}
        for name in names:
            array, handle = self.source.arrays[name], self.source.handles[name]
            allowed = 'fiuc' if name == 'amplitudes.npy' else 'iu'
            if array.size != rows or array.dtype.kind not in allowed:
                raise ValueError('Preparation requires scalar ordinary source arrays.')
            self.descriptors[name] = {
                'path': str(Path(handle.name).resolve()),
                'signature': signature(os.fstat(handle.fileno())),
                'path_signature': signature(os.stat(handle.name)),
                'dtype': array.dtype.str,
                'offset': int(array.offset),
                'rows': rows,
            }
        self.arrays = PinnedArrays(self.descriptors)

    def _config(self, phase, worker, **extra):
        return {
            'phase': phase,
            'worker': worker,
            'directory': str(self.directory),
            'frame_bytes': max(65536, self.plan.batch_size * PACKED.itemsize + 65536),
            'batch_size': self.plan.batch_size,
            'descriptors': self.descriptors,
            **extra,
        }

    def _binding(self):
        m = self.source.manifest
        return json.loads(
            json.dumps(
                {
                    'rows': m['num_spikes'],
                    'source': m['source'],
                    'partition': list(zip(m['unit_ids'], m['counts'])),
                    'amplitudes': m['source_array_inventory'].get('amplitudes.npy'),
                    'algorithm': ALGORITHM,
                    'radius': round(0.0003 * m['sample_rate']),
                    'row_order': 'original-global-row-uint64',
                    'bit_order': 'little',
                }
            )
        )

    def prepare_decisions(self, *, bitmap=None):
        if self.failed:
            raise ValueError('Preparation context invalid after previous failure.')
        requested = self.want_bitmap if bitmap is None else bitmap
        if requested and not self.want_bitmap:
            raise ValueError('Bitmap was not reserved by preparation preflight.')
        if self.certified:
            self.check_certificate()
            if requested and not self.certified['bitmap']:
                raise ValueError('Existing RP decisions have no bitmap; use a bitmap context.')
            return self.certified
        if self.directory is None:
            raise ValueError('Enter preparation context before work.')
        try:
            return self._decisions(requested)
        except BaseException:
            self.failed = True
            self._stop_workers()
            raise

    def _decisions(self, bitmap):
        self._authenticate()
        m, p = self.source.manifest, self.plan
        units = sorted(map(int, m['unit_ids']))
        counts = dict(zip(map(int, m['unit_ids']), map(int, m['counts'])))
        groups, loads = [[] for _ in range(p.workers)], [0] * p.workers
        for unit in sorted(units, key=lambda u: (-counts[u], u)):
            owner = min(range(p.workers), key=lambda w: (loads[w], w))
            groups[owner].append(unit)
            loads[owner] += counts[unit]
        ownership = {u: w for w, group in enumerate(groups) for u in group}
        component_per_unit = max(1, self.rp_component_rows // max(1, len(units)))
        minimal_manifest = {k: m[k] for k in ('sample_rate', 'num_samples', 'valid_intervals')}
        from .refractory import RefractoryGeometry

        geometry = self.geometry or RefractoryGeometry(
            m['sample_rate'], m['num_samples'], m['valid_intervals']
        )
        geometry_data = {
            name: getattr(geometry, name)
            for name in (
                'fs',
                'num_samples',
                'valid_intervals',
                'radius',
                'tr',
                'bin_samples',
                'n_bins',
                'recorded',
            )
        }

        if bitmap:
            self.bitmap = KeepBitmap(
                self.directory / 'keep.bin',
                m['num_spikes'],
                min(65536, p.cache_bytes),
                self.cancel,
            )
        for w, group in enumerate(groups):
            self.workers.append(
                _Worker(
                    self._config(
                        'rp',
                        w,
                        manifest=minimal_manifest,
                        geometry=geometry_data,
                        units=sorted(group),
                        component_per_unit=component_per_unit,
                        emit_decisions=bool(bitmap),
                        batch_size=self.rp_batch_size,
                        frame_bytes=max(65536, self.rp_batch_size * PACKED.itemsize + 65536),
                    ),
                    self.cancel,
                )
            )
        previous, covered = -1, 0
        sent, acknowledged = [0] * p.workers, [0] * p.workers

        def consume(w, final=False):
            while True:
                result = self.workers[w].receive()
                if result[0] == 'decisions':
                    _, unit, rows = result
                    if ownership.get(unit) != w:
                        raise ValueError('Decision returned by wrong unit owner.')
                    if self.bitmap:
                        self.bitmap.remove(rows)
                elif result[0] == ('final' if final else 'ack'):
                    return result
                else:
                    raise ValueError('Missing or repeated preparation acknowledgement.')

        for batch_id, start in enumerate(range(0, m['num_spikes'], self.rp_batch_size)):
            check_cancel(self.cancel)
            if start != covered:
                raise ValueError('Noncontiguous preparation producer coverage.')
            stop = min(start + self.rp_batch_size, m['num_spikes'])
            ticks = self.arrays.read('spike_times.npy', start, stop)
            labels = self.arrays.read('spike_clusters.npy', start, stop)
            if (
                ticks.dtype.kind not in 'iu'
                or labels.dtype.kind not in 'iu'
                or int(ticks[0]) < max(0, previous)
                or int(ticks[-1]) >= m['num_samples']
                or int(ticks[-1]) > np.iinfo(np.int64).max
                or np.any(ticks[1:] < ticks[:-1])
            ):
                raise ValueError('Invalid chronological original source rows.')
            previous = int(ticks[-1])
            packed = np.empty(stop - start, dtype=PACKED)
            packed['tick'], packed['unit'] = ticks, labels
            packed['row'] = np.arange(start, stop, dtype=np.uint64)
            packed['amplitude'] = (
                self.arrays.read('amplitudes.npy', start, stop)
                if 'amplitudes.npy' in self.descriptors
                and np.dtype(self.descriptors['amplitudes.npy']['dtype']).kind in 'fiu'
                else np.nan
            )
            # Group once by OWNER. At most one packed input per owner per feed.
            dense = np.searchsorted(units, labels)
            sorted_units = np.asarray(units)
            if np.any(dense >= len(units)) or not np.array_equal(sorted_units[dense], labels):
                raise ValueError('Source assignments outside original unit partition.')
            owners = np.asarray([ownership[u] for u in units], dtype=np.int64)[dense]
            order = np.argsort(owners, kind='stable')
            sorted_owners = owners[order]
            active = []
            for w in range(p.workers):
                a, b = np.searchsorted(sorted_owners, [w, w + 1])
                if a == b:
                    continue
                selected = packed[order[a:b]]
                self.workers[w].send(('batch', batch_id, selected))
                sent[w] += len(selected)
                active.append((w, len(selected)))
            for w, count in active:
                result = consume(w)
                if result != ('ack', batch_id, count):
                    raise ValueError('Invalid RP owner acknowledgement.')
                acknowledged[w] += count
            covered = stop
            if self.progress:
                self.progress('preparing complete RP/dedup decisions', stop, m['num_spikes'])
        if covered != m['num_spikes'] or sent != acknowledged:
            raise ValueError('Incomplete producer/owner coverage.')
        for worker in self.workers:
            worker.send(('finish',))
        seen = set()
        for w in range(p.workers):
            final = consume(w, final=True)
            catalog = self.directory / f'rp-{w}.json'
            if final[1] != w or catalog.stat().st_size > 65536 + len(groups[w]) * 2048:
                raise ValueError('Invalid RP worker finalization.')
            if digest_file(catalog, self.cancel) != final[2]:
                raise ValueError('RP final catalog hash mismatch.')
            item = json.loads(catalog.read_text())
            data = self.directory / f'rp-{w}.bin'
            if (
                data.stat().st_size != item['bytes']
                or digest_file(data, self.cancel) != item['sha256']
            ):
                raise ValueError('RP final output hash mismatch.')
            for text, record in item['records'].items():
                unit = int(text)
                if unit in seen or ownership.get(unit) != w or record['processed'] != counts[unit]:
                    raise ValueError('Incomplete or repeated unit finalization/count.')
                seen.add(unit)
                self.statuses[unit] = {k: v for k, v in record.items() if k != 'offset'}
            self.catalogs.append(item)
        if seen != set(units):
            raise ValueError('Missing unit finalization, including empty/unavailable units.')
        self._stop_workers()
        self.arrays.check()
        self.source._unchanged()
        bitmap_hash = self.bitmap.finish(self.cancel) if self.bitmap else None
        self.certified = {
            'binding': self._binding(),
            'statuses': self.statuses.copy(),
            'bitmap': bitmap_hash,
            'coverage': [0, covered],
        }
        self.header_path = self.directory / 'keep.json'
        with self.header_path.open('w') as stream:
            stream.write(json.dumps(self.certified, sort_keys=True))
            stream.flush()
            os.fsync(stream.fileno())
        self.header_hash = digest_file(self.header_path, self.cancel)
        self.stats['producer_rows'] = covered
        self.stats['producer_bytes_read'] = self.arrays.bytes_read
        self.stats['bitmap_page_io'] = (
            {'read': self.bitmap.bytes_read, 'written': self.bitmap.bytes_written}
            if self.bitmap
            else None
        )
        self.stats['transport_queue_frames_per_direction'] = 1
        self.stats['decision_frame_bytes'] = 65536
        self.stats['input_frame_bytes'] = max(65536, p.batch_size * PACKED.itemsize + 65536)
        self.stats['rp_workers'] = [item['usage'] for item in self.catalogs]
        return self.certified

    def check_certificate(self, expression=None):
        if expression is not None:
            # Edited memberships, including unions of original units, MUST use
            # a new complete resolver; this bitmap cannot be filtered for them.
            if expression.get('kind') != 'source' or expression.get('unit') not in self.statuses:
                raise ValueError('Bitmap belongs only to the original source partition.')
        if (
            self.failed
            or not self.certified
            or self.certified['binding'] != self._binding()
            or digest_file(self.header_path, self.cancel) != self.header_hash
            or hashlib.sha256(json.dumps(self.certified, sort_keys=True).encode()).hexdigest()
            != self.header_hash
        ):
            raise ValueError('Preparation decision certificate changed or incomplete.')
        if self.bitmap and digest_file(self.bitmap.path, self.cancel) != self.certified['bitmap']:
            raise ValueError('Certified keep bitmap hash mismatch.')
        self.arrays.check()
        self.source._unchanged()

    def counters(self):
        """Existing RP publisher protocol, consumed before count releases files."""
        self.prepare_decisions()
        self.check_certificate()
        m = self.source.manifest
        bins = (m['num_samples'] + round(1800 * m['sample_rate']) - 1) // round(
            1800 * m['sample_rate']
        )
        for w, catalog in enumerate(self.catalogs):
            path = self.directory / f'rp-{w}.bin'
            if not path.exists():
                raise ValueError('RP buffers released by CCG phase; consume counters first.')
            if digest_file(path, self.cancel) != catalog['sha256']:
                raise ValueError('RP counters changed before consumption.')
            for text, record in catalog['records'].items():
                check_cancel(self.cancel)
                result = {k: v for k, v in record.items() if k not in ('offset', 'processed')}
                if record['status'] == 'ready':
                    # Do not suspend this generator while the temporary counter
                    # file is open. The publisher may fail while serializing the
                    # yielded arrays and retain its traceback; Windows then keeps
                    # the file locked and cannot remove the preparation directory.
                    with path.open('rb') as stream:
                        stream.seek(record['offset'])
                        raw = stream.read(bins * 32)
                    if len(raw) != bins * 32:
                        raise ValueError('Truncated RP counters.')
                    values = np.frombuffer(raw, dtype='<i8').reshape(4, bins)
                    if np.any(values < 0):
                        raise ValueError('Negative RP counters.')
                    result.update(spikes=values[0], violations=values[1])
                    if record.get('jitter_status') != 'unavailable':
                        result.update(jitter_observed=values[2], jitter_expected=values[3])
                yield int(text), result
        self.source._unchanged()

    def count(self):
        """Dynamic coarse tasks; one cumulative histogram/result per worker."""
        if self.counted:
            raise ValueError('CCG context already counted; cumulative ranges are never retried.')
        if self.grid is None or not self.want_bitmap:
            raise ValueError('CCG grid and bitmap must be reserved in preflight.')
        self.prepare_decisions(bitmap=True)
        self.check_certificate()
        try:
            result = self._count()
            self.counted = True
            return result
        except BaseException:
            self.failed = True
            raise
        finally:
            self._stop_workers()

    def _count(self):
        m, p = self.source.manifest, self.plan
        units = sorted(map(int, m['unit_ids']))
        ready = [u for u in units if self.statuses[u]['status'] == 'ready']
        for w in range(p.workers):
            # No RP counters/component state overlaps CCG allocations.
            (self.directory / f'rp-{w}.bin').unlink()
            (self.directory / f'rp-{w}.json').unlink()
        for w in range(p.workers):
            config = self._config(
                'ccg',
                w,
                grid={
                    k: getattr(self.grid, k) for k in ('sample_rate', 'bin_size', 'window_size')
                },
                pairs=np.asarray(self.pairs),
                units=units,
                ready_units=ready,
                tail_rows=p.tail_rows,
                memory_bytes=self.memory_bytes,
                num_samples=m['num_samples'],
                bitmap=str(self.bitmap.path),
            )
            self.workers.append(_Worker(config, self.cancel))
        ledger = []
        active, next_start = {}, 0

        def assign(w):
            nonlocal next_start
            if next_start == m['num_spikes']:
                return False
            stop = min(next_start + self.task_rows, m['num_spikes'])
            task_id = len(ledger)
            ledger.append((next_start, stop, w, False))
            active[w] = task_id
            self.workers[w].send(('range', task_id, next_start, stop))
            next_start = stop
            self.stats['max_inflight_ranges'] = max(self.stats['max_inflight_ranges'], len(active))
            return True

        for w in range(p.workers):
            assign(w)
        while active:
            check_cancel(self.cancel)
            # No unbounded future/result collection: each owner has one range
            # and a one-frame transport queue. Event wait keeps cancellation
            # responsive while readers block on platform-independent pipes.
            if not any(not self.workers[w].incoming.empty() for w in active):
                for w in active:
                    if self.workers[w].process.poll() is not None:
                        raise RuntimeError('CCG worker died; ambiguous range is never retried.')
                check_cancel(self.cancel)
                self.workers[next(iter(active))].stopped.wait(0.01)
                continue
            for w in list(active):
                worker = self.workers[w]
                if worker.incoming.empty():
                    continue
                result = worker.receive()
                task_id = active.pop(w)
                start, stop, owner, done = ledger[task_id]
                if (
                    done
                    or owner != w
                    or result[0:3] != ('ack', task_id, stop - start)
                    or len(result[3]) != 64
                ):
                    raise ValueError('Missing/repeated CCG range acknowledgement.')
                ledger[task_id] = (start, stop, owner, True)
                assign(w)
        if next_start != m['num_spikes'] or any(not item[3] for item in ledger):
            raise ValueError('Incomplete CCG ownership ledger.')
        for worker in self.workers:
            worker.send(('finish',))
        # Final files and small receipts survive worker exit; histogram memory
        # does not. Reap every child before allocating the parent reducer.
        finals = []
        for w, worker in enumerate(self.workers):
            final = worker.receive()
            path = self.directory / f'ccg-{w}.bin'
            if (
                final[0:2] != ('final', w)
                or final[3] != p.histogram_bytes
                or path.stat().st_size != p.histogram_bytes
            ):
                raise ValueError('CCG final result size/hash mismatch.')
            finals.append(final)
        self._stop_workers()
        raw = PairAccumulator(
            self.grid, self.pairs, batch_size=1, max_tail=1, max_bytes=self.memory_bytes
        )
        autos = PairAccumulator(
            self.grid,
            [(u, u) for u in units],
            batch_size=1,
            max_tail=1,
            max_bytes=self.memory_bytes,
        )
        near = np.zeros((len(raw.pairs), self.grid.near_bins), dtype=np.int64)
        for w, final in enumerate(finals):
            path = self.directory / f'ccg-{w}.bin'
            digest = hashlib.sha256()
            with path.open('rb') as stream:
                for counts in (raw.counts, autos.counts, near):
                    for block in histogram_blocks(counts, p.histogram_bytes):
                        check_cancel(self.cancel)
                        payload = stream.read(block.nbytes)
                        digest.update(payload)
                        if len(payload) != block.nbytes:
                            raise ValueError('Invalid final worker histogram.')
                        values = np.frombuffer(payload, dtype='<i8')
                        if np.any(values < 0):
                            raise ValueError('Invalid final worker histogram.')
                        checked_add(block, values.reshape(block.shape))
            if digest.hexdigest() != final[2]:
                raise ValueError('CCG final result hash mismatch; discard reduction.')
            self.stats.setdefault('workers', []).append(final[4])
            path.unlink()
        self.stats.update(
            ranges=len(ledger),
            worker_result_files=p.workers,
            worker_result_bytes=p.workers * p.histogram_bytes,
            coordinator_usage=process_usage(),
            usage_measurement='phase-end snapshots; interpreter baseline included',
        )
        self.check_certificate()
        # Expose lightweight per-unit views using the publisher's existing API.
        views = {u: SimpleNamespace(pair=lambda a, b, u=u: autos.pair(u, u)) for u in ready}
        return SimpleNamespace(
            raw=raw,
            near_counts=near,
            autos=views,
            unavailable={
                u: self.statuses[u].get('message', 'Unavailable amplitudes')
                for u in units
                if u not in ready
            },
            stats=self.stats,
        )


def prepare_refractory_counters(
    source,
    plan=None,
    geometry=None,
    cancel=None,
    progress=None,
    *,
    workers=1,
    context=None,
    memory_bytes=67108864,
    temp_bytes=67108864,
    batch_size=100000,
):
    """Exact owner hook for refractory_store._prepare_counters (no publication).

    Pass the builder's existing plan/geometry positionally, or a context already
    admitted for both phases. The owner must use the SAME source object for the
    entire shared preparation. The context owns all authentication and checks.
    The RP artifact estimator remains authoritative for published disk bytes.
    """
    if context is not None:
        if context.source is not source or context.plan.workers != workers:
            raise ValueError('RP preparation context/source/worker mismatch.')
        yield from context.counters()
        return
    from .refractory_resources import plan_parallel_refractory_summaries

    if plan is not None:
        batch_size = min(batch_size, plan.batch_size)
    resident = sum(getattr(source, name, np.empty(0)).nbytes for name in ('edges', 'exposure'))
    preparation = plan_parallel_refractory_summaries(
        source.manifest,
        workers=workers,
        memory_bytes=memory_bytes,
        temp_bytes=temp_bytes,
        batch_size=batch_size,
        resident_bytes=resident,
    )
    with PreparationContext(
        source,
        workers=workers,
        memory_bytes=memory_bytes,
        temp_bytes=temp_bytes,
        batch_size=preparation.batch_size,
        bitmap=False,
        geometry=geometry,
        cancel=cancel,
        progress=progress,
    ) as owned:
        yield from owned.counters()
