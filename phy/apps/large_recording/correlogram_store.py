"""Optional atomic, record-authenticated original full-recording histograms."""

import hashlib
import json
import os
import shutil
import tempfile
from contextlib import ExitStack, nullcontext
from itertools import combinations
from pathlib import Path

import numpy as np

from .correlogram_engine import leaf_units
from .correlogram_graph import build_pair_graph
from .correlograms import CorrelogramGrid, merge_raw_acg
from .live_summaries import LiveSummaryEngine, _check_cancel, _signature
from .parallel_preparation import PreparationContext
from .preparation_resources import plan_preparation
from .source import hash_json, publish_directory
from .summary_store import StoreIntegrityError, _atomic_json, _attachment_lock

REFERENCE = 'correlograms.json'
DEFAULT_MAX_BYTES = 2 * 1024**3
DEFAULT_MEMORY_BYTES = 512 * 1024**2


def binding(source, grid):
    m = source.manifest
    return {
        'version': 1,
        'source': m['source']['identity'],
        'revision': m['source']['revision'],
        'grid': grid.binding,
        'num_samples': m['num_samples'],
        'intervals': m['valid_intervals'],
        'dedup': 'amplitude-priority-complete-components-round-0.3ms-v1',
        'exclusion': {'auto': False, 'cross': False},
        'dtype': '<i8',
    }


def plan_correlograms(
    source,
    pairs,
    grid=None,
    max_bytes=DEFAULT_MAX_BYTES,
    disk_bytes=None,
    memory_bytes=DEFAULT_MEMORY_BYTES,
    max_pairs=100000,
    batch_size=100000,
    workers=1,
    temp_bytes=DEFAULT_MAX_BYTES,
):
    """Admission before histogram allocation; graph includes all original autos."""
    grid = grid or CorrelogramGrid(source.manifest['sample_rate'])
    if min(max_bytes, memory_bytes, max_pairs, batch_size) <= 0:
        raise ValueError('Positive correlogram budgets required.')
    if len(pairs) > max_pairs:
        raise ValueError('Correlogram pair budget exceeded.')
    units = source.manifest['unit_ids']
    size = (len(pairs) + len(units)) * grid.n_bins * 8
    size += (len(pairs) + len(units)) * 512 + 65536
    size += workers * 2048 + 4 * len(json.dumps(binding(source, grid)).encode())
    if size > max_bytes or (disk_bytes is not None and size > disk_bytes):
        raise ValueError('Correlogram attachment exceeds disk/artifact budget.')
    preparation = plan_preparation(
        source.manifest,
        pairs,
        grid,
        workers=workers,
        memory_bytes=memory_bytes,
        temp_bytes=temp_bytes,
        batch_size=batch_size,
        resident_bytes=sum(
            getattr(source, name, np.empty(0)).nbytes for name in ('edges', 'exposure')
        ),
    )
    return {
        'artifact_bytes': size,
        'fixed_bytes': preparation.histogram_bytes,
        'memory_bytes': memory_bytes,
        'pairs': len(pairs),
        **preparation.dictionary(),
    }


def estimate_correlogram_store(
    package_path,
    source_dir=None,
    *,
    max_bytes=DEFAULT_MAX_BYTES,
    disk_bytes=None,
    max_pairs=100000,
    memory_bytes=DEFAULT_MEMORY_BYTES,
    batch_size=100000,
    neighbors=50,
    workers=1,
    temp_bytes=DEFAULT_MAX_BYTES,
    context=None,
    cancel=None,
    progress=None,
):
    """Plan the exact bounded graph without opening original spike arrays.

    Intended for explicit prepare/CLI cost reporting before counting. The
    builder repeats admission against its own current graph and source binding.
    """
    with (
        nullcontext(context.source)
        if context
        else LiveSummaryEngine(
            package_path, source_dir=source_dir, batch_size=batch_size, max_bytes=memory_bytes
        )
    ) as source:
        pairs, _ = build_pair_graph(
            package_path,
            neighbors=neighbors,
            max_pairs=max_pairs,
            cancel=cancel,
            progress=progress,
        )
        return plan_correlograms(
            source,
            pairs,
            max_bytes=max_bytes,
            disk_bytes=disk_bytes,
            max_pairs=max_pairs,
            memory_bytes=memory_bytes,
            batch_size=batch_size,
            workers=workers,
            temp_bytes=temp_bytes,
        )


def build_correlogram_store(
    package_path,
    source_dir=None,
    *,
    max_bytes=DEFAULT_MAX_BYTES,
    disk_bytes=None,
    max_pairs=100000,
    memory_bytes=DEFAULT_MEMORY_BYTES,
    batch_size=100000,
    neighbors=50,
    workers=1,
    temp_bytes=DEFAULT_MAX_BYTES,
    context=None,
    cancel=None,
    progress=None,
):
    """Explicit optional preparation; refuses rather than dropping graph edges.

    Unit owners finalize complete decisions, then persistent CCG workers count
    disjoint later-row ranges with inclusive seeded left context.
    No filtered rows become persistent membership. Cancellation never publishes
    a reference or partial trusted directory. Existing attachments are immutable.
    """
    path = Path(package_path)
    parent = path / '.phy'
    output = parent / 'correlogram-store'
    reference = parent / REFERENCE
    _check_cancel(cancel)
    lock = parent / 'correlogram-build'
    lock.mkdir(parents=True, exist_ok=True)
    with _attachment_lock(lock, lambda: _check_cancel(cancel)):
        if output.exists() or reference.exists():
            raise ValueError('Correlogram attachment already exists.')
        with ExitStack() as stack:
            source = stack.enter_context(
                nullcontext(context.source)
                if context
                else LiveSummaryEngine(
                    path, source_dir=source_dir, batch_size=batch_size, max_bytes=memory_bytes
                )
            )
            if source.path.resolve() != path.resolve():
                raise ValueError('Preparation context belongs to a different package.')
            pairs, provenance = build_pair_graph(
                path, neighbors=neighbors, max_pairs=max_pairs, cancel=cancel, progress=progress
            )
            grid = CorrelogramGrid(source.manifest['sample_rate'])
            plan = plan_correlograms(
                source,
                pairs,
                grid,
                max_bytes,
                disk_bytes,
                memory_bytes,
                max_pairs,
                batch_size,
                workers=workers,
                temp_bytes=temp_bytes,
            )
            parent.mkdir(parents=True, exist_ok=True)
            if shutil.disk_usage(parent).free < plan['artifact_bytes'] + plan['temp_bytes']:
                raise ValueError('Insufficient disk space for correlogram attachment.')
            if context is None:
                context = stack.enter_context(
                    PreparationContext(
                        source,
                        pairs,
                        grid,
                        workers=workers,
                        memory_bytes=memory_bytes,
                        temp_bytes=temp_bytes,
                        batch_size=batch_size,
                        temporary_parent=parent,
                        cancel=cancel,
                        progress=progress,
                    )
                )
            elif (
                context.grid is None
                or context.grid.binding != grid.binding
                or context.plan.workers != workers
                or context.plan.memory_bytes > memory_bytes
                or context.plan.temp_bytes > temp_bytes
                or not np.array_equal(np.asarray(context.pairs), np.asarray(pairs))
            ):
                raise ValueError('Preparation context does not match CCG execution plan.')
            state = context.count()
            source._unchanged()
            staged = Path(tempfile.mkdtemp(prefix='.correlograms-', dir=parent))
            published = False
            try:
                records = {}
                with (staged / 'data.bin').open('wb') as stream:

                    def write(key, counts):
                        _check_cancel(cancel)
                        raw = np.asarray(counts, dtype='<i8').tobytes()
                        records[key] = {
                            'offset': stream.tell(),
                            'sha256': hashlib.sha256(raw).hexdigest(),
                        }
                        stream.write(raw)

                    for pair in state.raw.pairs:
                        a, b = map(int, pair)
                        write(f'raw:{a}:{b}', state.raw.pair(a, b))
                    for unit, acc in state.autos.items():
                        write(f'dedup:{unit}', acc.pair(unit, unit))
                    stream.flush()
                    os.fsync(stream.fileno())
                index = {
                    'binding': binding(source, grid),
                    'graph': provenance,
                    'records': records,
                    'unavailable': state.unavailable,
                    'payload_bytes': (staged / 'data.bin').stat().st_size,
                    'plan': plan,
                    'execution': state.stats,
                }
                catalog_bytes = len(json.dumps(index, sort_keys=True).encode())
                if index['payload_bytes'] + catalog_bytes > plan['artifact_bytes']:
                    raise ValueError('Correlogram payload/catalog exceeds admitted disk budget.')
                _atomic_json(staged / 'index.json', index)
                source._unchanged()
                _check_cancel(cancel)
                publish_directory(staged, output)
                published = True
                # Cancellation after rename removes the unreferenced complete artifact.
                _check_cancel(cancel)
                _atomic_json(reference, {'path': output.name, 'index_sha256': hash_json(index)})
            except BaseException:
                if published and not reference.exists():
                    shutil.rmtree(output)
                raise
            finally:
                if staged.exists():
                    shutil.rmtree(staged)
    return output


class CorrelogramStore:
    """Read only consumed records; validate binding and signatures at delivery."""

    @classmethod
    def optional(cls, source, grid):
        if not (source.path / '.phy' / REFERENCE).exists():
            return None
        return cls(source, grid)

    def __init__(self, source, grid):
        self.reference = source.path / '.phy' / REFERENCE
        if self.reference.stat().st_size > 65536:
            raise StoreIntegrityError('Oversized correlogram reference.')
        self.reference_bytes = self.reference.read_bytes()
        if len(self.reference_bytes) > 65536:
            raise StoreIntegrityError('Oversized correlogram reference.')
        ref = json.loads(self.reference_bytes)
        if ref['path'] != 'correlogram-store':
            raise StoreIntegrityError('Invalid correlogram attachment path.')
        self.path = self.reference.parent / ref['path']
        if (self.path / 'index.json').stat().st_size > 64 * 1024**2:
            raise StoreIntegrityError('Correlogram catalog exceeds limit.')
        self.index_bytes = (self.path / 'index.json').read_bytes()
        index = json.loads(self.index_bytes)
        if hash_json(index) != ref['index_sha256']:
            raise StoreIntegrityError('Correlogram index checksum mismatch.')
        self.index, self.grid = index, grid
        # A different requested grid is demand work, not a corrupt attachment.
        stored_grid = CorrelogramGrid(
            **{k: index['binding']['grid'][k] for k in ('sample_rate', 'bin_size', 'window_size')}
        )
        if index['binding'] != binding(source, stored_grid):
            raise StoreIntegrityError('Correlogram source/scientific binding mismatch.')
        self.matching_grid = grid.binding == stored_grid.binding
        self.record_bytes = stored_grid.n_bins * 8
        self.stream = (self.path / 'data.bin').open('rb')
        self.signature = _signature(os.fstat(self.stream.fileno()))
        if self.signature[2] != index['payload_bytes']:
            self.close()
            raise StoreIntegrityError('Correlogram payload size mismatch.')
        self.stamp = hash_json({'reference': ref, 'signature': self.signature})

    def check(self):
        if (
            self.reference.read_bytes() != self.reference_bytes
            or (self.path / 'index.json').read_bytes() != self.index_bytes
            or _signature(os.fstat(self.stream.fileno())) != self.signature
            or _signature((self.path / 'data.bin').stat()) != self.signature
        ):
            raise StoreIntegrityError('Correlogram attachment changed before publication.')

    def close(self):
        self.stream.close()

    def record(self, key, cancel=None):
        _check_cancel(cancel)
        item = self.index['records'].get(key)
        if item is None:
            return None
        offset = item['offset']
        if (
            not isinstance(offset, int)
            or offset < 0
            or offset + self.record_bytes > self.index['payload_bytes']
        ):
            raise StoreIntegrityError('Invalid correlogram record bounds.')
        self.stream.seek(offset)
        raw = self.stream.read(self.record_bytes)
        if len(raw) != self.record_bytes or hashlib.sha256(raw).hexdigest() != item['sha256']:
            raise StoreIntegrityError('Correlogram record checksum mismatch.')
        value = np.frombuffer(raw, dtype='<i8')
        if np.any(value < 0):
            raise StoreIntegrityError('Negative correlogram counts.')
        return value

    def cell(self, left, right, dedup, *, auto=False, cancel=None):
        if not self.matching_grid:
            return None
        a, b = leaf_units(left), leaf_units(right)
        if not a or not b:
            return None
        if auto and dedup:
            return self.record(f'dedup:{next(iter(a))}', cancel) if len(a) == 1 else None
        if auto:
            autos = [self.record(f'raw:{u}:{u}', cancel) for u in sorted(a)]
            crosses = [self.record(f'raw:{u}:{v}', cancel) for u, v in combinations(sorted(a), 2)]
            if any(v is None for v in autos + crosses):
                return None
            return merge_raw_acg(autos, crosses)
        if a & b:
            return None
        result = np.zeros(self.grid.n_bins, dtype=np.int64)
        from .correlograms import checked_add

        for u in sorted(a):
            for v in sorted(b):
                value = self.record(f'raw:{min(u, v)}:{max(u, v)}', cancel)
                if value is None:
                    return None
                checked_add(result, value if u < v else value[::-1])
        return result
