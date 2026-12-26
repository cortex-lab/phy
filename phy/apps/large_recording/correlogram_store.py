"""Optional atomic, record-authenticated original full-recording histograms."""

import hashlib
import json
import os
import shutil
import tempfile
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from threading import Lock
from weakref import WeakValueDictionary

import numpy as np

from ._immutable import freeze, retained_bytes
from .correlogram_engine import leaf_units
from .correlogram_evidence import Capability, CellEvidence
from .correlogram_graph import build_pair_graph
from .correlogram_projection import HistogramProjection
from .correlograms import CorrelogramGrid, checked_add
from .history_memory import decode_json, object_admission
from .live_summaries import LiveSummaryEngine, _check_cancel, _signature
from .parallel_preparation import PreparationContext
from .preparation_resources import plan_preparation
from .source import hash_json, publish_directory
from .summary_store import StoreIntegrityError, _atomic_json, _attachment_lock

REFERENCE = 'correlograms.json'
DEFAULT_MAX_BYTES = 2 * 1024**3
DEFAULT_MEMORY_BYTES = 512 * 1024**2
_CATALOGS = WeakValueDictionary()
_CATALOG_LOCK = Lock()


@dataclass(frozen=True)
class CatalogSnapshot:
    raw: bytes
    signature: tuple
    index: dict
    resident_bytes: int


def read_prepared_grid(package, *, with_catalog=False, hint_only=False):
    """Read grid metadata; optional cheap preference hint is verified by workers.

    New references duplicate the grid for nonblocking view initialization. This
    hint never certifies counts; the reader checks it against the authenticated
    catalog before returning scientific evidence. Legacy references load once.
    """
    parent = Path(package) / '.phy'
    path = parent / REFERENCE
    if not path.exists():
        return None
    if path.stat().st_size > 65536:
        raise StoreIntegrityError('Oversized correlogram reference.')
    ref = json.loads(path.read_bytes())
    if ref.get('path') != 'correlogram-store':
        raise StoreIntegrityError('Invalid correlogram attachment path.')
    if hint_only and 'grid' in ref:
        grid = ref['grid']
        checked = CorrelogramGrid(
            **{k: grid[k] for k in ('sample_rate', 'bin_size', 'window_size')}
        )
        if checked.binding != grid:
            raise StoreIntegrityError('Invalid correlogram grid preference hint.')
        return (grid, None) if with_catalog else grid
    index_path = parent / ref['path'] / 'index.json'
    if index_path.stat().st_size > 64 * 1024**2:
        raise StoreIntegrityError('Correlogram catalog exceeds limit.')
    snapshot = _catalog(index_path, ref['index_sha256'], DEFAULT_MEMORY_BYTES)
    grid = dict(snapshot.index['binding']['grid'])
    return (grid, snapshot) if with_catalog else grid


def _catalog(path, expected, memory_bytes):
    key = (str(path.resolve()), expected)
    with _CATALOG_LOCK:
        signature = _signature(path.stat())
        old = _CATALOGS.get(key)
        if old is not None and old.signature == signature:
            if old.resident_bytes > memory_bytes:
                raise ValueError('Correlogram catalog exceeds request memory budget.')
            return old
        if signature[2] > min(64 * 1024**2, memory_bytes):
            raise ValueError('Correlogram catalog exceeds request memory budget.')
        raw = path.read_bytes()
        if _signature(path.stat()) != signature:
            raise StoreIntegrityError('Correlogram catalog changed during authentication.')
        index = decode_json(raw, memory_bytes=memory_bytes)
        if hash_json(index) != expected:
            raise StoreIntegrityError('Correlogram index checksum mismatch.')
        object_admission(index, memory_bytes=memory_bytes, wire_bytes=len(raw))
        index = freeze(index)
        result = CatalogSnapshot(raw, signature, index, retained_bytes(raw, index))
        _CATALOGS[key] = result
        return result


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
    size += len(pairs) * grid.near_bins * 8
    size += (2 * len(pairs) + len(units)) * 512 + 65536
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
    publication_bytes = (
        preparation.histogram_bytes
        + (2 * len(pairs) + len(units)) * 1024
        + len(str(source.manifest).encode()) * 8
        + sum(getattr(source, n, np.empty(0)).nbytes for n in ('edges', 'exposure'))
        + len(pairs) * 256
        + len(units) ** 2 * 16
        + 1048576
    )
    if publication_bytes > memory_bytes:
        raise ValueError('Correlogram publication/catalog exceeds memory budget.')
    return {
        'artifact_bytes': size,
        'fixed_bytes': preparation.histogram_bytes,
        'memory_bytes': memory_bytes,
        'pairs': len(pairs),
        'publication_bytes': publication_bytes,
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
    bin_size=0.0002,
    window_size=0.1,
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
            grid=CorrelogramGrid(source.manifest['sample_rate'], bin_size, window_size),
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
    bin_size=0.0002,
    window_size=0.1,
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
            grid = CorrelogramGrid(source.manifest['sample_rate'], bin_size, window_size)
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
            dedup_counts = {
                str(unit): int(context.statuses[unit]['processed'])
                - int(context.statuses[unit]['duplicates_removed'])
                for unit in state.autos
            }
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
                            'bins': len(counts),
                        }
                        stream.write(raw)

                    for pair in state.raw.pairs:
                        a, b = map(int, pair)
                        write(f'raw:{a}:{b}', state.raw.pair(a, b))
                    for unit, acc in state.autos.items():
                        write(f'dedup:{unit}', acc.pair(unit, unit))
                    for pair, counts in zip(state.raw.pairs, state.near_counts):
                        a, b = map(int, pair)
                        write(f'near:{a}:{b}', counts)
                    stream.flush()
                    os.fsync(stream.fileno())
                index = {
                    'schema_version': 2,
                    'near_zero': {
                        'semantics': 'inclusive-pair-lag-v1',
                        'radius_samples': grid.near_radius,
                        'bins': grid.near_bins,
                    },
                    'binding': binding(source, grid),
                    'graph': provenance,
                    'records': records,
                    'unavailable': state.unavailable,
                    'dedup_counts': dedup_counts,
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
                _atomic_json(
                    reference,
                    {
                        'path': output.name,
                        'index_sha256': hash_json(index),
                        'grid': grid.binding,
                    },
                )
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
    def optional(cls, source, grid, catalog=None, memory_bytes=DEFAULT_MEMORY_BYTES):
        if not (source.path / '.phy' / REFERENCE).exists():
            return None
        return cls(source, grid, catalog=catalog, memory_bytes=memory_bytes)

    def __init__(self, source, grid, *, catalog=None, memory_bytes=DEFAULT_MEMORY_BYTES):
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
        self.catalog = _catalog(self.path / 'index.json', ref['index_sha256'], memory_bytes)
        self.index_bytes = self.catalog.raw
        index = self.catalog.index
        self.index, self.grid = index, grid
        if index.get('schema_version', 1) not in (1, 2):
            raise StoreIntegrityError('Unsupported correlogram storage schema.')
        # A different requested grid is demand work, not a corrupt attachment.
        stored_grid = CorrelogramGrid(
            **{k: index['binding']['grid'][k] for k in ('sample_rate', 'bin_size', 'window_size')}
        )
        if 'grid' in ref and ref['grid'] != stored_grid.binding:
            raise StoreIntegrityError('Correlogram grid hint differs from authenticated catalog.')
        if index['binding'] != binding(source, stored_grid):
            raise StoreIntegrityError('Correlogram source/scientific binding mismatch.')
        self.matching_grid = grid.binding == stored_grid.binding
        self.stored_grid = stored_grid
        self.projection = HistogramProjection.compatible(stored_grid, grid)
        self._raw_populations = dict(zip(source.manifest['unit_ids'], source.manifest['counts']))
        self._dedup_populations = index.get('dedup_counts')
        self._source = source
        if 'dedup_counts' in index:
            if not isinstance(self._dedup_populations, dict):
                raise StoreIntegrityError('Invalid complete deduplicated population mapping.')
            originals = {str(unit): int(n) for unit, n in self._raw_populations.items()}
            for unit, count in self._dedup_populations.items():
                if (
                    unit not in originals
                    or type(count) is not int
                    or not 0 <= count <= originals[unit]
                ):
                    raise StoreIntegrityError('Invalid complete deduplicated population.')
        # Older stores can borrow populations from the independently bound RP
        # catalog. Pin those dependencies in cache keys AND publication checks,
        # including warm hits which no longer call populations().
        self._rp_paths = (
            (
                source.path / '.phy' / 'refractory-summaries.json',
                source.path / '.phy' / 'refractory-summaries' / 'index.json',
            )
            if self._dedup_populations is None
            else ()
        )
        self._rp_signatures = self._rp_state()
        self.record_bytes = stored_grid.n_bins * 8
        self.near = index.get('near_zero')
        if self.near is not None and (
            self.near.get('semantics') != 'inclusive-pair-lag-v1'
            or self.near.get('radius_samples') != stored_grid.near_radius
            or self.near.get('bins') != stored_grid.near_bins
        ):
            raise StoreIntegrityError('Invalid correction scientific binding.')
        self.stream = (self.path / 'data.bin').open('rb')
        self.signature = _signature(os.fstat(self.stream.fileno()))
        if self.signature[2] != index['payload_bytes']:
            self.close()
            raise StoreIntegrityError('Correlogram payload size mismatch.')
        # Keep independent baselines for the opened file and its pathname.
        # Windows does not guarantee that stat(path) and fstat(handle) expose
        # identical inode/ctime fields, even when they refer to the same file.
        self.path_signature = _signature((self.path / 'data.bin').stat())
        self.stamp = hash_json(
            {
                'reference': ref,
                'signature': self.signature,
                'path_signature': self.path_signature,
                'population_dependencies': self._rp_signatures,
            }
        )

    def check(self):
        if (
            self.reference.read_bytes() != self.reference_bytes
            or _signature((self.path / 'index.json').stat()) != self.catalog.signature
            or _signature(os.fstat(self.stream.fileno())) != self.signature
            or _signature((self.path / 'data.bin').stat()) != self.path_signature
            or self._rp_state() != self._rp_signatures
        ):
            raise StoreIntegrityError('Correlogram attachment changed before publication.')

    def _rp_state(self):
        result = []
        for path in self._rp_paths:
            try:
                result.append(_signature(path.stat()))
            except FileNotFoundError:
                result.append(None)
        return result

    def close(self):
        self.stream.close()

    def record(self, key, cancel=None):
        _check_cancel(cancel)
        item = self.index['records'].get(key)
        if item is None:
            return None
        bins = self.stored_grid.near_bins if key.startswith('near:') else self.stored_grid.n_bins
        if item.get('bins', bins) != bins:
            raise StoreIntegrityError('Invalid correlogram record shape.')
        record_bytes = bins * 8
        offset = item['offset']
        if (
            not isinstance(offset, int)
            or offset < 0
            or offset + record_bytes > self.index['payload_bytes']
        ):
            raise StoreIntegrityError('Invalid correlogram record bounds.')
        self.stream.seek(offset)
        raw = self.stream.read(record_bytes)
        if len(raw) != record_bytes or hashlib.sha256(raw).hexdigest() != item['sha256']:
            raise StoreIntegrityError('Correlogram record checksum mismatch.')
        value = np.frombuffer(raw, dtype='<i8')
        if np.any(value < 0):
            raise StoreIntegrityError('Negative correlogram counts.')
        return value

    def _compose(self, left, right, dedup, *, auto=False, cancel=None, prefix='raw'):
        if self.projection is None:
            return None
        a, b = leaf_units(left), leaf_units(right)
        if not a or not b:
            return None
        if auto and dedup:
            return (
                self.record(f'dedup:{next(iter(a))}', cancel)
                if len(a) == 1 and prefix == 'raw'
                else None
            )
        if auto:
            result = np.zeros(
                self.stored_grid.near_bins if prefix == 'near' else self.stored_grid.n_bins,
                dtype=np.int64,
            )
            for u in sorted(a):
                value = self.record(f'{prefix}:{u}:{u}', cancel)
                if value is None:
                    return None
                checked_add(result, value)
            for u, v in combinations(sorted(a), 2):
                value = self.record(f'{prefix}:{u}:{v}', cancel)
                if value is None:
                    return None
                checked_add(result, value)
                # Canonical cross center contributes once to a folded auto.
                reverse = value[::-1].copy()
                reverse[len(reverse) // 2] = 0
                checked_add(result, reverse)
            return result
        if a & b:
            return None
        result = np.zeros(
            self.stored_grid.near_bins if prefix == 'near' else self.stored_grid.n_bins,
            dtype=np.int64,
        )
        for u in sorted(a):
            for v in sorted(b):
                value = self.record(f'{prefix}:{min(u, v)}:{max(u, v)}', cancel)
                if value is None:
                    return None
                checked_add(result, value if u < v else value[::-1])
        return result

    def evidence(self, left, right, dedup, *, auto=False, cancel=None):
        if self.projection is None:
            return CellEvidence(
                capability=Capability.GRID,
                message='requested grid integer lag intervals require exact demand computation',
            )
        raw = self._compose(left, right, dedup, auto=auto, cancel=cancel)
        if raw is None:
            return CellEvidence(
                capability=Capability.MISSING,
                message='membership or pair not covered by prepared evidence',
            )
        populations = self.populations(left, right, dedup and auto)
        if auto and dedup:
            return CellEvidence(
                raw=self.projection.project(raw, auto=True),
                zero_through=round(0.3 * self.grid.sample_rate * 1e-3),
                populations=populations,
            )
        correction = (
            self._compose(left, right, False, auto=auto, cancel=cancel, prefix='near')
            if self.near is not None
            else None
        )
        if correction is not None:
            k = self.stored_grid.near_center
            center = self.stored_grid.half_bins
            if np.any(correction > raw[center - k : center + k + 1]):
                raise StoreIntegrityError('Correlogram correction exceeds raw evidence.')
        return CellEvidence(
            raw=self.projection.project(raw, auto=auto),
            correction=(
                self.projection.project(correction, auto=auto, near=True)
                if correction is not None
                else None
            ),
            radius=self.grid.near_radius if self.near else None,
            populations=populations,
        )

    def populations(self, left, right, dedup=False):
        """Complete populations without opening spike rows, including old stores."""
        if dedup and self._dedup_populations is None:
            from .refractory_store import REFERENCE as RP_REFERENCE
            from .refractory_store import refractory_binding

            parent = self._source.path / '.phy'
            reference = parent / RP_REFERENCE
            counts = {}
            if reference.exists():
                from .history_memory import read_json

                ref = read_json(reference, metadata_bytes=65536)
                path = parent / 'refractory-summaries' / 'index.json'
                catalog = read_json(path)
                if hash_json(catalog) != ref['index_sha256'] or catalog[
                    'binding'
                ] != refractory_binding(self._source):
                    raise StoreIntegrityError('RP population source/scientific binding mismatch.')
                for unit, item in catalog['units'].items():
                    if item.get('status') == 'ready':
                        removed = item.get('duplicates_removed')
                        original = self._raw_populations.get(int(unit))
                        if (
                            type(removed) is not int
                            or original is None
                            or not 0 <= removed <= original
                        ):
                            raise StoreIntegrityError('Invalid complete deduplicated population.')
                        counts[unit] = int(original) - removed
                if read_json(reference, metadata_bytes=65536) != ref:
                    raise StoreIntegrityError('RP population reference changed while reading.')
            self._dedup_populations = counts
        values = []
        for expression in (left, right):
            leaves = leaf_units(expression)
            if leaves is None:
                return None
            if dedup:
                if len(leaves) != 1:
                    return None
                value = self._dedup_populations.get(str(next(iter(leaves))))
                if type(value) is not int or value < 0:
                    return None
            else:
                value = sum(int(self._raw_populations[unit]) for unit in leaves)
            values.append(value)
        return tuple(values)

    def cell(
        self, left, right, dedup, *, auto=False, cancel=None, exclude=False, exclusion_ms=0.3
    ):
        from .preparation_resources import exclusion_radius

        evidence = self.evidence(left, right, dedup, auto=auto, cancel=cancel)
        return evidence.project(
            self.grid, exclude, exclusion_radius(exclusion_ms, self.grid.sample_rate)
        )[0]
