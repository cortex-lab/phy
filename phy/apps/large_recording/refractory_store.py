"""Optional exact RP artifacts, bound to an authenticated prepared snapshot."""

import hashlib
import json
import os
import shutil
import tempfile
from collections import OrderedDict
from contextlib import ExitStack, nullcontext
from io import BytesIO
from pathlib import Path

import numpy as np

from .jitter import JitterUnavailable, attach_curve, jitter_binding
from .live_summaries import LiveSummaryEngine, _check_cancel, _signature
from .refractory import (
    BIN_SECONDS,
    VERSION,
    RefractoryAccumulator,
    RefractoryGeometry,
    RefractoryUnavailable,
    window_curve,
)
from .refractory_resources import (
    DEFAULT_RP_MAX_BYTES,
    DEFAULT_RP_MEMORY_BYTES,
    estimate_refractory_disk,
    plan_refractory_summaries,
)
from .source import hash_file, hash_json, publish_directory
from .summary_store import (
    StoreIntegrityError,
    SummaryStore,
    _atomic_json,
    _attachment_lock,
    summary_store_reference,
)

REFERENCE = 'refractory-summaries.json'
COUNTER_ARRAYS = ('spikes', 'violations', 'jitter_observed', 'jitter_expected')
JITTER_SCALARS = (
    'jitter_observed_total',
    'jitter_expected_total',
    'jitter_index',
    'jitter_median',
)


def refractory_binding(source):
    """Include scientific parameters as well as source identity and assignments."""
    m = source.manifest
    return {
        'algorithm': VERSION,
        'bin_seconds': BIN_SECONDS,
        'identity': m['source']['identity'],
        'revision': m['source']['revision'],
        'sample_rate': m['sample_rate'],
        'num_samples': m['num_samples'],
        'valid_intervals': m['valid_intervals'],
    }


def estimate_refractory_summaries(source):
    """Conservative disk bound, including per-unit array headers and metadata."""
    m = source.manifest
    samples = round(BIN_SECONDS * m['sample_rate'])
    if samples <= 0:
        raise RefractoryUnavailable('Unsupported RP sample rate.')
    bins = (m['num_samples'] + samples - 1) // samples
    return estimate_refractory_disk(m, bins)


def _prepare_counters(source, plan, geometry, cancel, progress):
    m = source.manifest
    names = {'spike_times.npy', 'spike_clusters.npy', 'amplitudes.npy'}
    if 'amplitudes.npy' not in m['source_array_inventory']:
        raise RefractoryUnavailable('Raw source amplitudes unavailable.')
    source._open(names, cancel, progress)
    accumulators = {
        u: RefractoryAccumulator(
            m['sample_rate'],
            m['num_samples'],
            m['valid_intervals'],
            max_component=plan.max_component,
            geometry=geometry,
        )
        for u in m['unit_ids']
    }
    unavailable = {}
    chunk = plan.batch_size
    for start in range(0, m['num_spikes'], chunk):
        _check_cancel(cancel)
        stop = min(start + chunk, m['num_spikes'])
        ticks, labels, amplitudes = (
            source.arrays[n][start:stop].reshape(-1)
            for n in ('spike_times.npy', 'spike_clusters.npy', 'amplitudes.npy')
        )
        # Group each source batch once, instead of scanning it once per unit.
        order = np.argsort(labels, kind='stable')
        sorted_labels = labels[order]
        boundaries = np.r_[0, np.flatnonzero(np.diff(sorted_labels)) + 1, len(order)]
        for first, last in zip(boundaries[:-1], boundaries[1:]):
            _check_cancel(cancel)
            unit = int(sorted_labels[first])
            if unit in unavailable:
                continue
            selected = order[first:last]
            try:
                accumulators[unit].feed(ticks[selected], amplitudes[selected], cancel)
            except RefractoryUnavailable as error:
                unavailable[unit] = {'status': 'unavailable', 'message': str(error)}
                del accumulators[unit]
        if progress:
            progress('preparing RP summaries', stop, m['num_spikes'])
    source._unchanged()
    for unit in m['unit_ids']:
        _check_cancel(cancel)
        if unit in unavailable:
            yield unit, unavailable.pop(unit)
        else:
            acc = accumulators.pop(unit)
            yield unit, acc.finish_counters(cancel)


def build_refractory_summaries(
    package_path,
    source_dir=None,
    max_bytes=DEFAULT_RP_MAX_BYTES,
    memory_bytes=DEFAULT_RP_MEMORY_BYTES,
    batch_size=100000,
    cancel=None,
    progress=None,
    *,
    workers=1,
    temp_bytes=2147483648,
    context=None,
):
    """Publish original-unit counters atomically, independently of row stores.

    A single authenticated source scan maintains complete close components for
    every original unit. One plan covers counters, shared exposure, unresolved
    components, source batches and serialization. No display curves are built.
    Existing artifacts are never overwritten. The package survives failure.
    """
    from .streaming import worker_count

    worker_count(workers)
    if temp_bytes <= 0:
        raise ValueError('RP temporary disk budget must be positive.')
    output = Path(package_path) / '.phy' / 'refractory-summaries'
    if output.exists():
        raise ValueError(f'RP summaries already exist: {output}.')
    if min(max_bytes, memory_bytes, batch_size) <= 0:
        raise ValueError('RP budgets must be positive.')
    with ExitStack() as stack:
        source = stack.enter_context(
            nullcontext(context.source)
            if context is not None
            else LiveSummaryEngine(
                package_path,
                source_dir=source_dir,
                batch_size=batch_size,
                max_bytes=memory_bytes,
            )
        )
        if source.path.resolve() != Path(package_path).resolve():
            raise ValueError('Preparation context belongs to a different package.')
        m = source.manifest
        plan = plan_refractory_summaries(
            m,
            max_bytes,
            memory_bytes,
            batch_size,
            native_grid_bytes=source.edges.nbytes + source.exposure.nbytes,
        )
        geometry = RefractoryGeometry(m['sample_rate'], m['num_samples'], m['valid_intervals'])
        if progress:
            progress(
                f'RP plan: {plan.units} units × {plan.bins} bins; '
                f'disk <= {plan.disk_bytes} bytes; allocations <= {plan.memory_bytes} bytes; '
                f'batch {plan.batch_size}',
                0,
                m['num_spikes'],
            )
        output.parent.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(output.parent).free < plan.disk_bytes:
            raise OSError(f'RP summaries need {plan.disk_bytes} bytes of free disk space.')
        temporary = Path(tempfile.mkdtemp(prefix='.rp-building-', dir=output.parent))
        try:
            if context is not None:
                if context.plan.workers != workers or context.plan.rp_peak > memory_bytes:
                    raise ValueError('RP preparation context exceeds worker/memory admission.')
                results = context.counters()
            elif workers != 1:
                from .parallel_preparation import PreparationContext
                from .refractory_resources import plan_parallel_refractory_summaries

                parallel_plan = plan_parallel_refractory_summaries(
                    m,
                    workers=workers,
                    memory_bytes=memory_bytes,
                    temp_bytes=temp_bytes,
                    batch_size=min(plan.batch_size, batch_size),
                    resident_bytes=source.edges.nbytes + source.exposure.nbytes,
                )
                # The publisher owns this lifetime explicitly: an exception in
                # serialization must reap workers even while its traceback lives.
                context = stack.enter_context(
                    PreparationContext(
                        source,
                        workers=workers,
                        memory_bytes=memory_bytes,
                        temp_bytes=temp_bytes,
                        batch_size=parallel_plan.batch_size,
                        bitmap=False,
                        geometry=geometry,
                        cancel=cancel,
                        progress=progress,
                    )
                )
                results = context.counters()
            else:
                results = _prepare_counters(source, plan, geometry, cancel, progress)
            # Jitter parameters are recorded beside, not inside, the RP binding:
            # artifacts published before jitter support keep their RP counters.
            catalog = {
                'binding': refractory_binding(source),
                'jitter': _jitter_binding(m['sample_rate']),
                'units': {},
            }
            for index, (unit, result) in enumerate(results):
                _check_cancel(cancel)
                arrays = {k: v for k, v in result.items() if k in COUNTER_ARRAYS}
                item = {k: v for k, v in result.items() if not isinstance(v, np.ndarray)}
                if arrays:
                    filename = f'{index}.npz'
                    with (temporary / filename).open('wb') as stream:
                        np.savez(stream, **arrays)
                        stream.flush()
                        os.fsync(stream.fileno())
                    item.update(file=filename, sha256=hash_file(temporary / filename))
                catalog['units'][str(unit)] = item
            if context is not None:
                catalog['preparation'] = context.stats.copy()
            _atomic_json(temporary / 'index.json', catalog)
            if sum(p.stat().st_size for p in temporary.iterdir()) > max_bytes:
                raise ValueError('RP summaries exceed disk budget.')
            _check_cancel(cancel)
            lock = output.parent / 'rp-summary-publication'
            lock.mkdir(exist_ok=True)
            with _attachment_lock(lock, lambda: _check_cancel(cancel)):
                if output.exists():
                    raise ValueError(f'RP summaries already exist: {output}.')
                # Pin before publication: interruption can leave a dangling
                # reference, but never an unattachable completed directory.
                _atomic_json(
                    output.parent / REFERENCE,
                    {'index_sha256': hash_json(catalog)},
                )
                publish_directory(temporary, output)
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)
    return output


def _catalog(source):
    """The authenticated RP catalog, its reference bytes and path; None if absent."""
    path = source.path / '.phy'
    reference = path / REFERENCE
    if not reference.exists():
        return None
    catalog_path = path / 'refractory-summaries' / 'index.json'
    if reference.stat().st_size > 65536 or catalog_path.stat().st_size > 16777216:
        raise StoreIntegrityError('RP catalog exceeds limit.')
    reference_bytes = reference.read_bytes()
    catalog = json.loads(catalog_path.read_bytes())
    if hash_json(catalog) != json.loads(reference_bytes)['index_sha256'] or catalog[
        'binding'
    ] != refractory_binding(source):
        raise StoreIntegrityError('RP summary binding mismatch.')
    return catalog, reference_bytes, catalog_path


def _jitter_binding(fs):
    try:
        return jitter_binding(fs)
    except JitterUnavailable:
        return None  # RP remains available at rates too low for jitter windows.


def _has_jitter(catalog, source):
    binding = _jitter_binding(source.manifest['sample_rate'])
    return binding is not None and catalog.get('jitter') == binding


def _strip_jitter(result, message):
    for name in (*COUNTER_ARRAYS[2:], *JITTER_SCALARS, 'jitter_contamination'):
        result.pop(name, None)
    result['jitter_status'] = 'unavailable'
    result['jitter_message'] = message
    return result


OLD_JITTER_MESSAGE = 'Jitter counters absent: prepared before jitter support.'


def prepared_jitter_medians(source, units):
    """Catalog medians of original units, without reading per-unit arrays.

    Returns ``{unit: median or None}`` for units with prepared jitter scalars;
    units of an artifact prepared before jitter support are omitted.
    """
    loaded = _catalog(source)
    if loaded is None or not _has_jitter(loaded[0], source):
        return {}
    catalog, reference_bytes, _ = loaded
    results = {}
    for unit in units:
        item = catalog['units'].get(str(unit))
        if item is not None and item.get('status') == 'ready' and 'jitter_median' in item:
            value = item['jitter_median']
            if value is not None and not (isinstance(value, (int, float)) and value >= 0):
                raise StoreIntegrityError('Invalid prepared jitter median.')
            results[int(unit)] = None if value is None else float(value)
    if (source.path / '.phy' / REFERENCE).read_bytes() != reference_bytes:
        raise StoreIntegrityError('RP summary reference changed while reading.')
    return results


def _counters(source, expressions, cancel, result_bytes=8388608):
    loaded = _catalog(source)
    if loaded is None:
        return {}
    catalog, reference_bytes, catalog_path = loaded
    reference = source.path / '.phy' / REFERENCE
    jitter = _has_jitter(catalog, source)
    originals = {u: e for u, e in expressions.items() if e['kind'] == 'source'}
    if _result_bytes(source, len(originals)) > result_bytes:
        return {
            u: {'status': 'unavailable', 'message': 'RP result grids exceed memory budget.'}
            for u in originals
        }
    results = {}
    recorded = None
    for unit, expression in expressions.items():
        _check_cancel(cancel)
        if expression['kind'] != 'source':
            continue
        item = catalog['units'][str(expression['unit'])]
        result = {k: v for k, v in item.items() if k not in ('file', 'sha256')}
        if 'file' in item:
            filename = item['file']
            if Path(filename).name != filename:
                raise StoreIntegrityError('Invalid RP array path.')
            with (catalog_path.parent / filename).open('rb') as stream:
                raw = stream.read(16777217)
                if len(raw) > 16777216:
                    raise StoreIntegrityError('RP unit arrays exceed limit.')
                if hashlib.sha256(raw).hexdigest() != item['sha256']:
                    raise StoreIntegrityError('RP summary checksum mismatch.')
                with np.load(BytesIO(raw), allow_pickle=False) as data:
                    result.update({k: data[k] for k in data.files})
            if recorded is None:
                m = source.manifest
                recorded = RefractoryGeometry(
                    m['sample_rate'], m['num_samples'], m['valid_intervals']
                ).recorded
            centres, curve = window_curve(
                result['violations'], result['spikes'], recorded, source.manifest['sample_rate']
            )
            result.update(recorded_seconds=recorded, window_centres_h=centres, contamination=curve)
            if jitter and {'jitter_observed', 'jitter_expected'} <= result.keys():
                if any(
                    result[n].shape != result['spikes'].shape
                    or result[n].dtype.kind != 'i'
                    or np.any(result[n] < 0)
                    for n in ('jitter_observed', 'jitter_expected')
                ):
                    raise StoreIntegrityError('Invalid prepared jitter counters.')
                attach_curve(result, source.manifest['sample_rate'])
            else:
                _strip_jitter(
                    result,
                    OLD_JITTER_MESSAGE
                    if 'jitter' not in catalog
                    else result.get('jitter_message', 'Jitter counters unavailable.'),
                )
        for value in result.values():
            if isinstance(value, np.ndarray):
                value.flags.writeable = False
        results[unit] = result
    _check_cancel(cancel)
    if reference.read_bytes() != reference_bytes:
        raise StoreIntegrityError('RP summary reference changed while reading.')
    return results


def _unit_batches(store, source, root, batch_size, cancel):
    previous = -1
    previous_order = -1
    batches = store.batches(root, batch_size, cancel)
    try:
        for rows in batches:
            bins = rows['bin'].astype(np.int64)
            if np.any(bins < 0) or np.any(bins >= source.bins):
                raise StoreIntegrityError('Timestamp bin outside native grid.')
            offsets = rows['tick_offset']
            if np.any(offsets >= (source.edges[bins + 1] - source.edges[bins]).astype(np.uint64)):
                raise StoreIntegrityError('Timestamp offset outside native bin.')
            ticks = source.edges[bins] + offsets.astype(np.int64)
            if len(ticks) and (ticks[0] < previous or np.any(np.diff(ticks) < 0)):
                raise StoreIntegrityError('Timestamp rows must be monotonic.')
            if len(ticks):
                previous = int(ticks[-1])
            batch = {
                'spike_times.npy': ticks,
                'spike_clusters.npy': np.full(len(rows), root, dtype=np.int64),
                'amplitudes.npy': rows['amplitude'],
            }
            if 'parent_token' in rows.dtype.names:
                from .parent_history import TOKENS

                batch[TOKENS] = rows['parent_token']
            if 'global_order' in rows.dtype.names:
                order = rows['global_order']
                if len(order) and (
                    int(order[0]) <= previous_order or np.any(order[1:] <= order[:-1])
                ):
                    raise StoreIntegrityError(
                        'Global source row order changed across timestamp chunks.'
                    )
                if len(order):
                    previous_order = int(order[-1])
                batch['global_order'] = order
            yield batch
    finally:
        batches.close()


def _use_array_merge(batch_size, roots):
    """Array prefixes eliminate per-row Python work (and GIL hold) for merged roots.

    Each watermark round costs a few searches per active root and exhausts at
    least one chunk, so the array merge wins while chunks are large relative to
    the root count. Tiny chunks keep the measured heap fallback.
    """
    return batch_size >= 256 and (roots <= 64 or batch_size >= ARRAY_MERGE_ROWS_PER_ROOT * roots)


# tools/benchmark_merge_root_threshold.py, uneven rates, s per million rows
# (heap/array): 65 roots 1.28/0.16, 128 roots 1.30/0.50, 256 roots 1.35/1.65.
# Break-even is near 2.5 rows per root; 4 keeps a margin (about 180 roots at
# the default 64 MiB budget, up from 64). The heap holds the GIL for every row.
ARRAY_MERGE_ROWS_PER_ROOT = 4


def _chronological(store, source, roots, cancel):
    """Merge ordered unit chunks using watermarks; scratch never scales with spikes."""
    import heapq

    roots = sorted(roots)
    from .global_order import CURSOR_BYTES

    decoder_bytes = CURSOR_BYTES if getattr(store, 'global_row_order', False) else 0
    from ._immutable import retained_bytes

    index_bytes = getattr(store, 'index_memory_bytes', None)
    if index_bytes is None:
        index_bytes = retained_bytes(getattr(store, 'index', {}))
    available = source.max_bytes - len(roots) * decoder_bytes - index_bytes
    if len(roots) * 512 > available:
        raise RefractoryUnavailable('RP ancestor streams exceed memory budget.')
    batch_size = min(source.batch_size, max(1, available // (512 * max(1, len(roots)))))
    streams = [_unit_batches(store, source, r, batch_size, cancel) for r in roots]
    array = _use_array_merge(batch_size, len(roots))
    from .perf_trace import note

    note('merge', path='array' if array else 'heap', roots=len(roots), batch_size=batch_size)
    if array:
        from .chronological_merge import merge_chunks

        yield from merge_chunks(streams, batch_size, cancel)
        return
    active, positions, heap = {}, {}, []

    def push(i):
        batch, pos = active[i], positions[i]
        order = int(batch['global_order'][pos]) if 'global_order' in batch else i
        heapq.heappush(heap, (int(batch['spike_times.npy'][pos]), order, i))

    try:
        for i, stream in enumerate(streams):
            batch = next(stream, None)
            if batch is not None and len(batch['spike_times.npy']):
                active[i], positions[i] = batch, 0
                push(i)
        output = {}
        count = 0
        while heap:
            _check_cancel(cancel)
            _, _, i = heapq.heappop(heap)
            batch, pos = active[i], positions[i]
            for name, values in batch.items():
                output.setdefault(name, []).append(values[pos])
            count += 1
            positions[i] += 1
            if positions[i] == len(batch['spike_times.npy']):
                following = next(streams[i], None)
                if following is None:
                    del active[i]
                else:
                    active[i], positions[i] = following, 0
            if i in active:
                push(i)
            if count == batch_size:
                yield {k: np.asarray(v) for k, v in output.items()}
                output, count = {}, 0
        if count:
            yield {k: np.asarray(v) for k, v in output.items()}
    finally:
        for stream in streams:
            stream.close()


def _result_bytes(source, units):
    m = source.manifest
    samples = round(BIN_SECONDS * m['sample_rate'])
    if samples <= 0:
        raise RefractoryUnavailable('Unsupported RP sample rate.')
    bins = (m['num_samples'] + samples - 1) // samples
    # RP: spikes, violations, exposure, centres and curve. Jitter: two counters
    # and a curve at half resolution.
    return units * (4096 + bins * 64)


def resolve_prepared(engine, expressions, cancel, progress):
    """Try verified snapshot evidence before any source open/stat/hash operation."""
    from .refractory_engine import ancestors

    source = engine.source
    results = {}
    try:
        results = _counters(source, expressions, cancel, engine.result_bytes)
        if results:
            engine.last_path = 'prepared RP counters'
    except (OSError, ValueError, KeyError, TypeError):
        pass  # Authenticated source fallback remains available.
    remaining = {u: e for u, e in expressions.items() if u not in results}
    # Counters prepared before jitter support keep their RP curve. Their jitter
    # counters come from timestamp rows when available, never a source scan.
    upgrades = {
        u: expressions[u]
        for u, r in results.items()
        if r.get('jitter_message') == OLD_JITTER_MESSAGE
    }
    from .parent_history import TOKENS

    supported = {
        u: e
        for u, e in {**remaining, **upgrades}.items()
        if not source._required(e) - {'amplitudes.npy', TOKENS}
    }
    if not supported or summary_store_reference(source.path, allow_invalid=True) is None:
        return results
    try:
        reference = summary_store_reference(source.path)
        with SummaryStore(source) as store:
            if not store.timestamps or 'amplitude' not in store.dtype.names:
                return results
            supported = {
                u: e
                for u, e in supported.items()
                if TOKENS not in source._required(e) or store.parent_tokens
            }
            if not supported:
                return results
            if (
                _result_bytes(source, len(supported))
                + sum(engine._bytes(value) for u, value in results.items() if u not in upgrades)
                > engine.result_bytes
            ):
                results.update(
                    {
                        u: {
                            'status': 'unavailable',
                            'message': 'RP result grids exceed memory budget.',
                        }
                        for u in supported
                        if u not in upgrades
                    }
                )
                return results
            stamp = (
                reference,
                hash_json(store.index),
                _signature(store.signature),
                _signature(store.path_signature),
            )
            if stamp != engine.artifact_stamp:
                engine.prepared_results = OrderedDict()
                engine.artifact_stamp = stamp
            pending = {}
            for unit, expression in supported.items():
                _check_cancel(cancel)
                key = engine.key(expression)
                if key in engine.prepared_results:
                    pending[unit] = engine.prepared_results[key]
                    continue
                m = source.manifest
                acc = RefractoryAccumulator(
                    m['sample_rate'], m['num_samples'], m['valid_intervals']
                )
                error = None
                for batch in _chronological(store, source, ancestors(expression), cancel):
                    if error is None:
                        try:
                            mask = source._mask(expression, batch)
                            acc.feed(
                                batch['spike_times.npy'][mask],
                                batch['amplitudes.npy'][mask],
                                cancel,
                            )
                        except RefractoryUnavailable as exc:
                            error = {'status': 'unavailable', 'message': str(exc)}
                    if progress:
                        progress('RP prepared timestamp rows', 0, None)
                pending[unit] = error if error else acc.finish(cancel)
            _check_cancel(cancel)
            # Recheck attachment and signatures even for a cached result.
            if (
                summary_store_reference(source.path) != stamp[0]
                or _signature(os.fstat(store.stream.fileno())) != stamp[2]
                or _signature((store.path / 'data.bin').stat()) != stamp[3]
            ):
                raise StoreIntegrityError('RP timestamp snapshot changed while reading.')
            for unit, value in pending.items():
                engine.prepared_results[engine.key(supported[unit])] = value
            engine._trim(engine.prepared_results, engine.result_bytes)
            # A failed jitter upgrade keeps the verified prepared RP counters.
            results.update(
                {
                    u: v
                    for u, v in pending.items()
                    if u not in upgrades or v.get('status') != 'unavailable'
                }
            )
            engine.last_path = 'prepared timestamp rows'
    except (OSError, ValueError, KeyError, TypeError):
        engine.artifact_stamp = None
    return results
