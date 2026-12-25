"""One chronological count of the missing curated graph, partitioned by later row."""

import os
import shutil
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from ._immutable import retained_bytes, thaw
from .correlogram_engine import _EvidenceEntry, _oriented
from .correlogram_evidence import CellEvidence
from .correlograms import checked_add
from .parallel_preparation import _Worker
from .parent_history import TOKENS
from .preparation_resources import check_cancel, exclusion_radius
from .preparation_worker import digest_file, signature
from .source import hash_json

_MIB = 1024**2
_BATCH = 100000


def _required(source, expressions):
    names = {'spike_times.npy', 'spike_clusters.npy'}
    for expr in expressions:
        names.update(source._required(expr))

    return names


def available(source, plan, pending):
    """Allow an indexed-only package to work when any source input is offline."""
    units = {u for pair in pending for u in pair}
    names = _required(source, (plan.expressions[u] for u in units))
    if TOKENS in names:
        catalog = source._history()[0]
        if catalog['version'] == 2:
            from .history_frames import INDEX, PACK

            names.remove(TOKENS)
            names.add(PACK)
            names.update(catalog['anchors'])
            if isinstance(catalog['frames'], dict):
                names.add(INDEX)
    return all((source.source_dir / name).is_file() for name in names)


def _inputs(source, expressions, cancel, status):
    names = _required(source, expressions)

    def validating(stage, done, total):
        with status.lock:
            status.stage = 'Validating source'
            status.fraction = 0.1 * done / max(total, 1)

    source._open(names, cancel, validating)
    descriptors = {}
    history = None
    for name in names:
        if name == TOKENS and name not in source.handles:
            reader = source.arrays[name]
            history = {
                'path': str(source.source_dir),
                'catalog': thaw(source._history()[0]),
                'memory_bytes': reader.fixed_bytes + reader.frame_work + 8 * _MIB,
            }
            continue
        array = source.arrays[name]
        rows = source.manifest['num_spikes']
        if array.size != rows or (
            name in ('spike_times.npy', 'spike_clusters.npy') and array.dtype.kind not in 'iu'
        ):
            raise ValueError('Expected scalar source rows and integer timestamps and assignments.')
        handle = source.handles[name]
        descriptors[name] = {
            'path': str(Path(handle.name).resolve()),
            'signature': signature(os.fstat(handle.fileno())),
            'path_signature': signature(os.stat(handle.name)),
            'dtype': array.dtype.str,
            'offset': int(array.offset),
            'rows': rows,
        }
    source._unchanged()
    return descriptors, history


def _admit(config, workers, memory_bytes, temp_bytes, size):
    """Charge graph, worker tables, compiled memberships and bounded row buffers."""
    n = len(config['expressions'])
    # Two dense lookup tables, one histogram per worker, plus graph construction,
    # transport, history decoder and membership compilation. Excludes interpreter RSS.
    graph = 16 * n * n + size + 256 * len(config['pairs'])
    fixed = graph + 8 * retained_bytes(config) + 8 * _MIB
    if config['history']:
        fixed += config['history']['memory_bytes']
    available = memory_bytes - memory_bytes // 4 - 8 * _MIB
    count = min(workers, int(temp_bytes) // size, available // (fixed + 2 * _MIB))
    if count < 1:
        raise ValueError(
            f'Curated sweep exceeds memory or temporary disk budget ({size:,} bytes per result).'
        )
    budget = available // count
    # Charge 512 bytes per row for source, grouping, thresholds, native feeds and tails.
    capacity = (budget - fixed) // 512
    batch = min(_BATCH, capacity // 2)
    config.update(memory_bytes=budget, batch_size=batch, tail_rows=min(1000000, capacity - batch))
    return count


def _count(config, directory, rows, workers, size, cancel, status):
    """Each child owns one contiguous stripe plus read-only left context."""
    paths, active, done = [], {}, [0] * workers
    with ExitStack() as stack:
        for index in range(workers):
            check_cancel(cancel)
            start, stop = rows * index // workers, rows * (index + 1) // workers
            path = directory / f'{index}.bin'
            worker = _Worker(dict(config, start=start, stop=stop, output=str(path)), cancel)
            stack.callback(worker.close)
            paths.append(path)
            active[index] = worker, stop - start
        while active:
            check_cancel(cancel)
            advanced = False
            for index, (worker, length) in list(active.items()):
                if worker.incoming.empty() and worker.process.poll() is None:
                    continue
                message = worker.receive()
                advanced = True
                if message[0] == 'progress' and done[index] < message[1] <= length:
                    done[index] = message[1]
                    with status.lock:
                        status.fraction = 0.1 + 0.8 * sum(done) / rows
                elif message[0] == 'done' and message[1] == done[index] == length:
                    path = paths[index]
                    if path.stat().st_size != size or digest_file(path, cancel) != message[2]:
                        raise ValueError('Invalid curated worker histogram.')
                    del active[index]
                else:
                    raise ValueError('Invalid curated range acknowledgement.')
            if not advanced:
                time.sleep(0.005)
    return paths


def _sum(streams, offset, rows, width):
    result = np.zeros((rows, width), dtype=np.int64)
    for stream in streams:
        stream.seek(offset * 8)
        block = stream.read(result.nbytes)
        if len(block) != result.nbytes:
            raise ValueError('Truncated curated histogram.')
        checked_add(result, np.frombuffer(block, dtype=np.int64).reshape(result.shape))
    return result


def _reduce(paths, graph, n, grid, collect, cancel):
    """Reduce only complete histograms, with scratch independent of graph size."""
    with ExitStack() as stack:
        streams = [stack.enter_context(path.open('rb')) for path in paths]
        populations = _sum(streams, 0, n, 1).ravel()
        step = max(1, _MIB // (8 * grid.n_bins))
        for start in range(0, len(graph), step):
            check_cancel(cancel)
            length = min(step, len(graph) - start)
            raw = _sum(streams, n + start * grid.n_bins, length, grid.n_bins)
            if collect:
                near = _sum(
                    streams,
                    n + len(graph) * grid.n_bins + start * grid.near_bins,
                    length,
                    grid.near_bins,
                )
            for i, (a, b) in enumerate(graph[start : start + length]):
                check_cancel(cancel)
                yield CellEvidence(
                    raw[i],
                    near[i] if collect else None,
                    radius=grid.near_radius if collect else None,
                    populations=(int(populations[a]), int(populations[b])),
                )


def sweep(
    engine,
    plan,
    pending,
    grid,
    policy,
    workers,
    memory_bytes,
    temp_bytes,
    cancel,
    status,
    remaining,
):
    """Count in source order and publish in the online cache's canonical orientation."""
    source = engine.source
    rows = source.manifest['num_spikes']
    units = sorted({u for pair in pending for u in pair})
    dense = {unit: i for i, unit in enumerate(units)}
    pairs = sorted(pending)
    graph = np.array([(dense[a], dense[b]) for a, b in pairs], dtype=np.int64)
    expressions = [thaw(plan.expressions[u]) for u in units]
    radius = exclusion_radius(policy['exclusion_ms'], grid.sample_rate)
    collect = (
        radius == grid.near_radius
        or radius >= grid.max_lag
        or not (policy['exclude_auto'] or policy['exclude_cross'])
    )
    size = 8 * (len(units) + len(pairs) * (grid.n_bins + (grid.near_bins if collect else 0)))
    directory = source.path / '.phy'
    directory.mkdir(exist_ok=True)
    descriptors, history = _inputs(source, expressions, cancel, status)
    config = {
        'phase': 'curated',
        'frame_bytes': 65536,
        'descriptors': descriptors,
        'history': history,
        'expressions': expressions,
        'pairs': graph,
        'collect': collect,
        'policy': policy,
        'grid': {k: getattr(grid, k) for k in ('sample_rate', 'bin_size', 'window_size')},
        'num_samples': source.manifest['num_samples'],
    }
    count = _admit(
        config,
        min(rows, workers),
        memory_bytes,
        min(temp_bytes, shutil.disk_usage(directory).free),
        size,
    )
    with status.lock:
        status.stage = (
            'Counting in one process' if count == 1 else f'Counting in {count} processes'
        )
    with tempfile.TemporaryDirectory(prefix='.curated-', dir=directory) as tmp:
        paths = _count(config, Path(tmp), rows, count, size, cancel, status)
        source._unchanged()
        with status.lock:
            status.stage = 'Saving correlograms'
        products = _reduce(paths, graph, len(units), grid, collect, cancel)
        for pair, product in zip(pairs, products, strict=True):
            a, b = pair
            left, right = plan.expressions[a], plan.expressions[b]
            key, reverse = engine.persistent_key(left, right, grid, False, a == b)
            if not collect:
                key = engine._projected_key(left, right, grid, False, policy, a == b) or hash_json(
                    {'raw_only': key}
                )
            entry = _EvidenceEntry(_oriented(product, reverse), 'source')
            if not engine.persistent_cache.put(key, entry):
                raise OSError(
                    'Could not retain full correlograms. Check available disk space and permissions.'
                )
            with status.lock:
                status.pairs_computed += 1
                status.fraction = 0.9 + 0.1 * status.pairs_computed / len(pairs)
                for unit in set(pair).intersection(remaining):
                    remaining[unit].remove(pair)
                    if not remaining[unit]:
                        status.units_done += 1
                        status.units_ready += 1
