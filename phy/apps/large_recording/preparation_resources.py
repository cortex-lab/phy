"""Spawn-safe compute primitives and total preparation allocation admission."""

from concurrent.futures import CancelledError
from dataclasses import asdict, dataclass
from decimal import ROUND_FLOOR, Decimal

import numpy as np


def check_cancel(cancel):
    if cancel is not None and cancel():
        raise CancelledError()


def exclusion_radius(exclusion_ms, sample_rate):
    width = float(exclusion_ms)
    if not np.isfinite(width) or width < 0:
        raise ValueError('exclusion_ms must be finite and nonnegative.')
    radius = Decimal(str(exclusion_ms)) * Decimal(str(sample_rate)) / 1000
    return min(int(radius.to_integral_value(rounding=ROUND_FLOOR)), 2**63 - 1)


@dataclass(frozen=True)
class PreparationPlan:
    """Charged working data, excluding interpreter baseline and OS page cache.

    RP buffers die before CCG allocation. All transport is synchronous bounded
    pipe frames: one packed input per owner and one decision frame in flight.
    512 bytes/row charges copies, serialization, sorting and partner scratch.
    """

    workers: int
    batch_size: int
    component_rows: int
    tail_rows: int
    rp_peak: int
    ccg_peak: int
    temp_bytes: int
    histogram_bytes: int
    io_bytes: int
    cache_bytes: int

    @property
    def memory_bytes(self):
        return max(self.rp_peak, self.ccg_peak)

    def dictionary(self):
        return asdict(self) | {'required_memory_bytes': self.memory_bytes}


def graph_resident_bytes(pairs):
    """Parent graph, configuration copies and Python row/tuple representations."""
    # Builders retain a NumPy graph, while callers may supply Python tuples.
    # Charge a second graph during publication validation, and Python objects
    # only when that representation is actually retained.
    return (
        np.asarray(pairs).nbytes * 2
        + 256
        + (0 if isinstance(pairs, np.ndarray) else len(pairs) * 160)
    )


def plan_preparation(
    manifest,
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
    resident_bytes=0,
):
    """Fail before authentication, spawning or temporary allocation.

    Explicit worker counts never shrink. Component and lag allowances are global,
    split across owners, rather than multiplied per-unit independent budgets.
    """
    if (
        isinstance(workers, bool)
        or int(workers) != workers
        or workers < 1
        or min(memory_bytes, temp_bytes, batch_size, task_rows) <= 0
        or any(
            isinstance(v, bool) or int(v) != v
            for v in (memory_bytes, temp_bytes, batch_size, task_rows)
        )
    ):
        raise ValueError('Positive integral workers and preparation budgets required.')
    workers = int(workers)
    unit_ids = manifest['unit_ids']
    units, rows = len(unit_ids), int(manifest['num_spikes'])
    if (
        rows < 0
        or rows > np.iinfo(np.uint64).max
        or units != len(set(unit_ids))
        or any(int(u) != u or not 0 <= u <= np.iinfo(np.int64).max for u in unit_ids)
        or len(manifest.get('counts', [])) != units
        or any(int(c) != c or c < 0 for c in manifest['counts'])
        or sum(manifest['counts']) != rows
        or resident_bytes < 0
    ):
        raise ValueError('Invalid original source partition/counts or resident allowance.')
    fs, samples = manifest['sample_rate'], manifest['num_samples']
    if (
        not np.isfinite(fs)
        or fs <= 0
        or round(0.001 * fs) <= round(0.0003 * fs)
        or samples <= 0
        or samples > np.iinfo(np.int64).max - round(0.001 * fs)
    ):
        raise ValueError('Invalid preparation scientific geometry.')
    bins = (int(manifest['num_samples']) + round(1800 * manifest['sample_rate']) - 1) // round(
        1800 * manifest['sample_rate']
    )
    if bins > 200000:
        raise ValueError('Preparation scientific grid exceeds resource budget.')
    previous = 0
    for start, stop in manifest['valid_intervals']:
        if not (0 <= previous <= start < stop <= samples):
            raise ValueError('Invalid preparation exposure intervals.')
        previous = stop
    if not manifest['valid_intervals']:
        raise ValueError('Preparation exposure unavailable.')
    graph = np.asarray(pairs)
    if graph.size and (
        graph.ndim != 2
        or graph.shape[1] != 2
        or graph.dtype.kind not in 'iu'
        or np.any(graph < 0)
        or np.any(graph[:, 0] > graph[:, 1])
        or not np.isin(graph, unit_ids).all()
        or len(np.unique(graph, axis=0)) != len(graph)
    ):
        raise ValueError('Preparation requires a unique canonical original-unit pair graph.')
    # Dirty page + read buffer + replacement page coexist on eviction.
    cache = 3 * 65536 if bitmap else 0
    # Hashing, JSON/catalog copies, source grid, descriptors and task ledger.
    tasks = (rows + task_rows - 1) // task_rows
    metadata = (
        len(str(manifest).encode()) * 8 * (workers + 2)
        + units * 8192
        + tasks * 256
        + workers * 128 * len(manifest['valid_intervals'])
    )
    # Streamed RP publication can retain one counter record and a parent
    # exposure grid while serialization completes; never assume these are free.
    common = (
        2 * 1048576
        + cache
        + metadata
        + resident_bytes
        + graph_resident_bytes(pairs)
        + bins * 32
        + min(16 * 1048576, bins * 8)
        + 65536
    )
    # Charge all three OS pipes, two queued/decoded result frames, reader
    # scratch and child stdio buffering, including very small feed batches.
    transport = workers * (batch_size * 512 + 8 * 65536)
    # Child exposure plus bounded configuration serialization copies.
    # RP and jitter counters (four int64 per bin), per unit.
    counters = units * bins * 32 + workers * bins * 24
    minimum_components = max(units, 1)
    component_rows = (
        max(
            minimum_components,
            min(1000000, (memory_bytes - common - transport - counters) // 1024),
        )
        if component_rows is None
        else component_rows
    )
    histogram = (len(pairs) + units) * grid.n_bins * 8 if grid is not None else 0
    histogram += len(pairs) * grid.near_bins * 8 if grid is not None else 0
    # Python lookup + immutable native copy in prepared workers. The common
    # row scratch/tail reservation also covers their one-byte keep flags.
    lookup = units * units * 16 + (len(pairs) + units) * 256
    worker_fixed = (
        common
        + workers * (histogram + (histogram + 7) // 8 + lookup)
        + (grid.n_bins * 64 if grid is not None else 0)
        + transport
    )
    tail_rows = (
        max(1, min(1000000, (memory_bytes - worker_fixed) // (512 * workers)))
        if tail_rows is None
        else tail_rows
    )
    if (
        component_rows < minimum_components
        or tail_rows <= 0
        or any(isinstance(v, bool) or int(v) != v for v in (component_rows, tail_rows))
    ):
        raise ValueError('Preparation row allowances must be positive.')
    rp_peak = common + transport + counters + component_rows * 512
    # Children are reaped before parent allocation: these are disjoint phases.
    ccg_peak = (
        max(
            worker_fixed + workers * tail_rows * 512,
            common + histogram + (histogram + 7) // 8 + lookup + grid.n_bins * 64,
        )
        if grid is not None
        else 0
    )
    bitmap_bytes = (rows + 7) // 8 if bitmap else 0
    rp_output = counters + units * 2048 + 65536 * workers
    temporary = bitmap_bytes + workers * histogram + rp_output + 65536
    # Source authentication + routing + counting, bitmap init/update/hash,
    # final worker write/read/hash and final artifact write; halos bounded by
    # task count * tail allowance. This is an upper bound, not a timing promise.
    source_row_bytes = sum(
        np.dtype(
            manifest.get('source_array_inventory', {}).get(n, {}).get('dtype', 'float64')
        ).itemsize
        for n in ('spike_times.npy', 'spike_clusters.npy', 'amplitudes.npy')
    )
    io_bytes = rows * source_row_bytes * (3 if grid is not None else 2)
    # A single dirty-page cache has a deliberately conservative worst-case
    # late-update bound: every removed row could force a read/write page.
    # Execution statistics report actual page traffic separately.
    io_bytes += tasks * (tail_rows * source_row_bytes + 64 * 8)
    io_bytes += 8 * bitmap_bytes + (2 * rows * cache if bitmap else 0)
    io_bytes += workers * histogram * 3 + histogram + rp_output * 5
    plan = PreparationPlan(
        workers,
        int(batch_size),
        int(component_rows),
        int(tail_rows),
        int(rp_peak),
        int(ccg_peak),
        int(temporary),
        int(histogram),
        int(io_bytes),
        cache,
    )
    if plan.memory_bytes > memory_bytes:
        raise ValueError(
            f'Preparation PREFLIGHT needs {plan.memory_bytes} memory bytes for '
            f'{workers} workers; configured {memory_bytes}.'
        )
    if temporary > temp_bytes:
        raise ValueError(
            f'Preparation PREFLIGHT needs {temporary} temporary disk bytes; '
            f'configured {temp_bytes}.'
        )
    return plan
