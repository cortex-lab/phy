"""Shared, allocation-based planning for exact RP counter builds."""

import json
from dataclasses import dataclass

import numpy as np

from .refractory import BIN_SECONDS, RefractoryUnavailable

# Four int64 counters per unit and 30 min bin: about 64 MiB at 962 units and
# 1,026 h, the largest geometry we prepare, with headroom for the plan.
DEFAULT_RP_MAX_BYTES = 134217728
DEFAULT_RP_MEMORY_BYTES = 134217728
# Authentication reads 1 MiB blocks; allow the old and new block to coexist.
AUTH_BYTES = 2 * 1048576
# Two NPY headers and ZIP entries fit within 1 KiB per unit. Catalog entries
# (IDs, filename, SHA256, status and scalar statistics) get another 1 KiB.
UNIT_ARCHIVE_BYTES = 1024
UNIT_CATALOG_BYTES = 1024
# Dictionaries, arrays, per-unit stream state and bounded partner tails.
UNIT_STATE_BYTES = 8192
# Includes pending input copies, dedup sorting/masks and feed temporaries,
# and the jitter pair scratch and pending ticks of the same rows.
COMPONENT_ROW_BYTES = 256
# Per-bin int64 counters per unit: RP spikes and violations, jitter observed
# and scaled expected pairs.
COUNTER_BYTES_PER_BIN = 32


@dataclass(frozen=True)
class RefractoryBuildPlan:
    """Algorithm allocation allowances; not a ceiling on total process RSS."""

    units: int
    bins: int
    disk_bytes: int
    fixed_bytes: int
    component_bytes: int
    max_component: int
    batch_size: int
    row_bytes: int

    @property
    def memory_bytes(self):
        return self.fixed_bytes + self.component_bytes + self.batch_size * self.row_bytes


def estimate_refractory_disk(manifest, bins):
    """Bound the int64 counter arrays, archive overhead and catalog, without curves."""
    units = len(manifest['unit_ids'])
    # Include arbitrary source binding/exposure metadata rather than assuming
    # a fixed number of acquisition intervals or a fixed source path length.
    binding_bytes = len(json.dumps(manifest.get('source', {})).encode())
    binding_bytes += len(json.dumps(manifest['valid_intervals']).encode())
    catalog_bytes = 65536 + binding_bytes + units * UNIT_CATALOG_BYTES
    if catalog_bytes > 16777216:
        raise RefractoryUnavailable('RP catalog exceeds reader resource limit.')
    return catalog_bytes + units * (COUNTER_BYTES_PER_BIN * bins + UNIT_ARCHIVE_BYTES)


def plan_refractory_summaries(
    manifest,
    max_bytes=DEFAULT_RP_MAX_BYTES,
    memory_bytes=DEFAULT_RP_MEMORY_BYTES,
    batch_size=100000,
    native_grid_bytes=0,
    disk_option='--max-bytes',
    memory_option='--memory-bytes',
):
    """Validate geometry and budgets before allocating grids or scanning spikes.

    Counters and one shared exposure grid remain resident. Authentication and
    serialization scratch are reserved alongside them. Remaining memory is split
    between complete duplicate components and batch processing. A requested batch
    size is an upper bound, never an additional independent memory allowance.
    """
    if min(max_bytes, memory_bytes, batch_size) <= 0 or native_grid_bytes < 0:
        raise ValueError('RP budgets and batch size must be positive.')
    fs, samples = float(manifest['sample_rate']), int(manifest['num_samples'])
    if not np.isfinite(fs) or fs <= 0:
        raise RefractoryUnavailable('Unsupported RP sample rate.')
    width, radius, tr = round(BIN_SECONDS * fs), round(0.0003 * fs), round(0.001 * fs)
    if width <= 0 or tr <= radius:
        raise RefractoryUnavailable('Unsupported RP sample rate.')
    bins = (samples + width - 1) // width
    if samples <= 0 or samples > np.iinfo(np.int64).max - tr or bins > 200000:
        raise RefractoryUnavailable(
            'Scientific grid or sample arithmetic exceeds resource budget.'
        )
    units = len(manifest['unit_ids'])
    disk_bytes = estimate_refractory_disk(manifest, bins)
    geometry = f'{units} units × {bins} bins'
    if disk_bytes > max_bytes:
        raise ValueError(
            f'RP disk budget for {geometry}: need {disk_bytes} bytes, configured {max_bytes}; '
            f'increase {disk_option}.'
        )
    inventory = manifest.get('source_array_inventory', {})
    names = ('spike_times.npy', 'spike_clusters.npy', 'amplitudes.npy')
    input_bytes = sum(
        np.dtype(inventory.get(n, {}).get('dtype', 'float64')).itemsize for n in names
    )
    row_bytes = max(256, 128 + 8 * input_bytes)
    # np.savez uses at most a 16 MiB write buffer, or one counter array if smaller.
    serialization_bytes = min(16 * 1048576, bins * 8) + 65536
    fixed_bytes = (
        units * (COUNTER_BYTES_PER_BIN * bins + UNIT_STATE_BYTES)
        + bins * 8
        # Geometry retains an outer tuple and one pair per acquisition interval;
        # validating a shared geometry temporarily constructs a second copy.
        + 128 * len(manifest['valid_intervals'])
        # Binding/catalog serialization may be large even with few units/bins.
        # Allow simultaneous encoded/string metadata and catalog bookkeeping.
        + 4 * (disk_bytes - units * (COUNTER_BYTES_PER_BIN * bins + UNIT_ARCHIVE_BYTES))
        + native_grid_bytes
        + AUTH_BYTES
        + serialization_bytes
    )
    minimum = fixed_bytes + units * COMPONENT_ROW_BYTES + row_bytes
    if minimum > memory_bytes:
        raise ValueError(
            f'RP memory budget for {geometry}: need at least {minimum} bytes, '
            f'configured {memory_bytes}; increase {memory_option}.'
        )
    spare = memory_bytes - fixed_bytes
    component_rows = max(units, (spare // 2) // COMPONENT_ROW_BYTES)
    max_component = component_rows // max(1, units)
    component_bytes = units * max_component * COMPONENT_ROW_BYTES
    effective_batch = min(batch_size, (spare - component_bytes) // row_bytes)
    return RefractoryBuildPlan(
        units,
        bins,
        disk_bytes,
        fixed_bytes,
        component_bytes,
        max_component,
        effective_batch,
        row_bytes,
    )


def plan_parallel_refractory_summaries(
    manifest,
    *,
    workers=1,
    memory_bytes=DEFAULT_RP_MEMORY_BYTES,
    temp_bytes=DEFAULT_RP_MAX_BYTES,
    batch_size=100000,
    resident_bytes=0,
    bitmap=False,
):
    """Total owner-process RP admission, including transport and final files.

    This is the context plan, separate from the immutable artifact's existing
    disk estimator. Requested batches are upper bounds. Explicit worker counts
    are preserved; the minimum one-row plan must fit before any source read.
    """
    from .preparation_resources import plan_preparation

    options = {
        'workers': workers,
        'memory_bytes': memory_bytes,
        'temp_bytes': temp_bytes,
        'bitmap': bitmap,
        'resident_bytes': resident_bytes,
    }
    minimum = plan_preparation(
        manifest, batch_size=1, component_rows=max(1, len(manifest['unit_ids'])), **options
    )
    # The bounded transport reserves 512 bytes per incoming row per worker.
    effective = min(batch_size, 1 + (memory_bytes - minimum.memory_bytes) // (1024 * workers))
    return plan_preparation(manifest, batch_size=max(1, effective), **options)
