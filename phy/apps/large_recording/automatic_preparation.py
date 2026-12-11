"""Conservative CLI defaults; explicit user limits remain authoritative."""

import os
import shutil
from contextlib import suppress
from pathlib import Path

GIB = 1024**3


def _cgroups():
    root = Path('/sys/fs/cgroup')
    yield root
    try:
        relative = next(
            line.split(':', 2)[2]
            for line in Path('/proc/self/cgroup').read_text().splitlines()
            if line.startswith('0::')
        )
        path = (root / relative.lstrip('/')).resolve()
        while path != root and root in path.parents:
            yield path
            path = path.parent
    except (OSError, StopIteration):
        pass


def available_resources():
    """Use available memory and CPU affinity, including Linux cgroup v2 limits."""
    try:
        cpus = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cpus = os.cpu_count() or 1
    memory = None
    try:
        fields = dict(
            line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines()
        )
        memory = int(fields['MemAvailable'].split()[0]) * 1024
    except (OSError, KeyError, ValueError):
        with suppress(AttributeError, OSError, ValueError):
            memory = os.sysconf('SC_AVPHYS_PAGES') * os.sysconf('SC_PAGE_SIZE')
    unknown_limit = False
    for path in _cgroups():
        try:
            limit = (path / 'memory.max').read_text().strip()
            if limit != 'max':
                remaining = max(1, int(limit) - int((path / 'memory.current').read_text()))
                memory = min(memory, remaining) if memory is not None else remaining
        except FileNotFoundError:
            # The v2 root and groups without an enabled memory controller have
            # no local limit file; ancestor limits are still inspected.
            unknown_limit |= path.is_dir() and not (path / 'cgroup.controllers').exists()
        except (OSError, ValueError):
            # Legacy or unreadable controller hierarchies cannot establish that
            # host MemAvailable is available to this process. Keep the serial
            # 512 MiB fallback instead of sizing workers from the host's RAM.
            unknown_limit |= path.is_dir()
        try:
            quota, period = (path / 'cpu.max').read_text().split()
            if quota != 'max':
                cpus = min(cpus, max(1, int(quota) // int(period)))
        except (OSError, ValueError, ZeroDivisionError):
            pass
    return max(1, cpus), None if unknown_limit else memory


def defaults(path, *, workers=None, memory_bytes=None, temp_bytes=None, rows=None):
    """Aim for four large-job workers, reserving 2 GiB allocation room per owner.

    Automatic caps use at most one eighth of currently available RAM and one
    quarter of free disk, each capped at 8 GiB. Unknown RAM keeps the old 512 MiB
    allowance. Exact geometry-dependent preflight still precedes computation.
    """
    cpus, available = available_resources()
    if memory_bytes is None:
        memory_bytes = min(8 * GIB, max(1, available // 8)) if available is not None else GIB // 2
    if temp_bytes is None:
        parent = Path(path).resolve()
        while not parent.exists():
            parent = parent.parent
        temp_bytes = min(8 * GIB, max(1, shutil.disk_usage(parent).free // 4))
    if workers is None:
        workers = min(4, cpus, max(1, memory_bytes // (2 * GIB)))
        if rows is not None and rows < 2_000_000:
            workers = 1
    return {'workers': workers, 'memory_bytes': memory_bytes, 'temp_bytes': temp_bytes}


def for_package(path, **kwargs):
    from .history_memory import read_manifest

    manifest_path = Path(path) / '_phy_curation_manifest.json'
    # A missing package is diagnosed by the builder, as before.
    rows = read_manifest(manifest_path).get('num_spikes') if manifest_path.exists() else None
    return defaults(path, rows=rows, **kwargs)


def for_prepare(params, output, options):
    import numpy as np

    # This optional header probe does not execute params.py or scan spike rows.
    rows = None
    try:
        times = np.load(Path(params).parent / 'spike_times.npy', mmap_mode='r', allow_pickle=False)
        rows = len(times)
        times._mmap.close()
    except (OSError, ValueError):
        pass
    memory_keys = ('rp_summary_memory_bytes', 'correlogram_memory_bytes')
    explicit = [options[key] for key in memory_keys if options.get(key) is not None]
    settings = defaults(
        output,
        workers=options.get('workers'),
        memory_bytes=min(explicit) if explicit else None,
        temp_bytes=options.get('preparation_temp_bytes'),
        rows=rows,
    )
    options['workers'] = settings['workers']
    options['preparation_temp_bytes'] = settings['temp_bytes']
    for key in memory_keys:
        if options.get(key) is None:
            options[key] = settings['memory_bytes']


def announce(settings):
    import click

    click.echo(
        f'Preparation: {settings["workers"]} worker(s); '
        f'memory budget {settings["memory_bytes"]:,} bytes; '
        f'temporary disk budget {settings["temp_bytes"]:,} bytes.',
        err=True,
    )
