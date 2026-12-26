"""Finite read-only lab-slice benchmark of raw plus deduplicated preparation.

This exercises the actual CountState path, including grouping/filtering. It
excludes source authentication and artifact publication; it is not a full build.
Run without concurrent tests/benchmarks. OS page caches remain uncontrolled.
"""

import argparse
import hashlib
import json
import resource
import signal
from pathlib import Path
from time import perf_counter

import numpy as np

from phy.apps.large_recording.correlogram_engine import CountState
from phy.apps.large_recording.correlogram_graph import build_pair_graph
from phy.apps.large_recording.correlograms import CorrelogramGrid


def digest(array):
    return hashlib.sha256(memoryview(np.ascontiguousarray(array)).cast('B')).hexdigest()


def stat(path):
    value = path.stat()
    return [value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns]


def timeout(*_):
    raise TimeoutError('Pipeline exceeded the explicit wall-time cap.')


def run(args):
    if not 0 < args.rows <= 5_000_000 or args.start < 0 or args.seconds <= 0:
        raise ValueError('Require positive budgets and at most 5M rows.')
    paths = [
        args.source / name for name in ('spike_times.npy', 'spike_clusters.npy', 'amplitudes.npy')
    ]
    before = {str(p): stat(p) for p in paths}
    arrays = [np.load(p, mmap_mode='r', allow_pickle=False).reshape(-1) for p in paths]
    if any(args.start + args.rows > len(a) for a in arrays):
        raise ValueError('Requested slice exceeds source rows.')
    times, labels, amplitudes = [a[args.start : args.start + args.rows] for a in arrays]
    pairs, provenance = build_pair_graph(args.package)
    units = np.unique(pairs)
    report = {
        'limitation': 'Finite source slice; excludes authentication/publication; uncontrolled cache.',
        'row_range': [args.start, args.start + args.rows],
        'slice_sha256': {p.name: digest(a) for p, a in zip(paths, (times, labels, amplitudes))},
        'graph': provenance,
        'pairs': len(pairs),
        'source_stats_before': before,
        'batch_size': args.batch_size,
        'memory_bytes': args.memory_bytes,
        'sample_rate': args.sample_rate,
        'code_sha256': {},
    }
    directory = Path(__file__).resolve().parents[1] / 'phy/apps/large_recording'
    for path in [
        Path(__file__),
        *(
            directory / n
            for n in (
                'correlograms.py',
                '_correlograms.c',
                'correlogram_engine.py',
                'refractory.py',
            )
        ),
    ]:
        report['code_sha256'][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, args.seconds)
    started = perf_counter()
    try:
        state = CountState(
            CorrelogramGrid(args.sample_rate),
            pairs,
            dedup_units=units,
            memory_bytes=args.memory_bytes,
            batch_size=args.batch_size,
        )
        for start in range(0, len(times), args.batch_size):
            ticks = times[start : start + args.batch_size]
            assignment = labels[start : start + args.batch_size]
            amplitude = amplitudes[start : start + args.batch_size]
            state.check(2 * len(ticks))
            state.raw.feed(ticks, assignment)
            order = np.argsort(assignment, kind='stable')
            sorted_labels = assignment[order]
            edges = np.r_[0, np.flatnonzero(np.diff(sorted_labels)) + 1, len(order)]
            for first, last in zip(edges[:-1], edges[1:]):
                rows = order[first:last]
                state.filtered(int(sorted_labels[first]), ticks[rows], amplitude[rows])
            state.check()
        for unit in list(state.filters):
            state.filtered(unit, np.empty(0, dtype=np.int64), np.empty(0), final=True)
        report.update(
            status='complete',
            counting_wall_seconds=perf_counter() - started,
            raw_sha256=digest(state.raw.counts),
            unavailable=state.unavailable,
            dedup_sha256={str(u): digest(a.counts) for u, a in state.autos.items()},
        )
    except TimeoutError as error:
        report.update(status='time_cap', error=str(error), wall_seconds=perf_counter() - started)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        report['peak_rss_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        report['source_stats_after'] = {str(p): stat(p) for p in paths}
        report['source_unchanged'] = before == report['source_stats_after']
        args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: report[k] for k in ('status', 'source_unchanged', 'peak_rss_bytes')}))
    if not report['source_unchanged'] or report['status'] != 'complete':
        raise RuntimeError('Pipeline benchmark did not complete successfully.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', required=True, type=Path)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--start', type=int, default=100_000_000)
    parser.add_argument('--rows', type=int, default=500_000)
    parser.add_argument('--batch-size', type=int, default=100_000)
    parser.add_argument('--memory-bytes', type=int, default=536870912)
    parser.add_argument('--sample-rate', type=float, default=30000)
    parser.add_argument('--seconds', type=float, default=120)
    run(parser.parse_args())
