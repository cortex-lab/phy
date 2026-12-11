"""Read-only bounded Wave2 counting gate; never scan a full source implicitly.

Run from the main checkout with PYTHONPATH pointing at the managed worktree.
OS caches are uncontrolled. Slice hashes authenticate only the measured rows.
"""

import argparse
import hashlib
import json
import platform
import resource
import signal
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from phy.apps.large_recording import correlograms as kernel
from phy.apps.large_recording.correlogram_graph import build_pair_graph


def digest(value):
    return hashlib.sha256(memoryview(np.ascontiguousarray(value)).cast('B')).hexdigest()


def stat(path):
    s = path.stat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def timeout(*_):
    raise TimeoutError('Variant exceeded wall-time cap.')


def run(args):
    if (
        args.start < 0
        or args.seconds <= 0
        or any(b <= 0 for b in args.batches)
        or any(r <= 0 or r > 5_000_000 for r in args.rows)
    ):
        raise ValueError('Positive budgets and row counts up to 5M required.')
    if any(r > 500_000 for r in args.rows) and args.rows[0] != 500_000:
        raise ValueError('Start with a successful 500k comparison before larger slices.')
    paths = [args.source / name for name in ('spike_times.npy', 'spike_clusters.npy')]
    before = {str(p): stat(p) for p in paths}
    report = {
        'cache': 'uncontrolled OS cache; no cold-cache claim',
        'workers': 1,
        'timing_method': (
            'wall_seconds includes feed and histogram SHA256; '
            'counting_wall_seconds excludes output hash. Both exclude '
            'accumulator allocation, graph planning and source slice hashes. '
            'Source hashes touch the mapped slice before timing.'
        ),
        'environment': {
            'python': sys.version,
            'numpy': np.__version__,
            'platform': platform.platform(),
        },
        'memory_method': (
            'Scratch is the conservative PairAccumulator budget, not RSS. '
            'RSS is cumulative process high-water including imports, graph '
            'planning, histogram, allocator retention and mapped source pages. '
            'Backends run serially in the same process, without histogram copies.'
        ),
        'source_stats_before': before,
        'runs': [],
        'code_sha256': {},
    }
    root = Path(kernel.__file__).resolve().parents[3]
    for p in [
        Path(kernel.__file__),
        Path(__file__),
        root / 'setup.py',
        Path(kernel.__file__).with_name('_correlograms.c'),
        Path(kernel.__file__).with_name('correlogram_graph.py'),
    ]:
        if p.exists():
            report['code_sha256'][str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    started = perf_counter()
    pairs, binding = build_pair_graph(args.package)
    report['graph'] = {
        'pairs': len(pairs),
        'units': np.unique(pairs).tolist(),
        'sha256': digest(pairs),
        'binding': binding,
        'wall_seconds': perf_counter() - started,
    }
    arrays = [np.load(p, mmap_mode='r', allow_pickle=False).reshape(-1) for p in paths]
    native = getattr(kernel, '_native', None)
    if native is not None:
        binary = Path(native.__file__)
        report['code_sha256'][str(binary)] = hashlib.sha256(binary.read_bytes()).hexdigest()
    signal.signal(signal.SIGALRM, timeout)
    try:
        for rows in args.rows:
            if rows <= 0 or rows > 5_000_000 or args.start < 0:
                raise ValueError('Explicit positive row count capped at 5M required.')
            stop = args.start + rows
            if any(stop > len(a) for a in arrays):
                raise ValueError('Row range exceeds source.')
            ticks, labels = [a[args.start : stop] for a in arrays]
            source_hashes = {p.name: digest(a) for p, a in zip(paths, (ticks, labels))}
            report.setdefault('row_slices', []).append(
                {
                    'rows': rows,
                    'all_source_rows': True,
                    'observed_units': np.unique(labels).tolist(),
                    'first_tick': int(ticks[0]),
                    'last_tick': int(ticks[-1]),
                }
            )
            previous = None
            for backend in args.backends:
                if backend == 'native' and native is None:
                    continue
                kernel._native = native if backend == 'native' else None
                for batch in args.batches:
                    grid = kernel.CorrelogramGrid(args.sample_rate)
                    entry = {
                        'backend': backend,
                        'rows': rows,
                        'row_range': [args.start, stop],
                        'batch_rows': batch,
                        'source_slice_sha256': source_hashes,
                        'grid': grid.binding,
                        'bins': grid.n_bins,
                        'peak_rss_before_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                        * 1024,
                    }
                    report['runs'].append(entry)
                    acc = kernel.PairAccumulator(grid, pairs, batch_size=batch)
                    entry['histogram_bytes'] = acc.counts.nbytes
                    entry['scratch_budget_bytes'] = (batch + acc.max_tail) * 128
                    entry['lookup_bytes'] = acc.lookup.nbytes
                    max_tail_rows = 0
                    started = perf_counter()
                    signal.setitimer(signal.ITIMER_REAL, args.seconds)
                    try:
                        for first in range(0, rows, batch):
                            acc.feed(ticks[first : first + batch], labels[first : first + batch])
                            max_tail_rows = max(max_tail_rows, len(acc.tail_ticks))
                        entry['counting_wall_seconds'] = perf_counter() - started
                        entry.update(
                            status='complete',
                            counts_sha256=digest(acc.counts),
                            examined=acc.examined,
                            kept=acc.kept,
                        )
                        if previous is not None:
                            entry['equivalent_to_previous'] = entry['counts_sha256'] == previous
                            if not entry['equivalent_to_previous']:
                                raise AssertionError('Backend/batch histogram mismatch.')
                        previous = entry['counts_sha256']
                    except TimeoutError:
                        entry['status'] = 'time_cap'
                    finally:
                        signal.setitimer(signal.ITIMER_REAL, 0)
                        entry['wall_seconds'] = perf_counter() - started
                        entry['max_retained_tail_rows'] = max_tail_rows
                        entry['peak_rss_bytes'] = (
                            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
                        )
                        print(json.dumps(entry), flush=True)
                    del acc
                    if entry['status'] != 'complete':
                        break
            if rows == 500_000 and any(r > rows for r in args.rows):
                completed = [e for e in report['runs'] if e['status'] == 'complete']
                if {e['backend'] for e in completed} != {'numpy', 'native'} or any(
                    e['status'] != 'complete' for e in report['runs']
                ):
                    report['larger_slice_skipped'] = '500k backend comparison did not complete.'
                    break
    finally:
        kernel._native = native
        report['source_stats_after'] = {str(p): stat(p) for p in paths}
        report['source_unchanged'] = before == report['source_stats_after']
        report['limitation'] = (
            'Slice hashes only; no full source authentication or preparation timing.'
        )
        args.output.write_text(json.dumps(report, indent=2) + '\n')
    if not report['source_unchanged']:
        raise RuntimeError('Source stat changed during benchmark.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--start', type=int, default=100_000_000)
    parser.add_argument('--rows', type=int, nargs='+', default=[500_000])
    parser.add_argument('--batches', type=int, nargs='+', default=[100_000])
    parser.add_argument(
        '--backends', nargs='+', choices=['numpy', 'native'], default=['numpy', 'native']
    )
    parser.add_argument('--sample-rate', type=float, default=30000)
    parser.add_argument('--seconds', type=float, default=60)
    run(parser.parse_args())
