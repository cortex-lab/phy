"""Bounded preparation benchmarks; fixtures are new copies, originals read only.

Create a finite engineering fixture, then run each worker variant in a fresh
process. Exposure in the fixture is synthetic; this is not biological validation.
Never run timing variants concurrently. Run --help for the two explicit modes.
"""

import argparse
import hashlib
import json
import os
import platform
import resource
import shutil
import sys
from contextlib import nullcontext
from pathlib import Path
from threading import Event, Thread
from time import perf_counter

import numpy as np


class UsageSampler:
    """Optional Linux observed peaks; separate from uninstrumented timing trials."""

    def __init__(self, context):
        self.context, self.stop = context, Event()
        self.samples, self.errors = [], []
        self.thread = Thread(target=self.run, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()
        if self.errors:
            raise RuntimeError(f'Resource sampler failed: {self.errors[0]}')

    def run(self):
        try:
            while not self.stop.is_set():
                pids = [os.getpid()] + [w.process.pid for w in tuple(self.context.workers)]
                pss, present = 0, []
                for pid in pids:
                    try:
                        raw = Path(f'/proc/{pid}/smaps_rollup').read_text()
                    except (FileNotFoundError, ProcessLookupError):
                        continue
                    pss += (
                        int(
                            next(
                                line.split()[1]
                                for line in raw.splitlines()
                                if line.startswith('Pss:')
                            )
                        )
                        * 1024
                    )
                    present.append(pid)
                logical = allocated = 0
                for path in self.context.directory.rglob('*'):
                    try:
                        st = path.stat()
                    except FileNotFoundError:
                        continue
                    if path.is_file():
                        logical += st.st_size
                        allocated += st.st_blocks * 512
                self.samples.append(
                    {
                        'seconds': perf_counter(),
                        'pids': present,
                        'pss_bytes': pss,
                        'scratch_logical_bytes': logical,
                        'scratch_allocated_bytes': allocated,
                    }
                )
                self.stop.wait(0.1)
        except Exception as error:
            self.errors.append(str(error))


def digest(value):
    return hashlib.sha256(memoryview(np.ascontiguousarray(value)).cast('B')).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block := stream.read(8 * 1048576):
            h.update(block)
    return h.hexdigest()


def signature(path):
    s = path.stat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def copy_rows(source, target, start, rows):
    original = np.load(source, mmap_mode='r', allow_pickle=False)
    if original.ndim not in (1, 2) or (original.ndim == 2 and original.shape[1] != 1):
        raise ValueError('Scalar source rows required.')
    if original.dtype.kind not in 'iuf' or start + rows > len(original):
        raise ValueError('Unsupported scalar dtype or source slice.')
    with source.open('rb') as incoming, target.open('xb') as outgoing:
        np.lib.format.write_array_header_2_0(
            outgoing,
            {
                'descr': np.lib.format.dtype_to_descr(original.dtype),
                'fortran_order': False,
                'shape': (rows,),
            },
        )
        incoming.seek(original.offset + start * original.dtype.itemsize)
        remaining = rows * original.dtype.itemsize
        while remaining:
            block = incoming.read(min(remaining, 8 * 1048576))
            if not block:
                raise ValueError('Truncated source slice.')
            outgoing.write(block)
            remaining -= len(block)
    del original


def fixture(args):
    from phy.apps.large_recording.correlogram_graph import build_pair_graph
    from phy.apps.large_recording.prepare import prepare_large

    if not 0 < args.rows <= 20_000_000 or args.start < 0 or args.output.exists():
        raise ValueError('Require a fresh destination and 1..20M rows.')
    names = ('spike_times.npy', 'spike_clusters.npy', 'spike_templates.npy', 'amplitudes.npy')
    paths = [args.source / n for n in names]
    before = {str(p): signature(p) for p in paths}
    pairs, graph = build_pair_graph(args.original_package)
    args.output.mkdir(parents=True)
    source = args.output / 'source'
    source.mkdir()
    for name in names:
        copy_rows(args.source / name, source / name, args.start, args.rows)
    for name in (
        'templates.npy',
        'template_ind.npy',
        'similar_templates.npy',
        'channel_map.npy',
        'channel_positions.npy',
    ):
        path = args.source / name
        if path.exists():
            shutil.copyfile(path, source / name)
    last = int(np.load(source / 'spike_times.npy', mmap_mode='r')[-1])
    (source / 'params.py').write_text(
        f'sample_rate = 30000.0\nnum_samples = {last + 1}\n'
        'dat_path = None\nn_channels_dat = 96\ndtype = "int16"\n'
    )
    units = np.unique(pairs)
    (source / 'cluster_group.tsv').write_text(
        'cluster_id\tgroup\n' + ''.join(f'{int(u)}\tunsorted\n' for u in units)
    )
    np.save(args.output / 'pairs.npy', pairs)
    prepared = prepare_large(
        source / 'params.py',
        args.output / 'bounded',
        max_spikes=10000,
        window_seconds=1,
        stratum_seconds=3600,
        bin_seconds=3600,
    )
    after = {str(p): signature(p) for p in paths}
    if before != after:
        raise RuntimeError('Original source changed during fixture copy.')
    report = {
        'kind': 'finite engineering copy; synthetic full-span exposure; no biological claim',
        'source_rows': [args.start, args.start + args.rows],
        'original_stats_before': before,
        'original_stats_after': after,
        'source_unchanged': True,
        'pairs': len(pairs),
        'pair_sha256': digest(pairs),
        'graph': graph,
        'prepared': str(prepared),
        'fixture_sha256': {n: file_digest(source / n) for n in names},
    }
    (args.output / 'fixture.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'fixture': str(args.output), 'rows': args.rows, 'pairs': len(pairs)}))


def run(args):
    from phy.apps.large_recording.correlograms import CorrelogramGrid
    from phy.apps.large_recording.live_summaries import LiveSummaryEngine
    from phy.apps.large_recording.parallel_preparation import PreparationContext

    if args.output.exists():
        raise ValueError('Use a fresh benchmark report path.')
    description = json.loads((args.fixture / 'fixture.json').read_text())
    source = args.fixture / 'source'
    before = {n: signature(source / n) for n in description['fixture_sha256']}
    pairs = np.load(args.fixture / 'pairs.npy', allow_pickle=False)
    if digest(pairs) != description['pair_sha256']:
        raise ValueError('Fixture graph changed.')
    report = {
        'fixture': description,
        'workers': args.workers,
        'bin_size': args.bin_size,
        'memory_bytes': args.memory_bytes,
        'temp_bytes': args.temp_bytes,
        'cache': 'uncontrolled OS cache; no cold-cache claim',
        'environment': {
            'python': sys.version,
            'numpy': np.__version__,
            'platform': platform.platform(),
        },
        'fixture_stats_before': before,
        'code_sha256': {},
    }
    directory = Path(__file__).resolve().parents[1] / 'phy/apps/large_recording'
    for name in (
        'parallel_preparation.py',
        'preparation_resources.py',
        'preparation_worker.py',
        'correlograms.py',
        '_correlograms.c',
        'refractory.py',
    ):
        report['code_sha256'][name] = file_digest(directory / name)
    from phy.apps.large_recording.correlograms import _native

    report['native'] = (
        {'file': str(_native.__file__), 'sha256': file_digest(Path(_native.__file__))}
        if _native is not None
        else None
    )
    with LiveSummaryEngine(
        args.fixture / 'bounded', batch_size=args.batch_size, max_bytes=args.memory_bytes
    ) as reader:
        started = perf_counter()
        with PreparationContext(
            reader,
            pairs,
            CorrelogramGrid(reader.manifest['sample_rate'], args.bin_size),
            workers=args.workers,
            memory_bytes=args.memory_bytes,
            temp_bytes=args.temp_bytes,
            batch_size=args.batch_size,
            task_rows=args.task_rows,
        ) as context:
            with UsageSampler(context) if args.sample_usage else nullcontext() as sampler:
                context.prepare_decisions(bitmap=True)
                decisions_done = perf_counter()
                rp = {}
                for unit, result in context.counters():
                    rp[str(unit)] = {
                        k: digest(v) if isinstance(v, np.ndarray) else v for k, v in result.items()
                    }
                count_started = perf_counter()
                result = context.count()
                count_done = perf_counter()
                semantic = {
                    'raw': digest(result.raw.counts),
                    'near': digest(result.near_counts) if hasattr(result, 'near_counts') else None,
                    'autos': {str(u): digest(a.pair(u, u)) for u, a in result.autos.items()},
                    'unavailable': result.unavailable,
                    'rp': rp,
                }
                report.update(
                    decision_wall_seconds=decisions_done - started,
                    count_wall_seconds=count_done - count_started,
                    full_wall_seconds=count_done - started,
                    semantic=semantic,
                    stats=context.stats,
                )
            if sampler is not None:
                report['resource_samples'] = sampler.samples
                report['resource_sample_scope'] = (
                    'Linux /proc aggregate PSS and scratch at nominal 100ms; observed lower bounds, adds profiling overhead; not timing comparison'
                )
    report['parent_peak_rss_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    report['fixture_stats_after'] = {n: signature(source / n) for n in before}
    assert report['fixture_stats_before'] == report['fixture_stats_after']
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    'workers',
                    'decision_wall_seconds',
                    'count_wall_seconds',
                    'full_wall_seconds',
                )
            }
        )
    )


def history(args):
    from phy.apps.large_recording.curation import BoundedSession
    from phy.apps.large_recording.replay import apply_curation
    from phy.apps.large_recording.source import Source

    description = json.loads((args.fixture / 'fixture.json').read_text())
    rows = description['source_rows'][1] - description['source_rows'][0]
    if rows > 20_000_000 or args.output.exists():
        raise ValueError('Require a fresh destination and a finite fixture of at most 20M rows.')
    source = args.fixture / 'source'
    before = {p.name: file_digest(p) for p in source.iterdir() if p.is_file()}
    args.output.mkdir()
    bounded = args.output / 'bounded'
    shutil.copytree(args.fixture / 'bounded', bounded)
    with BoundedSession(bounded) as session:
        units, counts = np.unique(session.assignments, return_counts=True)
        parents = units[np.argsort(-counts)[:2]].tolist()
        if len(parents) != 2:
            raise ValueError('Two units with retained evidence are required.')
        target = session.next_cluster_id
        session.record_merge(parents, target)
        session.save()
    started = perf_counter()
    output = apply_curation(
        source / 'params.py',
        bounded,
        args.output / 'curated',
        batch_size=100000,
        keep_parent_history=True,
    )
    elapsed = perf_counter() - started
    checked = perf_counter()
    original = np.load(source / 'spike_clusters.npy', mmap_mode='r').reshape(-1)
    with Source(output / 'params.py') as exported:
        for start in range(0, rows, 100000):
            labels = original[start : start + 100000]
            expected = np.where(np.isin(labels, parents), target, labels)
            np.testing.assert_array_equal(
                exported.arrays['spike_clusters.npy'][start : start + len(labels)],
                expected,
            )
        catalog = exported.parent_history
        atoms = len(catalog['atoms'])
        counts = catalog['counts']
        assert sum(counts) == rows
    assert before == {p.name: file_digest(p) for p in source.iterdir() if p.is_file()}
    files = {
        str(p.relative_to(output)): p.stat().st_size
        for p in (output / '_phy_parent_history').rglob('*')
        if p.is_file()
    }
    directory = Path(__file__).resolve().parents[1] / 'phy/apps/large_recording'
    report = {
        'fixture': description,
        'rows': rows,
        'parents': parents,
        'target': target,
        'export_seconds': elapsed,
        'verification_seconds': perf_counter() - checked,
        'history_bytes': sum(files.values()),
        'files': files,
        'atoms': atoms,
        'source_unchanged': True,
        'assignment_oracle': 'original labels with the two-parent union',
        'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'memory_scope': 'RSS includes interpreter and mapped file pages; history working cap is 64MiB',
        'code_sha256': {
            p.name: file_digest(p)
            for p in [
                *directory.glob('history*.py'),
                directory / 'parent_history.py',
                directory / 'replay.py',
                directory / 'source.py',
                directory / '_immutable.py',
            ]
        },
    }
    (args.output / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
    print(
        json.dumps(
            {k: report[k] for k in ('rows', 'export_seconds', 'history_bytes', 'peak_rss_bytes')}
        )
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    create = sub.add_parser('fixture')
    create.add_argument('output', type=Path)
    create.add_argument('--source', required=True, type=Path)
    create.add_argument('--original-package', required=True, type=Path)
    create.add_argument('--start', type=int, default=100000000)
    create.add_argument('--rows', type=int, default=500000)
    create.set_defaults(function=fixture)
    measure = sub.add_parser('run')
    measure.add_argument('--fixture', required=True, type=Path)
    measure.add_argument('--output', required=True, type=Path)
    measure.add_argument('--workers', type=int, default=1)
    measure.add_argument('--bin-size', type=float, default=0.0002)
    measure.add_argument('--sample-usage', action='store_true')
    measure.add_argument('--memory-bytes', type=int, default=4 * 1024**3)
    measure.add_argument('--temp-bytes', type=int, default=4 * 1024**3)
    measure.add_argument('--batch-size', type=int, default=100000)
    measure.add_argument('--task-rows', type=int, default=5000000)
    measure.set_defaults(function=run)
    keep = sub.add_parser('history')
    keep.add_argument('--fixture', required=True, type=Path)
    keep.add_argument('--output', required=True, type=Path)
    keep.set_defaults(function=history)
    options = parser.parse_args()
    options.function(options)
