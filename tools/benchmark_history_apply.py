"""Apply a heavily edited round with parent history, then use it in the next round.

Reproduces the shape of a real curation round: many saves, each with merges
and source-amplitude splits, on a synthetic sorting. Then:

1. ``apply_curation(keep_parent_history=True)`` with the default history
   memory budget (or ``--memory-bytes``), timed, with the phase reached;
2. ``prepare_large`` of the curated output for the next round (inherits the
   history);
3. opening the next round headless and restoring the earlier parents of the
   largest merged/split units.

Each step reports success, time, or the exact error. Nothing outside
``--output-dir`` is written.

    python tools/benchmark_history_apply.py --output-dir /tmp/history-bench \\
        --units 800 --spikes 20000000 --saves 31 --merges 6 --splits 4
"""

import argparse
import json
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_split_refresh import make_source  # noqa: E402


def step(name, function):
    started = time.perf_counter()
    try:
        value = function()
        print(
            json.dumps(
                {'step': name, 'ok': True, 'seconds': round(time.perf_counter() - started, 2)}
            ),
            flush=True,
        )
        return value
    except Exception as error:  # report every failure the same way
        print(
            json.dumps(
                {
                    'step': name,
                    'ok': False,
                    'seconds': round(time.perf_counter() - started, 2),
                    'error': f'{type(error).__name__}: {error}',
                    'where': traceback.format_exc().strip().splitlines()[-3:-1],
                }
            ),
            flush=True,
        )
        raise


def curate(bounded, args, rng):
    """Merges and amplitude splits over many saves, through the bounded supervisor."""
    from phy.apps.template.gui import TemplateController

    controller = TemplateController(
        dir_path=bounded, config_dir=args.output_dir / 'config', plugins=[], clear_cache=True
    )
    supervisor = controller.supervisor
    amplitudes = controller.model.amplitudes
    n_merges = n_splits = 0
    try:
        for _ in range(args.saves):
            for _ in range(args.merges):
                ids = supervisor.clustering.cluster_ids
                spc = supervisor.clustering.spikes_per_cluster
                candidates = [c for c in ids if len(spc[c])]
                pair = rng.choice(candidates, 2, replace=False)
                supervisor.merge([int(pair[0]), int(pair[1])])
                n_merges += 1
            for _ in range(args.splits):
                spc = supervisor.clustering.spikes_per_cluster
                ids = sorted(supervisor.clustering.cluster_ids, key=lambda c: -len(spc[c]))
                unit = int(ids[rng.integers(0, min(20, len(ids)))])
                threshold = float(np.median(amplitudes[spc[unit]]))
                try:
                    supervisor.split_source_amplitude(unit, threshold)
                    n_splits += 1
                except ValueError:
                    pass
            supervisor.save()
        return {
            'merges': n_merges,
            'splits': n_splits,
            'units': len(supervisor.clustering.cluster_ids),
        }
    finally:
        controller.close()


def restore_parents(bounded, args):
    """Restore the earlier parents of the first restorable units in the next round.

    Each restoration enters Merge mode; restoring another unit needs Merge mode
    left first, so the default restores one unit.
    """
    from phy.apps.template.gui import TemplateController

    controller = TemplateController(
        dir_path=bounded, config_dir=args.output_dir / 'config2', plugins=[], clear_cache=True
    )
    supervisor = controller.supervisor
    restored = 0
    try:
        for unit in list(supervisor.clustering.cluster_ids):
            if restored >= args.restores:
                break
            if int(unit) not in supervisor.clustering.spikes_per_cluster:
                continue  # replaced by an earlier restoration
            partitions = supervisor.earlier_parent_partitions(int(unit))
            if partitions:
                supervisor.restore_earlier_parents(int(unit), partitions[0]['node'])
                restored += 1
        return restored
    finally:
        controller.close()


def run(args):
    from phy.apps.large_recording.prepare import prepare_large
    from phy.apps.large_recording.replay import apply_curation

    rng = np.random.default_rng(args.seed)
    out = args.output_dir
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    params, duration = step(
        'make source',
        lambda: make_source(out / 'source', args.spikes, args.units, 16, args.hours, args.seed),
    )
    common = {
        'window_seconds': 30,
        'stratum_seconds': 3600,
        'bin_seconds': 3600,
        'seed': args.seed,
    }
    bounded = step(
        'prepare round 1',
        lambda: prepare_large(
            params, out / 'round1', duration_seconds=duration, max_spikes=args.max_spikes, **common
        ),
    )
    summary = step('curate round 1', lambda: curate(bounded, args, rng))
    print(json.dumps({'curation': summary}), flush=True)
    phases = []

    def progress(phase, done, total):
        now = time.perf_counter()
        if not phases or phases[-1][0] != phase:
            if phases:
                print(
                    json.dumps(
                        {'apply phase': phases[-1][0], 'seconds': round(now - phases[-1][1], 2)}
                    ),
                    flush=True,
                )
            phases.append((phase, now))

    kwargs = (
        {} if args.memory_bytes is None else {'parent_history_memory_bytes': args.memory_bytes}
    )
    profiler = None
    if args.profile:
        import cProfile

        profiler = cProfile.Profile()

    def apply():
        if profiler is not None:
            profiler.enable()
        try:
            return apply_curation(
                params,
                bounded,
                out / 'curated',
                batch_size=args.batch_size,
                workers=args.workers,
                progress=progress,
                keep_parent_history=True,
                **kwargs,
            )
        finally:
            if profiler is not None:
                profiler.disable()
                profiler.dump_stats(str(args.profile))

    curated = step('apply with parent history', apply)
    if phases:
        print(
            json.dumps(
                {
                    'apply phase': phases[-1][0],
                    'seconds': round(time.perf_counter() - phases[-1][1], 2),
                }
            ),
            flush=True,
        )
    if args.apply_only:
        return
    bounded2 = step(
        'prepare round 2',
        lambda: prepare_large(
            curated / 'params.py',
            out / 'round2',
            duration_seconds=duration,
            max_spikes=args.max_spikes,
            **common,
        ),
    )
    restored = step('restore earlier parents in round 2', lambda: restore_parents(bounded2, args))
    print(json.dumps({'restored': restored}), flush=True)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--units', type=int, default=800)
    parser.add_argument('--spikes', type=int, default=20_000_000)
    parser.add_argument('--hours', type=float, default=100.0)
    parser.add_argument('--max-spikes', type=int, default=1_000_000)
    parser.add_argument('--saves', type=int, default=31)
    parser.add_argument('--merges', type=int, default=6)
    parser.add_argument('--splits', type=int, default=4)
    parser.add_argument('--restores', type=int, default=1)
    parser.add_argument('--batch-size', type=int, default=1_000_000)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--memory-bytes', type=int, default=None)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--profile', type=Path, default=None, help='cProfile output for apply.')
    parser.add_argument('--apply-only', action='store_true', help='Stop after apply.')
    args = parser.parse_args()
    try:
        run(args)
    except Exception:
        sys.exit(1)


if __name__ == '__main__':
    main()
