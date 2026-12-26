"""GUI-thread cost of amplitude splits in a bounded GUI with live summaries.

Builds a synthetic sorting (many units, mixed templates, 64 channels), prepares a
bounded package, opens the bounded GUI offscreen with the default views, waits
for the initial full summaries, then performs amplitude splits of the largest
units. For each split it reports:

- ``split_s``: the split call itself;
- ``busy_s``: GUI-thread time not available to the event loop, from the split
  until live summaries are idle again (heartbeat gaps over 30 ms);
- ``settle_s``: wall time until live summaries are idle again.

``--profile`` prints the main-thread functions with the most cumulative time
over all splits. Nothing is saved; all files live under ``--output-dir``.

    QT_QPA_PLATFORM=offscreen python tools/benchmark_split_refresh.py \\
        --output-dir /tmp/split-bench --units 750 --spikes 20000000 --splits 5
"""

import argparse
import cProfile
import io
import json
import pstats
import shutil
import time
from pathlib import Path

import numpy as np

HEARTBEAT_MS = 10
BUSY_GAP_S = 0.03


def make_source(path, spikes, units, channels, hours, seed, batch=5_000_000):
    """Units with a main template plus a minority of neighbouring templates."""
    rng = np.random.default_rng(seed)
    path.mkdir(parents=True)
    sample_rate = 30_000
    num_samples = int(hours * 3600 * sample_rate)
    out = {
        name: np.lib.format.open_memmap(path / name, mode='w+', dtype=dtype, shape=(spikes,))
        for name, dtype in (
            ('spike_times.npy', np.int64),
            ('spike_clusters.npy', np.int32),
            ('spike_templates.npy', np.int32),
            ('amplitudes.npy', np.float32),
        )
    }
    # Unequal unit sizes, as in real sortings.
    weights = rng.pareto(1.2, units) + 0.05
    weights /= weights.sum()
    for start in range(0, spikes, batch):
        stop = min(start + batch, spikes)
        n = stop - start
        rows = np.arange(start, stop, dtype=np.int64)
        out['spike_times.npy'][start:stop] = rows * (num_samples - 1) // spikes
        clusters = rng.choice(units, n, p=weights).astype(np.int32)
        templates = clusters.copy()
        other = rng.random(n) < 0.2
        templates[other] = np.clip(
            clusters[other] + rng.integers(-3, 4, other.sum()), 0, units - 1
        )
        out['spike_clusters.npy'][start:stop] = clusters
        out['spike_templates.npy'][start:stop] = templates
        out['amplitudes.npy'][start:stop] = rng.gamma(4.0, 5.0, n).astype(np.float32)
    for array in out.values():
        array.flush()
        array._mmap.close()

    n_samples = 41
    centers = rng.integers(0, channels, units)
    t = np.arange(n_samples) - n_samples // 2
    shape = -np.exp(-(t**2) / 8.0)
    distance = np.abs(np.arange(channels)[None, :] - centers[:, None])
    templates = shape[None, :, None] * np.exp(-distance / 3.0)[:, None, :]
    np.save(path / 'templates.npy', templates.astype(np.float32))
    np.save(path / 'channel_map.npy', np.arange(channels, dtype=np.int32))
    positions = np.column_stack(
        (np.tile([0.0, 32.0], channels)[:channels], np.arange(channels) * 10.0)
    )
    np.save(path / 'channel_positions.npy', positions.astype(np.float32))
    (path / 'params.py').write_text(
        f'sample_rate = {sample_rate}.0\nnum_samples = {num_samples}\n'
        f"n_channels_dat = {channels}\ndtype = 'int16'\ndat_path = None\n",
        encoding='utf-8',
    )
    return path / 'params.py', hours * 3600


def summaries_idle(service):
    return service._running is None and not service._pending and not service._timer.isActive()


def wait(app, predicate, timeout):
    deadline = time.perf_counter() + timeout
    while not predicate():
        if time.perf_counter() > deadline:
            raise TimeoutError('Live summaries did not settle.')
        app.processEvents()
        time.sleep(0.002)


class Heartbeat:
    """Sum GUI-thread gaps between timer ticks longer than BUSY_GAP_S."""

    def __init__(self):
        from phy.gui.qt import QTimer

        self.last = time.perf_counter()
        self.busy = 0.0
        self.timer = QTimer()
        self.timer.timeout.connect(self._tick)
        self.timer.start(HEARTBEAT_MS)

    def _tick(self):
        now = time.perf_counter()
        gap = now - self.last
        if gap > BUSY_GAP_S:
            self.busy += gap - HEARTBEAT_MS / 1000
        self.last = now

    def reset(self):
        self.last = time.perf_counter()
        self.busy = 0.0


def run(args):
    from phy.apps.large_recording.prepare import prepare_large
    from phy.apps.template.gui import TemplateController
    from phy.gui.qt import QApplication

    out = args.output_dir
    if out.exists() and not args.reuse:
        shutil.rmtree(out)
    params = out / 'source' / 'params.py'
    bounded = out / 'bounded'
    if not bounded.exists():
        started = time.perf_counter()
        params, duration = make_source(
            out / 'source', args.spikes, args.units, args.channels, args.hours, args.seed
        )
        prepare_large(
            params,
            bounded,
            duration_seconds=duration,
            max_spikes=args.max_spikes,
            window_seconds=args.window_seconds,
            stratum_seconds=3600,
            bin_seconds=3600,
            seed=args.seed,
        )
        print(f'prepared in {time.perf_counter() - started:.1f} s', flush=True)
    work = out / 'work'
    if work.exists():
        shutil.rmtree(work)
    shutil.copytree(bounded, work)

    app = QApplication.instance() or QApplication([])
    controller = TemplateController(
        dir_path=work, config_dir=out / 'config', plugins=[], clear_cache=True
    )
    gui = controller.create_gui(do_prompt_save=False)
    gui.show()
    service = controller._live_summaries
    supervisor = controller.supervisor
    started = time.perf_counter()
    app.processEvents()
    wait(app, lambda: summaries_idle(service), args.timeout)
    first = supervisor.clustering.cluster_ids[0]
    if controller.get_full_count(first) is None:
        raise RuntimeError(f'Live summaries unavailable: {service.status(first)}')
    print(
        f'{len(supervisor.clustering.cluster_ids)} units, initial summaries in '
        f'{time.perf_counter() - started:.1f} s',
        flush=True,
    )

    from phy.cluster.supervisor import Supervisor

    rows = [0]
    original_info = Supervisor.get_cluster_info

    def counted_info(self, *a, **k):
        rows[0] += 1
        return original_info(self, *a, **k)

    Supervisor.get_cluster_info = counted_info
    heartbeat = Heartbeat()
    profile = cProfile.Profile() if args.profile else None
    results = []
    try:
        for _ in range(args.splits):
            spc = supervisor.clustering.spikes_per_cluster
            unit = max(supervisor.clustering.cluster_ids, key=lambda c: len(spc[c]))
            threshold = float(np.median(controller.model.amplitudes[spc[unit]]))
            supervisor.select([unit])
            wait(app, lambda: summaries_idle(service), args.timeout)
            for _ in range(20):
                app.processEvents()
            heartbeat.reset()
            rows[0] = 0
            if profile:
                profile.enable()
            t0 = time.perf_counter()
            supervisor.split_source_amplitude(unit, threshold)
            t1 = time.perf_counter()
            app.processEvents()
            wait(app, lambda: summaries_idle(service), args.timeout)
            t2 = time.perf_counter()
            for child in supervisor.clustering.cluster_ids[-2:]:
                assert controller.get_full_count(child) is not None
            if profile:
                profile.disable()
            busy = heartbeat.busy  # its first gap includes the split call
            results.append(
                {
                    'unit': int(unit),
                    'split_s': t1 - t0,
                    'busy_s': busy,
                    'settle_s': t2 - t0,
                    'rows_built': rows[0],
                }
            )
            print(
                json.dumps(
                    {k: round(v, 3) if isinstance(v, float) else v for k, v in results[-1].items()}
                ),
                flush=True,
            )
    finally:
        gui.close()
        controller.close()

    busy = np.array([r['busy_s'] for r in results])
    print(f'busy median {np.median(busy):.2f} s, range {busy.min():.2f}-{busy.max():.2f} s')
    if profile:
        stream = io.StringIO()
        stats = pstats.Stats(profile, stream=stream)
        stats.dump_stats(args.output_dir / 'split-profile.pstats')
        stats.sort_stats('cumulative').print_stats(r'phy/(apps|cluster|gui|plot)/', args.profile)
        stats.sort_stats('tottime').print_stats(args.profile)
        print(stream.getvalue())


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--units', type=int, default=750)
    parser.add_argument('--spikes', type=int, default=20_000_000)
    parser.add_argument('--channels', type=int, default=64)
    parser.add_argument('--hours', type=float, default=100.0)
    parser.add_argument('--max-spikes', type=int, default=1_000_000)
    parser.add_argument('--window-seconds', type=float, default=30.0)
    parser.add_argument('--splits', type=int, default=5)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--timeout', type=float, default=600.0)
    parser.add_argument('--profile', type=int, default=0, help='print this many profile rows')
    parser.add_argument('--reuse', action='store_true', help='reuse a prepared package')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
