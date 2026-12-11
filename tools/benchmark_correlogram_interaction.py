"""Native Qt key-to-frame probe on a disposable copy of a prepared Carl fixture.

Uses the real session, service, workers and sampled provider. Covered queries must
not read spikes. Run sequentially, with no tests/profilers competing for the host.
The frame endpoint is Qt frameSwapped, not physical monitor presentation.
"""

import argparse
import cProfile
import hashlib
import json
import shutil
import tempfile
import time
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np


def wait(app, predicate, timeout=30):
    deadline = perf_counter() + timeout
    while not predicate():
        if perf_counter() > deadline:
            raise TimeoutError('Timed out waiting for a verified native frame.')
        app.processEvents()
        time.sleep(0.001)


def clique(catalog, count):
    adjacency = {}
    for key in catalog.index['records']:
        if not key.startswith('raw:'):
            continue
        a, b = map(int, key.split(':')[1:])
        adjacency.setdefault(a, set())
        adjacency.setdefault(b, set())
        if a != b:
            adjacency[a].add(b)
            adjacency[b].add(a)
    for seed in sorted(adjacency):
        selected, remaining = [seed], adjacency[seed].copy()
        while remaining and len(selected) < count:
            unit = max(remaining, key=lambda u: (len(adjacency[u] & remaining), -u))
            selected.append(unit)
            remaining &= adjacency[unit]
        if len(selected) == count:
            return sorted(selected)
    raise ValueError(f'No covered {count}-unit clique in fixture.')


def fingerprint(values):
    digest = hashlib.sha256()
    for pair, value in sorted(values.items()):
        digest.update(str(pair).encode())
        digest.update(value['counts'].tobytes())
    return digest.hexdigest()


def run(args):
    from phylib.utils import Bunch
    from PyQt5.QtGui import QImage
    from PyQt5.QtTest import QTest

    from phy.apps.large_recording import correlogram_engine
    from phy.apps.large_recording.correlogram_engine import CorrelogramEngine
    from phy.apps.large_recording.correlogram_service import CorrelogramService
    from phy.apps.large_recording.correlogram_store import read_prepared_grid
    from phy.apps.large_recording.correlograms import CorrelogramGrid
    from phy.apps.large_recording.curation import BoundedSession
    from phy.apps.large_recording.live_summaries import LiveSummaryEngine
    from phy.apps.large_recording.statistics import window_correlograms
    from phy.apps.large_recording.views import SampledCorrelogramView
    from phy.gui import GUI
    from phy.gui.qt import QApplication, QPoint, Qt, create_app

    if args.output.exists():
        raise ValueError('Use a fresh output report path.')
    app = create_app()
    report = {
        'scope': 'Warm real service, QTest key delivery to actually focused native canvas; '
        'endpoint frameSwapped with latest exact displayed data; Mesa/Xvfb, '
        'not physical monitor latency. Disposable package copy; source inputs forbidden.',
        'cases': [],
        'code_sha256': {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (
                Path('phy/apps/large_recording/views.py'),
                Path('phy/apps/large_recording/correlogram_service.py'),
                Path('phy/cluster/views/correlogram.py'),
                Path('phy/plot/gloo/variable.py'),
            )
        },
    }
    reads = {'spike_inputs': 0}

    def forbidden(*args, **kwargs):
        reads['spike_inputs'] += 1
        raise AssertionError('Covered interaction attempted a timestamp/source sweep.')

    with tempfile.TemporaryDirectory(prefix='phy-correlogram-interaction-') as directory:
        directory = Path(directory)
        package = directory / 'bounded'
        shutil.copytree(args.package, package)
        hint, catalog = read_prepared_grid(package, with_catalog=True)
        grid = CorrelogramGrid(**{k: hint[k] for k in ('sample_rate', 'bin_size', 'window_size')})
        manifest = json.loads((package / '_phy_curation_manifest.json').read_text())
        ticks = np.load(package / 'spike_times.npy').reshape(-1)
        windows = np.load(package / manifest['windows_file'])
        with (
            BoundedSession(package) as session,
            LiveSummaryEngine(package) as source,
            patch.object(correlogram_engine, 'source_batches', forbidden),
            patch.object(correlogram_engine, 'timestamp_batches', forbidden),
        ):
            truth_engine = CorrelogramEngine(source)
            truth_engine.catalog = catalog
            controller = Bunch(dir_path=package, bounded_session=session)
            service = CorrelogramService(controller)

            def sampled(ids, width, window, **policy):
                return window_correlograms(
                    ticks,
                    session.assignments,
                    windows,
                    ids,
                    grid.sample_rate,
                    width,
                    window,
                    return_baseline=True,
                    display_normalized=True,
                    **policy,
                )

            gui = GUI(config_dir=directory / 'config')
            gui.resize(1280, 900)
            view = SampledCorrelogramView(
                correlograms=sampled,
                exclusion_correlograms=sampled,
                sample_rate=grid.sample_rate,
                full_service=service,
            )
            view.attach(gui)
            view.deduplicate_full_acg = False
            gui.show()
            receipt, pending = {}, {}
            plots = []
            original_data, original_plot = view.get_clusters_data, view.plot

            def data(*a, **k):
                result = original_data(*a, **k)
                receipt.update(
                    key=(tuple(view.cluster_ids), view.exclude_auto, view.exclude_cross),
                    generation=service._generation,
                    bunches=result,
                )
                return result

            def plot(*a, **k):
                start = perf_counter()
                value = original_plot(*a, **k)
                plots.append(
                    {'seconds': perf_counter() - start, 'generation': service._generation}
                )
                return value

            view.get_clusters_data, view.plot = data, plot

            def swapped():
                if not pending or pending.get('done'):
                    return
                bunches = receipt.get('bunches', ())
                if (
                    receipt.get('key') == pending['key']
                    and receipt.get('generation') == service._generation
                    and len(bunches) == len(view.cluster_ids) ** 2
                    and all(b.full for b in bunches)
                ):
                    pending.update(done=True, seconds=perf_counter() - pending['start'])

            view.canvas.frameSwapped.connect(swapped)
            try:
                for count in args.units:
                    ids = clique(catalog, count)
                    truth = {
                        (auto, cross): truth_engine.resolve(
                            session.membership_snapshot(ids),
                            grid,
                            dedup=False,
                            exclude_auto=auto,
                            exclude_cross=cross,
                        )
                        for auto, cross in (
                            (False, False),
                            (True, False),
                            (True, True),
                            (False, True),
                        )
                    }
                    hashes = {str(key): fingerprint(value) for key, value in truth.items()}
                    view.exclude_auto = view.exclude_cross = False
                    view.cluster_ids = ids
                    pending.clear()
                    pending.update(key=(tuple(ids), False, False), start=perf_counter())
                    view.plot()
                    wait(app, lambda: pending.get('done'))
                    wait(app, lambda: service.state == 'complete')
                    # Drain the other lane so warm timing starts from a stable display.
                    for _ in range(10):
                        app.processEvents()
                        time.sleep(0.01)
                    view.canvas.requestActivate()
                    wait(app, lambda: QApplication.focusWindow() == view.canvas)
                    trials = []
                    for _ in range(args.repeats):
                        for key, modifier, auto, cross in (
                            (Qt.Key_D, Qt.NoModifier, True, False),
                            (Qt.Key_D, Qt.ShiftModifier, True, True),
                            (Qt.Key_D, Qt.NoModifier, False, True),
                            (Qt.Key_D, Qt.ShiftModifier, False, False),
                        ):
                            before = len(plots)
                            pending.clear()
                            pending.update(key=(tuple(ids), auto, cross), start=perf_counter())
                            QTest.keyClick(view.canvas, key, modifier)
                            assert (view.exclude_auto, view.exclude_cross) == (auto, cross)
                            wait(app, lambda: pending.get('done'))
                            expected = truth[auto, cross]
                            assert fingerprint(service.results) == hashes[str((auto, cross))]
                            for bunch in receipt['bunches']:
                                i, j = bunch.pair_index
                                a, b = ids[i], ids[j]
                                raw = expected.get((a, b), expected.get((b, a)))['counts']
                                if (a, b) not in expected:
                                    raw = raw[::-1]
                                np.testing.assert_array_equal(
                                    bunch.correlogram, raw * grid.display_weights()
                                )
                            trials.append(
                                {
                                    'auto': auto,
                                    'cross': cross,
                                    'seconds': pending['seconds'],
                                    'plots_to_frame': len(plots) - before,
                                }
                            )
                            for _ in range(5):
                                app.processEvents()
                                time.sleep(0.01)
                    image = view.canvas.grabFramebuffer().convertToFormat(QImage.Format_RGBA8888)
                    assert not image.isNull()
                    pixels = image.bits().asstring(image.byteCount())
                    image_path = args.output.with_name(args.output.stem + f'-{count}.png')
                    image.save(str(image_path))
                    profiler = cProfile.Profile()
                    profiler.runcall(view.plot)
                    profiler.dump_stats(
                        str(args.output.with_name(args.output.stem + f'-{count}.prof'))
                    )
                    report['cases'].append(
                        {
                            'units': ids,
                            'trials': trials,
                            'pixel_sha256': hashlib.sha256(pixels).hexdigest(),
                            'frame_size': [image.width(), image.height()],
                            'truth_sha256': hashes,
                            'plot_seconds': plots[-1]['seconds'],
                        }
                    )
                if args.stress:
                    import gc

                    from phy.gui.tasks import heavy_io

                    ids = report['cases'][0]['units']
                    snapshot = session.snapshot()
                    original_memberships = session.membership_snapshot(ids)
                    expected = truth_engine.resolve(original_memberships, grid, dedup=False)
                    expected_hash = fingerprint(expected)
                    memory, max_queue, max_pending = [], 0, 0
                    for cycle in range(12):
                        view.cluster_ids = ids
                        view.exclude_auto = view.exclude_cross = False
                        view._update_exclusion()
                        view.canvas.requestActivate()
                        wait(app, lambda: QApplication.focusWindow() == view.canvas)
                        # Block only the demand lane. Missing split cells must
                        # cancel here, before any source sweep can start.
                        with heavy_io(lambda: None):
                            for key, modifier in (
                                (Qt.Key_D, Qt.NoModifier),
                                (Qt.Key_D, Qt.ShiftModifier),
                                (Qt.Key_D, Qt.NoModifier),
                                (Qt.Key_D, Qt.ShiftModifier),
                            ):
                                QTest.keyClick(view.canvas, key, modifier)
                            target = session.next_cluster_id
                            session.record_merge(ids[:2], target)
                            view.cluster_ids = [target] + ids[2:]
                            view.plot()
                            app.processEvents()
                            session.restore(snapshot)
                            children = [session.next_cluster_id, session.next_cluster_id + 1]
                            session.record_threshold_split(
                                ids[0],
                                children,
                                {
                                    'attribute': 'amplitudes.npy',
                                    'operator': '>=',
                                    'threshold': 0,
                                    'nonfinite': 'keep',
                                },
                            )
                            view.cluster_ids = children
                            view.plot()
                            app.processEvents()
                            session.restore(snapshot)
                            view.cluster_ids = ids
                            pending.clear()
                            pending.update(key=(tuple(ids), False, False), start=perf_counter())
                            view.plot()
                            wait(app, lambda: pending.get('done'))
                            assert fingerprint(service.results) == expected_hash
                            assert session.membership_snapshot(ids) == original_memberships
                        # Give the cancelled old lane and latest queued request
                        # time to drain before checking retained state.
                        for _ in range(10):
                            app.processEvents()
                            time.sleep(0.005)
                        assert fingerprint(service.results) == expected_hash
                        assert receipt['generation'] == service._generation
                        max_queue = max(max_queue, *(w.jobs.qsize() for w in service._workers))
                        with service._delivery.lock:
                            max_pending = max(max_pending, len(service._delivery.pending))
                        assert max_queue <= 1 and max_pending <= 2
                        gc.collect()
                        usage = Path('/proc/self/smaps_rollup').read_text()
                        memory.append(
                            {
                                line.split(':')[0]: int(line.split()[1]) * 1024
                                for line in usage.splitlines()
                                if line.startswith(('Pss:', 'Rss:'))
                            }
                        )
                    final_frame = view.canvas.grabFramebuffer().convertToFormat(
                        QImage.Format_RGBA8888
                    )
                    final_pixels = final_frame.bits().asstring(final_frame.byteCount())
                    final_pixel_hash = hashlib.sha256(final_pixels).hexdigest()
                    assert final_pixel_hash == report['cases'][0]['pixel_sha256']
                    report['stress'] = {
                        'cycles': 12,
                        'key_toggles': 48,
                        'merges': 12,
                        'splits': 12,
                        'restores': 24,
                        'verified_final_memberships': True,
                        'verified_final_pixels': final_pixel_hash,
                        'verified_final_counts': expected_hash,
                        'max_job_queue_observed': max_queue,
                        'max_delivery_lanes_observed': max_pending,
                        'memory_after_cycle_bytes': memory,
                        'scope': 'Real merge/split/undo and rapid native key requests; demand lease held '
                        'during missing split work, then cancelled and restored to covered '
                        'selection. No uncancelled full split throughput claim.',
                    }
            finally:
                gui.close()
                service.close()
                wait(app, lambda: all(not w.thread.is_alive() for w in service._workers))
    report['reads'] = reads
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    for case in report['cases']:
        print(
            json.dumps(
                {
                    'units': len(case['units']),
                    'latency_p50_p95_max': np.percentile(
                        [t['seconds'] for t in case['trials']], [50, 95, 100]
                    ).tolist(),
                    'plots_to_frame': [t['plots_to_frame'] for t in case['trials']],
                }
            )
        )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('package', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--units', type=int, nargs='+', default=[16, 32])
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--stress', action='store_true')
    run(parser.parse_args())
