"""Measure prepared policy queries on an existing, copied Carl benchmark package.

This never opens original spike arrays. Build an attachment on a disposable copy
with build-correlogram-summaries first. Results include catalog reads and prohibit
both timestamp and raw-source demand; warm latency excludes drawing.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np


def render(selected, results, grid):
    """Time complete native-GL redraws separately from worker queries."""
    import tempfile

    from phylib.utils import Bunch

    from phy.apps.large_recording.views import SampledCorrelogramView
    from phy.gui import GUI
    from phy.gui.qt import QApplication, create_app

    create_app()

    def forbidden(*args, **kwargs):
        raise AssertionError('Complete full grid must not compute sampled histograms.')

    service = Bunch(
        results=results,
        message='',
        prepared_grid=grid.binding,
        request=lambda *a, **k: None,
        close=lambda: None,
        changed=Bunch(connect=lambda callback: None),
    )
    times = []
    with tempfile.TemporaryDirectory(prefix='phy-correlogram-render-') as directory:
        gui = GUI(config_dir=Path(directory))
        view = SampledCorrelogramView(
            correlograms=forbidden, sample_rate=grid.sample_rate, full_service=service
        )
        gui.add_view(view)
        gui.show()
        view.cluster_ids = selected
        try:
            for _ in range(6):
                start = perf_counter()
                view.plot()
                QApplication.processEvents()
                frame = view.canvas.grabFramebuffer()
                if frame.isNull():
                    raise RuntimeError('Native OpenGL framebuffer is unavailable.')
                times.append(perf_counter() - start)
        finally:
            gui.close()
            QApplication.processEvents()
    return {
        'seconds': times,
        'scope': f'plot + Qt event processing + framebuffer readback; six complete {len(selected)}x{len(selected)} redraws; first is cold',
    }


def run(package, output, repeats=5, native_render=False, selected_count=16):
    from phy.apps.large_recording import correlogram_engine
    from phy.apps.large_recording.correlogram_store import read_prepared_grid
    from phy.apps.large_recording.correlograms import CorrelogramGrid
    from phy.apps.large_recording.live_summaries import LiveSummaryEngine
    from phy.apps.large_recording.source import hash_file

    if output.exists():
        raise ValueError('Use a fresh report path.')
    files = sorted(Path('phy/apps/large_recording').glob('correlogram*.py')) + [
        Path(__file__),
        Path('phy/apps/large_recording/views.py'),
        Path('phy/plot/visuals.py'),
    ]
    pins = {str(p): hash_file(p) for p in files}
    started = perf_counter()
    hint, catalog = read_prepared_grid(package, with_catalog=True)
    cold = perf_counter() - started
    edges = {
        tuple(map(int, key.split(':')[1:]))
        for key in catalog.index['records']
        if key.startswith('raw:')
    }
    units = sorted({a for a, _ in edges})
    selected = []
    for unit in units:
        if all((min(unit, other), max(unit, other)) in edges for other in selected):
            selected.append(unit)
        if len(selected) == selected_count:
            break
    if len(selected) < selected_count:
        raise ValueError(f'Greedy covered selection has fewer than {selected_count} units.')
    expressions = {u: {'kind': 'source', 'unit': u} for u in selected}
    grid = CorrelogramGrid(**{k: hint[k] for k in ('sample_rate', 'bin_size', 'window_size')})
    reads = {'spike_inputs': 0, 'catalog': 0, 'records': 0}
    original_read = Path.read_bytes

    def read(path):
        if path.name == 'index.json' and path.parent.name == 'correlogram-store':
            reads['catalog'] += 1
        return original_read(path)

    def forbidden(*args, **kwargs):
        reads['spike_inputs'] += 1
        raise AssertionError('Prepared toggles attempted a spike-input read.')

    from phy.apps.large_recording.correlogram_store import CorrelogramStore

    original_record = CorrelogramStore.record

    def record(*args, **kwargs):
        reads['records'] += 1
        return original_record(*args, **kwargs)

    trials = []
    render_values = None
    with (
        LiveSummaryEngine(package) as source,
        patch.object(Path, 'read_bytes', read),
        patch.object(CorrelogramStore, 'record', record),
        patch.object(correlogram_engine, 'source_batches', forbidden),
        patch.object(correlogram_engine, 'timestamp_batches', forbidden),
    ):
        engine = correlogram_engine.CorrelogramEngine(source)
        engine.catalog = catalog
        for trial in range(repeats):
            for dedup in (False, True):
                for auto, cross in ((False, False), (True, False), (False, True), (True, True)):
                    start = perf_counter()
                    arrivals = []
                    result = engine.resolve(
                        expressions,
                        grid,
                        dedup=dedup,
                        exclude_auto=auto,
                        exclude_cross=cross,
                        allow_incompatible=False,
                        deliver=lambda cells, terminal, arrivals=arrivals, start=start: (
                            arrivals.append(
                                {'seconds': perf_counter() - start, 'cells': len(cells)}
                            )
                        ),
                    )
                    elapsed = perf_counter() - start
                    assert len(result) == selected_count * (selected_count + 1) // 2 and all(
                        v['status'] == 'full' for v in result.values()
                    )
                    if trial == 0 and not dedup and not auto and not cross:
                        render_values = result
                    h = hashlib.sha256()
                    for pair in sorted(result):
                        h.update(result[pair]['counts'].tobytes())
                    trials.append(
                        {
                            'trial': trial,
                            'dedup': dedup,
                            'auto': auto,
                            'cross': cross,
                            'seconds': elapsed,
                            'arrivals': arrivals,
                            'sha256': h.hexdigest(),
                        }
                    )
        retained = {
            'catalog': catalog.resident_bytes,
            'evidence': sum(e.nbytes for e in engine.evidence.values()),
            'derived': sum(v[0].nbytes for v in engine.results.values()),
        }
    report = {
        'package': str(package),
        'units': selected,
        'grid': grid.binding,
        'cold_catalog_seconds': cold,
        'reads': reads,
        'retained_bytes': retained,
        'trials': trials,
        'code_sha256': pins,
        'scope': f'{selected_count} covered units / {selected_count * (selected_count + 1) // 2} cells; worker queries; optional GUI measured separately; warm OS cache',
    }
    if native_render:
        report['render'] = render(selected, render_values, grid)
    assert pins == {str(p): hash_file(p) for p in files}, 'Source changed during benchmark'
    report['pins_unchanged'] = True
    output.write_text(json.dumps(report, indent=2) + '\n')
    warm = [t['seconds'] for t in trials if t['trial'] > 0]
    print(
        json.dumps(
            {
                'cold_catalog_seconds': cold,
                'warm_seconds_p50_p95_max': np.percentile(warm, [50, 95, 100]).tolist(),
                'reads': reads,
                'retained_bytes': retained,
            }
        )
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('package', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--native-render', action='store_true')
    parser.add_argument('--units', type=int, choices=(16, 32), default=16)
    args = parser.parse_args()
    run(args.package, args.output, args.repeats, args.native_render, args.units)
