"""Compare exact edited-membership demand on a read-only Carl engineering copy.

Run from the repository with uv run --no-sync python tools/benchmark_correlogram_demand.py
--package /path/to/copy/bounded --baseline-revision b3c08696 --output /fresh/report.json.
Each implementation opens an independent source engine; no curation is saved.
"""

import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np


def run(package, baseline_revision, output, repeats, dedup=False):
    from phy.apps.large_recording import correlogram_engine
    from phy.apps.large_recording.live_summaries import LiveSummaryEngine
    from phy.apps.large_recording.source import hash_file

    if output.exists():
        raise ValueError('Use a fresh report path.')
    directory = Path(correlogram_engine.__file__).parent
    files = [Path(__file__)] + [
        directory / name
        for name in (
            'correlogram_engine.py',
            'correlogram_evidence.py',
            'correlogram_store.py',
            'correlogram_projection.py',
            'correlograms.py',
            'live_summaries.py',
            'source.py',
            'history_memory.py',
            '_immutable.py',
        )
    ]
    from phy.apps.large_recording.correlograms import _native

    if _native is not None:
        files.append(Path(_native.__file__))
    pins = {str(p): hash_file(p) for p in files}
    manifest_path = package / '_phy_curation_manifest.json'
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    source = Path(manifest['source']['path'])
    if source.name == 'params.py':
        source = source.parent
    labels = np.load(source / 'spike_clusters.npy', mmap_mode='r')
    if len(labels) != manifest['num_spikes']:
        raise ValueError('Benchmark source differs from the declared finite copy.')
    units, counts = np.unique(labels, return_counts=True)
    selected = units[np.argsort(-counts, kind='stable')[:15]].tolist()
    if len(selected) != 15:
        raise ValueError('Benchmark requires at least 15 original units.')
    expressions = {int(unit): {'kind': 'source', 'unit': int(unit)} for unit in selected[1:]}
    amplitude = np.load(source / 'amplitudes.npy', mmap_mode='r')
    threshold = float(np.median(amplitude[labels == selected[0]]))
    for i, chosen in enumerate((True, False)):
        expressions[-i - 1] = {
            'kind': 'split',
            'parent': {'kind': 'source', 'unit': int(selected[0])},
            'selected': chosen,
            'predicate': {
                'attribute': 'amplitudes.npy',
                'operator': '<',
                'threshold': threshold,
                'nonfinite': 'keep',
            },
        }
    del labels, amplitude
    historical = subprocess.check_output(
        ['git', 'show', f'{baseline_revision}:phy/apps/large_recording/correlogram_engine.py'],
        text=True,
    )
    with tempfile.TemporaryDirectory(prefix='phy-demand-baseline-') as directory:
        module_path = Path(directory) / 'engine.py'
        module_path.write_text(historical)
        name = 'phy.apps.large_recording._demand_benchmark_baseline'
        spec = importlib.util.spec_from_file_location(name, module_path)
        baseline = importlib.util.module_from_spec(spec)
        sys.modules[name] = baseline
        spec.loader.exec_module(baseline)
        runs = []
        for trial in range(repeats):
            # Alternate process-local order; this is warm-cache engineering timing,
            # not a controlled cold-disk measurement or a full B01 acceptance run.
            implementations = [('baseline', baseline), ('current', correlogram_engine)]
            if trial % 2:
                implementations.reverse()
            for label, module in implementations:
                streams = []
                timestamp_streams = []
                original = module.source_batches
                original_timestamp = module.timestamp_batches

                def batches(*args, streams=streams, original=original, **kwargs):
                    streams.append(0)
                    index = len(streams) - 1
                    for batch in original(*args, **kwargs):
                        streams[index] += len(batch['spike_times.npy'])
                        yield batch

                def timestamps(
                    *args, streams=timestamp_streams, original=original_timestamp, **kwargs
                ):
                    streams.append(0)
                    index = len(streams) - 1
                    for batch in original(*args, **kwargs):
                        streams[index] += len(batch['spike_times.npy'])
                        yield batch

                results = []
                with (
                    LiveSummaryEngine(package, batch_size=4096, cache_bytes=0) as reader,
                    patch.object(module, 'source_batches', batches),
                    patch.object(module, 'timestamp_batches', timestamps),
                ):
                    engine = module.CorrelogramEngine(reader)
                    for auto, cross in (
                        (False, False),
                        (True, False),
                        (False, True),
                        (True, True),
                    ):
                        start = perf_counter()
                        values = engine.resolve(
                            expressions, dedup=dedup, exclude_auto=auto, exclude_cross=cross
                        )
                        elapsed = perf_counter() - start
                        assert len(values) == 136
                        digest = hashlib.sha256()
                        for pair in sorted(values):
                            assert values[pair]['status'] == 'full', values[pair]
                            digest.update(values[pair]['counts'].tobytes())
                        results.append(
                            {
                                'auto': auto,
                                'cross': cross,
                                'seconds': elapsed,
                                'counts_sha256': digest.hexdigest(),
                            }
                        )
                run = {
                    'trial': trial,
                    'implementation': label,
                    'queries': results,
                    'source_stream_rows': streams,
                    'timestamp_stream_rows': timestamp_streams,
                }
                runs.append(run)
                print(json.dumps(run), flush=True)
        for trial in range(repeats):
            compared = [run['queries'] for run in runs if run['trial'] == trial]
            assert [q['counts_sha256'] for q in compared[0]] == [
                q['counts_sha256'] for q in compared[1]
            ]
    assert manifest_path.read_bytes() == manifest_bytes
    assert pins == {str(p): hash_file(p) for p in files}, 'Source changed during benchmark'
    report = {
        'scope': '16 edited memberships, 136 cells; four exclusion policies; counting only, no GUI; finite Carl AIND engineering copy, not full B01',
        'baseline_revision': baseline_revision,
        'dedup': dedup,
        'source_rows': manifest['num_spikes'],
        'original_units': selected,
        'split_threshold': threshold,
        'runs': runs,
        'manifest_sha256': hashlib.sha256(manifest_bytes).hexdigest(),
        'pins': pins,
        'pins_unchanged': True,
    }
    output.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', type=Path, required=True)
    parser.add_argument('--baseline-revision', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=2)
    parser.add_argument('--dedup', action='store_true')
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('--repeats must be positive')
    run(args.package, args.baseline_revision, args.output, args.repeats, args.dedup)
