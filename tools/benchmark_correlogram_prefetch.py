"""Read-only 51-edge edited-unit star on a finite Carl engineering copy.

This compares one shared source sweep with separate pair requests, then proves
all four policies survive RAM eviction using session spill without spike reads.
It does not establish full B01 performance or GUI latency.
"""

import argparse
import hashlib
import json
import platform
import subprocess
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np


def run(package, output, independent=False):
    from phy.apps.large_recording import correlogram_engine as module
    from phy.apps.large_recording.correlogram_engine import CorrelogramEngine
    from phy.apps.large_recording.correlogram_session_cache import SessionEvidenceCache
    from phy.apps.large_recording.live_summaries import LiveSummaryEngine
    from phy.apps.large_recording.source import hash_file

    if output.exists():
        raise ValueError('Use a fresh report path.')
    directory = Path(module.__file__).parent
    code = [Path(__file__)] + [
        directory / name
        for name in (
            'correlogram_engine.py',
            'correlogram_evidence.py',
            'correlogram_session_cache.py',
            'correlograms.py',
            'live_summaries.py',
            'source.py',
            'history_memory.py',
            '_immutable.py',
        )
    ]
    from phy.apps.large_recording.correlograms import _native

    if _native is not None:
        code.append(Path(_native.__file__))
    pins = {str(p): hash_file(p) for p in code}
    manifest_path = package / '_phy_curation_manifest.json'
    before = manifest_path.read_bytes()
    manifest = json.loads(before)
    counts = dict(zip(manifest['unit_ids'], manifest['counts']))
    units = sorted(counts, key=lambda u: (-counts[u], u))[:51]
    if len(units) != 51 or any(counts[u] <= 0 for u in units):
        raise ValueError('Need 51 populated original memberships.')
    root = units[0]
    source = Path(manifest['source']['path'])
    if source.name == 'params.py':
        source = source.parent
    labels = np.load(source / 'spike_clusters.npy', mmap_mode='r').reshape(-1)
    amplitudes = np.load(source / 'amplitudes.npy', mmap_mode='r').reshape(-1)
    root_amplitudes = amplitudes[labels == root]
    threshold = float(np.median(root_amplitudes[np.isfinite(root_amplitudes)]))
    del labels, amplitudes, root_amplitudes
    expressions = {u: {'kind': 'source', 'unit': u} for u in units[1:]}
    # A real threshold child forces demand rather than original prepared hits.
    expressions[root] = {
        'kind': 'split',
        'parent': {'kind': 'source', 'unit': root},
        'selected': True,
        'predicate': {
            'attribute': 'amplitudes.npy',
            'operator': '>=',
            'threshold': threshold,
            'nonfinite': 'keep',
        },
    }
    pairs = [(root, u) for u in units]
    runs, fingerprints = [], {}
    original = module.source_batches
    source_streams = []

    def batches(*args, **kwargs):
        source_streams.append(0)
        i = len(source_streams) - 1
        for batch in original(*args, **kwargs):
            source_streams[i] += len(batch['spike_times.npy'])
            yield batch

    def digest(results):
        h = hashlib.sha256()
        for pair in sorted(results):
            value = results[pair]
            if value['status'] != 'full':
                raise ValueError(value)
            h.update(value['counts'].tobytes())
            h.update(repr(value['populations']).encode())
        return h.hexdigest()

    with LiveSummaryEngine(package, batch_size=4096, cache_bytes=0) as reader:
        cache = SessionEvidenceCache()
        try:
            engine = CorrelogramEngine(reader)
            engine.session_cache = cache
            with patch.object(module, 'source_batches', batches):
                for auto, cross in ((False, False), (True, False), (False, True), (True, True)):
                    start = perf_counter()
                    result = engine.resolve(
                        expressions,
                        pairs=pairs,
                        dedup=False,
                        exclude_auto=auto,
                        exclude_cross=cross,
                    )
                    key = f'{auto}/{cross}'
                    assert result[root, root]['populations'][0] > 0
                    fingerprints[key] = digest(result)
                    runs.append(
                        {'kind': 'shared', 'policy': key, 'seconds': perf_counter() - start}
                    )
            # A fresh engine has no RAM results, including the initial selection.
            engine = CorrelogramEngine(reader)
            engine.session_cache = cache

            def forbidden(*args, **kwargs):
                raise AssertionError('Spilled star attempted a spike-input read')

            with (
                patch.object(module, 'source_batches', forbidden),
                patch.object(module, 'timestamp_batches', forbidden),
            ):
                for auto, cross in ((False, False), (True, False), (False, True), (True, True)):
                    start = perf_counter()
                    result = engine.resolve(
                        expressions,
                        pairs=pairs,
                        dedup=False,
                        exclude_auto=auto,
                        exclude_cross=cross,
                        prepared_only=True,
                    )
                    if len(result) != 51:
                        raise AssertionError('Session spill lost a star edge')
                    key = f'{auto}/{cross}'
                    assert digest(result) == fingerprints[key]
                    runs.append(
                        {'kind': 'spill', 'policy': key, 'seconds': perf_counter() - start}
                    )
            spill_bytes = cache.used_bytes
        finally:
            cache.close()
        if independent:
            engine = CorrelogramEngine(reader)
            start = perf_counter()
            results = {}
            with patch.object(module, 'source_batches', batches):
                for pair in pairs:
                    results.update(engine.resolve(expressions, pairs=[pair], dedup=False))
            assert digest(results) == fingerprints['False/False']
            runs.append(
                {'kind': 'independent-51-pair-requests', 'seconds': perf_counter() - start}
            )
    assert manifest_path.read_bytes() == before
    assert pins == {str(p): hash_file(p) for p in code}, 'Source changed during benchmark'
    report = {
        'scope': __doc__,
        'source_rows': manifest['num_spikes'],
        'populated_units': units,
        'input_spikes_by_unit': [counts[u] for u in units],
        'pairs': len(pairs),
        'split_threshold': threshold,
        'source_stream_rows': source_streams,
        'runs': runs,
        'fingerprints': fingerprints,
        'session_bytes': spill_bytes,
        'manifest_sha256': hashlib.sha256(before).hexdigest(),
        'head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        'python': platform.python_version(),
        'pins': pins,
        'pins_unchanged': True,
    }
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--independent', action='store_true')
    args = parser.parse_args()
    run(args.package, args.output, args.independent)
