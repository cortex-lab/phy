"""Run from the phy repository with uv run --no-sync python tools/benchmark_chronological_merge.py.

Example: --package /tmp/phy-carl-demand-indexed-5m/bounded --synthetic
--output /tmp/phy-chronological-watermark-final.json
The heap implementation is extracted from the pinned Git revision, so integrating
the new production merger does not accidentally change the benchmark reference.
"""

import argparse
import ast
import hashlib
import json
import subprocess
from concurrent.futures import CancelledError
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from phy.apps.large_recording.chronological_merge import merge_chunks
from phy.apps.large_recording.global_order import CURSOR_BYTES
from phy.apps.large_recording.live_summaries import LiveSummaryEngine, _check_cancel
from phy.apps.large_recording.refractory import RefractoryUnavailable
from phy.apps.large_recording.refractory_store import _unit_batches
from phy.apps.large_recording.summary_store import SummaryStore


def heap_reference(revision, unit_batches):
    raw = subprocess.check_output(
        ['git', 'show', f'{revision}:phy/apps/large_recording/refractory_store.py'], text=True
    )
    function = next(
        node
        for node in ast.parse(raw).body
        if isinstance(node, ast.FunctionDef) and node.name == '_chronological'
    )
    namespace = {
        '__package__': 'phy.apps.large_recording',
        'np': np,
        '_unit_batches': unit_batches,
        '_check_cancel': _check_cancel,
        'RefractoryUnavailable': RefractoryUnavailable,
    }
    exec(ast.get_source_segment(raw, function), namespace)
    return namespace['_chronological']


def consume(iterator, started):
    hashes, rows, timeout = {}, 0, False
    try:
        for batch in iterator:
            rows += len(batch['spike_times.npy'])
            for name, value in batch.items():
                hashes.setdefault(name, hashlib.sha256()).update(value.tobytes())
    except CancelledError:
        timeout = True
    finally:
        iterator.close()
    return {
        'seconds': perf_counter() - started,
        'rows': rows,
        'timeout': timeout,
        'digests': {name: digest.hexdigest() for name, digest in hashes.items()},
    }


def actual(package, revision, repeats):
    manifest_path = package / '_phy_curation_manifest.json'
    manifest = json.loads(manifest_path.read_bytes())
    roots = [
        unit
        for unit, _ in sorted(
            zip(manifest['unit_ids'], manifest['counts']), key=lambda pair: -pair[1]
        )[:15]
    ]
    heap = heap_reference(revision, _unit_batches)
    runs = []
    for repeat in range(repeats):
        names = ('heap', 'watermark') if repeat % 2 == 0 else ('watermark', 'heap')
        for name in names:
            with LiveSummaryEngine(package, batch_size=4096, max_bytes=67108864) as source:
                with SummaryStore(source) as store:
                    available = source.max_bytes - store.index_memory_bytes
                    if store.global_row_order:
                        available -= len(roots) * CURSOR_BYTES
                    size = min(source.batch_size, max(1, available // (512 * len(roots))))
                    readers = [
                        _unit_batches(store, source, root, size, None) for root in sorted(roots)
                    ]
                    iterator = (
                        heap(store, source, roots, None)
                        if name == 'heap'
                        else merge_chunks(readers, size)
                    )
                    run = consume(iterator, perf_counter())
                    run.update(name=name, repeat=repeat, batch_size=size)
                    runs.append(run)
                    print(
                        {key: value for key, value in run.items() if key != 'digests'}, flush=True
                    )
    assert all(
        run['rows'] == runs[0]['rows']
        and run['digests'] == runs[0]['digests']
        and not run['timeout']
        for run in runs
    )
    return {
        'roots': roots,
        'manifest_sha256': hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        'runs': runs,
    }


def synthetic_streams(units, size, skew):
    def one(root):
        count = 1300 if skew and root == 0 else 65
        ticks = np.arange(count, dtype=np.int64)
        if skew and root:
            ticks = ticks * 10000 + root * 1000000
        for start in range(0, count, size):
            part = ticks[start : start + size]
            yield {
                'spike_times.npy': part,
                'spike_clusters.npy': np.full(len(part), root, dtype=np.int64),
                'amplitudes.npy': np.ones(len(part)),
            }

    return [one(root) for root in range(units)]


def synthetic(revision, deadline):
    heap = heap_reference(revision, lambda store, source, root, size, cancel: store.streams[root])
    runs = []
    for units in (32, 1055):
        for skew in (False, True):
            for size in (1, 8, 28, 64, 4096):
                pair = []
                for name in ('heap', 'watermark'):
                    readers = synthetic_streams(units, size, skew)
                    store = SimpleNamespace(
                        streams=readers, index_memory_bytes=0, global_row_order=False
                    )
                    source = SimpleNamespace(max_bytes=10**12, batch_size=size)
                    started = perf_counter()
                    iterator = (
                        heap(store, source, range(units), None)
                        if name == 'heap'
                        else merge_chunks(
                            readers, size, cancel=lambda: perf_counter() - started > deadline
                        )
                    )
                    run = consume(iterator, started)
                    run['name'] = name
                    pair.append(run)
                if not pair[1]['timeout']:
                    assert pair[0]['rows'] == pair[1]['rows']
                    assert pair[0]['digests'] == pair[1]['digests']
                item = {'units': units, 'skew': skew, 'chunk_size': size, 'runs': pair}
                runs.append(item)
                print(
                    {
                        **item,
                        'runs': [
                            {key: value for key, value in run.items() if key != 'digests'}
                            for run in pair
                        ],
                    },
                    flush=True,
                )
    return runs


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--package', type=Path)
parser.add_argument('--synthetic', action='store_true')
parser.add_argument('--revision', default='b3c08696')
parser.add_argument('--repeats', type=int, default=3)
parser.add_argument('--deadline', type=float, default=0.75)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
if args.output.exists():
    parser.error('Use a fresh output path')
helper = Path('phy/apps/large_recording/chronological_merge.py')
report = {
    'heap_revision': args.revision,
    'helper_sha256': hashlib.sha256(helper.read_bytes()).hexdigest(),
}
if args.package:
    report['actual'] = actual(args.package, args.revision, args.repeats)
if args.synthetic:
    report['synthetic'] = synthetic(args.revision, args.deadline)
args.output.write_text(json.dumps(report, indent=2) + '\n')
print('Report:', args.output, flush=True)
