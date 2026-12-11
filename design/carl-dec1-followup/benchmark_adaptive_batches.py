import gc
import hashlib
import json
import subprocess
import types
from pathlib import Path
from time import perf_counter

import numpy as np

from phy.apps.large_recording import correlograms as current
from phy.apps.large_recording.correlogram_graph import build_pair_graph

old = types.ModuleType('phy.apps.large_recording._previous_correlograms')
old.__package__ = 'phy.apps.large_recording'
code = subprocess.check_output(
    ['git', 'show', 'ffcaaf41:phy/apps/large_recording/correlograms.py'], text=True
)
exec(compile(code, '<ffcaaf41/correlograms.py>', 'exec'), old.__dict__)
source = Path(
    '/home/cyrille/GIT/IBL/phy-data/carl/aind-b1b0782a-b3ea-4f34-81d7-b3c6e36452b3/phy/experiment1_AmplifierData_recording1_group0'
)
paths = [source / n for n in ('spike_times.npy', 'spike_clusters.npy')]


def stat(p):
    s = p.stat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


before = {str(p): stat(p) for p in paths}
ticks, labels = [np.load(p, mmap_mode='r').reshape(-1)[100000000:100500000] for p in paths]
pairs, _ = build_pair_graph('/tmp/phy-carl-rp-real-pkysoday/bounded')
r = {
    'baseline': 'ffcaaf41',
    'rows': 500000,
    'source_stats_before': before,
    'cache': 'uncontrolled; slice pre-touched',
    'runs': [],
    'current_code_sha256': hashlib.sha256(Path(current.__file__).read_bytes()).hexdigest(),
}
for a in (ticks, labels):
    hashlib.sha256(memoryview(np.ascontiguousarray(a)).cast('B')).hexdigest()
expected = None
for name in ('baseline', 'adaptive', 'adaptive', 'baseline', 'baseline', 'adaptive'):
    module = old if name == 'baseline' else current
    acc = module.PairAccumulator(module.CorrelogramGrid(30000), pairs, batch_size=100000)
    t = perf_counter()
    for start in range(0, len(ticks), 100000):
        acc.feed(ticks[start : start + 100000], labels[start : start + 100000])
    seconds = perf_counter() - t
    digest = hashlib.sha256(memoryview(acc.counts).cast('B')).hexdigest()
    if expected is None:
        expected = digest
    assert digest == expected
    r['runs'].append(
        {
            'variant': name,
            'seconds': seconds,
            'counts_sha256': digest,
            'adaptive_splits': getattr(acc, 'adaptive_splits', 0),
        }
    )
    del acc
    gc.collect()
r['source_stats_after'] = {str(p): stat(p) for p in paths}
r['source_unchanged'] = before == r['source_stats_after']
assert r['source_unchanged']
Path('design/carl-dec1-followup/adaptive-batching-benchmark.json').write_text(
    json.dumps(r, indent=2) + '\n'
)
print(json.dumps(r['runs']))
