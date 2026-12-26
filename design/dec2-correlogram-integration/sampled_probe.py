import hashlib
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from phy.apps.large_recording.correlogram_store import read_prepared_grid
from phy.apps.large_recording.statistics import window_correlograms

p = Path('/tmp/phy-dec2-query-final-20m')
query = json.loads(Path('/tmp/phy-dec2-queries-final.json').read_text())
manifest = json.loads((p / '_phy_curation_manifest.json').read_text())
original = Path.read_bytes
reads = []


def read(path):
    if path.name == 'index.json':
        reads.append(str(path))
    return original(path)


hints = []
with patch.object(Path, 'read_bytes', read):
    for _ in range(5):
        start = perf_counter()
        hint = read_prepared_grid(p, hint_only=True)
        hints.append(perf_counter() - start)
assert not reads
samples = np.load(p / 'spike_times.npy')
clusters = np.load(p / 'spike_clusters.npy')
windows = np.load(p / manifest['windows_file'])
trials = []
for repeat in range(5):
    for auto, cross in ((False, False), (True, False), (False, True), (True, True)):
        start = perf_counter()
        hist, base = window_correlograms(
            samples,
            clusters,
            windows,
            query['units'],
            30000,
            0.0002,
            0.1,
            return_baseline=True,
            display_normalized=True,
            exclude_auto=auto,
            exclude_cross=cross,
        )
        elapsed = perf_counter() - start
        trials.append(
            {
                'repeat': repeat,
                'auto': auto,
                'cross': cross,
                'seconds': elapsed,
                'counts_sha256': hashlib.sha256(hist.tobytes()).hexdigest(),
                'baseline_sha256': hashlib.sha256(base.tobytes()).hexdigest(),
                'nonzero_bins': int(np.count_nonzero(hist)),
            }
        )
assert any(t['nonzero_bins'] for t in trials)
report = {
    'package': str(p),
    'preference_hint_seconds': hints,
    'hint_catalog_reads': len(reads),
    'bounded_rows': len(samples),
    'selected_rows': int(np.isin(clusters, query['units']).sum()),
    'windows': len(windows),
    'units': query['units'],
    'trials': trials,
    'scope': 'Actual retained bounded Carl AIND engineering-slice windows; not full B01 sampled evidence or end-to-end GUI latency',
}
Path('design/dec2-correlogram-integration/sampled.json').write_text(
    json.dumps(report, indent=2) + '\n'
)
print(
    json.dumps(
        {
            'hint_seconds_max': max(hints),
            'sample_seconds_p50_p95_max': np.percentile(
                [t['seconds'] for t in trials], [50, 95, 100]
            ).tolist(),
            'bounded_rows': len(samples),
            'selected_rows': report['selected_rows'],
        }
    )
)
