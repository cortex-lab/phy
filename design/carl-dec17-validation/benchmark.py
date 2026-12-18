"""Time actual inherited replay and live summaries on a disposable two-round source.

Run from the repository root with PYTHONPATH=. uv run --no-sync python
design/carl-dec17-validation/benchmark.py DIR RUN [--rows 19999800] [--workers 4].
Reuse DIR and change RUN to compare revisions on exactly the same input.
"""

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np

from phy.apps.large_recording.curation import BoundedSession
from phy.apps.large_recording.live_summaries import LiveSummaryEngine
from phy.apps.large_recording.prepare import prepare_large
from phy.apps.large_recording.replay import apply_curation
from phy.apps.large_recording.source import hash_file
from phy.apps.large_recording.tests.test_source import make_sorting


def create_fixture(root, n):
    """Build the four merged roots and two restores without recording-sized RAM buffers."""
    path = make_sorting(root / 'original')
    for f in path.parent.glob('*.npy'):
        if f.stem in ('spike_positions', 'pc_features', 'pc_feature_ind', 'spike_depths'):
            f.unlink()
            continue
        values = np.load(f)
        if len(values) != 12:
            continue
        dst = np.lib.format.open_memmap(f, mode='w+', dtype=values.dtype, shape=(n,))
        for first in range(0, n, 120000):
            rows = np.arange(first, min(n, first + 120000))
            if f.stem == 'spike_times':
                data = rows
            elif f.stem == 'spike_clusters':
                data = rows % 615
            else:
                data = values[rows % len(values)]
            dst[first : first + len(rows)] = data
        del dst
    path.write_text(
        path.read_text().replace('= 20', f'= {n}').replace('rate = 1.0', 'rate = 30000.0')
    )

    def prepare(params, name):
        return prepare_large(
            params,
            root / name,
            batch_size=100000,
            window_seconds=0.2,
            stratum_seconds=30,
            bin_seconds=1,
            max_spikes=300000,
            workers=4,
        )

    with BoundedSession(prepare(path, 'p1')) as session:
        for i, (a, b) in enumerate([(0, 3), (3, 7), (7, 20), (20, 34)]):
            session.record_merge(list(range(a, b)), 615 + i)
        session.save()
    full = apply_curation(path, root / 'p1', root / 'full', keep_parent_history=True, workers=4)
    with BoundedSession(prepare(full / 'params.py', 'p2')) as session:
        session.record_restore_parents(615, [619, 620, 621])
        session.record_restore_parents(616, [622, 623, 624, 625])
        session.record_merge([617, 618, 34], 626)
        session.save()


def run(root, name, n, workers):
    if not (root / 'p2').exists():
        root.mkdir(exist_ok=True, parents=True)
        create_fixture(root, n)
    source = root / 'full' / 'params.py'
    assert np.load(source.parent / 'spike_times.npy', mmap_mode='r').size == n
    package = root / 'p2'
    phases = {}
    memory = {}

    def sample_memory():
        status = Path('/proc/self/status')
        if not status.exists():
            return
        for line in status.read_text().splitlines():
            field, _, value = line.partition(':')
            if field in ('RssAnon', 'RssFile'):
                memory[field] = max(memory.get(field, 0), int(value.split()[0]))

    start = time.monotonic()

    def progress(phase, i, total):
        now = time.monotonic() - start
        if phase not in phases or i == total or i % 1000000 == 0:
            sample_memory()
        phases.setdefault(phase, [now, now])[1] = now

    out = apply_curation(
        source, package, root / name, workers=workers, keep_parent_history=True, progress=progress
    )
    stats = {
        'rows': n,
        'workers': workers,
        'apply_s': time.monotonic() - start,
        'progress_peak_kib': memory,
        'process_maxrss': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        'phase_first_last_s': phases,
    }
    actual = np.load(out / 'spike_clusters.npy', mmap_mode='r').reshape(-1)
    assert len(actual) == n
    for first in range(0, n, 100000):
        labels = np.arange(first, min(n, first + 100000)) % 615
        expected = np.where(labels < 7, labels + 619, np.where(labels <= 34, 626, labels))
        np.testing.assert_array_equal(actual[first : first + len(labels)], expected)
    stats['sha256'] = hash_file(out / 'spike_clusters.npy')
    with (
        BoundedSession(package) as session,
        LiveSummaryEngine(package, batch_size=100000) as engine,
    ):
        # Force an independent source scan even if another run populated the disk cache.
        engine.cache_dir = root / name / '.bench-cache'
        engine.cache_bytes = 0
        expr = {619: session.membership_snapshot()[619]}
        start = time.monotonic()
        result = engine.resolve(expr)
        stats['live_s'] = time.monotonic() - start
        stats['resolution'] = engine.last_resolution_path
        assert engine.last_resolution_path == 'source'
        assert result[619]['counts'].sum() == (n + 614) // 615
    print(json.dumps(stats, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('name')
    parser.add_argument('--rows', dest='n', type=int, default=19999800)
    parser.add_argument('--workers', type=int, default=4)
    run(**vars(parser.parse_args()))
