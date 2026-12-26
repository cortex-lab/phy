"""Benchmark array vs heap chronological merging of per-root timestamp chunks.

Usage: uv run python tools/benchmark_merge_root_threshold.py [--rows N]

Synthetic roots have log-normally distributed firing rates (uneven, as after
merges). Batch sizes follow ``_chronological``'s 64 MiB admission rule. Both
paths must produce identical output; the script reports seconds per million
rows and the ratio, which sets ``ARRAY_MERGE_ROWS_PER_ROOT``.
"""

import argparse
import time
from types import SimpleNamespace

import numpy as np

from phy.apps.large_recording import refractory_store as rs


def make_data(roots, rows, seed):
    rng = np.random.default_rng(seed)
    rates = rng.lognormal(0.0, 1.5, roots)
    counts = np.maximum(1, (rates / rates.sum() * rows).astype(np.int64))
    duration = 10**9
    data = []
    for root, count in enumerate(counts):
        times = np.sort(rng.integers(0, duration, count))
        data.append(
            {
                'spike_times.npy': times,
                'spike_clusters.npy': np.full(count, root, dtype=np.int64),
                'amplitudes.npy': np.ones(count),
            }
        )
    return data


def run(data, array):
    store = SimpleNamespace(global_row_order=False, index_memory_bytes=0)
    source = SimpleNamespace(batch_size=4096, max_bytes=64 * 1024**2)

    def unit_batches(store, source, root, batch, cancel):
        columns = data[root]
        n = len(columns['spike_times.npy'])
        for i in range(0, n, batch):
            yield {k: v[i : i + batch] for k, v in columns.items()}

    old_batches, old_policy = rs._unit_batches, rs._use_array_merge
    rs._unit_batches = unit_batches
    rs._use_array_merge = lambda batch_size, roots: array
    try:
        start = time.perf_counter()
        out = [
            b['spike_times.npy'] for b in rs._chronological(store, source, range(len(data)), None)
        ]
        elapsed = time.perf_counter() - start
    finally:
        rs._unit_batches, rs._use_array_merge = old_batches, old_policy
    return elapsed, np.concatenate(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--rows', type=int, default=1_000_000)
    args = parser.parse_args()
    print('roots batch rows   heap_s/M  array_s/M  heap/array')
    for roots in (32, 64, 65, 128, 256, 512, 1024):
        data = make_data(roots, args.rows, roots)
        rows = sum(len(d['spike_times.npy']) for d in data)
        batch = min(4096, max(1, 64 * 1024**2 // (512 * roots)))
        heap, a = run(data, False)
        array, b = run(data, True)
        assert np.array_equal(a, b)
        print(
            f'{roots:5d} {batch:5d} {rows:7d} {heap / rows * 1e6:9.3f} '
            f'{array / rows * 1e6:10.3f} {heap / array:10.1f}'
        )


if __name__ == '__main__':
    main()
