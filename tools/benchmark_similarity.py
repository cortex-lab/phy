"""Compare bounded template rankings with read-only package access."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from threading import Event
from time import perf_counter
from weakref import ref

import numpy as np
from phylib.io.array import _spikes_per_cluster

from phy.apps.large_recording.similarity_service import TemplateMembershipCache
from phy.cluster.similarity import (
    combined_similarity,
    ranked_template_similarity,
    template_similarity_scores,
)


def load_evidence(package):
    if package:
        assignments, templates, matrix = (
            np.load(package / f'{name}.npy', mmap_mode='r').squeeze()
            for name in ('spike_clusters', 'spike_templates', 'similar_templates')
        )
        return _spikes_per_cluster(assignments), templates, np.atleast_2d(matrix)

    rng = np.random.default_rng(1428)
    n_units, n_spikes = 1055, 23_700_000
    weights = rng.lognormal(0, 1, n_units)
    counts = rng.multinomial(n_spikes, weights / weights.sum())
    templates = np.empty(n_spikes, dtype=np.int32)
    matrix = rng.random((n_units, n_units), dtype=np.float32)
    np.fill_diagonal(matrix, 1)
    memberships = {}
    start = 0
    for unit, count in enumerate(counts):
        end = start + count
        memberships[unit] = np.arange(start, end, dtype=np.intp)
        templates[start:end] = unit
        if unit % 3 == 0:
            templates[start:end:4] = (unit + 1) % n_units
        if unit % 11 == 0:
            templates[start:end:7] = (unit + 5) % n_units
        start = end
    return memberships, templates, matrix


def peak_rss_bytes():
    import resource

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss if sys.platform == 'darwin' else rss * 1024)


def baseline(memberships, spike_templates, matrix, seeds):
    scans = 0

    def template_ids(unit):
        nonlocal scans
        scans += 1
        return np.flatnonzero(
            np.bincount(spike_templates[memberships[unit]], minlength=len(matrix))
        )

    result = combined_similarity(
        seeds,
        lambda seed: ranked_template_similarity(matrix, template_ids, memberships, seed),
        live_ids=memberships,
        score_candidates=lambda seed, candidates: template_similarity_scores(
            matrix, template_ids, seed, candidates
        ),
    )
    return result, scans, 0


def run(args):
    memberships, templates, matrix = load_evidence(args.package)
    memberships = {int(unit): rows for unit, rows in sorted(memberships.items())}
    seeds = tuple(args.seeds or (range(746, 759) if not args.package else list(memberships)[:13]))
    if len(seeds) != 13 or len(set(seeds)) != 13 or not set(seeds) <= memberships.keys():
        raise ValueError('Provide exactly 13 distinct live seed IDs.')
    templates.flags.writeable = matrix.flags.writeable = False
    snapshot = {}
    for unit, rows in memberships.items():
        rows.flags.writeable = False
        snapshot[unit] = (ref(rows), rows)

    report = {
        'dataset': str(args.package) if args.package else 'synthetic 23.7M spikes',
        'units': len(memberships),
        'spikes': len(templates),
        'initial_peak_rss_bytes': peak_rss_bytes(),
        'runs': [],
    }

    def measure(mode, seed_ids, compute, *inputs):
        start = perf_counter()
        result, scans, cache_bytes = compute(*inputs)
        elapsed = perf_counter() - start
        report['runs'].append(
            {
                'mode': mode,
                'seeds': list(seed_ids),
                'seconds': elapsed,
                'scans': scans,
                'cache_bytes': cache_bytes,
                'peak_rss_bytes': peak_rss_bytes(),
                'rows': len(result),
                'sha256': hashlib.sha256(json.dumps(result, default=int).encode()).hexdigest(),
            }
        )
        return result

    def cached(cache, seed_ids):
        before = cache.scans
        result = cache.rank(snapshot, seed_ids, Event())
        return result, cache.scans - before, cache.bytes

    for seed_ids in (seeds[:1], seeds):
        expected = None
        if args.mode in ('compare', 'baseline'):
            expected = measure(
                'baseline', seed_ids, baseline, memberships, templates, matrix, seed_ids
            )
        if args.mode in ('compare', 'cache'):
            cache = TemplateMembershipCache(templates, matrix)
            cold = measure('cold', seed_ids, cached, cache, seed_ids)
            warm = measure('warm', seed_ids, cached, cache, seed_ids)
            assert cold == warm
            if expected is not None:
                assert cold == expected
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', type=Path)
    parser.add_argument('--seeds', type=int, nargs=13)
    parser.add_argument('--mode', choices=('compare', 'baseline', 'cache'), default='compare')
    print(json.dumps(run(parser.parse_args()), indent=2))
