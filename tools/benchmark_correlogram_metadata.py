"""Synthetic Carl-scale catalog benchmark; zero payloads are NOT biological data.

Creates and destroys a private small preparation and sparse zero-count artifact.
Only catalog dimensions model Carl's report. No existing data or stores are read
or changed. OS page caches are uncontrolled; "cold" means no Python catalog cache.
Run from the repository with uv run --no-sync python tools/benchmark_correlogram_metadata.py.
"""

import argparse
import builtins
import gc
import hashlib
import io
import json
import os
import platform
import resource
import subprocess
import sys
import tempfile
from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
from itertools import combinations, combinations_with_replacement
from pathlib import Path
from time import perf_counter

import numpy as np

from phy.apps.large_recording import correlogram_store as stores
from phy.apps.large_recording._immutable import retained_bytes
from phy.apps.large_recording.correlogram_engine import CorrelogramEngine
from phy.apps.large_recording.correlograms import CorrelogramGrid
from phy.apps.large_recording.live_summaries import LiveSummaryEngine
from phy.apps.large_recording.prepare import prepare_large
from phy.apps.large_recording.source import hash_file, hash_json
from phy.apps.large_recording.tests.test_source import make_sorting

MAX_MEMORY = 512 * 1024**2


def rss():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == 'darwin' else value * 1024)


def current_rss():
    try:
        fields = dict(
            line.split(':', 1) for line in Path('/proc/self/status').read_text().splitlines()
        )
        return int(fields['VmRSS'].split()[0]) * 1024
    except (OSError, KeyError, ValueError):
        return None


def fingerprint(directory):
    return {
        str(p.relative_to(directory)): hash_file(p) for p in directory.rglob('*') if p.is_file()
    }


def fixture(root, units, record_pairs):
    params = make_sorting(root / 'source')
    params.write_text(params.read_text().replace('sample_rate = 1.0', 'sample_rate = 30000.0'))
    package = prepare_large(
        params,
        root / 'bounded',
        max_spikes=8,
        window_seconds=0.0001,
        stratum_seconds=0.0002,
        bin_seconds=0.0002,
    )
    path = package / '_phy_curation_manifest.json'
    manifest = json.loads(path.read_text())
    counts = dict(zip(manifest['unit_ids'], manifest['counts']))
    original_units = manifest['unit_ids']
    for name in ('bounded_counts', 'waveform_counts'):
        if name in manifest:
            values = dict(zip(original_units, manifest[name]))
            manifest[name] = [values.get(u, 0) for u in range(units)]
    manifest['unit_ids'] = list(range(units))
    manifest['counts'] = [counts.get(u, 0) for u in range(units)]
    manifest.pop('preparation_identity', None)
    manifest['preparation_identity'] = hash_json(manifest)
    path.write_text(json.dumps(manifest, sort_keys=True))
    grid = CorrelogramGrid(manifest['sample_rate'])
    selected = set(combinations_with_replacement(range(32), 2))
    selected.update((u, u) for u in range(units))
    if len(selected) > record_pairs:
        raise ValueError('Pair count must include all autos and the first 32-unit clique.')
    for pair in combinations(range(units), 2):
        if len(selected) >= record_pairs:
            break
        selected.add(pair)
    if len(selected) != record_pairs:
        raise ValueError('Requested more records than possible unique unordered pairs.')
    store = package / '.phy' / 'correlogram-store'
    store.mkdir(parents=True)
    records, offset = {}, 0
    for prefix, pairs, bins in (
        ('raw', sorted(selected), grid.n_bins),
        ('near', sorted(selected), grid.near_bins),
        ('dedup', [(u,) for u in range(units)], grid.n_bins),
    ):
        digest = hashlib.sha256(bytes(bins * 8)).hexdigest()
        for pair in pairs:
            name = ':'.join([prefix, *map(str, pair)])
            records[name] = {'offset': offset, 'sha256': digest, 'bins': bins}
            offset += bins * 8
    with (store / 'data.bin').open('wb') as stream:
        stream.truncate(offset)  # Sparse, synthetic zero counts, never scientific evidence.
    source = LiveSummaryEngine(package)
    index = {
        'schema_version': 2,
        'binding': stores.binding(source, grid),
        'records': records,
        'payload_bytes': offset,
        'near_zero': {
            'semantics': 'inclusive-pair-lag-v1',
            'radius_samples': grid.near_radius,
            'bins': grid.near_bins,
        },
        'dedup_counts': {str(u): counts.get(u, 0) for u in range(units)},
        'synthetic_metadata_benchmark': True,
    }
    digest = hash_json(index)
    (store / 'index.json').write_text(json.dumps(index, sort_keys=True, separators=(',', ':')))
    (package / '.phy' / stores.REFERENCE).write_text(
        json.dumps(
            {
                'path': 'correlogram-store',
                'index_sha256': digest,
                'grid': grid.binding,
            }
        )
    )
    source.close()
    stats = {
        'units': units,
        'raw_records': len(selected),
        'near_records': len(selected),
        'dedup_records': units,
        'record_count': len(records),
        'grid': grid.binding,
        'catalog_wire_bytes': (store / 'index.json').stat().st_size,
        'payload_logical_bytes': offset,
        'payload_allocated_bytes': getattr((store / 'data.bin').stat(), 'st_blocks', 0) * 512,
    }
    del index, records, selected
    gc.collect()
    return package, root / 'source', grid, digest, stats


@contextmanager
def catalog_phases():
    times, originals = defaultdict(float), {}
    for name in ('decode_json', 'hash_json', 'object_admission', 'freeze', 'retained_bytes'):
        original = getattr(stores, name)
        originals[name] = original

        def timed(*args, _name=name, _original=original, **kwargs):
            started = perf_counter()
            try:
                return _original(*args, **kwargs)
            finally:
                times[_name] += perf_counter() - started

        setattr(stores, name, timed)
    try:
        yield times
    finally:
        for name, original in originals.items():
            setattr(stores, name, original)


@contextmanager
def query_reads(source_path, package):
    counts = defaultdict(
        int, dict.fromkeys(('record_calls', 'record_bytes_read', 'spike_array_open_attempts'), 0)
    )
    timings = defaultdict(
        float,
        dict.fromkeys(
            ('record_read_seconds', 'record_sha256_seconds', 'record_total_seconds'), 0.0
        ),
    )
    original_io, original_builtin = io.open, builtins.open
    original_record = stores.CorrelogramStore.record
    original_digest = hashlib.sha256
    active_record = [False]

    class Payload:
        def __init__(self, stream):
            self.stream = stream

        def __getattr__(self, name):
            return getattr(self.stream, name)

        def read(self, size=-1):
            started = perf_counter()
            value = self.stream.read(size)
            timings['record_read_seconds'] += perf_counter() - started
            counts['record_bytes_read'] += len(value)
            return value

    def opening(original, file, *args, **kwargs):
        if not isinstance(file, int):
            path = Path(file)
            mode = args[0] if args else kwargs.get('mode', 'r')
            if (
                'r' in mode
                and path.suffix == '.npy'
                and (source_path in path.parents or package in path.parents)
            ):
                counts['spike_array_open_attempts'] += 1
                raise AssertionError('Prepared query tried to open a spike array.')
            result = original(file, *args, **kwargs)
            if path.name == 'data.bin' and 'r' in mode:
                return Payload(result)
            return result
        return original(file, *args, **kwargs)

    def record(self, *args, **kwargs):
        counts['record_calls'] += 1
        active_record[0] = True
        started = perf_counter()
        try:
            return original_record(self, *args, **kwargs)
        finally:
            timings['record_total_seconds'] += perf_counter() - started
            active_record[0] = False

    def digest(*args, **kwargs):
        started = perf_counter()
        result = original_digest(*args, **kwargs)
        if active_record[0]:
            timings['record_sha256_seconds'] += perf_counter() - started
        return result

    io.open = lambda file, *args, **kwargs: opening(original_io, file, *args, **kwargs)
    builtins.open = lambda file, *args, **kwargs: opening(original_builtin, file, *args, **kwargs)
    stores.CorrelogramStore.record = record
    hashlib.sha256 = digest
    try:
        yield counts, timings
    finally:
        io.open, builtins.open = original_io, original_builtin
        stores.CorrelogramStore.record = original_record
        hashlib.sha256 = original_digest


def run(args):
    modules = [
        'correlogram_store.py',
        'correlogram_engine.py',
        'correlogram_evidence.py',
        'correlogram_projection.py',
        'history_memory.py',
        'live_summaries.py',
        '_immutable.py',
        'source.py',
    ]
    report = {
        'kind': 'synthetic-metadata-only',
        'utc_started': datetime.now(timezone.utc).isoformat(),
        'limitations': [
            'Sparse zero-count payloads are fabricated, not biological evidence.',
            'Only metadata dimensions model Carl; source fixture has 12 spikes.',
            'No B01 data, no 8.96-billion-spike performance claim, no GUI drawing timings.',
            'Cold means empty process catalog cache; OS storage cache is uncontrolled.',
            'Peak RSS includes fixture construction and Python/scientific imports.',
        ],
        'environment': {
            'python': sys.version,
            'platform': platform.platform(),
            'numpy': np.__version__,
            'git_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
            'source_pins': {
                name: hash_file(Path(stores.__file__).parent / name) for name in modules
            },
            'benchmark_sha256': hash_file(__file__),
        },
        'catalog_memory_budget_bytes': MAX_MEMORY,
    }
    started = perf_counter()
    with tempfile.TemporaryDirectory(
        prefix='phy-carl-metadata-', dir=args.temp_parent
    ) as temporary:
        package, source_path, grid, digest, stats = fixture(
            Path(temporary), args.units, args.pairs
        )
        report['fixture'] = stats
        report['fixture_seconds'] = perf_counter() - started
        before = fingerprint(source_path)
        package_before = fingerprint(package)
        source = LiveSummaryEngine(package)
        array_open_calls = [0]

        def no_source(*args, **kwargs):
            array_open_calls[0] += 1
            raise AssertionError('Prepared query tried to scan source spike arrays.')

        source._open = no_source
        catalog_path = package / '.phy' / 'correlogram-store' / 'index.json'
        report['peak_rss_before_catalog_bytes'] = rss()
        report['current_rss_before_catalog_bytes'] = current_rss()
        try:
            with catalog_phases() as phases:
                start = perf_counter()
                catalog = stores._catalog(catalog_path, digest, MAX_MEMORY)
                report['cold_catalog_seconds'] = perf_counter() - start
            report['catalog_phases_seconds'] = dict(phases)
            report['catalog_retained_bytes'] = catalog.resident_bytes
            report['catalog_object_admission_bytes'] = stores.object_admission(
                catalog.index, MAX_MEMORY, wire_bytes=len(catalog.raw)
            )
            report['peak_rss_after_catalog_bytes'] = rss()
            report['current_rss_after_catalog_bytes'] = current_rss()
            lookup_times = []
            for _ in range(100):
                start = perf_counter()
                assert stores._catalog(catalog_path, digest, MAX_MEMORY) is catalog
                lookup_times.append(perf_counter() - start)
            report['warm_catalog_lookup'] = {
                'repeats': len(lookup_times),
                'median_seconds': float(np.median(lookup_times)),
                'max_seconds': max(lookup_times),
            }
            store = stores.CorrelogramStore(source, grid, memory_bytes=MAX_MEMORY)
            report['exact_source_binding'] = store.index['binding'] == stores.binding(source, grid)
            store.close()
            engine = CorrelogramEngine(source, memory_bytes=MAX_MEMORY)
            engine.catalog = catalog
            queries = []
            for size in (16, 32):
                expressions = {u: {'kind': 'source', 'unit': u} for u in range(size)}
                for repeat in range(args.repeats + 1):
                    with query_reads(source_path, package) as (counts, timings):
                        start = perf_counter()
                        values = engine.resolve(expressions, dedup=False)
                        elapsed = perf_counter() - start
                    assert len(values) == size * (size + 1) // 2
                    assert all(
                        v['status'] == 'full' and not v['counts'].any() for v in values.values()
                    )
                    numerical = hashlib.sha256()
                    for pair, value in sorted(values.items()):
                        numerical.update(str(pair).encode())
                        numerical.update(value['counts'].tobytes())
                    queries.append(
                        {
                            'units': size,
                            'cells': len(values),
                            'repeat': repeat,
                            'state': 'first-selection' if repeat == 0 else 'warm',
                            'seconds': elapsed,
                            'fingerprint': numerical.hexdigest(),
                            **dict(counts),
                            **dict(timings),
                        }
                    )
            report['queries'] = queries
            report['warm_latency'] = {
                str(size): {
                    'median_seconds': float(
                        np.median(
                            [q['seconds'] for q in queries if q['units'] == size and q['repeat']]
                        )
                    ),
                    'max_seconds': max(
                        q['seconds'] for q in queries if q['units'] == size and q['repeat']
                    ),
                }
                for size in (16, 32)
            }
        except (ValueError, AssertionError) as error:
            report['failure'] = {'type': type(error).__name__, 'message': str(error)}
            if 'phases' in locals():
                report['catalog_phases_seconds'] = dict(phases)
        finally:
            source.close()
        report['source_array_open_calls'] = array_open_calls[0]
        report['source_unchanged'] = fingerprint(source_path) == before
        report['package_unchanged_during_queries'] = fingerprint(package) == package_before
        report['source_pins_unchanged_during_run'] = all(
            hash_file(Path(stores.__file__).parent / name) == digest
            for name, digest in report['environment']['source_pins'].items()
        )
        report['source_fingerprint'] = hash_json(before)
        report['peak_rss_bytes'] = rss()
        report['total_seconds'] = perf_counter() - started
    report['temporary_fixture_removed'] = not Path(temporary).exists()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    'kind',
                    'fixture',
                    'source_array_open_calls',
                    'source_unchanged',
                    'peak_rss_bytes',
                )
            }
            | {
                k: report[k]
                for k in ('cold_catalog_seconds', 'warm_latency', 'failure')
                if k in report
            },
            indent=2,
        )
    )
    return 1 if 'failure' in report else 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--units', type=int, default=1055)
    parser.add_argument('--pairs', type=int, default=92147)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--temp-parent', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    arguments = parser.parse_args()
    if arguments.units < 100 or arguments.repeats < 1:
        parser.error('Use at least 100 units and one warm repeat.')
    raise SystemExit(run(arguments))
