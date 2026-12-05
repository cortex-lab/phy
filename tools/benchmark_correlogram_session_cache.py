"""Synthetic session-retention churn; no recordings or spike arrays are opened.

Uses a conservative 8-MiB RAM LRU simulation and the real session disk cache.
Counts/provenance are fabricated; this measures storage, not scientific source
validation, GUI scheduling, or biological correctness. Host load and OS caches
are uncontrolled, including any concurrent repository validation jobs.
"""

import argparse
import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
import tempfile
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np

from phy.apps.large_recording._immutable import retained_bytes
from phy.apps.large_recording.correlogram_engine import _EvidenceEntry
from phy.apps.large_recording.correlogram_evidence import CellEvidence
from phy.apps.large_recording.correlogram_session_cache import SessionEvidenceCache
from phy.apps.large_recording.source import hash_file, hash_json

RAM_BYTES = 8 * 1024**2
DISK_BYTES = 512 * 1024**2
EDGES = 51


def rss():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == 'darwin' else value * 1024)


def key(edit, edge):
    return hash_json({'synthetic_edit': edit, 'edge': edge, 'raw_bins': 501, 'version': 1})


def entry(edit, edge):
    ordinal = edit * EDGES + edge
    product = CellEvidence(
        raw=np.arange(501, dtype=np.int64) + ordinal + 1000,
        correction=np.array(
            [ordinal % 3, ordinal % 5, ordinal % 7, ordinal % 11, ordinal % 13], dtype=np.int64
        ),
        radius=9,
        zero_through=0,
        populations=(1000000 + edit, 50000 + edge),
        message='synthetic storage benchmark; no biological interpretation',
    )
    return _EvidenceEntry(
        product,
        'source',
        (('synthetic-spike-times.npy', (1, 2, 4008, 12345, 12346)),),
        {'synthetic-provenance.json': (1, 3, 64, 23456, 23457)},
    )


def checksum(value):
    digest = hashlib.sha256()
    digest.update(value.product.raw.tobytes())
    digest.update(value.product.correction.tobytes())
    digest.update(
        json.dumps(
            {
                'radius': value.product.radius,
                'zero_through': value.product.zero_through,
                'populations': value.product.populations,
                'capability': value.product.capability,
                'message': value.product.message,
                'path': value.path,
                'signatures': value.signatures,
                'metadata': value.metadata,
            },
            sort_keys=True,
        ).encode()
    )
    return digest.hexdigest()


def latency(values):
    return {
        'samples': len(values),
        'p50_seconds': float(np.median(values)),
        'p95_seconds': float(np.percentile(values, 95)),
        'max_seconds': max(values),
    }


class RamLRU:
    def __init__(self):
        self.entries = OrderedDict()
        self.bytes = self.peak = self.evictions = 0

    def put(self, identity, value):
        # Production entry.nbytes plus explicit simulation slack for Python
        # object graphs and the OrderedDict. Retained size is checked below.
        charged = value.nbytes + 2048
        while self.entries and self.bytes + charged > RAM_BYTES:
            _, (_, removed) = self.entries.popitem(last=False)
            self.bytes -= removed
            self.evictions += 1
        if charged <= RAM_BYTES:
            self.entries[identity] = (value, charged)
            self.bytes += charged
            self.peak = max(self.peak, self.bytes)

    def clear(self):
        self.entries.clear()
        self.bytes = 0


def quota_probe(root, bytes_per_entry):
    cache = SessionEvidenceCache(root, max_bytes=bytes_per_entry * 2 - 1)
    path = cache.path
    try:
        assert cache.put(key(0, 0), entry(0, 0))
        assert not cache.put(key(0, 1), entry(0, 1))
        assert cache.full
        assert not cache.put(key(0, 2), entry(0, 2))
        retained = cache.get(key(0, 0))
        assert retained is not None and checksum(retained) == checksum(entry(0, 0))
        result = {
            'quota_bytes': cache.max_bytes,
            'used_bytes': cache.used_bytes,
            'full': cache.full,
            'new_admission_paused': True,
            'earlier_entry_retained': True,
        }
    finally:
        cache.close()
    result['cleanup'] = not path.exists()
    return result


def run(args):
    module_root = Path(sys.modules[SessionEvidenceCache.__module__].__file__).parent
    names = (
        'correlogram_session_cache.py',
        'correlogram_engine.py',
        'correlogram_evidence.py',
        '_immutable.py',
        'source.py',
    )
    pins = {name: hash_file(module_root / name) for name in names}
    report = {
        'kind': 'synthetic-session-cache-churn',
        'utc_started': datetime.now(timezone.utc).isoformat(),
        'limitations': [
            'Fabricated counts and provenance; no spike inputs, recordings, or source validation.',
            'RAM retention uses a conservative LRU simulation, not engine scheduling.',
            'Host load and OS caches uncontrolled; repository tests may run concurrently.',
            'RSS includes Python/scientific imports and the disk cache in-memory index.',
            'Disk bytes are logical file contents; allocated filesystem blocks reported separately.',
        ],
        'environment': {
            'python': sys.version,
            'platform': platform.platform(),
            'numpy': np.__version__,
            'git_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
            'benchmark_sha256': hash_file(__file__),
            'source_pins': pins,
        },
        'ram_budget_bytes': RAM_BYTES,
        'disk_budget_bytes': DISK_BYTES,
        'entry_budget': 100000,
        'edges_per_edit': EDGES,
        'raw_bins': 501,
        'near_bins': 5,
    }
    milestones = [2] if args.smoke else [10, 100, 1000]
    started = perf_counter()
    fsync_calls = [0]
    original_fsync = os.fsync

    def fsync(*args, **kwargs):
        fsync_calls[0] += 1
        return original_fsync(*args, **kwargs)

    os.fsync = fsync
    try:
        with tempfile.TemporaryDirectory(
            prefix='phy-carl-cache-churn-', dir=args.temp_parent
        ) as root:
            cache = SessionEvidenceCache(root, max_bytes=DISK_BYTES, max_entries=100000)
            cache_path = cache.path
            ram = RamLRU()
            report['peak_rss_before_churn_bytes'] = rss()
            batches, completed = [], 0
            single_entry_bytes = None
            try:
                for milestone in milestones:
                    batch_started = perf_counter()
                    put_times = []
                    for edit in range(completed, milestone):
                        # One transaction per synthetic edit models all 51 final
                        # products becoming admissible together after validation.
                        with cache.admission():
                            for edge in range(EDGES):
                                identity, value = key(edit, edge), entry(edit, edge)
                                before = perf_counter()
                                assert cache.put(identity, value)
                                put_times.append(perf_counter() - before)
                                if single_entry_bytes is None:
                                    single_entry_bytes = cache.used_bytes
                                ram.put(identity, value)
                    batch_seconds = perf_counter() - batch_started
                    ram_size = retained_bytes(ram.entries)
                    assert ram.bytes <= RAM_BYTES and ram_size <= RAM_BYTES
                    retained_in_ram_before_probe = len(ram.entries)
                    # Even the 10-edit checkpoint fits in RAM. Explicitly evict
                    # it before probing, so each repeated read really uses disk.
                    ram.clear()
                    get_times, probes = [], []
                    positions = [(0, 0), (milestone // 2, 25), (milestone - 1, 50)]
                    for edit, edge in positions:
                        identity = key(edit, edge)
                        expected = checksum(entry(edit, edge))
                        observed = []
                        for _ in range(3):
                            before = perf_counter()
                            value = cache.get(identity)
                            get_times.append(perf_counter() - before)
                            assert value is not None
                            actual = checksum(value)
                            assert actual == expected
                            assert not value.product.raw.flags.writeable
                            assert not value.product.correction.flags.writeable
                            observed.append(actual)
                        probes.append(
                            {
                                'edit': edit,
                                'edge': edge,
                                'key': identity,
                                'checksum': expected,
                                'repeats_verified': len(observed),
                            }
                        )
                    files = list(cache.path.glob('*.bin'))
                    assert len(files) == milestone * EDGES
                    logical = sum(path.stat().st_size for path in files)
                    allocated = sum(getattr(path.stat(), 'st_blocks', 0) * 512 for path in files)
                    assert logical == cache.used_bytes <= DISK_BYTES
                    batches.append(
                        {
                            'completed_edits': milestone,
                            'batch_edits': milestone - completed,
                            'batch_seconds': batch_seconds,
                            'put_latency': latency(put_times),
                            'get_latency_after_ram_eviction': latency(get_times),
                            'entries': len(files),
                            'disk_logical_bytes': logical,
                            'disk_allocated_bytes': allocated,
                            'disk_full': cache.full,
                            'ram_entries_before_forced_probe_eviction': retained_in_ram_before_probe,
                            'ram_actual_retained_bytes_before_probe': ram_size,
                            'ram_peak_charged_bytes': ram.peak,
                            'ram_natural_lru_evictions': ram.evictions,
                            'ram_explicitly_cleared_for_probe': True,
                            'probes': probes,
                            'peak_rss_bytes': rss(),
                        }
                    )
                    completed = milestone
                report['batches'] = batches
                report['quota_pause_probe'] = quota_probe(root, single_entry_bytes)
                report['total_entries'] = completed * EDGES
                report['final_disk_bytes'] = cache.used_bytes
                report['peak_rss_bytes'] = rss()
            finally:
                cache.close()
            report['session_directory_removed'] = not cache_path.exists()
        report['outer_temporary_directory_removed'] = not Path(root).exists()
    finally:
        os.fsync = original_fsync
    report['fsync_calls'] = fsync_calls[0]
    assert fsync_calls[0] == 0
    report['source_pins_unchanged'] = all(
        hash_file(module_root / name) == digest for name, digest in pins.items()
    )
    assert report['source_pins_unchanged']
    report['elapsed_seconds_including_cleanup'] = perf_counter() - started
    if not args.smoke:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    print(
        json.dumps(
            {
                'smoke': args.smoke,
                'total_entries': report['total_entries'],
                'final_disk_bytes': report['final_disk_bytes'],
                'fsync_calls': report['fsync_calls'],
                'elapsed_seconds_including_cleanup': report['elapsed_seconds_including_cleanup'],
                'source_pins_unchanged': report['source_pins_unchanged'],
                'batches': [
                    {
                        k: b[k]
                        for k in (
                            'completed_edits',
                            'batch_seconds',
                            'put_latency',
                            'get_latency_after_ram_eviction',
                            'peak_rss_bytes',
                        )
                    }
                    for b in report['batches']
                ],
            },
            indent=2,
        )
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--smoke', action='store_true', help='Exercise two edits without writing evidence.'
    )
    parser.add_argument('--temp-parent', type=Path)
    parser.add_argument(
        '--output', type=Path, default=Path('design/carl-dec4-validation/cache-churn.json')
    )
    run(parser.parse_args())
