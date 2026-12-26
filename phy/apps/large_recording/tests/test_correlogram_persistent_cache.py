"""Cross-session correlogram products: integrity, keys, budget and lifecycle."""

import hashlib
import json
import os
from collections import namedtuple
from concurrent.futures import CancelledError
from contextlib import nullcontext

import numpy as np
import pytest
from phylib.utils import Bunch

from phy.apps.large_recording import correlogram_engine as engine_module
from phy.apps.large_recording import correlogram_session_cache as module
from phy.apps.large_recording.correlogram_engine import CorrelogramEngine, _EvidenceEntry
from phy.apps.large_recording.correlogram_evidence import CellEvidence
from phy.apps.large_recording.correlogram_service import CorrelogramService
from phy.apps.large_recording.correlogram_session_cache import (
    CACHE_DIRECTORY,
    PERSISTED,
    PersistentEvidenceCache,
)
from phy.apps.large_recording.correlograms import CorrelogramGrid
from phy.apps.large_recording.curation import BoundedSession
from phy.apps.large_recording.live_summaries import LiveSummaryEngine
from phy.apps.large_recording.tests.test_refractory_engine import make_package


def key(number=0):
    return hashlib.sha256(str(number).encode()).hexdigest()


def entry(scale=1):
    product = CellEvidence(
        np.array([4, 8, 12, 20, 7], dtype=np.int64) * scale,
        np.array([2, 3, 5], dtype=np.int64),
        radius=9,
        populations=(317, 823),
        message='complete',
    )
    return _EvidenceEntry(product, 'timestamps')


def files(package):
    path = package / '.phy' / CACHE_DIRECTORY
    return sorted(path.glob('*.ccg')) if path.exists() else []


def test_roundtrip_across_sessions_without_provenance(tmp_path):
    first = PersistentEvidenceCache(tmp_path)
    assert first.get(key()) is None
    assert not (tmp_path / '.phy').exists()  # Created lazily by the first admission.
    assert first.put(key(), entry())
    first.close()
    assert first.get(key()) is None and first.put(key(1), entry()) is False
    second = PersistentEvidenceCache(tmp_path)  # A later session.
    result = second.get(key())
    assert result.path == PERSISTED and result.signatures == () and result.metadata is None
    np.testing.assert_array_equal(result.product.raw, entry().product.raw)
    np.testing.assert_array_equal(result.product.correction, entry().product.correction)
    assert result.product.populations == (317, 823) and result.product.radius == 9
    assert not result.product.raw.flags.writeable
    assert second.contains(key()) and not second.contains(key(1))
    used = second.used_bytes
    assert second.put(key(), entry())  # Content-addressed: no rewrite.
    assert second.used_bytes == used
    assert not list((tmp_path / '.phy' / CACHE_DIRECTORY).glob('*.tmp'))


@pytest.mark.parametrize('damage', ['flip', 'truncate', 'magic', 'rename', 'symlink', 'pickle'])
def test_damaged_or_foreign_files_are_deleted_misses(tmp_path, damage):
    cache = PersistentEvidenceCache(tmp_path)
    assert cache.put(key(), entry())
    path = files(tmp_path)[0]
    data = bytearray(path.read_bytes())
    if damage == 'flip':
        data[-3] ^= 1
        path.write_bytes(bytes(data))
    elif damage == 'truncate':
        path.write_bytes(bytes(data[:-8]))
    elif damage == 'magic':
        path.write_bytes(b'X' + bytes(data[1:]))
    elif damage == 'rename':  # Valid bytes under another key never authenticate.
        os.replace(path, path.with_name(key(1) + '.ccg'))
        assert PersistentEvidenceCache(tmp_path).get(key(1)) is None
        assert not files(tmp_path)
        return
    elif damage == 'symlink':
        target = tmp_path / 'elsewhere'
        os.replace(path, target)
        path.symlink_to(target)
    else:
        import pickle

        path.write_bytes(pickle.dumps({'raw': [1, 2, 3]}))
    later = PersistentEvidenceCache(tmp_path)
    assert later.get(key()) is None
    assert not path.exists() and not path.is_symlink()
    assert later.used_bytes == 0


def test_checksum_matching_but_invalid_header_is_refused(tmp_path):
    cache = PersistentEvidenceCache(tmp_path)
    payload = module._encode(key(), entry().product, PERSISTED)
    header_size = module._HEADER.unpack_from(payload)[0]
    document = json.loads(payload[8 : 8 + header_size])
    document['path'] = 'source'  # Persisted products never carry session provenance.
    document['signatures'] = [['spike_times.npy', [1, 2, 3, 4, 5]]]
    header = json.dumps(document, sort_keys=True, separators=(',', ':')).encode()
    payload = module._HEADER.pack(len(header)) + header + payload[8 + header_size :]
    cache.path.mkdir(parents=True)
    path = cache.path / (key() + '.ccg')
    path.write_bytes(module._MAGIC + hashlib.sha256(payload).digest() + payload)
    assert cache.get(key()) is None
    assert not path.exists()


def test_eviction_keeps_this_sessions_products_and_evicts_oldest_first(tmp_path):
    first = PersistentEvidenceCache(tmp_path)
    for number in range(3):
        assert first.put(key(number), entry())
        os.utime(first.path / (key(number) + '.ccg'), ns=(10**9 * number, 10**9 * number))
    size = first.used_bytes // 3
    # A later session reads key(0): it becomes recently used and protected.
    second = PersistentEvidenceCache(tmp_path, max_bytes=3 * size)
    assert second.get(key(0)) is not None
    assert second.put(key(3), entry(2))
    assert not second.contains(key(1))  # Oldest unprotected entry went first.
    assert second.contains(key(0)) and second.contains(key(2))
    assert second.put(key(4), entry(3))
    assert not second.contains(key(2))
    # Only this session's own products remain: refuse rather than evict them.
    assert second.put(key(5), entry(4)) is False
    assert second.full
    assert {p.stem for p in files(tmp_path)} == {key(0), key(3), key(4)}


def test_reserve_sizes_and_persists_budget_or_refuses_before_work(tmp_path, monkeypatch):
    cache = PersistentEvidenceCache(tmp_path, max_bytes=4096)
    assert cache.put(key(), entry())
    assert cache.reserve(10 * 1024**2) >= 10 * 1024**2 + cache.used_bytes
    assert json.loads((cache.path / 'budget.json').read_bytes())['max_bytes'] == cache.max_bytes
    assert PersistentEvidenceCache(tmp_path, max_bytes=4096).max_bytes == cache.max_bytes
    usage = namedtuple('usage', 'total used free')
    monkeypatch.setattr(module.shutil, 'disk_usage', lambda path: usage(1, 1, 1024))
    with pytest.raises(ValueError, match='Insufficient disk space'):
        cache.reserve(10 * 1024**2)
    with pytest.raises(ValueError, match='cache limit'):
        cache.reserve(module.MAX_PERSISTENT_BYTES + 1)
    (cache.path / 'budget.json').write_text('{"version": 1, "max_bytes": "huge"}')
    assert PersistentEvidenceCache(tmp_path, max_bytes=4096).max_bytes == 4096


def test_misses_are_answered_from_the_index_without_opening_files(tmp_path, monkeypatch):
    cache = PersistentEvidenceCache(tmp_path)
    assert cache.put(key(), entry())
    opened = []
    real_open = module.os.open
    monkeypatch.setattr(module.os, 'open', lambda *a, **k: opened.append(a) or real_open(*a, **k))
    assert all(cache.get(key(n)) is None for n in range(1, 50))
    assert not opened
    assert cache.get(key()) is not None and len(opened) == 1
    (cache.path / (key() + '.ccg')).unlink()  # Removed by another process.
    assert cache.get(key()) is None and not cache.contains(key())


def test_stale_temporaries_are_removed_and_fresh_ones_kept(tmp_path):
    cache = PersistentEvidenceCache(tmp_path)
    assert cache.put(key(), entry())
    stale, fresh = cache.path / '.a-stale.tmp', cache.path / '.b-fresh.tmp'
    stale.write_bytes(b'x')
    fresh.write_bytes(b'x')
    os.utime(stale, ns=(0, 0))
    later = PersistentEvidenceCache(tmp_path)
    assert later.contains(key())
    assert not stale.exists() and fresh.exists()


def test_failed_write_never_leaves_partial_files(tmp_path, monkeypatch):
    import errno

    cache = PersistentEvidenceCache(tmp_path)
    assert cache.put(key(), entry())

    def no_space(*args):
        raise OSError(errno.ENOSPC, 'full')

    monkeypatch.setattr(module.os, 'replace', no_space)
    assert cache.put(key(1), entry()) is False
    assert cache.full
    assert [p.name for p in cache.path.iterdir()] == [key() + '.ccg']


# --- Engine integration on a real bounded package --------------------------


def _resolve(package, cache, expressions, pairs, **kwargs):
    with LiveSummaryEngine(package, batch_size=3) as reader:
        engine = CorrelogramEngine(reader)
        engine.persistent_cache = cache
        return engine.resolve(expressions, dedup=False, pairs=pairs, **kwargs)


def _no_rows(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail('A persisted correlogram must not read spike rows')

    monkeypatch.setattr(engine_module.CorrelogramEngine, '_demand', fail)


def test_curated_products_survive_closing_and_are_bound_to_membership(tmp_path, monkeypatch):
    _, package = make_package(tmp_path)
    with BoundedSession(package) as session:
        session.record_merge([0, 1], 100)
        expressions = session.membership_snapshot([100, 2])
        pairs = [(100, 100), (2, 100)]
        computed = _resolve(package, PersistentEvidenceCache(package), expressions, pairs)
        assert all(r['status'] == 'full' for r in computed.values())
        assert len(files(package)) == 2
        session.record_threshold_split(
            100,
            [101, 102],
            {'attribute': 'amplitudes.npy', 'operator': '>=', 'threshold': 0, 'nonfinite': 'keep'},
        )
        changed = session.membership_snapshot([101, 2])
    with monkeypatch.context() as patch:
        _no_rows(patch)
        # A later session: new cache object, new reader, unchanged memberships.
        again = _resolve(
            package, PersistentEvidenceCache(package), expressions, pairs, prepared_only=True
        )
        assert set(again) == set(pairs)
        for pair in pairs:
            np.testing.assert_array_equal(again[pair]['counts'], computed[pair]['counts'])
            assert again[pair]['firing_rate'] == computed[pair]['firing_rate']
        # Exclusion settings project the same policy-independent evidence.
        excluded = _resolve(
            package,
            PersistentEvidenceCache(package),
            expressions,
            pairs,
            prepared_only=True,
            exclude_auto=True,
            exclude_cross=True,
        )
        assert all(r['status'] == 'full' for r in excluded.values())
        # A changed membership (same row unit, different expression) is a miss.
        assert (
            _resolve(
                package,
                PersistentEvidenceCache(package),
                changed,
                [(101, 101), (2, 101)],
                prepared_only=True,
            )
            == {}
        )
        # So are another grid and another source binding.
        grid = CorrelogramGrid(30000.0, 0.0002, 0.05)
        assert (
            _resolve(
                package,
                PersistentEvidenceCache(package),
                expressions,
                pairs,
                grid=grid,
                prepared_only=True,
            )
            == {}
        )
        initialize = LiveSummaryEngine.__init__

        def rebound(self, *args, **kwargs):
            initialize(self, *args, **kwargs)
            self.binding_digest = 'f' * 64

        patch.setattr(LiveSummaryEngine, '__init__', rebound)
        assert (
            _resolve(
                package, PersistentEvidenceCache(package), expressions, pairs, prepared_only=True
            )
            == {}
        )


def test_failed_or_cancelled_publication_persists_nothing(tmp_path, monkeypatch):
    _, package = make_package(tmp_path)
    with BoundedSession(package) as session:
        session.record_merge([0, 1], 100)
        expressions = session.membership_snapshot([100, 2])
    calls = []

    def cancel():
        calls.append(None)
        return len(calls) > 3

    with pytest.raises(CancelledError):
        _resolve(package, PersistentEvidenceCache(package), expressions, [(2, 100)], cancel=cancel)
    assert not files(package)
    original = CorrelogramEngine.timestamp_signatures
    state = {'n': 0}

    def changing(self):
        state['n'] += 1
        return original(self) if state['n'] == 1 else {'changed': state['n']}

    monkeypatch.setattr(CorrelogramEngine, 'timestamp_signatures', changing)
    with pytest.raises(ValueError, match='changed'):
        _resolve(package, PersistentEvidenceCache(package), expressions, [(2, 100)])
    assert not files(package)


def test_persisted_entries_are_not_respilled_into_the_session_cache(tmp_path):
    _, package = make_package(tmp_path)
    with BoundedSession(package) as session:
        session.record_merge([0, 1], 100)
        expressions = session.membership_snapshot([100])
    cache = PersistentEvidenceCache(package)
    _resolve(package, cache, expressions, [(100, 100)])
    stored = cache.get(files(package)[0].stem)
    assert stored.path == PERSISTED
    # Persisted entries are never re-spilled into the session cache.
    with LiveSummaryEngine(package, batch_size=3) as reader:
        engine = CorrelogramEngine(reader)
        engine.persistent_cache = PersistentEvidenceCache(package)
        spilled = []
        engine.session_cache = Bunch(
            get=lambda key: None,
            put=lambda *a, **k: spilled.append(a),
            admission=lambda cancel=None: nullcontext(),
        )
        result = engine.resolve(expressions, dedup=False, prepared_only=True)
        assert result[100, 100]['status'] == 'full' and not spilled


def _controller(package, session):
    return Bunch(
        dir_path=package,
        bounded_session=session,
        similarity='current',
        similarity_functions={'current': lambda u: []},
    )


def test_online_results_are_kept_for_the_next_session(qtbot, tmp_path, monkeypatch):
    _, package = make_package(tmp_path)
    with BoundedSession(package) as session:
        session.record_merge([0, 1], 100)
        service = CorrelogramService(_controller(package, session))
        assert not (package / '.phy' / CACHE_DIRECTORY).exists()
        try:
            service.request([100, 2], bin_size=0.0002, window_size=0.1, dedup=False)
            qtbot.waitUntil(lambda: service.state == 'complete', timeout=15000)
            first = {pair: r['counts'] for pair, r in service.results.items()}
            # Progressive cells can complete the view before the job persists.
            qtbot.waitUntil(lambda: len(files(package)) == 3, timeout=15000)
        finally:
            service.close()
        _no_rows(monkeypatch)
        service = CorrelogramService(_controller(package, session))
        try:
            service.request([100, 2], bin_size=0.0002, window_size=0.1, dedup=False)
            qtbot.waitUntil(lambda: service.state == 'complete', timeout=15000)
            assert 'unavailable' not in service.message
            for pair, counts in first.items():
                np.testing.assert_array_equal(service.results[pair]['counts'], counts)
        finally:
            service.close()


def test_service_close_releases_persistent_cache(qtbot, tmp_path):
    session = Bunch(membership_snapshot=lambda ids=None: {})
    service = CorrelogramService(_controller(tmp_path, session))
    cache = service.persistent_cache
    service.close()
    assert cache.put(key(), entry()) is False
    assert not (tmp_path / '.phy').exists()


def test_orientation_is_shared_with_session_keys(tmp_path):
    _, package = make_package(tmp_path)
    with BoundedSession(package) as session, LiveSummaryEngine(package) as reader:
        session.record_merge([0, 1], 100)
        left, right = session.membership_snapshot([100, 2]).values()
        engine = CorrelogramEngine(reader)
        grid = CorrelogramGrid(reader.manifest['sample_rate'])
        for a, b in ((left, right), (right, left)):
            assert (
                engine.persistent_key(a, b, grid, False)[1]
                == engine.key(a, b, grid, False, {}, 'x')[1]
            )
        assert (
            engine.persistent_key(left, right, grid, False)[0]
            == (engine.persistent_key(right, left, grid, False)[0])
        )
        assert (
            engine.persistent_key(left, right, grid, False)[0]
            != (engine.persistent_key(left, right, grid, True)[0])
        )


def test_schema_v2_keys_cannot_collide_with_v1(tmp_path, monkeypatch):
    # v1 mixed exclusion sweeps stored raw-only evidence under the full key.
    old_schema = (
        'phy-ccg-evidence-v1;amplitude-priority-complete-components-round-0.3ms-v1;'
        'inclusive-pair-lag-v1'
    )
    assert old_schema != engine_module.PERSISTENT_SCHEMA
    _, package = make_package(tmp_path)
    with BoundedSession(package) as session, LiveSummaryEngine(package) as reader:
        session.record_merge([0, 1], 100)
        left, right = session.membership_snapshot([100, 2]).values()
        engine = CorrelogramEngine(reader)
        grid = CorrelogramGrid(reader.manifest['sample_rate'])
        policy = {'exclude_cross': True, 'exclusion_ms': 1.0}

        def keys():
            persistent = {
                engine.persistent_key(left, right, grid, dedup)[0] for dedup in (False, True)
            }
            custom = {
                engine._projected_key(left, right, grid, dedup, policy, False)
                for dedup in (False, True)
            }
            return persistent, custom

        with monkeypatch.context() as m:
            m.setattr(engine_module, 'PERSISTENT_SCHEMA', old_schema)
            old_persistent, old_custom = keys()
        new_persistent, new_custom = keys()
        assert None not in old_custom | new_custom
        old = old_persistent | old_custom
        assert old.isdisjoint(new_persistent)
        assert old.isdisjoint(new_custom)
