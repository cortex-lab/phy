"""One shared sparse sweep only for structurally disjoint memberships."""

import os
from concurrent.futures import CancelledError
from threading import Event

import numpy as np
import pytest

from phy.apps.large_recording import correlogram_engine as module
from phy.apps.large_recording import correlograms
from phy.apps.large_recording.correlogram_engine import CorrelogramEngine, _disjoint, _shared_units
from phy.apps.large_recording.live_summaries import LiveSummaryEngine
from phy.apps.large_recording.tests.test_refractory_engine import make_package


def leaf(unit):
    return {'kind': 'source', 'unit': unit}


def split(parent, selected, threshold=0):
    return {
        'kind': 'split',
        'parent': parent,
        'selected': selected,
        'predicate': {
            'attribute': 'amplitudes.npy',
            'operator': '<',
            'threshold': threshold,
            'nonfinite': 'keep',
        },
    }


def test_disjoint_proofs_are_conservative():
    a, b = leaf(0), leaf(1)
    lo, hi = split(a, True), split(a, False)
    assert _disjoint(a, b)
    assert _disjoint(lo, hi)
    assert _disjoint(split(lo, True, 2), hi)
    assert _disjoint(lo, split(hi, False, 2))
    assert _disjoint({'kind': 'union', 'parts': [lo, b]}, hi)
    assert not _disjoint(a, lo)
    assert not _disjoint(lo, split(a, False, 1))
    assert not _disjoint(a, a)
    inherited = lambda tokens: {'kind': 'inherited', 'unit': 0, 'binding': 'b', 'tokens': tokens}
    assert _disjoint(inherited([1, 2]), inherited([3]))
    assert not _disjoint(inherited([1, 2]), inherited([2, 3]))
    other = {**inherited([3]), 'binding': 'other'}
    assert not _disjoint(inherited([1]), other)
    # Distinct displayed IDs carrying the same membership cannot be dense labels.
    assert _shared_units({(10, 11): (a, a, False)}) is None


@pytest.mark.parametrize('native', [False, True])
@pytest.mark.parametrize('dedup', [False, True])
@pytest.mark.parametrize('edited', [False, True])
def test_shared_and_generic_counts_match(tmp_path, monkeypatch, native, dedup, edited):
    if native and not hasattr(correlograms._native, '_prepare_raw_near'):
        pytest.skip('Optional raw/near native kernel unavailable')
    if not native:
        monkeypatch.setattr(correlograms, '_native', None)
    _, package = make_package(tmp_path)
    expressions = (
        {10: split(leaf(0), True), 11: split(leaf(0), False), 2: leaf(2)}
        if edited
        else {u: leaf(u) for u in (0, 1, 2)}
    )
    feeds = []
    original_feed = correlograms._RawNearAccumulator.feed

    def feed(self, *args, **kwargs):
        feeds.append(id(self))
        return original_feed(self, *args, **kwargs)

    monkeypatch.setattr(correlograms._RawNearAccumulator, 'feed', feed)
    with LiveSummaryEngine(package, batch_size=3) as reader:
        shared = CorrelogramEngine(reader).resolve(
            expressions, dedup=dedup, exclude_auto=True, exclude_cross=True
        )
    # Source fallback is one cohort, regardless of how many graph edges it needs.
    assert len(set(feeds)) == 1
    feeds.clear()
    monkeypatch.setattr(module, '_shared_units', lambda cells: None)
    with LiveSummaryEngine(package, batch_size=3) as reader:
        generic = CorrelogramEngine(reader).resolve(
            expressions, dedup=dedup, exclude_auto=True, exclude_cross=True
        )
    assert len(set(feeds)) > 1
    assert shared.keys() == generic.keys()
    for pair in shared:
        assert shared[pair]['status'] == generic[pair]['status'] == 'full'
        np.testing.assert_array_equal(shared[pair]['counts'], generic[pair]['counts'])


def test_runtime_overlap_refuses_publication(tmp_path, monkeypatch):
    _, package = make_package(tmp_path)
    expressions = {0: leaf(0), 1: leaf(0)}
    # Simulate a bad proof; runtime checks remain a final integrity barrier.
    monkeypatch.setattr(module, '_shared_units', lambda cells: ({0: 0, 1: 1}, expressions))
    with LiveSummaryEngine(package, batch_size=3) as reader:
        engine = CorrelogramEngine(reader)
        result = engine.resolve(expressions, dedup=False)
        assert all(value['status'] == 'unavailable' for value in result.values())
        assert not engine.results and not engine.evidence


def test_sparse_star_does_not_expand_to_neighbor_clique(tmp_path):
    _, package = make_package(tmp_path)
    expressions = {u: leaf(u) for u in range(51)}
    pairs = [(0, u) for u in expressions]
    with LiveSummaryEngine(package, batch_size=3) as reader:
        engine = CorrelogramEngine(reader, max_cells=51)
        with pytest.raises(ValueError, match='cell budget'):
            engine.resolve(expressions, dedup=False)
        result = engine.resolve(expressions, dedup=False, pairs=pairs)
        assert set(result) == set(pairs)
        assert len(engine.evidence) == 51
        assert all(r['status'] == 'full' for r in result.values())
        assert all(not r['counts'].any() for (a, b), r in result.items() if b > 2)
        with pytest.raises(ValueError, match='Repeated'):
            engine.resolve(expressions, pairs=[(0, 1), (1, 0)])
        with pytest.raises(ValueError, match='unknown'):
            engine.resolve(expressions, pairs=[(0, 52)])


def test_cancel_during_spill_rolls_back_disk_and_ram(tmp_path, monkeypatch):
    from phy.apps.large_recording.correlogram_session_cache import SessionEvidenceCache

    _, package = make_package(tmp_path)
    cache = SessionEvidenceCache(tmp_path)
    try:
        with LiveSummaryEngine(package, batch_size=3) as reader:
            engine = CorrelogramEngine(reader)
            engine.session_cache = cache
            engine.resolve({0: leaf(0)}, dedup=False)
            old_keys = list(engine.evidence)
            old_bytes = cache.used_bytes
            token = Event()
            calls = []
            original = cache.put

            def cancel_after_write(key, entry, cancel=None):
                result = original(key, entry, cancel=cancel)
                calls.append(key)
                token.set()
                return result

            monkeypatch.setattr(cache, 'put', cancel_after_write)
            with pytest.raises(CancelledError):
                engine.resolve({u: leaf(u) for u in (0, 1, 2)}, dedup=False, cancel=token.is_set)
            assert len(calls) == 1
            assert list(engine.evidence) == old_keys
            assert not engine.results
            assert cache.used_bytes == old_bytes
            assert cache.get(old_keys[0]) is not None
    finally:
        cache.close()


def test_source_mutation_during_spill_rolls_back_all_admissions(tmp_path, monkeypatch):
    from phy.apps.large_recording.correlogram_session_cache import SessionEvidenceCache

    source, package = make_package(tmp_path)
    cache = SessionEvidenceCache(tmp_path)
    try:
        with LiveSummaryEngine(package, batch_size=3) as reader:
            engine = CorrelogramEngine(reader)
            engine.session_cache = cache
            original = cache.put

            def mutate_after_write(key, entry, cancel=None):
                result = original(key, entry, cancel=cancel)
                path = source / 'spike_times.npy'
                stat = path.stat()
                os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 2_000_000_000))
                return result

            monkeypatch.setattr(cache, 'put', mutate_after_write)
            with pytest.raises(ValueError, match='changed'):
                engine.resolve({u: leaf(u) for u in (0, 1, 2)}, dedup=False)
            assert not engine.evidence and not engine.results
            assert cache.used_bytes == 0
    finally:
        cache.close()


def test_raw_near_refuses_oversized_flags_before_allocation(monkeypatch):
    acc = correlograms._RawNearAccumulator(
        correlograms.CorrelogramGrid(30000), [(0, 0)], batch_size=2
    )

    def fail(*args, **kwargs):
        pytest.fail('Oversized keep flags allocated before admission')

    monkeypatch.setattr(correlograms.np, 'zeros', fail)
    with pytest.raises(ValueError, match='batch'):
        acc.feed(np.array([0, 1, 2]), np.array([0, 0, 0]))


def test_full_grid_admission_is_bounded_at_64_units(tmp_path):
    _, package = make_package(tmp_path)
    expressions = {u: leaf(u) for u in range(64)}
    with LiveSummaryEngine(package) as reader:
        engine = CorrelogramEngine(reader)
        result = engine.resolve(expressions, dedup=False)
        assert len(result) == 2080
        assert all(cell['status'] == 'full' for cell in result.values())
        assert sum(entry.nbytes for entry in engine.evidence.values()) <= engine.result_bytes
        with pytest.raises(ValueError, match='cell budget'):
            engine.resolve({**expressions, 64: leaf(64)}, dedup=False)
