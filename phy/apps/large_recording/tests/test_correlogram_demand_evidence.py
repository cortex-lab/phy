"""Demand-derived raw and near-field evidence reuse regressions."""

from concurrent.futures import CancelledError

import numpy as np
import pytest

from phy.apps.large_recording.correlogram_engine import CorrelogramEngine
from phy.apps.large_recording.curation import BoundedSession, project_assignments
from phy.apps.large_recording.live_summaries import LiveSummaryEngine
from phy.apps.large_recording.summary_store import build_summary_store
from phy.apps.large_recording.tests.test_correlogram_storage import oracle
from phy.apps.large_recording.tests.test_refractory_engine import make_package


def _inputs(source):
    return tuple(
        np.load(source / name)
        for name in ('spike_times.npy', 'spike_clusters.npy', 'amplitudes.npy')
    )


def _assert_oracle(result, ticks, masks, *, auto_excluded, cross_excluded, exclusion_ms=0.3):
    radius = int(round(exclusion_ms * 30))
    for (left, right), value in result.items():
        assert value['status'] == 'full', value
        cutoff = radius if (auto_excluded if left == right else cross_excluded) else None
        np.testing.assert_array_equal(
            value['counts'],
            oracle(ticks, masks[left], masks[right], auto=left == right, cutoff=cutoff),
        )


def _unavailable_batches(monkeypatch):
    import phy.apps.large_recording.correlogram_engine as module

    def fail(*args, **kwargs):
        pytest.fail('A warm demand-evidence hit reread source or timestamp batches')

    monkeypatch.setattr(module, 'source_batches', fail)
    monkeypatch.setattr(module, 'timestamp_batches', fail)


@pytest.mark.parametrize('timestamps', [False, True])
def test_raw_demand_evidence_projects_policies_and_reuses_merge_split(
    tmp_path, monkeypatch, timestamps
):
    source, package = make_package(tmp_path)
    ticks, labels, amplitudes = _inputs(source)
    if timestamps:
        build_summary_store(package, tmp_path / 'timestamps', timestamps=True, batch_size=3)
    with BoundedSession(package) as session, LiveSummaryEngine(package, batch_size=3) as reader:
        engine = CorrelogramEngine(reader)
        original = {u: {'kind': 'source', 'unit': u} for u in (0, 1, 2)}
        masks = {u: labels == u for u in original}
        # The unfiltered full result is the source of both raw and near-field evidence.
        first = engine.resolve(original, dedup=False)
        _assert_oracle(first, ticks, masks, auto_excluded=False, cross_excluded=False)

        import phy.apps.large_recording.correlogram_engine as module

        original_source, original_timestamps = module.source_batches, module.timestamp_batches
        _unavailable_batches(monkeypatch)

        for auto_excluded in (False, True):
            for cross_excluded in (False, True):
                projected = engine.resolve(
                    original,
                    dedup=False,
                    exclude_auto=auto_excluded,
                    exclude_cross=cross_excluded,
                )
                _assert_oracle(
                    projected,
                    ticks,
                    masks,
                    auto_excluded=auto_excluded,
                    cross_excluded=cross_excluded,
                )
        # Selection orientation also reuses the authenticated evidence.
        reverse = dict(reversed(list(original.items())))
        projected = engine.resolve(reverse, dedup=False, exclude_auto=True, exclude_cross=True)
        _assert_oracle(
            projected,
            ticks,
            masks,
            auto_excluded=True,
            cross_excluded=True,
        )

        session.record_merge([0, 1], 100)
        merged = session.membership_snapshot({100: None, 2: None})
        assignments = project_assignments(labels, session.events, {'amplitudes.npy': amplitudes})
        merged_masks = {u: assignments == u for u in merged}
        # A newly edited membership needs one authenticated demand. Once warm,
        # every default exclusion projection must avoid further row reads.
        monkeypatch.setattr(module, 'source_batches', original_source)
        monkeypatch.setattr(module, 'timestamp_batches', original_timestamps)
        result = engine.resolve(merged, dedup=False, exclude_auto=True, exclude_cross=True)
        _unavailable_batches(monkeypatch)
        engine.resolve(merged, dedup=False)
        engine.resolve(merged, dedup=False, exclude_cross=True)
        engine.resolve(merged, dedup=False, exclude_auto=True)
        _assert_oracle(
            result,
            ticks,
            merged_masks,
            auto_excluded=True,
            cross_excluded=True,
        )

        session.record_threshold_split(
            100,
            [101, 102],
            {
                'attribute': 'amplitudes.npy',
                'operator': '<',
                'threshold': 0,
                'nonfinite': 'keep',
            },
        )
        split = session.membership_snapshot({101: None, 102: None, 2: None})
        assignments = project_assignments(labels, session.events, {'amplitudes.npy': amplitudes})
        split_masks = {u: assignments == u for u in split}
        monkeypatch.setattr(module, 'source_batches', original_source)
        monkeypatch.setattr(module, 'timestamp_batches', original_timestamps)
        result = engine.resolve(split, dedup=False, exclude_auto=True, exclude_cross=True)
        _unavailable_batches(monkeypatch)
        for auto_excluded in (False, True):
            for cross_excluded in (False, True):
                projected = engine.resolve(
                    split,
                    dedup=False,
                    exclude_auto=auto_excluded,
                    exclude_cross=cross_excluded,
                )
                _assert_oracle(
                    projected,
                    ticks,
                    split_masks,
                    auto_excluded=auto_excluded,
                    cross_excluded=cross_excluded,
                )
        _assert_oracle(
            result,
            ticks,
            split_masks,
            auto_excluded=True,
            cross_excluded=True,
        )


def test_demand_evidence_invalidates_on_source_change(tmp_path):
    source, package = make_package(tmp_path)
    expressions = {0: {'kind': 'source', 'unit': 0}, 1: {'kind': 'source', 'unit': 1}}
    with LiveSummaryEngine(package, batch_size=3) as reader:
        engine = CorrelogramEngine(reader)
        engine.resolve(expressions, dedup=False)
        path = source / 'spike_times.npy'
        changed = np.load(path)
        changed[-1] += 1
        before = path.stat()
        # Windows disallows truncating a mapped source. Mutate its existing
        # payload and make the new file version observable on coarse clocks.
        with path.open('r+b') as stream:
            stream.seek(-changed.dtype.itemsize, 2)
            stream.write(changed[-1:].tobytes())
        import os

        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 2_000_000_000))
        np.testing.assert_array_equal(np.load(path), changed)
        with pytest.raises(ValueError, match='source changed'):
            engine.resolve(expressions, dedup=False, exclude_auto=True)


def test_unsupported_exclusion_radius_does_not_reuse_wrong_correction(tmp_path):
    source, package = make_package(tmp_path)
    ticks, labels, _ = _inputs(source)
    expressions = {0: {'kind': 'source', 'unit': 0}, 1: {'kind': 'source', 'unit': 1}}
    masks = {u: labels == u for u in expressions}
    with LiveSummaryEngine(package, batch_size=3) as reader:
        engine = CorrelogramEngine(reader)
        engine.resolve(expressions, dedup=False)
        result = engine.resolve(
            expressions,
            dedup=False,
            exclude_auto=True,
            exclude_cross=True,
            exclusion_ms=0.4,
        )
        _assert_oracle(
            result,
            ticks,
            masks,
            auto_excluded=True,
            cross_excluded=True,
            exclusion_ms=0.4,
        )


def test_cancelled_demand_does_not_warm_evidence(tmp_path, monkeypatch):
    source, package = make_package(tmp_path)
    expressions = {0: {'kind': 'source', 'unit': 0}, 1: {'kind': 'source', 'unit': 1}}
    with LiveSummaryEngine(package, batch_size=2) as reader:
        engine = CorrelogramEngine(reader)
        with pytest.raises(CancelledError):
            engine.resolve(expressions, dedup=False, cancel=lambda: True)
        import phy.apps.large_recording.correlogram_engine as module

        calls = []
        original = module.source_batches

        def counted(*args, **kwargs):
            calls.append(True)
            yield from original(*args, **kwargs)

        monkeypatch.setattr(module, 'source_batches', counted)
        result = engine.resolve(expressions, dedup=False)
        assert calls and all(value['status'] == 'full' for value in result.values())


def test_result_byte_limit_evicts_demand_evidence(tmp_path, monkeypatch):
    source, package = make_package(tmp_path)
    expressions = {u: {'kind': 'source', 'unit': u} for u in (0, 1, 2)}
    with LiveSummaryEngine(package, batch_size=3) as reader:
        engine = CorrelogramEngine(reader, result_bytes=1)
        engine.resolve(expressions, dedup=False)
        # Public budget configuration is the contract; a subsequent demand must
        # not silently exceed it by serving evicted evidence as a warm hit.
        import phy.apps.large_recording.correlogram_engine as module

        calls = []
        original = module.source_batches

        def counted(*args, **kwargs):
            calls.append(True)
            yield from original(*args, **kwargs)

        monkeypatch.setattr(module, 'source_batches', counted)
        result = engine.resolve(expressions, dedup=False, exclude_auto=True)
        assert calls and all(value['status'] == 'full' for value in result.values())


def test_demand_evidence_invalidates_on_timestamp_change(tmp_path, monkeypatch):
    _, package = make_package(tmp_path)
    store = build_summary_store(package, tmp_path / 'timestamps', timestamps=True, batch_size=3)
    expressions = {0: {'kind': 'source', 'unit': 0}, 1: {'kind': 'source', 'unit': 1}}
    with LiveSummaryEngine(package, batch_size=3) as reader:
        engine = CorrelogramEngine(reader)
        engine.resolve(expressions, dedup=False)
        payload = store / 'data.bin'
        raw = payload.read_bytes()
        payload.write_bytes(bytes([raw[0] ^ 1]) + raw[1:])
        import phy.apps.large_recording.correlogram_engine as module

        monkeypatch.setattr(
            module,
            'source_batches',
            lambda *a, **k: pytest.fail('A warm hit bypassed timestamp invalidation'),
        )
        result = engine.resolve(expressions, dedup=False, exclude_auto=True)
        assert all(value['status'] == 'unavailable' for value in result.values())


@pytest.mark.parametrize('native', [False, True])
@pytest.mark.parametrize('width', [0.0002, 0.00025, 0.00017])
def test_raw_near_native_and_fallback_match_direct_cutoff(native, width, monkeypatch):
    from phy.apps.large_recording import correlograms

    if native and not hasattr(correlograms._native, '_prepare_raw_near'):
        pytest.skip('Optional raw/near native kernel unavailable')
    if not native:
        monkeypatch.setattr(correlograms, '_native', None)
    grid = correlograms.CorrelogramGrid(30000, width)
    # Equal timestamps, cutoff ties, fractional bins and batch boundaries.
    ticks = np.array([0, 0, 2, 3, 8, 9, 10, 11, 1500, 1501], dtype=np.int64)
    labels = np.resize([0, 1, 0], len(ticks)).astype(np.int64)
    pairs = [(0, 0), (0, 1), (1, 1)]
    acc = correlograms._RawNearAccumulator(grid, pairs, batch_size=3)
    direct = correlograms.PairAccumulator(grid, pairs, exclude_auto=True, exclude_cross=True)
    direct.feed(ticks, labels)
    from phy.apps.large_recording.correlogram_evidence import CellEvidence

    for start in range(0, len(ticks), 3):
        acc.feed(ticks[start : start + 3], labels[start : start + 3])
    for a, b in pairs:
        product = CellEvidence(acc.pair(a, b), acc.near_pair(a, b), radius=9)
        np.testing.assert_array_equal(product.project(grid, True, 9)[0], direct.pair(a, b))
        np.testing.assert_array_equal(acc.near_pair(b, a), acc.near_pair(a, b)[::-1])


def test_overlapping_memberships_reuse_oriented_correction(tmp_path, monkeypatch):
    source, package = make_package(tmp_path)
    ticks, labels, _ = _inputs(source)
    leaf = lambda u: {'kind': 'source', 'unit': u}
    expressions = {0: leaf(0), 10: {'kind': 'union', 'parts': [leaf(0), leaf(1)]}}
    masks = {0: labels == 0, 10: np.isin(labels, [0, 1])}
    with LiveSummaryEngine(package, batch_size=2) as reader:
        engine = CorrelogramEngine(reader)
        engine.resolve(expressions, dedup=False)
        _unavailable_batches(monkeypatch)
        for order in (expressions, dict(reversed(list(expressions.items())))):
            for auto in (False, True):
                for cross in (False, True):
                    result = engine.resolve(
                        order, dedup=False, exclude_auto=auto, exclude_cross=cross
                    )
                    _assert_oracle(result, ticks, masks, auto_excluded=auto, cross_excluded=cross)


def test_cancel_after_demand_cannot_commit_evidence(tmp_path):
    _, package = make_package(tmp_path)
    expressions = {0: {'kind': 'source', 'unit': 0}}
    cancelled = False

    def deliver(cells, terminal):
        nonlocal cancelled
        cancelled = True

    with LiveSummaryEngine(package, batch_size=2) as reader:
        engine = CorrelogramEngine(reader)
        with pytest.raises(CancelledError):
            engine.resolve(expressions, dedup=False, cancel=lambda: cancelled, deliver=deliver)
        assert not engine.evidence and not engine.results


@pytest.mark.parametrize('width', [0.0002, 0.00025, 0.00017])
def test_older_native_extension_keeps_raw_near_fast_path(width, monkeypatch):
    from types import SimpleNamespace

    from phy.apps.large_recording import correlograms

    native = correlograms._native
    if native is None:
        pytest.skip('Optional native sweep unavailable')
    calls = []

    def sweep(*args):
        calls.append(args[5])
        return native.sweep(*args)

    # Simulate git pull with an existing compiled extension lacking new methods.
    monkeypatch.setattr(correlograms, '_native', SimpleNamespace(sweep=sweep))
    grid = correlograms.CorrelogramGrid(30000, width)
    ticks = np.array([0, 0, 2, 3, 8, 9, 10, 11, 1500, 1501], dtype=np.int64)
    labels = np.resize([0, 1, 0], len(ticks)).astype(np.int64)
    pairs = [(0, 0), (0, 1), (1, 1)]
    acc = correlograms._RawNearAccumulator(grid, pairs, batch_size=3)
    assert acc._prepared is None and acc._separate_near
    for start in range(0, len(ticks), 3):
        acc.feed(ticks[start : start + 3], labels[start : start + 3])
    assert calls == [value for _ in range(4) for value in (grid.max_lag, grid.near_radius)]
    from phy.apps.large_recording.correlogram_evidence import CellEvidence

    direct = correlograms.PairAccumulator(grid, pairs, exclude_auto=True, exclude_cross=True)
    direct.feed(ticks, labels)
    for a, b in pairs:
        product = CellEvidence(acc.pair(a, b), acc.near_pair(a, b), radius=9)
        np.testing.assert_array_equal(product.project(grid, True, 9)[0], direct.pair(a, b))


def test_older_native_cancel_between_products_cannot_publish(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from phy.apps.large_recording import correlograms

    native = correlograms._native
    if native is None:
        pytest.skip('Optional native sweep unavailable')
    cancelled, calls = False, []

    def sweep(*args):
        nonlocal cancelled
        calls.append(args[5])
        result = native.sweep(*args)
        cancelled = True
        return result

    monkeypatch.setattr(correlograms, '_native', SimpleNamespace(sweep=sweep))
    _, package = make_package(tmp_path)
    with LiveSummaryEngine(package, batch_size=2) as reader:
        engine = CorrelogramEngine(reader)
        with pytest.raises(CancelledError):
            engine.resolve(
                {0: {'kind': 'source', 'unit': 0}}, dedup=False, cancel=lambda: cancelled
            )
        assert len(calls) == 1
        assert not engine.evidence and not engine.results
