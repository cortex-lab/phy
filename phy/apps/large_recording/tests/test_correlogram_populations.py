"""Full population references never use sampled counts or histogram totals."""

import json

import numpy as np
import pytest

from phy.apps.large_recording.correlogram_engine import CorrelogramEngine
from phy.apps.large_recording.correlogram_evidence import CellEvidence
from phy.apps.large_recording.correlogram_store import build_correlogram_store
from phy.apps.large_recording.correlograms import CorrelogramGrid
from phy.apps.large_recording.curation import BoundedSession, project_assignments
from phy.apps.large_recording.live_summaries import LiveSummaryEngine
from phy.apps.large_recording.prepare import prepare_large
from phy.apps.large_recording.refractory_store import build_refractory_summaries
from phy.apps.large_recording.source import hash_json
from phy.apps.large_recording.tests.test_refractory import brute
from phy.apps.large_recording.tests.test_refractory_engine import make_package


def test_large_population_reference_avoids_integer_overflow():
    grid = CorrelogramGrid(30000)
    evidence = CellEvidence(populations=(9_000_000_000, 8_000_000_000))
    assert evidence.rate(grid, 30000 * 3600) == pytest.approx(4e12)
    assert CellEvidence().rate(grid, 1) is None
    assert evidence.rate(grid, 0) is None
    with pytest.raises(ValueError, match='populations'):
        CellEvidence(populations=(-1, 2))


@pytest.mark.parametrize('prepared', [False, True])
def test_full_reference_uses_valid_exposure_through_curation(tmp_path, prepared):
    source, _ = make_package(tmp_path)
    package = prepare_large(
        source / 'params.py',
        tmp_path / 'gapped',
        max_spikes=8,
        valid_intervals=[[0, 7], [10, 20]],
        window_seconds=0.0001,
        stratum_seconds=0.0002,
        bin_seconds=0.0002,
    )
    if prepared:
        build_correlogram_store(package, neighbors=0, batch_size=3)
    with BoundedSession(package) as session, LiveSummaryEngine(package, batch_size=3) as reader:
        engine = CorrelogramEngine(reader)
        result = engine.resolve(session.membership_snapshot([0]), dedup=False)
        assert result[0, 0]['firing_rate'] == pytest.approx(4 * 4 * 6 / 17)
        session.record_merge([0, 1], 100)
        result = engine.resolve(session.membership_snapshot([100]), dedup=False)
        assert result[100, 100]['firing_rate'] == pytest.approx(7 * 7 * 6 / 17)


@pytest.mark.parametrize('prepared', [False, True])
@pytest.mark.parametrize('dedup', [False, True])
def test_complete_counts_prepared_and_edited(tmp_path, prepared, dedup):
    source, package = make_package(tmp_path)
    ticks = np.load(source / 'spike_times.npy').reshape(-1)
    amplitudes = np.load(source / 'amplitudes.npy').reshape(-1)
    original_labels = np.load(source / 'spike_clusters.npy').reshape(-1)
    if prepared:
        np.save(package / 'similar_templates.npy', np.eye(3))
        build_correlogram_store(package, batch_size=3)
    with BoundedSession(package) as session, LiveSummaryEngine(package, batch_size=3) as reader:
        engine = CorrelogramEngine(reader)

        def check():
            expressions = session.membership_snapshot()
            labels = project_assignments(
                original_labels, session.events, {'amplitudes.npy': amplitudes}
            )
            for policy in (
                {},
                {'exclude_auto': True, 'exclude_cross': True},
                {'exclude_auto': True, 'exclusion_ms': 0.4},
            ):
                for _ in range(2):
                    results = engine.resolve(expressions, dedup=dedup, **policy)
                    for (a, b), result in results.items():
                        counts = [int(np.count_nonzero(labels == u)) for u in (a, b)]
                        if a == b and dedup:
                            selected = labels == a
                            n = len(brute(ticks[selected], amplitudes[selected]))
                            counts = [n, n]
                        assert result['status'] == 'full'
                        assert result['populations'] == tuple(counts)
                        valid = sum(
                            end - start for start, end in reader.manifest['valid_intervals']
                        )
                        expected = (
                            float(counts[0])
                            * counts[1]
                            * 0.0002
                            * reader.manifest['sample_rate']
                            / valid
                        )
                        assert result['firing_rate'] == pytest.approx(expected)

        check()
        session.record_merge([0, 1], 100)
        check()
        session.record_threshold_split(
            100,
            [101, 102],
            {
                'attribute': 'amplitudes.npy',
                'operator': '>=',
                'threshold': 0,
                'nonfinite': 'keep',
            },
        )
        check()


def test_legacy_store_uses_authenticated_rp_population(tmp_path):
    _, package = make_package(tmp_path)
    build_refractory_summaries(package, batch_size=3)
    np.save(package / 'similar_templates.npy', np.eye(3))
    build_correlogram_store(package, batch_size=3)
    parent = package / '.phy'
    path = parent / 'correlogram-store' / 'index.json'
    index = json.loads(path.read_text())
    del index['dedup_counts']
    path.write_text(json.dumps(index))
    ref_path = parent / 'correlograms.json'
    ref = json.loads(ref_path.read_text())
    ref['index_sha256'] = hash_json(index)
    ref_path.write_text(json.dumps(ref))
    with LiveSummaryEngine(package) as reader:
        expressions = {u: {'kind': 'source', 'unit': u} for u in reader.manifest['unit_ids']}
        engine = CorrelogramEngine(reader)
        results = engine.resolve(expressions, dedup=True, prepared_only=True)
        assert all(
            r['status'] == 'full' and r['firing_rate'] is not None for r in results.values()
        )
        (parent / 'refractory-summaries' / 'index.json').write_text('{}')
        with pytest.raises(ValueError, match='binding'):
            engine.resolve(expressions, dedup=True, prepared_only=True)


@pytest.mark.parametrize('bad', [None, [], {'0': -1}, {'0': True}, {'0': 10**12}, {'999': 0}])
def test_invalid_prepared_population_is_rejected(tmp_path, bad):
    _, package = make_package(tmp_path)
    build_correlogram_store(package, neighbors=0, batch_size=3)
    parent = package / '.phy'
    path = parent / 'correlogram-store' / 'index.json'
    index = json.loads(path.read_text())
    index['dedup_counts'] = bad
    path.write_text(json.dumps(index))
    ref_path = parent / 'correlograms.json'
    ref = json.loads(ref_path.read_text())
    ref['index_sha256'] = hash_json(index)
    ref_path.write_text(json.dumps(ref))
    with LiveSummaryEngine(package) as reader, pytest.raises(ValueError, match='population'):
        CorrelogramEngine(reader).resolve({0: {'kind': 'source', 'unit': 0}}, dedup=True)


def test_rp_population_late_mutation_revokes_warm_delivery(tmp_path, monkeypatch):
    _, package = make_package(tmp_path)
    build_refractory_summaries(package, batch_size=3)
    build_correlogram_store(package, neighbors=0, batch_size=3)
    parent = package / '.phy'
    path = parent / 'correlogram-store' / 'index.json'
    index = json.loads(path.read_text())
    del index['dedup_counts']
    path.write_text(json.dumps(index))
    ref_path = parent / 'correlograms.json'
    ref = json.loads(ref_path.read_text())
    ref['index_sha256'] = hash_json(index)
    ref_path.write_text(json.dumps(ref))
    with LiveSummaryEngine(package) as reader:
        engine = CorrelogramEngine(reader)
        expressions = {0: {'kind': 'source', 'unit': 0}}
        engine.resolve(expressions, dedup=True)
        original = CellEvidence.project

        def mutate(self, *args, **kwargs):
            result = original(self, *args, **kwargs)
            (parent / 'refractory-summaries' / 'index.json').write_text('{}')
            return result

        monkeypatch.setattr(CellEvidence, 'project', mutate)
        deliveries = []
        with pytest.raises(ValueError, match='changed'):
            engine.resolve(expressions, dedup=True, deliver=lambda *a: deliveries.append(a))
        assert not deliveries


def test_legacy_without_rp_fills_population_once_without_delaying_full_counts(
    tmp_path, monkeypatch
):
    source, package = make_package(tmp_path)
    build_correlogram_store(package, neighbors=0, batch_size=3)
    parent = package / '.phy'
    path = parent / 'correlogram-store' / 'index.json'
    index = json.loads(path.read_text())
    del index['dedup_counts']
    path.write_text(json.dumps(index))
    ref_path = parent / 'correlograms.json'
    ref = json.loads(ref_path.read_text())
    ref['index_sha256'] = hash_json(index)
    ref_path.write_text(json.dumps(ref))
    with LiveSummaryEngine(package, batch_size=3) as reader:
        engine = CorrelogramEngine(reader)
        expressions = {0: {'kind': 'source', 'unit': 0}}
        arrivals = []
        result = engine.resolve(expressions, dedup=True, deliver=lambda v, _: arrivals.append(v))
        assert arrivals[0][0, 0]['status'] == 'full'
        assert arrivals[0][0, 0].get('firing_rate') is None
        assert result[0, 0]['firing_rate'] is not None
        original_open = reader._open
        reader._open = lambda *a, **k: pytest.fail('Known complete populations must not rescan')
        again = engine.resolve(expressions, dedup=True)
        assert again[0, 0]['firing_rate'] == result[0, 0]['firing_rate']
        reader._open = original_open
        # Simulate an offline source after releasing its mapped/open files.
        # Keep the same warm engine and evidence cache through the transition.
        reader.close()
        source.rename(tmp_path / 'offline-source')
        offline = engine.resolve(expressions, dedup=True)
        assert offline[0, 0]['status'] == 'full'
        assert offline[0, 0].get('firing_rate') is None
        assert 'rate reference unavailable' in offline[0, 0]['message']
