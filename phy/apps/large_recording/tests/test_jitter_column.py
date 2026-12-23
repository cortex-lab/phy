"""Jitter-adjusted contamination medians: column, apply-curation and later rounds."""

import json

import numpy as np
import pytest

from phy.apps.large_recording.contamination_column import column_values
from phy.apps.large_recording.curation import BoundedSession
from phy.apps.large_recording.jitter import (
    FIELD,
    SIDECAR,
    JitterAccumulator,
    read_sidecar,
    summary_scalars,
)
from phy.apps.large_recording.live_summaries import LiveSummaryEngine
from phy.apps.large_recording.prepare import prepare_large
from phy.apps.large_recording.refractory_engine import RefractoryEngine
from phy.apps.large_recording.refractory_store import prepared_jitter_medians
from phy.apps.large_recording.replay import apply_curation
from phy.apps.large_recording.source import Source
from phy.apps.large_recording.tests.test_source import make_sorting

FS = 30000
HOURS = 3
NUM_SAMPLES = HOURS * 3600 * FS


def make_jitter_sorting(path, producer_column=True):
    """Bursty refractory, Poisson and sparse units at 30 kHz over three hours."""
    params = make_sorting(path)
    rng = np.random.default_rng(0)
    trains = {}
    # Unit 0: refractory (2 ms dead time) with bursts of close spikes.
    isi = rng.exponential(FS / 3, 40000) + 2 * FS // 1000
    burst = np.cumsum(isi).astype(np.int64)
    burst = np.r_[burst, burst[::7] + 80 + rng.integers(0, 200, len(burst[::7]))]
    trains[0] = burst
    # Unit 1: Poisson at 3 Hz, no refractory period.
    trains[1] = rng.integers(0, NUM_SAMPLES, 30000)
    # Unit 2: a few spikes; unit 99: refractory, a fraction merged into unit 1.
    trains[2] = rng.integers(0, NUM_SAMPLES, 50)
    trains[99] = np.cumsum(rng.exponential(FS / 2, 20000) + 3 * FS // 1000).astype(np.int64)
    ticks = np.concatenate([t for t in trains.values()])
    labels = np.concatenate([np.full(len(t), u, dtype=np.int32) for u, t in trains.items()])
    keep = (ticks >= 0) & (ticks < NUM_SAMPLES)
    ticks, labels = ticks[keep], labels[keep]
    order = np.argsort(ticks, kind='stable')
    ticks, labels = ticks[order], labels[order]
    np.save(path / 'spike_times.npy', ticks)
    np.save(path / 'spike_clusters.npy', labels)
    np.save(path / 'spike_templates.npy', (labels % 3).astype(np.int32))
    np.save(path / 'amplitudes.npy', rng.normal(10, 1, len(ticks)).astype(np.float32))
    for name in (
        'spike_positions.npy',
        'spike_depths.npy',
        'pc_features.npy',
        'pc_feature_ind.npy',
    ):
        (path / name).unlink(missing_ok=True)
    for subset in path.glob('_phy_spikes_subset.*.npy'):
        subset.unlink()
    params.write_text(
        params.read_text()
        .replace('sample_rate = 1.0', f'sample_rate = {float(FS)}')
        .replace('num_samples = 20', f'num_samples = {NUM_SAMPLES}')
    )
    if producer_column:
        # A round-1 producer column with the same name (phytastic's), stale on purpose.
        (path / f'cluster_{FIELD}.tsv').write_text(
            f'cluster_id\t{FIELD}\n0\t9.5\n1\t9.5\n2\t9.5\n99\t9.5\n'
        )
    return params


def reference_medians(directory):
    """Independent medians from a complete sorting's own arrays."""
    ticks = np.load(directory / 'spike_times.npy').reshape(-1)
    labels = np.load(directory / 'spike_clusters.npy').reshape(-1)
    bin_samples = 1800 * FS
    n_bins = (NUM_SAMPLES + bin_samples - 1) // bin_samples
    values = {}
    for unit in np.unique(labels):
        acc = JitterAccumulator(FS, bin_samples, n_bins)
        acc.feed(ticks[labels == unit], final=True)
        values[int(unit)] = summary_scalars(acc.observed, acc.expected, acc.scale)['jitter_median']
    return values


def prepare(params, output, rp=True):
    return prepare_large(
        params,
        output,
        max_spikes=400,
        window_seconds=10,
        stratum_seconds=1800,
        bin_seconds=1800,
        rp_summaries=rp,
        store_timestamps=rp,
        summary_store=output.parent / f'{output.name}-store' if rp else None,
    )


@pytest.fixture
def round1(tmp_path):
    params = make_jitter_sorting(tmp_path / 'sorter')
    return params, prepare(params, tmp_path / 'bounded')


def test_medians_read_as_contamination_and_match_prepared_scalars(round1):
    params, bounded = round1
    expected = reference_medians(params.parent)
    assert expected[2] is None  # Too few expected pairs in every window.
    assert expected[0] < 0.2 and expected[99] == 0
    assert expected[1] == pytest.approx(1, abs=0.25)
    with LiveSummaryEngine(bounded) as reader:
        assert prepared_jitter_medians(reader, [0, 1, 2, 99]) == expected
        result = RefractoryEngine(reader).resolve({0: {'kind': 'source', 'unit': 0}})[0]
    curve = result['jitter_contamination']
    assert result['jitter_median'] == np.median(curve[np.isfinite(curve)])


def _sidecar(directory):
    with Source(directory / 'params.py') as source:
        return read_sidecar(
            directory, source.sample_rate, source.revision, source.identity['sha256']
        )


def test_apply_curation_writes_exact_medians_for_the_next_round(round1, tmp_path):
    params, bounded = round1
    with BoundedSession(bounded) as session:
        assert session.metadata[FIELD] == {0: '9.5', 1: '9.5', 2: '9.5', 99: '9.5'}
        # 99 is refractory; merged with Poisson unit 1 it gains short-lag pairs.
        session.record_merge([1, 99], 100)
        session.save()
        merged = session.membership_snapshot([100])
        labels = session.metadata
    curated = apply_curation(params, bounded, tmp_path / 'curated', batch_size=7919)
    values = _sidecar(curated)
    # Every final unit, including the merge, exactly; labels stay untouched.
    assert values == reference_medians(curated)
    assert set(values) == {0, 2, 100} and values[100] is not None
    with Source(curated / 'params.py') as source:
        assert source.metadata == labels
        assert source.metadata[FIELD][0] == '9.5' and source.metadata[FIELD][100] is None
    # Same counters as the curve the UnitStabilityView shows for the merge.
    with LiveSummaryEngine(bounded) as reader:
        assert RefractoryEngine(reader).resolve(merged)[100]['jitter_median'] == values[100]

    # Round 2 without RP preparation: the column reads the sidecar for its
    # original units and computes new merges exactly.
    second = prepare(curated / 'params.py', tmp_path / 'bounded2', rp=False)
    with BoundedSession(second) as session:
        session.record_merge([0, 2], 101)
        session.save()
        expressions = session.membership_snapshot()
    with LiveSummaryEngine(second) as reader:
        assert prepared_jitter_medians(reader, [0, 2, 100]) == {}
        engine = RefractoryEngine(reader)
        result = column_values(engine, expressions)
        assert engine.last_path == 'source scan'  # Only for the new merge.
    third = apply_curation(curated / 'params.py', second, tmp_path / 'curated2')
    final = _sidecar(third)
    assert final == reference_medians(third)
    assert result == {100: ('ready', values[100]), 101: ('ready', final[101])}
    # With RP preparation, the round-2 catalog agrees with the sidecar.
    with LiveSummaryEngine(prepare(curated / 'params.py', tmp_path / 'bounded3')) as reader:
        assert prepared_jitter_medians(reader, [0, 2, 100]) == values
    # Identical assignments on another recording do not establish identity.
    with Source(curated / 'params.py') as source:
        assert read_sidecar(curated, source.sample_rate, source.revision, '0' * 64) is None
    original = (curated / SIDECAR).read_text()
    modified = json.loads(original)
    modified['units']['100'] = 999.0
    (curated / SIDECAR).write_text(json.dumps(modified))
    assert _sidecar(curated) is None
    (curated / SIDECAR).write_text(original)
    # A stale sidecar (another revision) is never used.
    (tmp_path / 'curated' / SIDECAR).write_text(
        (tmp_path / 'curated' / SIDECAR).read_text().replace(values_revision(curated), '0' * 64)
    )
    with LiveSummaryEngine(second) as reader:
        stale = column_values(RefractoryEngine(reader), {100: expressions[100]})
    assert stale[100][0] == 'unavailable'


def values_revision(directory):
    return json.loads((directory / SIDECAR).read_text())['revision']


def test_cluster_column_is_live_for_original_and_curated_units(qtbot, round1, tmp_path):
    from phy.apps.template import TemplateController

    params, bounded = round1
    expected = reference_medians(params.parent)
    controller = TemplateController(
        dir_path=bounded,
        config_dir=tmp_path / 'config',
        plugins=[],
        enable_threading=False,
        # Keep .phy: it holds the prepared RP and jitter counters.
        clear_cache=False,
    )
    gui = controller.create_gui(default_views=[], do_prompt_save=False)
    supervisor = controller.supervisor
    try:
        assert FIELD in supervisor.columns
        qtbot.waitUntil(
            lambda: all(supervisor.cluster_view.get(u)[FIELD] == expected[u] for u in (0, 1, 99)),
            timeout=20000,
        )
        # The producer's stale label never overrides the computed median.
        assert supervisor.get_cluster_info(0)[FIELD] == expected[0]
        assert supervisor.cluster_meta.get(FIELD, 0) == '9.5'
        with pytest.raises(ValueError, match='read-only'):
            supervisor.label(FIELD, 0.1, cluster_ids=[0])
        supervisor.merge([1, 99])
        supervisor.block()
        new = max(supervisor.clustering.cluster_ids)
        with LiveSummaryEngine(bounded) as reader:
            merged = RefractoryEngine(reader).resolve(
                controller.bounded_session.membership_snapshot([new])
            )[new]['jitter_median']
        assert merged is not None
        qtbot.waitUntil(
            lambda: (
                supervisor.cluster_view.get(new) is not None
                and supervisor.cluster_view.get(new)[FIELD] == merged
            ),
            timeout=20000,
        )
        assert controller._contamination_column.status(new) == 'ready'
        # Undo restores the originals' settled values without recomputation.
        supervisor.undo()
        supervisor.block()
        assert controller.get_jitter_contamination_median(1) == expected[1]
    finally:
        gui.close()
        controller.close()
