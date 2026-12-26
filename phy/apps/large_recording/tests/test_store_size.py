"""Summary-store sizes: final budget versus scratch, compressible row order, combined cap."""

import logging
from pathlib import Path

import numpy as np
import pytest

from phy.apps.large_recording import global_order, prepare, summary_store
from phy.apps.large_recording.live_summaries import LiveSummaryEngine
from phy.apps.large_recording.range_build import (
    build_amplitude_index,
    estimate_range_index,
    plan_store_budget,
    preflight_summary_store,
)
from phy.apps.large_recording.source import Source
from phy.apps.large_recording.summary_store import (
    HISTORY_METADATA_BYTES,
    UNIT_METADATA_BYTES,
    SummaryStore,
    build_summary_store,
    estimate_summary_store,
    source_store_view,
)

from .test_parent_history import first_round, prepare_with_history


@pytest.fixture
def records():
    """Range-build reports go to the propagation-disabled phy logger."""
    messages = []

    class Recorder(logging.Handler):
        def emit(self, record):
            messages.append((record.levelno, record.getMessage()))

    logger = logging.getLogger('phy.apps.large_recording.range_build')
    handler, level = Recorder(), logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        yield messages
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)


@pytest.fixture
def history(tmp_path):
    """A second-round package inheriting a version-2 parent-history catalog."""
    _, full, _, _ = first_round(tmp_path, split=False)
    package = prepare_with_history(full / 'params.py', tmp_path / 'second')
    with LiveSummaryEngine(package) as engine:
        assert engine.manifest['parent_history']['catalog']['version'] == 2
        units = len(engine.manifest['unit_ids'])
    return full, package, units


def _leftovers(parent):
    return sorted(p.name for p in Path(parent).iterdir() if '.building-' in p.name)


def test_history_estimate_charges_row_order_once_and_scratch_separately(history, tmp_path):
    _, package, units = history
    estimate = estimate_summary_store(package, timestamps=True)
    count = estimate.source_spikes
    # The u64 scratch file is not part of the published store: before, both
    # were charged to the final size (16 bytes per spike).
    assert estimate.payload_bytes == count * estimate.record_bytes
    assert estimate.compressible_bytes == estimate.scratch_bytes == 8 * count
    assert estimate.estimated_bytes == (
        estimate.payload_bytes + 8 * count + HISTORY_METADATA_BYTES + UNIT_METADATA_BYTES * units
    )
    assert estimate.required_bytes == estimate.estimated_bytes - 8 * count
    assert estimate.peak_bytes == estimate.estimated_bytes + 8 * count
    plain = estimate_summary_store(package)
    assert plain.compressible_bytes == plain.scratch_bytes == 0
    assert plain.required_bytes == plain.estimated_bytes == plain.peak_bytes

    build_summary_store(package, tmp_path / 'store', timestamps=True, batch_size=2)
    store_path = tmp_path / 'store'
    assert (store_path / 'data.bin').stat().st_size == estimate.payload_bytes
    assert (store_path / 'global-order.bin').stat().st_size <= estimate.compressible_bytes
    assert not (store_path / 'global-order.raw').exists()
    with LiveSummaryEngine(package) as engine, SummaryStore(engine) as store:
        assert store.global_row_order
        assert store.index['payload_bytes'] == estimate.payload_bytes
        actual = sum(p.stat().st_size for p in store_path.iterdir() if p.is_file())
        assert store.disk_bytes() == actual <= estimate.estimated_bytes


def test_store_builds_under_a_budget_below_its_worst_case(history, tmp_path):
    _, package, _ = history
    estimate = estimate_summary_store(package, timestamps=True)
    # Previously refused up front: the worst case does not fit, the real store does.
    budget = estimate.required_bytes
    assert budget < estimate.estimated_bytes
    path = build_summary_store(
        package, tmp_path / 'store', timestamps=True, batch_size=2, max_bytes=budget
    )
    assert sum(p.stat().st_size for p in path.iterdir()) <= budget
    with pytest.raises(ValueError, match='at least .* increase max_bytes'):
        build_summary_store(
            package, tmp_path / 'small', timestamps=True, batch_size=2, max_bytes=budget - 1
        )
    assert not (tmp_path / 'small').exists()
    assert _leftovers(tmp_path) == []


def test_row_order_is_charged_to_the_budget_as_it_is_written(history, tmp_path, monkeypatch):
    _, package, _ = history
    # Without the metadata reserve the payload alone fits, the row order cannot.
    monkeypatch.setattr(summary_store, 'HISTORY_METADATA_BYTES', 0)
    monkeypatch.setattr(summary_store, 'UNIT_METADATA_BYTES', 0)
    estimate = estimate_summary_store(package, timestamps=True)
    assert estimate.required_bytes == estimate.payload_bytes
    limits = []
    original = global_order.compact

    def observe(*args, **kwargs):
        limits.append(kwargs['max_bytes'])
        return original(*args, **kwargs)

    monkeypatch.setattr(global_order, 'compact', observe)
    with pytest.raises(ValueError, match='while writing its global row order'):
        build_summary_store(
            package,
            tmp_path / 'store',
            timestamps=True,
            batch_size=2,
            max_bytes=estimate.payload_bytes + 1,
            attach=False,
        )
    assert limits == [1]
    # Atomic: nothing published, scratch removed, no attachment.
    assert not (tmp_path / 'store').exists()
    assert _leftovers(tmp_path) == []
    assert summary_store.summary_store_reference(package) is None


def test_compact_cap_counts_real_compressed_bytes(tmp_path):
    rows = 3 * global_order.ROWS // 2
    raw = np.memmap(tmp_path / 'raw', mode='w+', dtype='<u8', shape=(rows,))
    raw[:] = np.arange(rows, dtype=np.uint64) * 3
    raw.flush()
    del raw
    offsets = np.array([0, rows])
    index = global_order.compact(tmp_path / 'raw', tmp_path / 'free.bin', [7], offsets)
    size = (tmp_path / 'free.bin').stat().st_size
    assert size == sum(block['size'] for block in index['7'])
    assert size < rows * 8 // 100  # Compressed far below the 8 bytes/row bound.
    exact = global_order.compact(
        tmp_path / 'raw', tmp_path / 'exact.bin', [7], offsets, max_bytes=size
    )
    assert [b['sha256'] for b in exact['7']] == [b['sha256'] for b in index['7']]
    with pytest.raises(ValueError, match='exceeds max_bytes'):
        global_order.compact(
            tmp_path / 'raw', tmp_path / 'short.bin', [7], offsets, max_bytes=size - 1
        )


def test_combined_index_budget_counts_the_global_row_order(history, tmp_path):
    _, package, _ = history
    build_summary_store(package, tmp_path / 'store', timestamps=True, batch_size=2)
    store_path = tmp_path / 'store'
    order = (store_path / 'global-order.bin').stat().st_size
    assert order > 0
    with LiveSummaryEngine(package) as engine, SummaryStore(engine) as store:
        rows = store.disk_bytes()
        index = estimate_range_index(engine).final_bytes
    without_order = sum((store_path / n).stat().st_size for n in ('data.bin', 'index.json'))
    assert rows == without_order + order
    # The old check omitted global-order.bin and accepted this budget.
    with pytest.raises(ValueError, match='Combined row store'):
        build_amplitude_index(package, tmp_path / 'tight', max_bytes=without_order + index)
    assert not (tmp_path / 'tight').exists()
    assert _leftovers(tmp_path) == []
    output = build_amplitude_index(package, tmp_path / 'fits', max_bytes=rows + index)
    total = rows + sum(p.stat().st_size for p in output.iterdir())
    assert total <= rows + index


def test_preflight_refuses_only_what_cannot_fit_and_reports_the_rest(history, records):
    full, package, _ = history
    with LiveSummaryEngine(package) as engine:
        plan = plan_store_budget(engine, 2**62, timestamps=True)
    assert plan.required_bytes < plan.final_bytes
    assert records[-1][0] == logging.INFO
    assert 'at least' in records[-1][1] and 'temporary scratch' in records[-1][1]

    reported = preflight_summary_store(package, plan.required_bytes, timestamps=True)
    assert reported == plan.__class__(plan.store, plan.index_bytes, plan.required_bytes)
    assert records[-1][0] == logging.WARNING
    assert 'worst case exceeds the budget' in records[-1][1]

    with pytest.raises(ValueError, match='Combined store estimate .* --rows-only'):
        preflight_summary_store(package, plan.required_bytes - 1, timestamps=True)

    # Estimates made from the source before preparation match the package.
    with Source(full / 'params.py', batch_size=2) as source:
        view = source_store_view(source, 5 / source.sample_rate, inherit_parent_history=True)
        early = plan_store_budget(view, 2**62, timestamps=True)
    assert early.index_bytes == plan.index_bytes
    assert early.store.estimated_bytes == plan.store.estimated_bytes
    assert early.store.compressible_bytes == plan.store.compressible_bytes
    assert early.store.record_bytes == plan.store.record_bytes


def test_prepare_reports_or_refuses_the_store_budget_before_the_package(
    history, tmp_path, monkeypatch, records
):
    full, package, _ = history
    with LiveSummaryEngine(package) as engine:
        plan = plan_store_budget(engine, 2**62, timestamps=True)
    records.clear()
    with pytest.raises(ValueError, match='--summary-store-max-bytes'):
        prepare_with_history(
            full / 'params.py',
            tmp_path / 'refused',
            summary_store=tmp_path / 'refused-store',
            store_timestamps=True,
            summary_store_max_bytes=plan.required_bytes - 1,
        )
    assert not (tmp_path / 'refused').exists()
    assert not (tmp_path / 'refused-store').exists()

    seen = []
    original = prepare._prepare_source

    def observe(*args, **kwargs):
        seen.append(list(records))
        return original(*args, **kwargs)

    monkeypatch.setattr(prepare, '_prepare_source', observe)
    prepare_with_history(
        full / 'params.py',
        tmp_path / 'third',
        summary_store=tmp_path / 'third-store',
        store_timestamps=True,
        summary_store_max_bytes=plan.required_bytes,
    )
    # The worst case was reported before the package was prepared.
    assert any(level == logging.WARNING and 'worst case' in message for level, message in seen[0])
    with LiveSummaryEngine(tmp_path / 'third') as engine, SummaryStore(engine) as store:
        assert store.global_row_order
        rows = store.disk_bytes()
    index = sum(p.stat().st_size for p in (tmp_path / 'third-store' / 'amplitude-index').iterdir())
    assert rows + index <= plan.required_bytes


def test_gui_inspection_uses_the_attached_store_real_size(qtbot, history, tmp_path):
    from phy.apps.large_recording.summary_tasks import StoreRequest, inspect_summary_store
    from phy.gui.tasks import BackgroundTaskManager

    from .test_summary_tasks import execute

    _, package, _ = history
    build_summary_store(package, tmp_path / 'store', timestamps=True, batch_size=2)
    outcome = execute(
        qtbot,
        BackgroundTaskManager(),
        'inspect',
        inspect_summary_store,
        StoreRequest(str(package)),
    )
    assert outcome.state == 'succeeded'
    inspection = outcome.result
    with LiveSummaryEngine(package) as engine, SummaryStore(engine) as store:
        ranges = estimate_range_index(engine)
        assert inspection.required_bytes == store.disk_bytes() + ranges.final_bytes
    assert inspection.required_bytes < inspection.budget_bytes
    assert inspection.peak_bytes == ranges.peak_extra_bytes


@pytest.mark.parametrize('required_gib,enabled', [(1, True), (3, False)])
def test_gui_prompt_matches_the_cli_rule(qtbot, tmp_path, required_gib, enabled):
    from phy.apps.large_recording import summary_task_gui
    from phy.apps.large_recording.summary_store import StoreEstimate
    from phy.apps.large_recording.summary_tasks import StoreInspection

    gib = 1073741824
    estimate = StoreEstimate(gib, 3 * gib, 10, 6, str(tmp_path / 'source'), gib, gib)
    inspection = StoreInspection(
        estimate,
        False,
        True,
        additional_bytes=3 * gib,
        peak_bytes=1,
        budget_bytes=3 * gib,
        required_bytes=required_gib * gib,
    )
    prompt = summary_task_gui.StorePrompt(inspection, tmp_path / 'new-store', max_bytes=2 * gib)
    try:
        qtbot.waitUntil(lambda: 'Checking' not in prompt.available.text(), timeout=5000)
        assert prompt.build_button.isEnabled() is enabled
        if enabled:
            assert prompt.problem.text() == ''
            assert 'checked as it is written' in prompt.available.text()
        else:
            assert 'exceeds the store budget' in prompt.problem.text()
    finally:
        prompt.close()
