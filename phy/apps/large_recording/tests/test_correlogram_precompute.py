"""Edit > Precompute full correlograms: plan, reuse, budget, cancellation and GUI."""

from concurrent.futures import CancelledError
from contextlib import nullcontext
from threading import Barrier, Event, current_thread
from types import SimpleNamespace

import numpy as np
import pytest
from phylib.utils import Bunch

from phy.apps.large_recording import correlogram_precompute as module
from phy.apps.large_recording import correlogram_precompute_gui as gui_module
from phy.apps.large_recording.correlogram_engine import CorrelogramEngine
from phy.apps.large_recording.correlogram_precompute import (
    PrecomputeStatus,
    created_units,
    plan_precompute,
    run_precompute,
)
from phy.apps.large_recording.correlogram_session_cache import (
    CACHE_DIRECTORY,
    PersistentEvidenceCache,
)
from phy.apps.large_recording.correlograms import CorrelogramGrid
from phy.apps.large_recording.curation import BoundedSession
from phy.apps.large_recording.live_summaries import LiveSummaryEngine
from phy.apps.large_recording.tests.test_refractory_engine import make_package

SPLIT = {'attribute': 'amplitudes.npy', 'operator': '>=', 'threshold': 0, 'nonfinite': 'keep'}


def curated(session):
    session.record_merge([0, 1], 100)
    session.record_threshold_split(2, [101, 102], SPLIT)


def ranking(session):
    return lambda unit: [u for u in session.membership_snapshot() if u != unit]


def files(package):
    path = package / '.phy' / CACHE_DIRECTORY
    return sorted(path.glob('*.ccg')) if path.exists() else []


def run(package, plan, cache=None, **kwargs):
    kwargs.setdefault('lease', nullcontext)
    return run_precompute(
        package,
        plan,
        cache or PersistentEvidenceCache(package),
        bin_size=0.0002,
        window_size=0.1,
        **kwargs,
    )


def demand_cells(monkeypatch):
    calls = []
    original = CorrelogramEngine._demand

    def counted(self, cells, *args, **kwargs):
        calls.append(sorted(cells))
        return original(self, cells, *args, **kwargs)

    monkeypatch.setattr(CorrelogramEngine, '_demand', counted)
    return calls


def resolve_cached(package, plan):
    """A fresh session's lookup: every planned pair, without reading spike rows."""
    with LiveSummaryEngine(package) as reader:
        engine = CorrelogramEngine(reader, max_cells=4096)
        engine.persistent_cache = PersistentEvidenceCache(package)
        engine._demand = lambda *a, **k: pytest.fail('Precomputed pairs must not be recomputed')
        return engine.resolve(
            plan.expressions, dedup=False, pairs=list(plan.pairs), prepared_only=True
        )


# --- Planning ----------------------------------------------------------------


def test_plan_covers_created_units_partners_and_propositions_once(tmp_path):
    _, package = make_package(tmp_path)
    with BoundedSession(package) as session:
        curated(session)
        assert created_units(session) == [100, 101, 102]
        live = session.membership_snapshot()
        member = max(u for u in live if u not in (100, 101, 102))
        entry = SimpleNamespace(proposition=SimpleNamespace(unit_ids=(101, member, 999)))
        catalog = SimpleNamespace(pending_entries=lambda: [entry])
        # One ranked neighbour, which is never the unit itself or a dead unit.
        order = {100: [100, 102, 999], 101: [102, 999], 102: [999, 101]}
        plan = plan_precompute(session, lambda u: order[u], catalog, neighbors=1)
    pairs = plan.pairs
    assert len(pairs) == len(set(pairs))
    assert all(a <= b for a, b in pairs)
    for unit in (100, 101, 102):
        assert (unit, unit) in pairs  # Each ACG.
    # One ranked neighbour each, plus the live co-member of the pending proposition.
    assert (min(member, 101), max(member, 101)) in pairs
    assert all(999 not in pair for pair in pairs)
    assert plan.stars[100] == ((100, 100), (100, 102))
    # ACG, one neighbour, one proposition member; (101, 102) is claimed once.
    assert plan.stars[101] == ((101, 101), (101, 102), (member, 101))
    assert plan.stars[102] == ((102, 102),)
    assert plan.stars[100][0] == (100, 100)
    assert set(plan.expressions) == {u for pair in pairs for u in pair}
    assert all(plan.expressions[u] == live[u] for u in plan.expressions)


def test_plan_refuses_over_pair_budget_and_honours_cancellation(tmp_path):
    _, package = make_package(tmp_path)
    with BoundedSession(package) as session:
        curated(session)
        with pytest.raises(ValueError, match='more than 2 pairs'):
            plan_precompute(session, ranking(session), max_pairs=2)
        with pytest.raises(CancelledError):
            plan_precompute(session, ranking(session), cancel=lambda: True)


def test_chunks_respect_the_memory_budget_and_keep_every_pair():
    grid = CorrelogramGrid(30000.0)
    stars = {u: tuple((u, v) for v in range(u, u + 20)) for u in range(100, 110)}
    plan = module.PrecomputePlan(tuple(stars), {}, stars)
    pending = set(plan.pairs)
    budget = module._chunk_bytes(30, 60, grid)
    chunks = module._chunks(plan, pending, grid, budget)
    assert [p for chunk in chunks for p in chunk] == list(plan.pairs)
    for chunk in chunks:
        units = {u for pair in chunk for u in pair}
        assert len(chunk) == 1 or module._chunk_bytes(len(chunk), len(units), grid) <= budget
    assert len(module._even([plan.pairs[:4]], 3)) == 3


# --- Execution ---------------------------------------------------------------


def test_precompute_publishes_exact_products_reused_by_later_sessions(tmp_path, monkeypatch):
    _, package = make_package(tmp_path)
    with BoundedSession(package) as session:
        curated(session)
        plan = plan_precompute(session, ranking(session))
    status = PrecomputeStatus()
    result = run(package, plan, status=status)
    assert result['units_done'] == result['units_total'] == 3
    assert result['pairs_computed'] == len(plan.pairs) and not result['unavailable']
    assert result['fraction'] == 1.0 and len(files(package)) == len(plan.pairs)
    cached = resolve_cached(package, plan)
    with LiveSummaryEngine(package, batch_size=3) as reader:  # Uncached oracle.
        oracle = CorrelogramEngine(reader, max_cells=4096).resolve(
            plan.expressions, dedup=False, pairs=list(plan.pairs)
        )
    for pair in plan.pairs:
        assert cached[pair]['status'] == 'full'
        np.testing.assert_array_equal(cached[pair]['counts'], oracle[pair]['counts'])
    # Running again computes nothing: every pair is already available.
    calls = demand_cells(monkeypatch)
    again = run(package, plan)
    assert again['pairs_computed'] == 0 and again['pairs_reused'] == len(plan.pairs)
    assert again['units_done'] == 3 and calls == []


def test_only_missing_pairs_are_computed(tmp_path, monkeypatch):
    _, package = make_package(tmp_path)
    with BoundedSession(package) as session:
        curated(session)
        plan = plan_precompute(session, ranking(session))
    first = plan.pairs[:2]
    with LiveSummaryEngine(package) as reader:  # Online work of an earlier session.
        engine = CorrelogramEngine(reader)
        engine.persistent_cache = PersistentEvidenceCache(package)
        engine.resolve(
            {u: plan.expressions[u] for p in first for u in p}, dedup=False, pairs=list(first)
        )
    calls = demand_cells(monkeypatch)
    result = run(package, plan)
    assert result['pairs_reused'] == 2
    assert result['pairs_computed'] == len(plan.pairs) - 2
    computed = {pair for cells in calls for pair in cells}
    assert computed == set(plan.pairs) - set(first)


def test_cancellation_keeps_published_chunks_and_resumes_the_rest(tmp_path, monkeypatch):
    _, package = make_package(tmp_path)
    with BoundedSession(package) as session:
        curated(session)
        plan = plan_precompute(session, ranking(session))
    monkeypatch.setattr(
        module,
        '_chunks',
        lambda plan, pending, grid, budget: [[p] for p in plan.pairs if p in pending],
    )
    cancel = Event()
    original = CorrelogramEngine.resolve

    def cancelling(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        if not kwargs.get('prepared_only'):
            cancel.set()  # Cancel as soon as one chunk has been published.
        return result

    monkeypatch.setattr(CorrelogramEngine, 'resolve', cancelling)
    status = PrecomputeStatus()
    with pytest.raises(CancelledError):
        run(package, plan, cancel=cancel.is_set, status=status)
    kept = len(files(package))
    assert 1 <= kept < len(plan.pairs)
    assert status.snapshot()['units_done'] < 3
    monkeypatch.setattr(CorrelogramEngine, 'resolve', original)
    calls = demand_cells(monkeypatch)
    result = run(package, plan)
    assert result['pairs_reused'] == kept
    assert sum(len(cells) for cells in calls) == len(plan.pairs) - kept
    assert len(files(package)) == len(plan.pairs)


def test_budget_refusal_happens_before_any_computation(tmp_path, monkeypatch):
    _, package = make_package(tmp_path)
    with BoundedSession(package) as session:
        curated(session)
        plan = plan_precompute(session, ranking(session))
    cache = PersistentEvidenceCache(package)

    def refuse(nbytes):
        assert nbytes > 0
        raise ValueError('Insufficient disk space for precomputed correlograms')

    cache.reserve = refuse
    calls = demand_cells(monkeypatch)
    with pytest.raises(ValueError, match='Insufficient disk space'):
        run(package, plan, cache)
    assert calls == [] and not files(package)


def test_reservation_sizes_the_cache_for_the_whole_plan(tmp_path):
    _, package = make_package(tmp_path)
    with BoundedSession(package) as session:
        curated(session)
        plan = plan_precompute(session, ranking(session))
    cache = PersistentEvidenceCache(package, max_bytes=1024)  # Far too small by default.
    result = run(package, plan, cache)
    assert result['pairs_computed'] == len(plan.pairs)
    assert cache.max_bytes >= cache.used_bytes > 1024
    assert PersistentEvidenceCache(package, max_bytes=1024).max_bytes == cache.max_bytes


def test_memory_admission_refusals_split_chunks_without_recomputing(tmp_path, monkeypatch):
    _, package = make_package(tmp_path)
    with BoundedSession(package) as session:
        curated(session)
        plan = plan_precompute(session, ranking(session))
    original = CorrelogramEngine.resolve
    sizes = []

    def admission(self, expressions, *args, pairs=None, **kwargs):
        if not kwargs.get('prepared_only'):
            sizes.append(len(pairs))
            if len(pairs) > 2:
                raise ValueError('Selected correlogram outputs exceed request memory budget.')
        return original(self, expressions, *args, pairs=pairs, **kwargs)

    monkeypatch.setattr(CorrelogramEngine, 'resolve', admission)
    calls = demand_cells(monkeypatch)
    result = run(package, plan)
    assert result['pairs_computed'] == len(plan.pairs) and not result['unavailable']
    assert sizes[0] == len(plan.pairs) and min(sizes) <= 2
    assert sorted(p for cells in calls for p in cells) == sorted(plan.pairs)


def test_integrity_failures_are_reported_and_never_stored(tmp_path, monkeypatch):
    _, package = make_package(tmp_path)
    with BoundedSession(package) as session:
        curated(session)
        plan = plan_precompute(session, ranking(session))
    calls = []

    def corrupt(self, cells, *args, **kwargs):
        calls.append(len(cells))
        raise ValueError('Source hash mismatch: spike_times.npy.')

    monkeypatch.setattr(CorrelogramEngine, '_demand', corrupt)
    result = run(package, plan)
    assert result['pairs_computed'] == 0 and not files(package)
    assert set(result['unavailable']) == set(plan.pairs)
    assert all('hash mismatch' in m for m in result['unavailable'].values())
    assert calls == [len(plan.pairs)]  # Not a budget refusal: no bisection retries.
    assert result['units_done'] == 3  # Every unit was attempted.
    assert result['units_ready'] == 0


def test_indexed_rows_use_every_worker(tmp_path, monkeypatch):
    from phy.apps.large_recording import summary_store

    _, package = make_package(tmp_path)
    with BoundedSession(package) as session:
        curated(session)
        plan = plan_precompute(session, ranking(session))
    summary_store.build_summary_store(package, tmp_path / 'timestamps', timestamps=True)
    threads = set()
    original = CorrelogramEngine.resolve
    together = Barrier(3, timeout=10)  # Three chunks resolve concurrently.

    def recording(self, *args, **kwargs):
        if not kwargs.get('prepared_only') and current_thread().name not in threads:
            threads.add(current_thread().name)
            together.wait()
        return original(self, *args, **kwargs)

    monkeypatch.setattr(CorrelogramEngine, 'resolve', recording)
    result = run(package, plan, workers=3)
    assert len(threads) == 3
    again = run(package, plan, workers=3)
    assert again['pairs_computed'] == 0 and again['pairs_reused'] == len(plan.pairs)
    assert result['pairs_computed'] == len(plan.pairs)


def test_status_reports_units_and_time_left():
    status = PrecomputeStatus(units_total=4, units_done=1, fraction=0.25)
    status.started = module.time.monotonic() - 10
    snapshot = status.snapshot()
    assert snapshot['eta'] == pytest.approx(30, rel=0.1)
    assert gui_module.format_time_left(None) == 'estimating time left'
    assert gui_module.format_time_left(30) == 'less than a minute left'
    assert gui_module.format_time_left(180) == 'about 3 min left'


# --- GUI -------------------------------------------------------------------


def _controller(package, session):
    return Bunch(
        dir_path=package,
        bounded_session=session,
        similarity='current',
        similarity_functions={'current': lambda u: [(o, 1.0) for o in ranking(session)(u)]},
        supervisor=Bunch(merge_propositions=None),
    )


def test_dialog_precompute_then_nothing_to_do(qtbot, tmp_path):
    _, package = make_package(tmp_path)
    dialogs = []

    def factory(*args, **kwargs):
        dialog = gui_module.PrecomputeDialog(*args, **kwargs)
        dialogs.append(dialog)
        return dialog

    with BoundedSession(package) as session:
        assert gui_module.precompute_full_correlograms(_controller(package, session)) is None
        curated(session)
        result = gui_module.precompute_full_correlograms(
            _controller(package, session), dialog_factory=factory
        )
        plan = plan_precompute(session, ranking(session))
    assert result['units_done'] == 3 and result['pairs_computed'] == len(plan.pairs)
    assert dialogs and dialogs[0]._finished
    assert all(r['status'] == 'full' for r in resolve_cached(package, plan).values())


def test_dialog_cancel_blocks_until_workers_stop(qtbot, tmp_path, monkeypatch):
    from phy.gui.qt import QTimer

    _, package = make_package(tmp_path)
    seen = {}

    def blocking(*args, cancel, status, **kwargs):
        status.stage = 'Computing'
        while not cancel():
            module.time.sleep(0.01)
        seen['closed_while_running'] = seen['dialog'].isVisible()
        raise CancelledError()

    def factory(status, cancel, parent=None):
        dialog = gui_module.PrecomputeDialog(status, cancel)
        seen['dialog'] = dialog

        def attempt():
            dialog.close()  # Ignored: it requests cancellation and stays open.
            seen['visible_after_close'] = dialog.isVisible()

        QTimer.singleShot(100, attempt)
        return dialog

    monkeypatch.setattr(gui_module, 'run_precompute', blocking)
    with BoundedSession(package) as session:
        curated(session)
        messages = Bunch(status_message='')
        messages.get_view = lambda name: None
        result = gui_module.precompute_full_correlograms(
            _controller(package, session), messages, dialog_factory=factory
        )
    assert result is None
    assert seen['visible_after_close'] and seen['closed_while_running']
    assert 'cancelled' in messages.status_message
    assert seen['dialog'].cancel_event.is_set()


def test_edit_menu_precomputes_curated_units_for_the_view(qtbot, tmp_path, monkeypatch):
    from phy.apps.large_recording.tests.test_adapter import make_controller

    _, controller = make_controller(tmp_path)
    gui = controller.create_gui(default_views=['SampledCorrelogramView'], do_prompt_save=False)
    qtbot.addWidget(gui)
    try:
        supervisor = controller.supervisor
        action = supervisor.actions.get('Precompute full correlograms')
        assert action is not None
        assert action in gui.menuBar().actions()[1].menu().actions()  # Edit menu.
        supervisor.merge([0, 1])
        supervisor.block()
        merged = max(controller.bounded_session.membership_snapshot())
        view = gui.get_view('SampledCorrelogramView')
        results = []
        precompute = gui_module.precompute_full_correlograms
        monkeypatch.setattr(
            gui_module,
            'precompute_full_correlograms',
            lambda *a, **k: results.append(precompute(*a, **k)),
        )
        action.trigger()
        assert results and results[0]['units_total'] == 1
        assert results[0]['pairs_computed'] >= 1
        # Same grid and shared cache as the view's service: found at once.
        cache = view.full_service.persistent_cache
        with LiveSummaryEngine(controller.dir_path) as reader:
            engine = CorrelogramEngine(reader)
            engine.persistent_cache = cache
            grid = CorrelogramGrid(reader.manifest['sample_rate'], view.bin_size, view.window_size)
            expression = controller.bounded_session.membership_snapshot([merged])[merged]
            key = engine.persistent_key(expression, expression, grid, False, True)[0]
            assert cache.contains(key)
        assert 'Full correlograms ready' in gui.status_message
    finally:
        gui.close()
        controller.close()


def test_precompute_repairs_torn_hit_and_reports_write_failure(tmp_path, monkeypatch):
    _, package = make_package(tmp_path)
    with BoundedSession(package) as session:
        curated(session)
        plan = plan_precompute(session, ranking(session))
    run(package, plan)
    damaged = files(package)[0]
    damaged.write_bytes(b'partial')
    assert run(package, plan)['pairs_computed'] == 1
    assert len(resolve_cached(package, plan)) == len(plan.pairs)
    damaged.unlink()
    cache = PersistentEvidenceCache(package)
    monkeypatch.setattr(cache, 'put', lambda *args: False)
    with pytest.raises(OSError, match='retain'):
        run(package, plan, cache)
    with pytest.raises(ValueError, match='64 MiB'):
        run(package, plan, memory_bytes=1024)


def test_original_ids_restored_in_this_round_are_anchors(tmp_path):
    _, package = make_package(tmp_path)
    with BoundedSession(package) as session:
        session.record_merge([0, 1], 100)
        session.record_restore_original_parents(100)
        assert created_units(session) == [0, 1]
        plan = plan_precompute(session, ranking(session))
    assert (0, 1) in plan.pairs and (0, 0) in plan.pairs and (1, 1) in plan.pairs


@pytest.mark.parametrize('excluded', ['exclude_auto', 'exclude_cross'])
def test_custom_exclusion_survives_raw_cache_and_reopen(tmp_path, monkeypatch, excluded):
    _, package = make_package(tmp_path)
    with BoundedSession(package) as session:
        session.record_merge([0, 1], 100)
        plan = plan_precompute(session, ranking(session))
    policy = {excluded: True, 'exclusion_ms': 0.1}
    kwargs = {'pairs': plan.pairs, 'dedup': False, 'allow_incompatible': False}
    with LiveSummaryEngine(package) as reader:
        oracle = CorrelogramEngine(reader).resolve(plan.expressions, **kwargs, **policy)
        engine = CorrelogramEngine(reader)
        engine.persistent_cache = PersistentEvidenceCache(package)
        raw = engine.resolve(plan.expressions, **kwargs)
        engine.persistent_cache.close()
    assert run(package, plan, policy=policy)['units_ready'] == 1
    calls = demand_cells(monkeypatch)
    with LiveSummaryEngine(package) as reader:
        engine = CorrelogramEngine(reader)
        engine.persistent_cache = PersistentEvidenceCache(package)
        for expected, options in [(oracle, policy), (raw, {}), (oracle, policy)]:
            actual = engine.resolve(plan.expressions, **kwargs, **options)
            for pair in plan.pairs:
                assert actual[pair]['status'] == 'full'
                np.testing.assert_array_equal(actual[pair]['counts'], expected[pair]['counts'])
    assert not calls


def test_indexed_progress_counts_rows_before_completion(tmp_path, monkeypatch):
    from phy.apps.large_recording.summary_store import build_summary_store

    _, package = make_package(tmp_path)
    with BoundedSession(package) as session:
        curated(session)
        plan = plan_precompute(session, ranking(session))
    build_summary_store(package, tmp_path / 'timestamps', timestamps=True)
    status = PrecomputeStatus()
    original = CorrelogramEngine.resolve
    updates = []

    def record(self, *args, progress=None, **kwargs):
        if not progress:
            return original(self, *args, **kwargs)
        self.source.batch_size = 2

        def watch(stage, done, total):
            progress(stage, done, total)
            if stage == 'full correlogram timestamp rows':
                updates.append((done, total, status.snapshot()['fraction']))

        return original(self, *args, progress=watch, **kwargs)

    monkeypatch.setattr(CorrelogramEngine, 'resolve', record)
    run(package, plan, status=status, workers=1)
    assert any(0 < done < total and 0 < fraction < 1 for done, total, fraction in updates)
    assert updates[-1][0] == updates[-1][1] == 12


def test_dialog_honors_view_policy_on_reopen(qtbot, tmp_path, monkeypatch):
    _, package = make_package(tmp_path)
    view = Bunch(
        bin_size=0.0002, window_size=0.1, exclusion_ms=0.1, exclude_auto=True, exclude_cross=True
    )
    gui = Bunch(get_view=lambda name: view, status_message='')

    def factory(status, cancel, parent=None):
        return gui_module.PrecomputeDialog(status, cancel)

    with BoundedSession(package) as session:
        session.record_merge([0, 1], 100)
        plan = plan_precompute(session, ranking(session))
        result = gui_module.precompute_full_correlograms(
            _controller(package, session), gui, dialog_factory=factory
        )
        assert result['units_ready'] == 1
    calls = demand_cells(monkeypatch)
    with LiveSummaryEngine(package) as reader:
        engine = CorrelogramEngine(reader)
        engine.persistent_cache = PersistentEvidenceCache(package)
        result = engine.resolve(
            plan.expressions,
            pairs=plan.pairs,
            exclude_auto=True,
            exclude_cross=True,
            exclusion_ms=0.1,
            dedup=False,
            allow_incompatible=False,
        )
        assert all(cell['status'] == 'full' for cell in result.values())
        assert calls == []


@pytest.mark.parametrize('excluded', ['exclude_auto', 'exclude_cross'])
def test_mixed_custom_then_both_default_reuses_richer_counts(tmp_path, monkeypatch, excluded):
    _, package = make_package(tmp_path)
    with BoundedSession(package) as session:
        session.record_merge([0, 1], 100)
        plan = plan_precompute(session, ranking(session))
    custom = {excluded: True, 'exclusion_ms': 0.1}
    both = {'exclude_auto': True, 'exclude_cross': True, 'exclusion_ms': 0.3}
    for policy in (custom, both):
        assert run(package, plan, policy=policy)['units_ready'] == 1
    with LiveSummaryEngine(package) as reader:
        oracle = CorrelogramEngine(reader).resolve(
            plan.expressions, pairs=plan.pairs, dedup=False, **both
        )
    calls = demand_cells(monkeypatch)
    with LiveSummaryEngine(package) as reader:
        engine = CorrelogramEngine(reader)
        engine.persistent_cache = PersistentEvidenceCache(package)
        result = engine.resolve(
            plan.expressions,
            pairs=plan.pairs,
            dedup=False,
            prepared_only=True,
            allow_incompatible=False,
            **both,
        )
        for pair in plan.pairs:
            np.testing.assert_array_equal(result[pair]['counts'], oracle[pair]['counts'])
    for policy in (both, custom):
        assert run(package, plan, policy=policy)['pairs_reused'] == len(plan.pairs)
    assert not calls


@pytest.mark.parametrize(
    'policy',
    [
        {},
        {'exclude_auto': True, 'exclude_cross': True},
        {'exclude_auto': True, 'exclusion_ms': 0.1},
        {'exclude_cross': True, 'exclusion_ms': 0.1},
    ],
)
def test_process_sweep_matches_online_and_reopens(tmp_path, monkeypatch, policy):
    from phy.apps.large_recording import correlogram_sweep as sweep
    from phy.apps.large_recording.summary_store import build_summary_store

    _, package = make_package(tmp_path)
    with BoundedSession(package) as session:
        curated(session)
        session.record_threshold_split(100, [103, 104], SPLIT)
        session.record_merge([104, 101], 105)
        plan = plan_precompute(session, ranking(session))
    with LiveSummaryEngine(package) as reader:
        expected = CorrelogramEngine(reader).resolve(
            plan.expressions, pairs=plan.pairs, dedup=False, **policy
        )
    build_summary_store(package, tmp_path / 'indexed', timestamps=True)
    monkeypatch.setattr(module, '_SWEEP_ROWS', 1)
    monkeypatch.setattr(sweep, '_BATCH', 2)
    workers = []
    original = sweep._Worker

    def track(config, cancel):
        worker = original(config, cancel)
        workers.append((config['start'], config['stop'], worker.process))
        return worker

    monkeypatch.setattr(sweep, '_Worker', track)
    calls = demand_cells(monkeypatch)
    result = run(package, plan, workers=4, policy=policy)
    assert result['pairs_computed'] == len(plan.pairs)
    assert result['units_ready'] == len(plan.anchors)
    assert [(a, b) for a, b, _ in workers] == [(0, 3), (3, 6), (6, 9), (9, 12)]
    assert len({p.pid for _, _, p in workers}) == 4
    assert all(p.poll() is not None for _, _, p in workers)
    with LiveSummaryEngine(package) as reader:
        engine = CorrelogramEngine(reader)
        engine.persistent_cache = PersistentEvidenceCache(package)
        actual = engine.resolve(
            plan.expressions, pairs=plan.pairs, dedup=False, prepared_only=True, **policy
        )
        for pair in plan.pairs:
            assert actual[pair]['status'] == 'full'
            np.testing.assert_array_equal(actual[pair]['counts'], expected[pair]['counts'])
            assert actual[pair]['populations'] == expected[pair]['populations']
            assert actual[pair]['firing_rate'] == expected[pair]['firing_rate']
    assert run(package, plan, workers=4, policy=policy)['pairs_reused'] == len(plan.pairs)
    assert len(workers) == 4 and not calls


def test_process_sweep_inherited(tmp_path, monkeypatch):
    from phy.apps.large_recording.tests.test_parent_history import (
        first_round,
        prepare_with_history,
    )

    _, full, _, _ = first_round(tmp_path)
    package = prepare_with_history(full / 'params.py', tmp_path / 'second')
    with BoundedSession(package) as s:
        s.record_restore_parents(103, [104, 105])
        s.record_restore_parents(104, [106, 107])
        plan = plan_precompute(s, ranking(s))
    with LiveSummaryEngine(package) as reader:
        expected = CorrelogramEngine(reader).resolve(
            plan.expressions, pairs=plan.pairs, dedup=False
        )
    monkeypatch.setattr(module, '_SWEEP_ROWS', 1)
    run(package, plan, workers=2)
    actual = resolve_cached(package, plan)
    for pair in plan.pairs:
        np.testing.assert_array_equal(actual[pair]['counts'], expected[pair]['counts'])


def test_process_sweep_cancel_resume_and_budget(tmp_path, monkeypatch):
    from phy.apps.large_recording import correlogram_sweep as sweep

    _, package = make_package(tmp_path)
    with BoundedSession(package) as session:
        curated(session)
        plan = plan_precompute(session, ranking(session))
    monkeypatch.setattr(module, '_SWEEP_ROWS', 1)
    with pytest.raises(ValueError, match='temporary disk'):
        run(package, plan, temp_bytes=1)
    status = PrecomputeStatus()
    with pytest.raises(CancelledError):
        run(package, plan, status=status, workers=2, cancel=lambda: status.fraction > 0.1)
    assert not files(package)
    assert not list((package / '.phy').glob('.curated-*'))
    status = PrecomputeStatus()
    with pytest.raises(CancelledError):
        run(package, plan, status=status, workers=2, cancel=lambda: status.pairs_computed >= 2)
    assert len(files(package)) == 2
    result = run(package, plan, workers=2)
    assert result['pairs_reused'] == 2
    assert result['pairs_computed'] == len(plan.pairs) - 2
    assert result['units_ready'] == len(plan.anchors)
    assert not list((package / '.phy').glob('.curated-*'))


def test_curated_labels_sparse_and_nonfinite():
    from phy.apps.large_recording.curated_labels import CuratedLabels

    raw = {'kind': 'source', 'unit': 2**40}
    predicate = dict(SPLIT)

    def split(selected):
        return {'kind': 'split', 'parent': raw, 'selected': selected, 'predicate': predicate}

    batch = {
        'spike_times.npy': np.arange(5),
        'spike_clusters.npy': np.array([2**40, 1, 2**40, 2**40, 2**40 - 1]),
        'amplitudes.npy': np.array([np.nan, np.nan, -1, 0, 3]),
    }
    labels = CuratedLabels([split(True), split(False), {'kind': 'source', 'unit': 1}])
    np.testing.assert_array_equal(labels(batch), [1, 2, 1, 0, -1])
    with pytest.raises(ValueError, match='distinct'):
        CuratedLabels([raw, split(True)])(batch)
    predicate['nonfinite'] = 'reject'
    with pytest.raises(ValueError, match='Nonfinite'):
        CuratedLabels([split(True)])(batch)


def test_process_sweep_offline_split_attribute_uses_index(tmp_path, monkeypatch):
    from phy.apps.large_recording.summary_store import build_summary_store

    source, package = make_package(tmp_path)
    with BoundedSession(package) as session:
        curated(session)
        plan = plan_precompute(session, ranking(session))
    build_summary_store(package, tmp_path / 'indexed', timestamps=True)
    monkeypatch.setattr(module, '_SWEEP_ROWS', 1)
    (source / 'amplitudes.npy').rename(source / 'offline.npy')
    assert run(package, plan, workers=2)['pairs_computed'] == len(plan.pairs)


def test_process_sweep_corrupt_source_rejected(tmp_path, monkeypatch):
    from phy.apps.large_recording.summary_store import build_summary_store

    source, package = make_package(tmp_path)
    with BoundedSession(package) as session:
        curated(session)
        plan = plan_precompute(session, ranking(session))
    build_summary_store(package, tmp_path / 'indexed', timestamps=True)
    monkeypatch.setattr(module, '_SWEEP_ROWS', 1)
    np.save(source / 'amplitudes.npy', np.zeros(12))
    with pytest.raises(ValueError, match='hash mismatch'):
        run(package, plan, workers=2)
    assert not files(package)


def test_process_sweep_rejects_bad_receipt(tmp_path, monkeypatch):
    from phy.apps.large_recording import correlogram_sweep as sweep

    _, package = make_package(tmp_path)
    with BoundedSession(package) as session:
        curated(session)
        plan = plan_precompute(session, ranking(session))
    monkeypatch.setattr(module, '_SWEEP_ROWS', 1)
    monkeypatch.setattr(sweep, 'digest_file', lambda *args: 'bad digest')
    with pytest.raises(ValueError, match='worker histogram'):
        run(package, plan, workers=2)
    assert not files(package)
    assert not list((package / '.phy').glob('.curated-*'))


def test_process_sweep_ties_and_inclusive_left_boundary(tmp_path, monkeypatch):
    from phy.apps.large_recording import correlogram_sweep as sweep

    _, package = make_package(tmp_path)
    with BoundedSession(package) as session:
        curated(session)
        plan = plan_precompute(session, ranking(session))
    # At 30 kHz a 0.4 ms window has a six-sample half-width. A process
    # boundary splits the tie at tick 1 and another starts at tick 10.
    grid = CorrelogramGrid(30000, 0.0001, 0.0004)
    monkeypatch.setattr(module, '_SWEEP_ROWS', 1)
    monkeypatch.setattr(sweep, '_BATCH', 1)
    cache = PersistentEvidenceCache(package)
    run_precompute(
        package,
        plan,
        cache,
        bin_size=grid.bin_size,
        window_size=grid.window_size,
        lease=nullcontext,
        workers=6,
    )
    with LiveSummaryEngine(package) as reader:
        engine = CorrelogramEngine(reader)
        expected = engine.resolve(plan.expressions, grid, pairs=plan.pairs, dedup=False)
        fresh = CorrelogramEngine(reader)
        fresh.persistent_cache = cache
        actual = fresh.resolve(
            plan.expressions, grid, pairs=plan.pairs, dedup=False, prepared_only=True
        )
        for pair in plan.pairs:
            np.testing.assert_array_equal(actual[pair]['counts'], expected[pair]['counts'])
