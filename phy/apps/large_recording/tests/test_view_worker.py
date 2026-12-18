"""Bounded background evidence: latest-only delivery, snapshots and teardown."""

import threading
from concurrent.futures import CancelledError

import numpy as np
import pytest

from phy.apps.base import RawDataFilter
from phy.apps.large_recording.statistics import window_correlograms
from phy.apps.large_recording.tests.test_adapter import make_controller
from phy.apps.large_recording.view_worker import (
    CheckedWindows,
    ViewJobRunner,
    identities_current,
    membership_rows,
    snapshot_window_correlograms,
)

# Runner
# -----------------------------------------------------------------------------


def _gated(started, release, value, ran):
    def job(check):
        ran.append(value)
        started.set()
        assert release.wait(5)
        check()
        return value

    return job


def test_runner_delivers_only_latest_request_on_gui_thread(qtbot):
    runner = ViewJobRunner('test-view')
    started, release = threading.Event(), threading.Event()
    ran, delivered, threads = [], [], []

    def callback(token, result, error):
        threads.append(threading.current_thread() is threading.main_thread())
        delivered.append((token, result, error))

    def latest(check):
        threads.append(threading.current_thread() is threading.main_thread())
        ran.append('latest')
        return 'latest'

    try:
        assert runner.submit(1, _gated(started, release, 'first', ran), callback)
        assert started.wait(5)
        # A burst of requests while one runs keeps a single pending slot.
        for token in range(2, 100):
            runner.submit(token, _gated(threading.Event(), release, token, ran), callback)
        runner.submit(100, latest, callback)
        release.set()
        qtbot.waitUntil(lambda: bool(delivered), timeout=5000)
        assert runner.wait()
        assert delivered == [(100, 'latest', None)]
        # The running job was cancelled; superseded pending jobs never ran.
        assert ran == ['first', 'latest']
        assert threads == [False, True]
        assert runner.discarded >= 98
        assert not runner.pending
    finally:
        runner.close()


def test_runner_reports_errors_and_skips_cancellation(qtbot):
    runner = ViewJobRunner('test-view')
    delivered = []

    def fail(check):
        raise ValueError('boom')

    def cancelled(check):
        raise CancelledError()

    try:
        runner.submit('a', fail, lambda *args: delivered.append(args))
        assert runner.wait()
        assert delivered[0][0] == 'a' and isinstance(delivered[0][2], ValueError)
        runner.submit('b', cancelled, lambda *args: delivered.append(args))
        assert runner.wait()
        assert len(delivered) == 1
    finally:
        runner.close()


def test_runner_close_joins_worker_and_drops_late_results(qtbot):
    runner = ViewJobRunner('test-view')
    started, release = threading.Event(), threading.Event()
    ran, delivered = [], []
    runner.submit(1, _gated(started, release, 'first', ran), lambda *a: delivered.append(a))
    assert started.wait(5)
    runner.submit(2, _gated(threading.Event(), release, 'second', ran), lambda *a: 0)
    timer = threading.Timer(0.1, release.set)
    timer.start()
    runner.close()  # Blocks until the running job observed cancellation.
    timer.join()
    assert runner.closed and not runner.pending
    assert not any(t.name.startswith('test-view') for t in threading.enumerate())
    qtbot.wait(50)
    assert delivered == [] and ran == ['first']
    assert not runner.submit(3, lambda check: 3, lambda *a: delivered.append(a))
    runner.close()  # Idempotent.


def test_checked_windows_cancel_between_windows():
    cancelled = threading.Event()

    def check():
        if cancelled.is_set():
            raise CancelledError()

    windows = CheckedWindows(np.array([[0, 10], [10, 20], [20, 30]]), check)
    assert len(windows) == 3
    iterator = iter(windows)
    assert list(next(iterator)) == [0, 10]
    cancelled.set()
    with pytest.raises(CancelledError):
        next(iterator)


# Pure inputs
# -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    'options',
    [
        {},
        {'exclusion_ms': 0.3, 'exclude_auto': True},
        {'exclusion_ms': 1.0, 'exclude_auto': True, 'exclude_cross': True},
    ],
)
def test_snapshot_correlograms_equal_live_assignment_counts(options):
    rng = np.random.default_rng(0)
    n = 4000
    # Integer clocks with deliberate equal-time ties across units.
    samples = np.sort(rng.integers(0, 300000, n)).astype(np.int64)
    samples[100:110] = samples[100]
    clusters = rng.choice([3, 7, 11, 2_000_000_001], n)
    windows = np.array([[0, 100000], [150000, 220000], [250000, 300001]], dtype=np.int64)
    selected = [11, 3, 2_000_000_001]
    kwargs = dict(
        sample_rate=30000.0,
        bin_size=0.001,
        window_size=0.05,
        return_baseline=True,
        display_normalized=True,
        **options,
    )
    expected = window_correlograms(samples, clusters, windows, selected, **kwargs)
    rows = tuple(np.flatnonzero(clusters == c) for c in selected)
    job = snapshot_window_correlograms(
        window_correlograms, samples, windows, rows, selected, **kwargs
    )
    actual = job(lambda: None)
    np.testing.assert_array_equal(actual[0], expected[0])
    np.testing.assert_allclose(actual[1], expected[1], rtol=0, atol=0)


def test_raw_data_filter_function_is_fixed_to_its_name():
    filters = RawDataFilter()
    filters.add_default_filter(30000.0)
    arr = np.random.default_rng(1).normal(size=(3, 64, 2))
    high_pass = filters.function()
    filters.set('raw')
    # A filter switch after capture must not change a running computation.
    np.testing.assert_array_equal(
        high_pass(arr, axis=1), filters.apply(arr, axis=1, name='high_pass')
    )
    assert filters.current == 'high_pass'
    np.testing.assert_array_equal(filters.function('raw')(arr, axis=1), arr)


# Controller integration
# -----------------------------------------------------------------------------


def _waveform_gui(controller):
    gui = controller.create_gui(default_views=['WaveformView'], do_prompt_save=False)
    gui.show()
    return gui, gui.get_view('WaveformView')


def _with_waveforms(controller, n=2):
    clustering = controller.supervisor.clustering
    ids = [c for c in clustering.cluster_ids if controller.get_waveform_count(c) > 0]
    assert len(ids) >= n
    return ids[:n]


def _gate_waveforms(controller):
    """Hold worker waveform reads; record the threads that perform them."""
    original = controller.model.get_waveforms
    gate, threads = threading.Event(), []
    gate.set()

    def get_waveforms(*args, **kwargs):
        threads.append(threading.current_thread() is threading.main_thread())
        if threading.current_thread() is not threading.main_thread():
            assert gate.wait(5)
        return original(*args, **kwargs)

    controller.model.get_waveforms = get_waveforms
    return gate, threads


def test_waveforms_load_off_gui_thread_and_match_synchronous(qtbot, tmp_path):
    _, controller = make_controller(tmp_path)
    gui, view = _waveform_gui(controller)
    try:
        view.waveforms_type = 'waveforms'
        _, threads = _gate_waveforms(controller)
        controller.supervisor.select([0])
        controller.supervisor.block()
        assert controller.wait_evidence_views()
        assert threads and not any(threads)
        (bunch,) = view._displayed_bunchs
        expected = controller._get_waveforms(0)
        np.testing.assert_array_equal(bunch.spike_ids, expected.spike_ids)
        np.testing.assert_array_equal(bunch.channel_ids, expected.channel_ids)
        np.testing.assert_allclose(bunch.data, expected.data)

        view.waveforms_type = 'mean_waveforms'
        view.plot()
        assert controller.wait_evidence_views()
        (mean,) = view._displayed_bunchs
        np.testing.assert_allclose(mean.data, controller._get_mean_waveforms(0).data)
        assert 'spike_ids' not in mean

        # A layout-only redraw reuses the displayed traces without a worker job.
        count = len(threads)
        view.toggle_waveform_overlap(not view.overlap)
        assert not controller._view_runners[0].pending
        assert len(threads) == count
    finally:
        gui.close()
        controller.close()


def test_superseded_waveform_result_is_never_displayed(qtbot, tmp_path):
    _, controller = make_controller(tmp_path)
    gui, view = _waveform_gui(controller)
    shown = []
    plot_bunchs = view._plot_bunchs

    def record(bunchs):
        shown.append(list(view.cluster_ids))
        return plot_bunchs(bunchs)

    view._plot_bunchs = record
    try:
        view.waveforms_type = 'waveforms'
        a, b = _with_waveforms(controller)
        gate, _ = _gate_waveforms(controller)
        gate.clear()
        controller.supervisor.select([a])
        controller.supervisor.block()
        controller.supervisor.select([b])
        controller.supervisor.block()
        assert shown == []  # The GUI thread did not wait for either load.
        gate.set()
        assert controller.wait_evidence_views()
        qtbot.wait(20)
        assert shown == [[b]]
        assert view._displayed_bunchs[0].spike_ids.size
        labels = controller.supervisor.clustering.spike_clusters
        assert set(labels[view._displayed_bunchs[0].spike_ids]) == {b}
    finally:
        gui.close()
        controller.close()


def test_waveform_result_for_replaced_membership_is_requested_again(qtbot, tmp_path):
    _, controller = make_controller(tmp_path)
    gui, view = _waveform_gui(controller)
    try:
        view.waveforms_type = 'waveforms'
        ids = _with_waveforms(controller)
        controller.supervisor.select(ids)
        controller.supervisor.block()
        assert controller.wait_evidence_views()
        clustering = controller.supervisor.clustering
        _, identities = membership_rows(clustering, ids)
        assert identities_current(clustering, ids, identities)
        gate, _ = _gate_waveforms(controller)
        gate.clear()
        view.plot()
        # Same IDs, new membership arrays: merge then undo while loading.
        controller.supervisor.merge(ids)
        controller.supervisor.undo()
        assert not identities_current(clustering, ids, identities)
        view.cluster_ids = ids
        gate.set()
        assert controller.wait_evidence_views()
        displayed = view._displayed_bunchs
        assert [set(clustering.spike_clusters[b.spike_ids]) for b in displayed] == [
            {c} for c in ids
        ]
    finally:
        gui.close()
        controller.close()


def test_closing_gui_with_running_waveform_job_never_delivers(qtbot, tmp_path):
    _, controller = make_controller(tmp_path)
    gui, view = _waveform_gui(controller)
    view.waveforms_type = 'waveforms'
    gate, _ = _gate_waveforms(controller)
    gate.clear()
    controller.supervisor.select([0])
    controller.supervisor.block()
    runner = controller._view_runners[0]
    assert runner.pending
    displayed = []
    view._plot_bunchs = lambda bunchs: displayed.append(bunchs)
    # Released after GUI.closeEvent's initial 250 ms event pump, while closing.
    timer = threading.Timer(0.5, gate.set)
    timer.start()
    try:
        gui.close()
        assert runner.closed
        assert controller._view_runners == []
        qtbot.wait(50)
        assert displayed == []
    finally:
        timer.join()
        controller.close()
    assert not any(t.name.startswith('phy-waveforms') for t in threading.enumerate())


def test_synchronous_evidence_option(qtbot, tmp_path):
    _, controller = make_controller(tmp_path)
    controller.async_evidence = False
    gui, view = _waveform_gui(controller)
    try:
        view.waveforms_type = 'waveforms'
        controller.supervisor.select([0])
        controller.supervisor.block()
        assert controller._view_runners == []
        assert view._displayed_bunchs
    finally:
        gui.close()
        controller.close()


def _sampled(view):
    return np.asarray([b.correlogram for b in view._legacy_color_batch + view._centered_batch])


def test_sampled_correlograms_compute_off_gui_thread_latest_only(qtbot, tmp_path):
    _, controller = make_controller(tmp_path)
    gui = controller.create_gui(default_views=['SampledCorrelogramView'], do_prompt_save=False)
    gui.show()
    view = gui.get_view('SampledCorrelogramView')
    view.show_full = False
    runner, factory = view.sampled_async
    started, release = threading.Event(), threading.Event()
    threads = []

    def gated(*args, **kwargs):
        job, current = factory(*args, **kwargs)

        def run(check):
            threads.append(threading.current_thread() is threading.main_thread())
            started.set()
            assert release.wait(5)
            return job(check)

        return run, current

    view.sampled_async = (runner, gated)
    try:
        controller.supervisor.select([0])
        controller.supervisor.similarity_view.select([1])
        controller.supervisor.block()
        assert started.wait(5)
        assert view._frame_pending
        # Changing the configuration while computing supersedes the request.
        view.exclude_auto = True
        view.exclusion_ms = 1.0
        view.plot()
        release.set()
        assert controller.wait_evidence_views()
        qtbot.waitUntil(lambda: not view._frame_pending, timeout=5000)
        assert threads and not any(threads)
        assert view.displayed_cluster_ids == (0, 1)
        expected = controller._window_correlograms(
            [0, 1],
            view.bin_size,
            view.window_size,
            return_baseline=True,
            exclusion_ms=1.0,
            exclude_auto=True,
        )
        # Only the latest configuration was delivered, equal to the live provider.
        counts, baseline = view._sampled_data_cache[1]
        np.testing.assert_array_equal(counts, expected[0])
        np.testing.assert_array_equal(baseline, expected[1])
        assert expected[1].sum() > 0  # Per-window counts reached the worker.
        assert len(_sampled(view)) == 4
        assert runner.completed == 1  # The superseded first request was cancelled.
    finally:
        release.set()
        gui.close()
        controller.close()


def test_sampled_correlogram_teardown_joins_worker(qtbot, tmp_path):
    _, controller = make_controller(tmp_path)
    gui = controller.create_gui(default_views=['SampledCorrelogramView'], do_prompt_save=False)
    gui.show()
    view = gui.get_view('SampledCorrelogramView')
    view.show_full = False
    runner, factory = view.sampled_async
    release, delivered = threading.Event(), []

    def gated(*args, **kwargs):
        job, current = factory(*args, **kwargs)

        def run(check):
            assert release.wait(5)
            return job(check)

        return run, current

    view.sampled_async = (runner, gated)
    delivered_original = view._sampled_delivered
    view._sampled_delivered = lambda *a: delivered.append(a) or delivered_original(*a)
    controller.supervisor.select([0])
    controller.supervisor.block()
    assert runner.pending
    timer = threading.Timer(0.5, release.set)
    timer.start()
    try:
        gui.close()
        assert runner.closed
        qtbot.wait(50)
        assert delivered == []
    finally:
        timer.join()
        controller.close()
    assert not any(t.name.startswith('phy-sampled-ccg') for t in threading.enumerate())
