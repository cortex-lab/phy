"""Bounded waveform delivery: no stale frame while pending or failed; bounded lookups."""

import threading
import tracemalloc
from types import SimpleNamespace

import numpy as np
import pytest
from phylib.utils import connect, unconnect

from phy.apps.large_recording.statistics import window_correlograms
from phy.apps.large_recording.tests.test_adapter import make_controller
from phy.apps.large_recording.view_worker import WindowClusters

# Helpers
# -----------------------------------------------------------------------------


def _waveform_gui(controller):
    gui = controller.create_gui(default_views=['WaveformView'], do_prompt_save=False)
    gui.show()
    view = gui.get_view('WaveformView')
    view.waveforms_type = 'waveforms'
    return gui, view


def _two_units_with_waveforms(controller):
    clustering = controller.supervisor.clustering
    ids = [c for c in clustering.cluster_ids if controller.get_waveform_count(c) > 0]
    assert len(ids) >= 2
    return ids[:2]


def _control_worker_reads(controller):
    """Gate worker-thread waveform reads, and make them fail on demand."""
    original = controller.model.get_waveforms
    control = SimpleNamespace(gate=threading.Event(), fail=False)
    control.gate.set()

    def get_waveforms(*args, **kwargs):
        if threading.current_thread() is not threading.main_thread():
            assert control.gate.wait(5)
            if control.fail:
                raise OSError('simulated waveform read failure')
        return original(*args, **kwargs)

    controller.model.get_waveforms = get_waveforms
    return control


def _layers(view):
    return (
        view.waveform_visual,
        view.waveform_agg_visual,
        view.line_visual,
        view.tick_visual,
        view.text_visual,
    )


def _assert_hidden(view):
    assert view._displayed_bunchs == ()
    assert view.channel_ids is None
    assert all(visual._hidden for visual in _layers(view))


def _assert_shown(view, cluster_id, controller):
    (bunch,) = view._displayed_bunchs
    labels = controller.supervisor.clustering.spike_clusters
    assert set(labels[bunch.spike_ids]) == {cluster_id}
    assert view.channel_ids == sorted(int(c) for c in bunch.channel_ids)
    assert not view.waveform_visual._hidden
    assert not view.line_visual._hidden
    assert not view.tick_visual._hidden
    assert view.text_visual._hidden is (not view.do_show_labels)


class _Clicks:
    """Ctrl+click at the canvas center; record emitted channel selections."""

    def __init__(self, view):
        self.view = view
        self.channels = []
        connect(self._on_select_channel, event='select_channel', sender=view)

    def _on_select_channel(self, sender, channel_id=None, key=None, button=None):
        self.channels.append(channel_id)

    def click(self):
        w, h = self.view.canvas.get_size()
        event = SimpleNamespace(
            button='Left', modifiers=('Control',), key=None, pos=(w // 2, h // 2)
        )
        before = len(self.channels)
        self.view.on_mouse_click(event)
        return self.channels[before:]

    def close(self):
        unconnect(self._on_select_channel)


# Waveform view delivery
# -----------------------------------------------------------------------------


def test_pending_and_failed_frame_is_hidden_and_not_clickable_then_recovers(qtbot, tmp_path):
    _, controller = make_controller(tmp_path)
    gui, view = _waveform_gui(controller)
    clicks = _Clicks(view)
    try:
        a, b = _two_units_with_waveforms(controller)
        control = _control_worker_reads(controller)
        controller.supervisor.select([a])
        controller.supervisor.block()
        assert controller.wait_evidence_views()
        _assert_shown(view, a, controller)
        a_channels = list(view.channel_ids)
        assert clicks.click()[0] in a_channels

        # Select B while A is displayed: B's load is held in the worker.
        control.gate.clear()
        control.fail = True
        controller.supervisor.select([b])
        controller.supervisor.block()
        runner = controller._view_runners[0]
        assert runner.pending
        assert view.cluster_ids == [b]
        _assert_hidden(view)
        assert clicks.click() == []

        # B's load fails: the view stays empty and non-interactive.
        control.gate.set()
        assert controller.wait_evidence_views()
        qtbot.wait(20)
        assert not runner.pending
        _assert_hidden(view)
        assert clicks.click() == []
        # Layout-only actions cannot reveal the old frame or its labels.
        view.toggle_show_labels(False)
        view.toggle_show_labels(True)
        assert view.text_visual._hidden
        view.set_highlighted_spike_ids([0])
        _assert_hidden(view)

        # Recovery: a retry of the same selection delivers B and restores
        # every layer and the channel mapping.
        control.fail = False
        view.plot()
        _assert_hidden(view)
        assert controller.wait_evidence_views()
        qtbot.wait(20)
        _assert_shown(view, b, controller)
        assert clicks.click()[0] in view.channel_ids

        # Reselecting A uses a fresh request, never B's frame.
        controller.supervisor.select([a])
        controller.supervisor.block()
        assert controller.wait_evidence_views()
        _assert_shown(view, a, controller)
        assert view.channel_ids == a_channels
    finally:
        clicks.close()
        gui.close()
        controller.close()


def test_pending_result_is_dropped_on_empty_selection(qtbot, tmp_path):
    _, controller = make_controller(tmp_path)
    gui, view = _waveform_gui(controller)
    clicks = _Clicks(view)
    try:
        a, b = _two_units_with_waveforms(controller)
        control = _control_worker_reads(controller)
        controller.supervisor.select([a])
        controller.supervisor.block()
        assert controller.wait_evidence_views()
        control.gate.clear()
        controller.supervisor.select([b])
        controller.supervisor.block()
        _assert_hidden(view)
        controller.supervisor.select([])
        controller.supervisor.block()
        assert controller.supervisor.selected == []
        control.gate.set()
        assert controller.wait_evidence_views()
        qtbot.wait(20)
        _assert_hidden(view)
        assert not view.cluster_ids
        assert clicks.click() == []
    finally:
        clicks.close()
        gui.close()
        controller.close()


def test_displayed_frame_is_kept_on_empty_selection(qtbot, tmp_path):
    # Ordinary phy behavior: with nothing pending, an empty selection keeps
    # the last valid frame.
    _, controller = make_controller(tmp_path)
    gui, view = _waveform_gui(controller)
    try:
        a, _ = _two_units_with_waveforms(controller)
        controller.supervisor.select([a])
        controller.supervisor.block()
        assert controller.wait_evidence_views()
        controller.supervisor.select([])
        controller.supervisor.block()
        _assert_shown(view, a, controller)
    finally:
        gui.close()
        controller.close()


def test_result_for_a_superseded_filter_is_requested_again(qtbot, tmp_path):
    _, controller = make_controller(tmp_path)
    gui, view = _waveform_gui(controller)
    try:
        a, _ = _two_units_with_waveforms(controller)
        control = _control_worker_reads(controller)
        filters = controller.raw_data_filter
        assert len(filters.keys()) >= 2
        control.gate.clear()
        controller.supervisor.select([a])
        controller.supervisor.block()
        runner = controller._view_runners[0]
        completed = runner.completed
        # Change the filter without a view redraw (e.g. auto-update disabled).
        old = filters.current
        new = next(name for name in filters.keys() if name != old)
        filters.set(new)
        control.gate.set()
        assert controller.wait_evidence_views()
        qtbot.wait(20)
        # The stale-filter result was rejected and the current one requested.
        assert runner.completed >= completed + 2
        (bunch,) = view._displayed_bunchs
        expected = controller._get_waveforms(a)
        np.testing.assert_array_equal(bunch.spike_ids, expected.spike_ids)
        np.testing.assert_allclose(bunch.data, expected.data)
        _assert_shown(view, a, controller)
    finally:
        gui.close()
        controller.close()


def test_synchronous_fallback_restores_frame_after_failure(qtbot, tmp_path, monkeypatch):
    _, controller = make_controller(tmp_path)
    gui, view = _waveform_gui(controller)
    clicks = _Clicks(view)
    try:
        a, b = _two_units_with_waveforms(controller)
        control = _control_worker_reads(controller)
        controller.supervisor.select([a])
        controller.supervisor.block()
        assert controller.wait_evidence_views()
        control.fail = True
        controller.supervisor.select([b])
        controller.supervisor.block()
        assert controller.wait_evidence_views()
        qtbot.wait(20)
        _assert_hidden(view)
        # Plugin/overridden providers draw synchronously on the GUI thread.
        control.fail = False
        monkeypatch.setattr(controller, '_waveform_loader', lambda *args: None)
        view.plot()
        assert not controller._view_runners[0].pending
        _assert_shown(view, b, controller)
        assert clicks.click()[0] in view.channel_ids
    finally:
        clicks.close()
        gui.close()
        controller.close()


# Window lookups: no full-array dtype conversion per window
# -----------------------------------------------------------------------------

_N_ROWS = 4_000_000  # 32 MB once cast to int64/float64.
_PEAK_LIMIT = 4 * 1024 * 1024


def _peak(function):
    tracemalloc.start()
    try:
        result = function()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return result, peak


@pytest.mark.parametrize('dtype', [np.int32, np.uint64])
def test_window_clusters_lookup_does_not_copy_rows(dtype):
    rows = np.arange(0, 2 * _N_ROWS, 2, dtype=dtype)
    provider = WindowClusters(2 * _N_ROWS, (rows,), [7])
    start = _N_ROWS
    labels, peak = _peak(lambda: provider[start : start + 1000])
    assert peak < _PEAK_LIMIT, peak
    expected = np.full(1000, provider.sentinel, dtype=np.int64)
    expected[::2] = 7
    np.testing.assert_array_equal(labels, expected)
    # Boundaries: a window ending exactly at a row excludes it.
    assert provider[0:1].tolist() == [7]
    assert provider[1:2].tolist() == [provider.sentinel]
    assert provider[2 * _N_ROWS - 2 : 2 * _N_ROWS].tolist() == [7, provider.sentinel]


@pytest.mark.parametrize('dtype', [np.int32, np.uint64])
def test_window_correlograms_lookup_does_not_copy_samples(dtype):
    samples = np.arange(_N_ROWS, dtype=dtype) * 3
    clusters = (np.arange(_N_ROWS) % 2).astype(np.int32)
    windows = np.array([[3_000_000, 3_003_000], [9_000_000, 9_003_000]], dtype=np.int64)
    kwargs = {'sample_rate': 30000, 'bin_size': 0.001, 'window_size': 0.004}
    hist, peak = _peak(lambda: window_correlograms(samples, clusters, windows, [0, 1], **kwargs))
    assert peak < _PEAK_LIMIT, peak
    # Same counts as the windows alone, sliced out explicitly.
    parts = [np.flatnonzero((samples >= s) & (samples < e)) for s, e in windows]
    rows = np.concatenate(parts)
    local_samples = np.asarray(samples[rows], dtype=np.int64)
    local_windows = windows
    expected = window_correlograms(local_samples, clusters[rows], local_windows, [0, 1], **kwargs)
    np.testing.assert_array_equal(hist, expected)
