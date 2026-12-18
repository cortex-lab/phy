"""The opt-in performance trace and the GUI activity monitor."""

import io
import json
import threading
import time

import pytest

from phy.apps.large_recording import perf_trace


@pytest.fixture
def activity(monkeypatch):
    for key in ('input', 'input_kind', 'heartbeat'):
        monkeypatch.setitem(perf_trace._activity, key, perf_trace._activity[key])
    return perf_trace._activity


@pytest.fixture
def trace(tmp_path, monkeypatch):
    monkeypatch.setenv(perf_trace.TRACE_ENV, '1')
    perf_trace.stop_trace()
    path = perf_trace.start_trace(tmp_path)
    yield path
    perf_trace.stop_trace()


def _events(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_trace_records_environment_and_jobs(trace):
    with perf_trace.job('prefetch', units=3) as record:
        perf_trace.note('merge', path='heap', roots=65)
        perf_trace.note('merge', path='heap', roots=65)
        record['outcome'] = 'done'
    perf_trace.stop_trace()
    events = _events(trace)
    assert events[0]['type'] == 'environment'
    assert 'native_correlograms' in events[0] and events[0]['cpu_count']
    (job,) = [e for e in events if e['type'] == 'job']
    assert job['lane'] == 'prefetch' and job['outcome'] == 'done' and job['units'] == 3
    assert job['notes'] == {'merge:path=heap,roots=65': 2}
    assert job['cpu_s'] >= 0 and job['wall_s'] >= 0


def test_trace_is_opt_in(tmp_path, monkeypatch):
    perf_trace.stop_trace()
    monkeypatch.delenv(perf_trace.TRACE_ENV, raising=False)
    assert perf_trace.start_trace(tmp_path) is None
    assert not (tmp_path / perf_trace.TRACE_NAME).exists()
    with perf_trace.job('demand'):
        perf_trace.note('merge', path='array', roots=2)  # No trace: no-op.


def test_trace_size_cap(trace, monkeypatch):
    monkeypatch.setattr(perf_trace, 'MAX_TRACE_BYTES', trace.stat().st_size + 200)
    for _ in range(20):
        perf_trace.write({'type': 'filler', 'data': 'x' * 50})
    assert not perf_trace.trace_enabled()
    assert _events(trace)[-1]['type'] == 'truncated'


def _blocking_gui_work(seconds):
    time.sleep(seconds)


def test_monitor_input_and_stall_sampling(qtbot, trace):
    from phy.gui.qt import QWidget

    users = perf_trace._monitor['users']
    assert perf_trace.acquire_monitor()
    try:
        widget = QWidget()
        qtbot.addWidget(widget)
        widget.show()
        perf_trace._activity['input'] = float('-inf')
        qtbot.wait(150)
        assert perf_trace._activity['input'] == float('-inf')
        qtbot.keyClick(widget, 'a')
        assert perf_trace._activity['input'] > float('-inf')
        assert perf_trace._activity['input_kind'] == 'KeyPress'
        _blocking_gui_work(0.6)  # The GUI thread is busy: its heartbeat is late.
        qtbot.waitUntil(lambda: '_blocking_gui_work' in trace.read_text(), timeout=3000)
    finally:
        perf_trace.release_monitor()
    assert perf_trace._monitor['users'] == users
    if not users:
        assert perf_trace._activity['heartbeat'] is None
    # Other stalls (e.g. showing the widget) may be recorded too.
    (stall,) = [
        e
        for e in _events(trace)
        if e['type'] == 'stall'
        and any('_blocking_gui_work' in stack for _, stack in e['stacks'].get('MainThread', ()))
    ]
    # The sampling rate depends on OS scheduling (see the deterministic test below).
    assert stall['duration_s'] > 0.4 and stall['samples'] >= 1


def test_stall_sampling_repeats_until_heartbeat(activity, monkeypatch):
    stream = io.StringIO()
    monkeypatch.setitem(perf_trace._trace, 'stream', stream)
    monkeypatch.setitem(perf_trace._trace, 'start', time.monotonic())
    monkeypatch.setitem(perf_trace._trace, 'bytes', 0)
    beat = 100.0
    activity.update(heartbeat=beat, input=float('-inf'), input_kind='Wheel')
    sampler = perf_trace._Sampler(stream)
    pauses = []

    def pause(seconds):
        # A controlled clock: the GUI heartbeat resumes after the 8th sample.
        pauses.append(seconds)
        if len(pauses) == 8:
            activity['heartbeat'] = beat + 0.75

    sampler._sample_pause = pause
    # Sample from another thread, as in production: the waiting test thread is sampled.
    thread = threading.Thread(target=sampler._stall, args=(beat,))
    thread.start()
    thread.join(10)
    assert not thread.is_alive()
    assert pauses == [perf_trace.STALL_SAMPLE_S] * 8
    (stall,) = [json.loads(line) for line in stream.getvalue().splitlines()]
    assert stall['type'] == 'stall'
    assert stall['samples'] == 8 and stall['duration_s'] == 0.75
    assert stall['since_input_s'] is None and stall['input_kind'] == 'Wheel'
    # Every sample of this (sampled) thread is aggregated into its stack counts.
    stacks = stall['stacks']['MainThread']
    assert sum(count for count, _ in stacks) == 8
    assert any('test_stall_sampling_repeats_until_heartbeat' in stack for _, stack in stacks)
