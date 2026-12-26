"""GUI activity signals and an opt-in performance trace.

The activity monitor records the last user input and a GUI-thread heartbeat,
which the trace uses to detect GUI freezes and report the kind of the last input.

Set ``PHY_PERF_TRACE=1`` to write ``phy-perf-trace.jsonl`` next to
``phy.log``: the environment (including whether the native correlogram
extension loaded), GUI stalls with sampled Python stacks of every thread,
per-thread CPU use, one record per correlogram job, and the time the GUI
thread spends planning prefetch work. It contains timings,
counts and code locations only, never spike data. The file is size-capped.

This module imports Qt lazily: merge helpers also run in worker subprocesses.
"""

import json
import logging
import os
import platform
import sys
import threading
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

logger = logging.getLogger(__name__)

GUI_STALL_S = 0.25
HEARTBEAT_MS = 100

TRACE_ENV = 'PHY_PERF_TRACE'
TRACE_NAME = 'phy-perf-trace.jsonl'
MAX_TRACE_BYTES = 50 * 1024 * 1024
STALL_SAMPLE_S = 0.02
MAX_STALL_SAMPLES = 500
CPU_SAMPLE_S = 30.0
STACK_DEPTH = 14

_INPUT_NAMES = ('KeyPress', 'MouseButtonPress', 'MouseButtonDblClick', 'Wheel')

# GUI-thread writes, trace sampler reads: plain floats; None means no live monitor.
_activity = {'input': float('-inf'), 'input_kind': None, 'heartbeat': None}
_monitor = {'object': None, 'users': 0}
_local = threading.local()


# -----------------------------------------------------------------------------
# GUI activity monitor
# -----------------------------------------------------------------------------


def _monitor_class():
    from phy.gui.qt import QEvent, QObject, QTimer

    class GuiActivityMonitor(QObject):
        """Record user input and a GUI-thread heartbeat; never consumes events."""

        def __init__(self, app):
            super().__init__()
            self._app = app
            self._types = {int(getattr(QEvent, name)): name for name in _INPUT_NAMES}
            app.installEventFilter(self)
            self._timer = QTimer(self)
            self._timer.setInterval(HEARTBEAT_MS)
            self._timer.timeout.connect(self._beat)
            self._timer.start()
            self._beat()

        def _beat(self):
            _activity['heartbeat'] = time.monotonic()

        def eventFilter(self, obj, event):
            kind = self._types.get(int(event.type()))
            if kind is not None:
                _activity['input'] = time.monotonic()
                _activity['input_kind'] = kind
            return False

        def stop(self):
            self._timer.stop()
            self._app.removeEventFilter(self)

    return GuiActivityMonitor


def acquire_monitor():
    """Start (or share) the GUI activity monitor. Call from the GUI thread."""
    from phy.gui.qt import QApplication

    if _monitor['object'] is None:
        app = QApplication.instance()
        if app is None:
            return False
        _activity.update(input=float('-inf'), input_kind=None)
        _monitor['object'] = _monitor_class()(app)
    _monitor['users'] += 1
    return True


def release_monitor():
    """Release one user; the last one stops the monitor."""
    if _monitor['users'] <= 0:
        return
    _monitor['users'] -= 1
    if _monitor['users'] == 0 and _monitor['object'] is not None:
        _monitor['object'].stop()
        _monitor['object'] = None
        _activity['heartbeat'] = None


# -----------------------------------------------------------------------------
# Job records
# -----------------------------------------------------------------------------


@contextmanager
def job(lane, **fields):
    """Record one background job: wall/CPU time, outcome and notes."""
    record = {'type': 'job', 'lane': lane, **fields}
    previous = getattr(_local, 'job', None)
    _local.job = record
    wall, cpu = time.monotonic(), time.thread_time()
    record['outcome'] = 'error'
    try:
        yield record
    finally:
        _local.job = previous
        record['wall_s'] = round(time.monotonic() - wall, 4)
        record['cpu_s'] = round(time.thread_time() - cpu, 4)
        write(record)


def note(kind, **fields):
    """Aggregate a detail (e.g. merge path) into the current job, if any."""
    record = getattr(_local, 'job', None)
    if record is None or _trace['stream'] is None:
        return
    notes = record.setdefault('notes', {})
    key = kind + ':' + ','.join(f'{k}={v}' for k, v in sorted(fields.items()))
    notes[key] = notes.get(key, 0) + 1


# -----------------------------------------------------------------------------
# Trace file
# -----------------------------------------------------------------------------

_trace = {'stream': None, 'path': None, 'bytes': 0, 'lock': threading.Lock(), 'start': None}


def trace_enabled():
    return _trace['stream'] is not None


def write(event):
    if _trace['stream'] is None:
        return
    event = {'t': round(time.monotonic() - _trace['start'], 3), **event}
    line = json.dumps(event, default=str, separators=(',', ':')) + '\n'
    with _trace['lock']:
        stream = _trace['stream']
        if stream is None:
            return
        if _trace['bytes'] + len(line) > MAX_TRACE_BYTES:
            stream.write(json.dumps({'type': 'truncated', 't': event['t']}) + '\n')
            stream.close()
            _trace['stream'] = None
            return
        stream.write(line)
        stream.flush()
        _trace['bytes'] += len(line)


def _environment():
    info = {
        'type': 'environment',
        'wall_time': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'python': sys.version,
        'executable': sys.executable,
        'platform': platform.platform(),
        'machine': platform.machine(),
        'cpu_count': os.cpu_count(),
        'switch_interval_s': sys.getswitchinterval(),
    }
    try:
        from phy._provenance import _software_info

        info['software'] = _software_info()
    except Exception as error:  # pragma: no cover - diagnostics only
        info['software'] = repr(error)
    try:
        import numpy

        info['numpy'] = numpy.__version__
    except Exception:  # pragma: no cover
        pass
    try:
        from . import _correlograms as native

        info['native_correlograms'] = {
            'file': getattr(native, '__file__', None),
            'functions': sorted(n for n in dir(native) if not n.startswith('__')),
        }
    except Exception as error:
        info['native_correlograms'] = {'error': repr(error)}
    try:
        from phy.gui.qt import PYQT_VERSION_STR, QT_VERSION_STR

        info['qt'] = {'qt': QT_VERSION_STR, 'pyqt': PYQT_VERSION_STR}
    except Exception:  # pragma: no cover
        pass
    return info


def start_trace(dir_path):
    """Open the trace once per process if PHY_PERF_TRACE is set; return its path."""
    if os.environ.get(TRACE_ENV, '').strip().lower() in ('', '0', 'false', 'no'):
        return None
    if _trace['stream'] is not None:
        return _trace['path']
    path = Path(dir_path) / TRACE_NAME
    try:
        stream = path.open('a', encoding='utf-8')
    except OSError as error:
        logger.warning('Performance trace unavailable (%s): %s', path, error)
        return None
    _trace.update(stream=stream, path=path, bytes=0, start=time.monotonic())
    write(_environment())
    _Sampler(stream).start()
    logger.info('Recording performance trace to %s', path)
    return path


def stop_trace():
    with _trace['lock']:
        stream, _trace['stream'] = _trace['stream'], None
    if stream is not None:
        stream.close()


def _frame_summary(frame):
    parts = []
    while frame is not None and len(parts) < STACK_DEPTH:
        code = frame.f_code
        name = code.co_filename.replace('\\', '/')
        for marker in ('/phy/', '/phylib/', '/numpy/', '/PyQt5/', '/PyQt6/'):
            index = name.rfind(marker)
            if index >= 0:
                name = name[index + 1 :]
                break
        else:
            name = name.rsplit('/', 1)[-1]
        parts.append(f'{name}:{frame.f_lineno}:{code.co_name}')
        frame = frame.f_back
    return ' < '.join(parts)


def _thread_cpu():
    """Linux per-thread CPU seconds by thread name (best effort)."""
    ticks = os.sysconf('SC_CLK_TCK') if hasattr(os, 'sysconf') else 100
    result = {}
    for thread in threading.enumerate():
        native = getattr(thread, 'native_id', None)
        try:
            with open(f'/proc/self/task/{native}/stat', encoding='ascii') as f:
                fields = f.read().rsplit(')', 1)[1].split()
            result[thread.name] = round((int(fields[11]) + int(fields[12])) / ticks, 2)
        except (OSError, ValueError, IndexError, TypeError):
            continue
    return result


class _Sampler(threading.Thread):
    """Detect GUI-thread stalls from a late heartbeat; sample every thread's stack."""

    # The pause between stack samples; the OS may oversleep it under load.
    _sample_pause = staticmethod(time.sleep)

    def __init__(self, stream):
        super().__init__(name='phy-perf-trace', daemon=True)
        self._stream = stream

    def _alive(self):
        # A restarted trace has a new stream and its own sampler: this one ends.
        return _trace['stream'] is self._stream

    def run(self):
        next_cpu = time.monotonic() + CPU_SAMPLE_S
        while self._alive():
            time.sleep(0.05)
            now = time.monotonic()
            beat = _activity['heartbeat']
            if beat is not None and now - beat > GUI_STALL_S:
                self._stall(beat)
            if now >= next_cpu:
                next_cpu = now + CPU_SAMPLE_S
                times = os.times()
                write(
                    {
                        'type': 'cpu',
                        'process_s': round(times.user + times.system, 2),
                        'threads_s': _thread_cpu(),
                    }
                )

    def _stall(self, beat):
        me = threading.get_ident()
        names = {t.ident: t.name for t in threading.enumerate()}
        stacks, samples = {}, 0
        input_age = time.monotonic() - _activity['input']
        while _activity['heartbeat'] == beat and samples < MAX_STALL_SAMPLES and self._alive():
            for ident, frame in sys._current_frames().items():
                if ident != me:
                    stacks.setdefault(names.get(ident, str(ident)), Counter())[
                        _frame_summary(frame)
                    ] += 1
            samples += 1
            self._sample_pause(STALL_SAMPLE_S)
        if not self._alive():
            return
        end = _activity['heartbeat']
        duration = (end if end is not None and end != beat else time.monotonic()) - beat
        write(
            {
                'type': 'stall',
                'duration_s': round(duration, 3),
                'samples': samples,
                'since_input_s': round(input_age, 3) if input_age != float('inf') else None,
                'input_kind': _activity['input_kind'],
                'stacks': {
                    name: [[count, stack] for stack, count in counter.most_common(5)]
                    for name, counter in stacks.items()
                },
            }
        )
