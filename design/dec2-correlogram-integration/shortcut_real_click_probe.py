import ctypes
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def real_click(qtbot, monkeypatch, request):
    from phy.gui.qt import QApplication, QPoint, QWidget

    x = ctypes.CDLL('libX11.so.6')
    t = ctypes.CDLL('libXtst.so.6')
    x.XOpenDisplay.argtypes = [ctypes.c_char_p]
    x.XOpenDisplay.restype = ctypes.c_void_p
    x.XSync.argtypes = [ctypes.c_void_p, ctypes.c_int]
    x.XCloseDisplay.argtypes = [ctypes.c_void_p]
    t.XTestFakeMotionEvent.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_ulong,
    ]
    t.XTestFakeButtonEvent.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint,
        ctypes.c_int,
        ctypes.c_ulong,
    ]
    d = x.XOpenDisplay(b':1')
    assert d
    original = qtbot.mouseClick

    def click(widget, *a, **k):
        if isinstance(widget, QWidget):
            return original(widget, *a, **k)
        point = widget.mapToGlobal(k.get('pos', QPoint(20, 20)))
        assert t.XTestFakeMotionEvent(d, -1, point.x(), point.y(), 0)
        assert t.XTestFakeButtonEvent(d, 1, 1, 0)
        assert t.XTestFakeButtonEvent(d, 1, 0, 0)
        x.XSync(d, 0)
        qtbot.waitUntil(lambda: QApplication.focusWindow() == widget)
        with Path('/tmp/phy-dec2-real-click-evidence.txt').open('a') as f:
            f.write(
                request.node.name
                + ': real XTest click established native canvas focus without requestActivate\n'
            )

    monkeypatch.setattr(qtbot, 'mouseClick', click)
    yield
    x.XCloseDisplay(d)
