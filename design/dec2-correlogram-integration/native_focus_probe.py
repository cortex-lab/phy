"""Give shown GUI windows real X focus on the owned, window-manager-free Xvfb."""

import ctypes
import os

import pytest


@pytest.fixture(autouse=True)
def native_focus(qapp):
    assert os.environ.get('DISPLAY') == ':1'
    from phy.gui import GUI
    from phy.gui.qt import QApplication, QTimer

    lib = ctypes.CDLL('libX11.so.6')
    lib.XOpenDisplay.argtypes = [ctypes.c_char_p]
    lib.XOpenDisplay.restype = ctypes.c_void_p
    lib.XSetInputFocus.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
    lib.XSync.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.XCloseDisplay.argtypes = [ctypes.c_void_p]
    display = lib.XOpenDisplay(b':1')
    assert display
    timer = QTimer()

    def focus():
        if QApplication.activeWindow() is not None:
            return
        for window in QApplication.topLevelWidgets():
            if isinstance(window, GUI) and window.isVisible():
                lib.XSetInputFocus(display, int(window.winId()), 1, 0)
                lib.XSync(display, 0)
                return

    timer.timeout.connect(focus)
    timer.start(20)
    yield
    timer.stop()
    lib.XCloseDisplay(display)
