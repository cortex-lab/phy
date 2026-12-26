"""Rendered rate-line and pending-frame checks with a real OpenGL context."""

import numpy as np
import pytest
from phylib.utils import Bunch
from PyQt5.QtGui import QImage

from phy.apps.large_recording.views import SampledCorrelogramView
from phy.gui import GUI
from phy.gui.qt import QApplication


def _pixels(canvas, qtbot):
    with qtbot.waitSignal(canvas.frameSwapped, timeout=5000):
        canvas.update()
    image = canvas.grabFramebuffer().convertToFormat(QImage.Format_RGBA8888)
    bits = image.bits()
    bits.setsize(image.byteCount())
    return (
        np.frombuffer(bits, np.uint8)
        .reshape(image.height(), image.bytesPerLine())[:, : 4 * image.width()]
        .reshape(image.height(), image.width(), 4)
        .copy()
    )


def test_rate_overlay_pixels_keep_width_under_zoom_and_old_frame(qtbot, tmp_path):
    if QApplication.platformName() != 'xcb':
        pytest.skip('Rendered pixel checks require the native Linux OpenGL gate.')
    service = Bunch(
        results={
            (1, 1): {
                'status': 'full',
                'counts': np.full(501, 10, dtype=np.int64),
                'firing_rate': 7.5,
            }
        },
        prepared_grid=None,
        fast_pending=False,
        message='',
        request=lambda *a, **k: None,
        close=lambda: None,
        changed=Bunch(connect=lambda callback: None),
    )
    gui = GUI(config_dir=tmp_path / 'config')
    qtbot.addWidget(gui)
    view = SampledCorrelogramView(
        correlograms=lambda *a: pytest.fail('A prepared frame must not sample'),
        sample_rate=30000,
        full_service=service,
    )
    try:
        gui.add_view(view)
        gui.resize(900, 700)
        gui.show()
        qtbot.waitExposed(gui)
        view.on_select([1])
        view.text_visual.hide()
        profiles = []
        for zoom in (1, 8):
            view.canvas.panzoom.set_pan_zoom(pan=np.zeros(2), zoom=(zoom, zoom))
            frame = _pixels(view.canvas, qtbot)
            h, w = frame.shape[:2]
            # The rate is half the weighted peak, hence centered under zoom.
            strip = frame[h // 2 - 20 : h // 2 + 20, w // 2 + 10 : w // 2 + 40, :3]
            # Antialiasing blends grey with the colored histogram. Detect the
            # narrow horizontal change from the surrounding bar color, rather
            # than requiring a fully opaque grey pixel at a subpixel boundary.
            difference = np.max(np.abs(strip.astype(int) - strip[-1].astype(int)), axis=2)
            rows = np.flatnonzero(difference.mean(axis=1) > 20)
            assert 1 <= len(rows) <= 4
            profiles.append(len(rows))
        assert abs(profiles[0] - profiles[1]) <= 1
        # A visible grey line over nonzero colored bars proves overlay ordering.
        assert np.any(frame[..., :3] > 100)
        view.set_rate_line_width(4)
        wide = _pixels(view.canvas, qtbot)
        strip = wide[h // 2 - 20 : h // 2 + 20, w // 2 + 10 : w // 2 + 40, :3]
        difference = np.max(np.abs(strip.astype(int) - strip[-1].astype(int)), axis=2)
        assert np.count_nonzero(difference.mean(axis=1) > 20) > profiles[-1]
        service.results[1, 1]['firing_rate'] = 1000
        view.canvas.panzoom.set_pan_zoom(pan=np.zeros(2), zoom=(1, 1))
        view.plot()
        off_scale = _pixels(view.canvas, qtbot)
        column = off_scale[: h // 4, w // 2 + 10 : w // 2 + 40, :3].astype(int)
        grey = (column.min(axis=2) > 50) & (np.ptp(column, axis=2) < 3)
        assert np.any(grey.mean(axis=1) > 0.8)
        before = _pixels(view.canvas, qtbot)
        service.fast_pending = True
        view.on_select([200000, 300000])
        after = _pixels(view.canvas, qtbot)
        np.testing.assert_array_equal(after, before)
        assert view.displayed_cluster_ids == (1,)
    finally:
        gui.close()
