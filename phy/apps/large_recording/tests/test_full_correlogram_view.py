"""Full/sample controls retain legacy interaction and per-cell baseline scope."""

import numpy as np
import pytest
from phylib.utils import emit

from phy.apps.large_recording.views import SampledCorrelogramView
from phy.gui import GUI
from phy.gui.qt import QObject, pyqtSignal


class Service(QObject):
    changed = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.results, self.message, self.requests = {}, 'computing', []
        self.closed = False

    def request(self, ids, **config):
        self.requests.append((tuple(ids), config))

    def close(self):
        self.closed = True


def sampled(ids, *args, **kwargs):
    return np.ones((len(ids), len(ids), 5), dtype=np.int64), np.full((len(ids), len(ids)), 2.0)


def test_all_full_cells_skip_sampled_computation(qtbot, tmp_path):
    gui = GUI(config_dir=tmp_path / 'config')
    qtbot.addWidget(gui)
    service = Service()
    service.results = {(1, 1): {'status': 'full', 'counts': np.ones(501, dtype=np.int64)}}
    view = SampledCorrelogramView(
        correlograms=lambda *a, **k: pytest.fail('A full grid must not compute sampled counts'),
        sample_rate=30000,
        full_service=service,
    )
    try:
        gui.add_view(view)
        view.on_select([1])
        assert view.get_clusters_data()[0].full
    finally:
        gui.close()


def test_legacy_package_does_not_start_full_source_work(qtbot, tmp_path):
    gui = GUI(config_dir=tmp_path / 'config')
    qtbot.addWidget(gui)
    service = Service()
    view = SampledCorrelogramView(
        correlograms=sampled,
        sample_rate=30000,
        full_service=service,
        full_default=False,
    )
    try:
        gui.add_view(view)
        view.on_select([1])
        assert not view.show_full
        assert not service.requests[-1][1]['enabled']
        assert view.bin_size == 0.001
        view.toggle_full_recording(True)
        assert service.requests[-1][1]['enabled']
    finally:
        gui.close()


def test_mixed_cells_toggles_labels_baseline_grid_controls_and_close(qtbot, tmp_path):
    gui = GUI(config_dir=tmp_path / 'config')
    qtbot.addWidget(gui)
    service = Service()
    view = SampledCorrelogramView(
        correlograms=sampled,
        exclusion_correlograms=sampled,
        sample_rate=30000,
        full_service=service,
    )
    try:
        view.attach(gui)
        view.cluster_ids = [7, 9]
        assert view.bin_size == 0.0002 and view.window_size == 0.1
        service.results[7, 7] = {'status': 'full', 'counts': np.arange(501, dtype=np.int64)}
        bunches = view.get_clusters_data()
        assert bunches[0].scope == 'F dedup'
        assert bunches[0].firing_rate is None
        assert bunches[1].firing_rate == 2
        assert bunches[1].scope == 'S sampled / computing'
        assert 'Full 1/4' in view.status
        view.plot()  # Includes clipped-edge triangles without a shaded zone.
        assert view.full_visual.n_vertices > 0
        requests = len(service.requests)
        view._dock_visible = True
        view.refresh_proposition_labels()
        assert 'F dedup' not in view.text_visual._acc.text
        assert 'S sampled / computing' not in view.text_visual._acc.text
        assert len(service.requests) == requests  # Label refresh does not reload counts.
        view.toggle_auto_exclusion(True)
        view.toggle_cross_exclusion(True)
        assert service.requests[-1][1]['exclude_auto']
        assert service.requests[-1][1]['exclude_cross']
        view.toggle_full_acg_duplicates(False)
        assert view.get_clusters_data()[0].scope == 'F raw'
        view.toggle_full_recording(False)
        assert all(b.scope == 'S sampled' for b in view.get_clusters_data())
        assert service.requests[-1][1]['enabled'] is False
        assert all(b.firing_rate == 2 for b in view.get_clusters_data())
        # Bin/window controls continue requesting exact new grids without interpolation.
        view.toggle_full_recording(True)
        view.set_bin(0.5)
        view.set_window(200)
        assert service.requests[-1][1]['bin_size'] == 0.0005
        assert service.requests[-1][1]['window_size'] == 0.2
        view._full_visibility(False)
        assert not service.requests[-1][1]['enabled']
        view._full_visibility(True)
        assert service.requests[-1][1]['enabled']
        assert 'show_full' in view.state_attrs
        assert 'deduplicate_full_acg' in view.local_state_attrs
        assert view.actions.get('toggle_auto_exclusion') is not None
        assert view.actions.get('toggle_cross_exclusion') is not None
        emit('close_view', view, gui)
        assert service.closed
    finally:
        gui.close()


def test_legacy_saved_grid_requires_explicit_choice_and_brightness_is_display_only(
    qtbot, tmp_path
):
    gui = GUI(config_dir=tmp_path / 'config')
    qtbot.addWidget(gui)
    service = Service()
    service.prepared_grid = {'sample_rate': 30000, 'bin_size': 0.00025, 'window_size': 0.1}
    view = SampledCorrelogramView(correlograms=sampled, sample_rate=30000, full_service=service)
    try:
        gui.add_view(view)
        assert view.bin_size == 0.00025
        view.set_state({'bin_size': 0.001, 'window_size': 0.1})
        view.cluster_ids = [7]
        view._request_full()
        assert view.grid_mode == 'legacy'
        assert not service.requests[-1][1]['allow_incompatible']
        view.use_prepared_grid()
        assert view.bin_size == 0.00025 and view.grid_mode == 'prepared'
        raw = np.ones(401, dtype=np.int64)
        service.results[7, 7] = {'status': 'full', 'counts': raw}
        before = raw.tobytes()
        view.set_full_brightness(90)
        assert raw.tobytes() == before
        assert view.get_clusters_data()[0].color[:3].max() <= 0.9
        with pytest.raises(ValueError):
            view.set_full_brightness(np.nan)
        view.set_state({'full_brightness': np.nan})
        assert view.full_brightness == 95
        view.set_bin(0.2)
        assert view.bin_size == 0.0002 and view.grid_mode == 'custom'
        assert service.requests[-1][1]['allow_incompatible']
    finally:
        gui.close()


@pytest.mark.parametrize('width,window', [(0.0002, 0.001), (0.00025, 0.001), (0.00017, 0.0013)])
def test_bulk_centered_geometry_matches_physical_rectangles(qtbot, monkeypatch, width, window):
    from phylib.utils import Bunch
    from phylib.utils.geometry import range_transform

    from phy.apps.large_recording.correlograms import CorrelogramGrid

    service = Service()
    view = SampledCorrelogramView(correlograms=sampled, sample_rate=30000, full_service=service)
    view.bin_size, view.window_size = width, window
    grid = CorrelogramGrid(30000, width, window)
    counts = np.arange(grid.n_bins, dtype=float) / 3
    bounds = (-window / 2, 0, window / 2, 10)
    view._centered_batch = [
        Bunch(
            correlogram=counts,
            data_bounds=bounds,
            color=np.array([0.3, 0.5, 0.7, 1]),
            pair_index=(1, 0),
        )
    ]
    uploads = []
    monkeypatch.setattr(
        view.canvas, 'update_visual', lambda visual, **kwargs: uploads.append(kwargs)
    )
    try:
        view._upload_centered()
        upload = uploads[-1]
        expected = []
        centers = [(k - grid.half_bins) * width for k in range(grid.n_bins)]
        for k, height in enumerate(counts):
            left = -window / 2 if k == 0 else (centers[k - 1] + centers[k]) / 2
            right = window / 2 if k == len(counts) - 1 else (centers[k] + centers[k + 1]) / 2
            left, right = np.clip([left, right], -window / 2, window / 2)
            expected.extend(
                [
                    (left, 0),
                    (right, 0),
                    (right, height),
                    (left, 0),
                    (right, height),
                    (left, height),
                ]
            )
        expected = range_transform(
            np.array([bounds]), np.array([[-1, -1, 1, 1]]), np.array(expected)
        )
        np.testing.assert_array_equal(upload['pos'], expected.astype(np.float32))
        np.testing.assert_array_equal(upload['box_index'], np.tile([1, 0], (6 * grid.n_bins, 1)))
        assert 'data_bounds' not in upload
        cached = view._centered_layout
        before = counts.copy()
        view._upload_centered()
        assert view._centered_layout is cached
        np.testing.assert_array_equal(counts, before)
        view.bin_size *= 1.1
        view._upload_centered()
        assert view._centered_layout is not cached
        view._centered_batch = []
        view.full_visual.n_vertices = 123
        view._upload_centered()
        assert view._centered_layout is None and view.full_visual.n_vertices == 0
    finally:
        view.canvas.close()


def test_full_frame_clears_previous_sampled_lines_and_legacy_bars(qtbot, tmp_path):
    gui = GUI(config_dir=tmp_path / 'config')
    qtbot.addWidget(gui)
    service = Service()
    view = SampledCorrelogramView(correlograms=sampled, sample_rate=30000, full_service=service)
    try:
        view.attach(gui)
        view.cluster_ids = [7]
        view.plot()
        assert view.line_visual.n_vertices > 0 and view.correlogram_visual.n_vertices > 0
        service.results[7, 7] = {'status': 'full', 'counts': np.ones(501, dtype=np.int64)}
        view.plot()
        assert view.full_visual.n_vertices == 501 * 6
        assert view.line_visual.n_vertices == view.correlogram_visual.n_vertices == 0
    finally:
        gui.close()


def test_duplicate_full_receipts_skip_draw_only_for_same_immutable_generation(
    qtbot, tmp_path, monkeypatch
):
    gui = GUI(config_dir=tmp_path / 'config')
    qtbot.addWidget(gui)
    service = Service()
    service._generation = 3
    counts = np.ones(501, dtype=np.int64)
    counts.flags.writeable = False
    service.results[7, 7] = {
        'status': 'full',
        'counts': counts,
        'evidence_key': 'verified-cell',
        'artifact_stamp': 'epoch-1',
    }
    view = SampledCorrelogramView(correlograms=sampled, sample_rate=30000, full_service=service)
    try:
        view.attach(gui)
        view.cluster_ids = [7]
        view.plot()
        draws = []
        monkeypatch.setattr(view, 'plot', lambda: draws.append(True))
        view._full_changed()
        assert not draws
        service.message = 'updated status only'
        view._full_changed()
        assert not draws and 'updated status only' in view.status
        service._generation += 1
        view._full_changed()
        assert len(draws) == 1
        service._generation -= 1
        service.results[7, 7]['artifact_stamp'] = 'epoch-2'
        view._full_changed()
        assert len(draws) == 2
        service.results[7, 7]['artifact_stamp'] = 'epoch-1'
        service.results[7, 7]['counts'] = counts.copy()
        view._full_changed()
        assert len(draws) == 3
        service.results.clear()
        view._full_changed()
        assert len(draws) == 4
    finally:
        gui.close()
