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
    service.results = {
        (1, 1): {
            'status': 'full',
            'counts': np.ones(501, dtype=np.int64),
            'firing_rate': 3.0,
        }
    }
    view = SampledCorrelogramView(
        correlograms=lambda *a, **k: pytest.fail('A full grid must not compute sampled counts'),
        sample_rate=30000,
        full_service=service,
    )
    try:
        gui.add_view(view)
        view.on_select([1])
        assert view.get_clusters_data()[0].full
        assert view.get_clusters_data()[0].firing_rate == 3.0
    finally:
        gui.close()


def test_prepared_first_barrier_retains_complete_old_frame(qtbot, tmp_path, monkeypatch):
    gui = GUI(config_dir=tmp_path / 'config')
    qtbot.addWidget(gui)
    service = Service()
    service.fast_pending = False
    service.results = {(1, 1): {'status': 'full', 'counts': np.ones(501, dtype=np.int64)}}
    view = SampledCorrelogramView(
        correlograms=lambda *a, **k: pytest.fail('Prepared selection must not sample'),
        sample_rate=30000,
        full_service=service,
    )
    try:
        gui.add_view(view)
        view.on_select([1])
        assert view.full_visual.n_vertices > 0
        old_count = view.full_visual.n_vertices
        old_position = view.full_visual.program['a_position']
        old_labels = list(view.text_visual._acc.text)
        old_scale = view._display_scale_for_size(800, 600)
        service.fast_pending = True
        service.results.clear()
        view.on_select([200000, 300000])
        assert view.full_visual.n_vertices == old_count
        assert view.full_visual.program['a_position'] is old_position
        assert view.correlogram_visual.n_vertices == 0
        assert list(view.text_visual._acc.text) == old_labels
        assert view.canvas.grid.shape == (1, 1)
        assert view.displayed_cluster_ids == (1,)
        assert view._cell_states == {(1, 1): 'F raw'}
        assert 'showing previous frame' in view.status
        assert view._display_scale_for_size(800, 600) == old_scale
        view.refresh_proposition_labels()
        assert list(view.text_visual._acc.text) == old_labels
        view.set_sampled_tint(60)
        view.toggle_auto_exclusion(True)
        view.toggle_cross_exclusion(True)
        view.toggle_normalization(True)
        assert view.full_visual.n_vertices == old_count
        assert view.full_visual.program['a_position'] is old_position
        # Old-cell interactions cannot be interpreted with the new requested IDs.
        from phy.cluster.views import CorrelogramView

        monkeypatch.setattr(
            CorrelogramView,
            'on_mouse_release',
            lambda *a: pytest.fail('A pending frame must not transfer a requested unit'),
        )
        view.on_mouse_release(None)
        # A newer request supersedes the first replacement; its late notification
        # cannot change the complete old frame while the latest lookup is pending.
        view.on_select([2])
        service.changed.emit()
        assert view.displayed_cluster_ids == (1,)
        service.results = {(2, 2): {'status': 'full', 'counts': np.ones(501, dtype=np.int64)}}
        service.fast_pending = False
        service.changed.emit()
        assert view.full_visual.n_vertices > 0
        assert view.cluster_ids == [2]
        assert view._cell_states == {(2, 2): 'F raw'}
        assert view.displayed_cluster_ids == (2,)
        assert 'previous frame' not in view.status
        from phylib.utils import Bunch

        view.on_select_threaded(Bunch(), [], gui=gui)
        assert view.displayed_cluster_ids == ()
        assert view.full_visual.n_vertices == view.text_visual.n_vertices == 0
    finally:
        gui.close()


@pytest.mark.parametrize('failure', ['data', 'labels'])
def test_failed_replacement_keeps_old_geometry_and_layout(qtbot, tmp_path, failure, monkeypatch):
    gui = GUI(config_dir=tmp_path / 'config')
    qtbot.addWidget(gui)
    service = Service()
    service.results = {(1, 1): {'status': 'full', 'counts': np.ones(501, dtype=np.int64)}}

    unavailable = False

    def failed(*args):
        if failure == 'data' and unavailable:
            raise ValueError('Replacement unavailable')
        return sampled(*args)

    def context():
        if failure == 'labels' and unavailable:
            raise ValueError('Replacement unavailable')
        return None, (), None

    view = SampledCorrelogramView(
        correlograms=failed,
        sample_rate=30000,
        full_service=service,
        proposition_context=context,
    )
    try:
        gui.add_view(view)
        view.on_select([1])
        old = view.full_visual.program['a_position']
        labels = list(view.text_visual._acc.text)
        old_scale = view._display_scale_for_size(800, 600)
        unavailable = True
        service.results.clear()
        with pytest.raises(ValueError, match='Replacement unavailable'):
            view.on_select([2, 3])
        assert view.full_visual.program['a_position'] is old
        assert view.canvas.grid.shape == (1, 1)
        assert list(view.text_visual._acc.text) == labels
        assert view.displayed_cluster_ids == (1,)
        assert view._cell_states == {(1, 1): 'F raw'}
        assert view._frame_pending and not view._building_frame
        assert 'previous frame' in view.status
        assert view._display_scale_for_size(800, 600) == old_scale
        view.refresh_proposition_labels()
        assert list(view.text_visual._acc.text) == labels
        from phy.cluster.views import CorrelogramView

        monkeypatch.setattr(
            CorrelogramView,
            'on_mouse_release',
            lambda *a: pytest.fail('A failed replacement cannot transfer a requested unit'),
        )
        view.on_mouse_release(None)
    finally:
        gui.close()


def test_prepared_window_crop_uses_one_effective_grid_and_survives_reopen(qtbot, tmp_path):
    from phy.apps.large_recording.correlogram_projection import HistogramProjection
    from phy.apps.large_recording.correlograms import CorrelogramGrid

    gui = GUI(config_dir=tmp_path / 'config')
    qtbot.addWidget(gui)
    service = Service()
    stored = CorrelogramGrid(30000, 0.0002, 0.1)
    service.prepared_grid = stored.binding
    requests = []

    def provider(ids, width, window):
        requests.append((width, window))
        grid = CorrelogramGrid(30000, width, window)
        return np.ones((len(ids), len(ids), grid.n_bins), dtype=np.int64), None

    view = SampledCorrelogramView(correlograms=provider, sample_rate=30000, full_service=service)
    try:
        gui.add_view(view)
        view.on_select([7])
        view.set_window(50)
        effective = CorrelogramGrid(30000, view.bin_size, view.window_size)
        assert effective.max_lag == 746
        assert view.requested_window_size == 0.05
        assert HistogramProjection.compatible(stored, effective) is not None
        assert requests[-1] == (view.bin_size, view.window_size)
        assert service.requests[-1][1]['window_size'] == view.window_size
        assert 'cropped from requested 50 ms' in view.status
        saved = dict(view.state)
        saved['deduplicate_full_acg'] = True  # Previously deliberate setting is retired too.
        view.use_prepared_grid()
        view.set_state(saved)
        assert view.window_size == effective.window_size
        view.set_bin(1)
        assert view.requested_window_size == 0.05
        assert (
            HistogramProjection.compatible(
                stored, CorrelogramGrid(30000, view.bin_size, view.window_size)
            )
            is not None
        )
        view.set_bin(0.4)  # Unsupported split bins retain the explicit demand path.
        assert view.window_size == 0.05
        assert service.requests[-1][1]['allow_incompatible']
    finally:
        gui.close()


def test_closed_gui_ignores_global_empty_selection(qtbot, tmp_path, monkeypatch):
    from phylib.utils import Bunch

    gui = GUI(config_dir=tmp_path / 'config')
    qtbot.addWidget(gui)
    view = SampledCorrelogramView(correlograms=sampled, sample_rate=30000)
    view.attach(gui)
    view.on_select([1])
    gui.close()
    monkeypatch.setattr(
        view, 'on_select', lambda *a, **k: pytest.fail('A closed GUI cannot clear a dead canvas')
    )
    emit('select', Bunch(), [])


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
        assert bunches[0].scope == 'F raw'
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
        assert not service.requests[-1][1]['dedup']
        assert view.get_clusters_data()[0].scope == 'F raw'
        assert view.actions.get('toggle_full_acg_duplicates') is None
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


def test_preference_migration_once_and_deliberate_grid_roundtrip(qtbot, tmp_path):
    gui = GUI(config_dir=tmp_path / 'config')
    qtbot.addWidget(gui)
    service = Service()
    service.prepared_grid = {'sample_rate': 30000, 'bin_size': 0.0002, 'window_size': 0.1}
    view = SampledCorrelogramView(correlograms=sampled, sample_rate=30000, full_service=service)
    try:
        gui.add_view(view)
        assert not view.deduplicate_full_acg
        view.set_state(
            {
                'bin_size': 0.00025,
                'window_size': 0.1,
                'deduplicate_full_acg': True,
                'grid_mode': 'legacy',
                'full_brightness': 90,
            }
        )
        assert view.bin_size == 0.0002 and view.grid_mode == 'prepared'
        assert not view.deduplicate_full_acg
        assert view.sampled_tint == 90
        assert 'full_brightness' not in view.state
        view.cluster_ids = [7]
        view.set_bin(0.25)
        view.set_sampled_tint(60)
        saved = dict(view.state)
        view.use_prepared_grid()
        view.set_state(saved)
        assert view.bin_size == 0.00025 and view.grid_mode == 'custom'
        assert not view.deduplicate_full_acg and view.sampled_tint == 60
        view.cluster_ids = [7]
        view._request_full()
        assert service.requests[-1][1]['allow_incompatible']
        view.use_prepared_grid()
        assert view.bin_size == 0.0002 and view.grid_mode == 'prepared'
        # Unversioned explicit custom grids are intentional choices too.
        view.set_state({'bin_size': 0.00025, 'grid_mode': 'custom'})
        assert view.bin_size == 0.00025 and view.grid_mode == 'custom'
        for invalid in (np.nan, 'invalid', None, -1, 101):
            view.set_state({'sampled_tint': invalid})
            assert view.sampled_tint == 85
        with pytest.raises(ValueError):
            view.set_sampled_tint(np.nan)
    finally:
        gui.close()


@pytest.mark.parametrize('centered', [False, True])
def test_sampled_tint_only_updates_colors_and_preserves_full_cells(
    qtbot, tmp_path, monkeypatch, centered
):
    from phy.utils.color import selected_cluster_color

    gui = GUI(config_dir=tmp_path / 'config')
    qtbot.addWidget(gui)
    service = Service()
    n_bins = 501 if centered else 5
    counts = np.arange(n_bins, dtype=np.int64)

    def provider(ids, *args, **kwargs):
        return np.tile(counts, (len(ids), len(ids), 1)), np.ones((len(ids), len(ids)))

    view = SampledCorrelogramView(correlograms=provider, sample_rate=30000, full_service=service)
    raw = np.arange(501, dtype=np.int64)
    service.results[7, 7] = {'status': 'full', 'counts': raw}
    try:
        view.attach(gui)
        assert view.actions.get('set_sampled_tint') is not None
        view.cluster_ids = [7, 9]
        view.plot()
        all_bunches = view._legacy_color_batch + view._centered_batch
        for bunch in all_bunches:
            if bunch.pair_index[0] != bunch.pair_index[1]:
                np.testing.assert_array_equal(bunch.base_color, (1, 1, 1, 1))
        full = next(b for b in all_bunches if b.full)
        np.testing.assert_array_equal(full.color, selected_cluster_color(0, 1))
        scientific = [b.correlogram.copy() for b in all_bunches]
        bounds = [b.data_bounds for b in all_bunches]
        layout = view._centered_layout
        positions = [
            (visual, visual.program['a_position'])
            for visual in (view.full_visual, view.correlogram_visual)
            if visual.n_vertices
        ]
        uploads = []
        monkeypatch.setattr(view.canvas, 'update_visual', lambda *a, **k: uploads.append(k))
        monkeypatch.setattr(
            view, 'plot', lambda **k: pytest.fail('Tint must not rebuild geometry')
        )
        monkeypatch.setattr(
            view, '_request_full', lambda: pytest.fail('Tint must not request data')
        )
        view.set_sampled_tint(100)
        assert not uploads
        assert view._centered_layout is layout
        for visual, position_buffer in positions:
            assert visual.program['a_position'] is position_buffer
        for bunch, before, bound in zip(all_bunches, scientific, bounds):
            np.testing.assert_array_equal(bunch.correlogram, before)
            assert bunch.data_bounds == bound
            assert bunch.color[3] == bunch.base_color[3]
            diagonal = bunch.pair_index[0] == bunch.pair_index[1]
            np.testing.assert_array_equal(  # sampled tint: CCGs only; ACGs keep their unit colour
                bunch.color[:3],
                bunch.base_color[:3] if bunch.full or diagonal else (0.85, 0.94, 1.0),
            )
        np.testing.assert_array_equal(raw, np.arange(501))
        np.testing.assert_array_equal(counts, np.arange(n_bins))
        view.set_sampled_tint(0)
        for bunch in all_bunches:
            np.testing.assert_array_equal(bunch.color, bunch.base_color)
    finally:
        gui.close()


@pytest.mark.parametrize('uniform', [False, True])
@pytest.mark.parametrize('peak', [0, 5])
def test_rate_overlay_uses_final_histogram_bounds(qtbot, tmp_path, uniform, peak):
    gui = GUI(config_dir=tmp_path / 'config')
    qtbot.addWidget(gui)
    service = Service()
    service.results = {
        (a, b): {
            'status': 'full',
            'counts': np.full(501, peak, dtype=np.int64),
            'firing_rate': 1000 if a == b else 0.1,
        }
        for a in (7, 9)
        for b in (7, 9)
    }
    view = SampledCorrelogramView(correlograms=sampled, sample_rate=30000, full_service=service)
    try:
        view.attach(gui)
        view.uniform_normalization = uniform
        view.on_select([7, 9])
        batches = view._centered_batch
        maximum = max(float(b.correlogram.max()) for b in batches) or 1
        assert all(b.data_bounds[3] == maximum for b in batches)
        assert view.rate_visual.n_vertices > 0
        assert view.rate_visual.line_width == 2
        for b, y, color in zip(
            batches, view.rate_visual._acc.items['y'], view.rate_visual._acc.items['color']
        ):
            expected = min(b.firing_rate, b.data_bounds[3])
            np.testing.assert_array_equal(y, [expected, expected])
            np.testing.assert_allclose(
                color, [view.RATE_OFF_SCALE_COLOR if b.firing_rate > maximum else view.RATE_COLOR]
            )
        # A width update only changes the viewport uniform, never counts/geometry.
        positions = view.full_visual.program['a_position']
        view.set_rate_line_width(3)
        assert view.rate_visual.program['u_linewidth'] == 3
        assert view.full_visual.program['a_position'] is positions
        view.set_state({'rate_line_width': 4})
        assert view.rate_visual.line_width == 4
        assert 'rate_line_width' in view.state_attrs
        for invalid in (0, -1, np.inf, np.nan, 21):
            with pytest.raises(ValueError):
                view.set_rate_line_width(invalid)
        view._update_display_scale(800, 600)
        np.testing.assert_allclose(
            view.rate_visual.program['u_display_scale'],
            view.full_visual.program['u_display_scale'],
        )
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


@pytest.mark.parametrize('n_units', [32, 64])
def test_max_units_shown_redraws_proposition_and_never_cleared_units(qtbot, tmp_path, n_units):
    from phylib.utils import Bunch

    gui = GUI(config_dir=tmp_path / 'config')
    qtbot.addWidget(gui)
    requested = []

    def provider(ids, *args, **kwargs):
        requested.append(tuple(ids))
        return sampled(ids)

    view = SampledCorrelogramView(correlograms=provider, sample_rate=30000)
    try:
        view.attach(gui)
        view._dock_visible = True  # the GUI window is not shown in this test
        sender = Bunch()  # a Supervisor-like sender without color slots
        emit('select', sender, list(range(100, 100 + n_units)))
        assert view.displayed_cluster_ids == tuple(range(100, 120))
        view.set_max_units_shown(n_units)
        assert view.displayed_cluster_ids == tuple(range(100, 100 + n_units))
        assert view.canvas.grid.shape == (n_units, n_units)
        assert view.state['max_n_clusters'] == n_units

        # The explicit empty selection clears the frame: a later setting change
        # must not bring the cleared units back.
        emit('select', sender, [])
        assert view._full_selection is None and view.displayed_cluster_ids == ()
        n = len(requested)
        view.set_max_units_shown(5)
        assert len(requested) == n
        assert view.displayed_cluster_ids == () and not view.cluster_ids
        emit('select', sender, list(range(10)))
        assert view.displayed_cluster_ids == tuple(range(5))
    finally:
        gui.close()
    assert view._full_selection is None
