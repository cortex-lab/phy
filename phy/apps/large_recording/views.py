"""Explicitly sampled statistics and source-amplitude evidence views."""

import logging
from decimal import Decimal

import numpy as np
from phylib.utils import connect, unconnect

from phy.cluster._proposition_annotations import WHITE, project_proposition_labels
from phy.cluster.views import AmplitudeView, CorrelogramView, ISIView
from phy.gui.qt import QApplication, QKeySequence, QLabel, Qt, QWidget
from phy.plot.visuals import PatchVisual, PlotAggVisual

from .correlograms import CorrelogramGrid

logger = logging.getLogger(__name__)


class SampledISIView(ISIView):
    ex_status = 'Selected windows only; intervals crossing window boundaries excluded.'


class _SampledPendingError(Exception):
    """Sampled counts are being computed in the background; keep the old frame."""


class SampledCorrelogramView(CorrelogramView):
    """Window-local pair counts with a conditional-uniform off-center chance line.

    The correlograms provider returns ``(counts, chance)`` computed from the same
    retained windows. The line is the mean off-center null expectation; the
    folded central bin has a different width/count convention.
    """

    ex_status = 'Selected windows only; chance line is the mean off-center window-local null.'

    _preference_version = 1
    _sampled_tint_color = (0.85, 0.94, 1.0)

    default_shortcuts = {
        **CorrelogramView.default_shortcuts,
        'toggle_auto_exclusion': 'd',
        'toggle_cross_exclusion': 'shift+d',
    }

    def __init__(
        self,
        *args,
        exclusion_correlograms=None,
        proposition_context=None,
        full_service=None,
        full_default=True,
        sampled_async=None,
        **kwargs,
    ):
        # An explicit provider preserves the original three-argument plugin API.
        self.exclusion_correlograms = exclusion_correlograms
        # ``(runner, factory)``: ``factory(cluster_ids, bin_size, window_size,
        # exclusion_ms=, exclude_auto=, exclude_cross=)`` captures immutable
        # inputs on the GUI thread and returns ``(job, check_current)``. The
        # job runs on ``runner``; ``check_current()`` validates the membership
        # snapshot at delivery. Without it, sampled counts stay synchronous.
        self.sampled_async = sampled_async
        self._sampled_deferrable = False
        self._sampled_request = None
        self._sampled_failure = None
        self.full_service = full_service
        self._grid_setting_ready = False
        self.grid_mode = 'prepared'
        self.sampled_tint = 85.0
        self.rate_line_width = 2.0
        self.preference_version = self._preference_version
        self._legacy_color_batch = []
        self._prepared_grid = getattr(full_service, 'prepared_grid', None)
        self.show_full, self.deduplicate_full_acg = bool(full_default), False
        self._full_enabled = True
        self._cell_states = {}
        self._sampled_data_cache = None
        self._centered_batch = []
        self._centered_layout = None
        self._plotted_full_signature = None
        self._frame_pending = False
        self._building_frame = False
        self.displayed_cluster_ids = ()
        self._displayed_annotations = None
        self._displayed_status = ''
        self.requested_window_size = self.window_size
        if full_service is not None and full_default:
            self.bin_size, self.window_size = 0.0002, 0.1
            if self._prepared_grid:
                self.bin_size = self._prepared_grid['bin_size']
                self.window_size = self._prepared_grid['window_size']
        self.requested_window_size = self.window_size
        self.exclusion_ms = 0.3
        self.exclude_auto = False
        self.exclude_cross = False
        self.proposition_context = proposition_context
        self._proposition_workspace = None
        self._proposition_color_keys = ()
        self._proposition_labels = project_proposition_labels(None, ())
        self._proposition_visible_keys = None
        self._proposition_labels_pending = False
        self._proposition_connections = False
        self.proposition_legend = None
        super().__init__(*args, **kwargs)
        attrs = ('exclusion_ms', 'exclude_auto', 'exclude_cross')
        self.state_attrs += attrs
        self.local_state_attrs += attrs
        self.state_attrs += ('show_full', 'deduplicate_full_acg')
        self.local_state_attrs += ('show_full', 'deduplicate_full_acg')
        presentation = (
            'grid_mode',
            'sampled_tint',
            'rate_line_width',
            'preference_version',
            'requested_window_size',
        )
        self.state_attrs += presentation
        self.local_state_attrs += presentation
        self._grid_setting_ready = True
        if full_service is not None:
            self.zone_visual = PatchVisual(primitive_type='triangles')
            self.full_visual = PatchVisual(primitive_type='triangles')
            self.canvas.add_visual(self.zone_visual)
            self.canvas.add_visual(self.full_visual)
            # Viewport-space thickness remains constant under pan/zoom. Added
            # after both histogram visuals so the reference remains visible.
            self.rate_visual = PlotAggVisual(line_width=self.rate_line_width)
            self.canvas.add_visual(self.rate_visual)
            full_service.changed.connect(self._full_changed)

    def set_state(self, state):
        state = dict(state)
        # Full ACGs always use raw counts, including previously saved preferences.
        state['deduplicate_full_acg'] = False
        migrating = state.get('preference_version', 0) < self._preference_version
        if migrating:
            # Old defaults selected a nonprepared 0.25-ms grid and deduplicated
            # ACGs. Repair them once; versioned deliberate choices survive.
            if state.get('grid_mode') != 'custom' and state.get('bin_size') == 0.00025:
                state['grid_mode'] = 'prepared'
            state['deduplicate_full_acg'] = False
        if state.get('grid_mode', 'prepared') not in ('prepared', 'legacy', 'custom'):
            state['grid_mode'] = 'legacy'
        tint = state.get('sampled_tint', state.pop('full_brightness', 85))
        try:
            tint = float(tint)
        except (TypeError, ValueError):
            tint = 85
        state['sampled_tint'] = tint if np.isfinite(tint) and 0 <= tint <= 100 else 85
        state.pop('full_brightness', None)
        try:
            width = float(state.get('rate_line_width', 2))
        except (TypeError, ValueError):
            width = 2
        state['rate_line_width'] = width if np.isfinite(width) and 0 < width <= 20 else 2
        state['preference_version'] = self._preference_version
        super().set_state(state)
        self.set_rate_line_width(self.rate_line_width)
        if 'grid_mode' not in state:
            matches = (
                self._prepared_grid
                and self.bin_size == self._prepared_grid['bin_size']
                and self.window_size == self._prepared_grid['window_size']
            )
            self.grid_mode = 'prepared' if 'bin_size' not in state or matches else 'legacy'
        if self.grid_mode == 'prepared' and self._prepared_grid:
            super()._set_bin_window(
                bin_size=self._prepared_grid['bin_size'],
                window_size=self._prepared_grid['window_size'],
            )
            self.requested_window_size = self.window_size
        else:
            self._resolve_crop(state.get('requested_window_size', self.window_size))

    def _set_bin_window(self, bin_size=None, window_size=None):
        if self._grid_setting_ready:
            self.grid_mode = 'custom'
            window_size = self.requested_window_size if window_size is None else window_size
        super()._set_bin_window(bin_size, window_size)
        if self._grid_setting_ready:
            self._resolve_crop(self.window_size)

    def _resolve_crop(self, requested_window):
        """Use one effective grid for lookup, sampled fallback and rendering."""
        from .correlogram_projection import resolve_correlogram_crop

        self.requested_window_size = requested_window
        self.window_size = requested_window
        if self._prepared_grid:
            stored = CorrelogramGrid(
                **{k: self._prepared_grid[k] for k in ('sample_rate', 'bin_size', 'window_size')}
            )
            requested = CorrelogramGrid(self.sample_rate, self.bin_size, requested_window)
            effective = resolve_correlogram_crop(stored, requested)
            if effective is not None:
                self.window_size = effective.window_size
        self.update_status()

    def set_bin(self, bin_size):
        """Set bin width in decimal milliseconds."""
        self._set_bin_window(bin_size=float(Decimal(str(bin_size)) / 1000))
        self.plot()

    def set_window(self, window_size):
        """Set window width in decimal milliseconds."""
        self._set_bin_window(window_size=float(Decimal(str(window_size)) / 1000))
        self.plot()

    def use_prepared_grid(self):
        """Use the attached grid without scheduling a mismatched full-source computation."""
        controller = getattr(self.full_service, 'controller', None)
        if controller is not None:
            from .correlogram_store import read_prepared_grid

            self._prepared_grid = read_prepared_grid(controller.dir_path, hint_only=True)
        if self._prepared_grid:
            self.grid_mode = 'prepared'
            super()._set_bin_window(
                bin_size=self._prepared_grid['bin_size'],
                window_size=self._prepared_grid['window_size'],
            )
            self.requested_window_size = self.window_size
            if self.cluster_ids:
                self.plot()

    def _histogram_color(self, bunch):
        color = np.array(bunch.base_color, dtype=float, copy=True)
        diagonal = bunch.pair_index[0] == bunch.pair_index[1]
        if self.full_service is not None and not diagonal:
            color[:3] = 1
        if not bunch.full and not diagonal:  # sampled tint: CCGs only; ACGs keep their unit colour
            strength = self.sampled_tint / 100
            color[:3] = (1 - strength) * color[:3] + strength * np.asarray(
                self._sampled_tint_color
            )
        return color

    def set_sampled_tint(self, percent):
        """Blend sampled histograms toward pale blue by zero to 100 percent."""
        percent = float(percent)
        if not np.isfinite(percent) or not 0 <= percent <= 100:
            raise ValueError('Tint must be between zero and 100 percent.')
        self.sampled_tint = percent
        # Only color uploads: positions, counts, normalization and labels survive.
        for bunch in self._legacy_color_batch + self._centered_batch:
            bunch.color = self._histogram_color(bunch)
        if self._legacy_color_batch:
            colors = np.asarray([b.color for b in self._legacy_color_batch], dtype=np.float32)
            self.correlogram_visual.program['u_color'] = colors[None, ...]
        if self._centered_batch:
            colors = np.repeat(
                np.asarray([b.color for b in self._centered_batch], dtype=np.float32),
                [6 * len(b.correlogram) for b in self._centered_batch],
                axis=0,
            )
            self.full_visual.set_color(colors)
        self.canvas.update()

    def set_rate_line_width(self, pixels):
        """Set the chance/reference line width in screen pixels (up to 20)."""
        pixels = float(pixels)
        if not np.isfinite(pixels) or not 0 < pixels <= 20:
            raise ValueError('Rate line width must be positive and at most 20 pixels.')
        self.rate_line_width = pixels
        if hasattr(self, 'rate_visual'):
            self.rate_visual.line_width = pixels
            if self.rate_visual.n_vertices:
                self.rate_visual.program['u_linewidth'] = pixels
            self.canvas.update()

    def _full_result_signature(self):
        """Only authenticated immutable full receipts can suppress a duplicate draw."""
        if self.full_service is None or not self.show_full or not self.cluster_ids:
            return None
        generation = getattr(self.full_service, '_generation', None)
        if generation is None:
            return None
        keys = []
        for i, a in enumerate(self.cluster_ids):
            for b in self.cluster_ids[i:]:
                result = self.full_service.results.get(
                    (a, b), self.full_service.results.get((b, a), {})
                )
                counts = result.get('counts')
                if (
                    result.get('status') != 'full'
                    or not result.get('evidence_key')
                    or not result.get('artifact_stamp')
                    or not isinstance(counts, np.ndarray)
                    or counts.flags.writeable
                ):
                    return None
                keys.append(
                    (result['evidence_key'], result['artifact_stamp'], result.get('firing_rate'))
                )
        return generation, tuple(self.cluster_ids), tuple(keys)

    def _full_changed(self):
        if self._full_enabled and self.cluster_ids:
            signature = self._full_result_signature()
            if signature is not None and signature == self._plotted_full_signature:
                self.update_status()
            else:
                self.plot()

    def _request_full(self):
        if self.full_service is not None:
            self.full_service.request(
                self.cluster_ids,
                bin_size=self.bin_size,
                window_size=self.window_size,
                dedup=False,
                enabled=self.show_full and self._full_enabled,
                prefetch_enabled=self.show_full,
                exclusion_ms=self.exclusion_ms,
                exclude_auto=self.exclude_auto,
                exclude_cross=self.exclude_cross,
                allow_incompatible=self.grid_mode == 'custom',
            )

    def toggle_full_recording(self, checked):
        """Compare full-recording evidence with sampled windows on the same grid."""
        self.show_full = bool(checked)
        self._request_full()
        if self.cluster_ids:
            self.plot()

    def get_clusters_data(self, load_all=None):
        self._request_full()
        bunches = super().get_clusters_data(load_all)
        grid = CorrelogramGrid(self.sample_rate, self.bin_size, self.window_size)
        weights = grid.display_weights()
        self._cell_states = {}
        for bunch in bunches:
            i, j = bunch.pair_index
            a, b = self.cluster_ids[i], self.cluster_ids[j]
            results = self.full_service.results if self.full_service and self.show_full else {}
            result = results.get((a, b), results.get((b, a), {}))
            state = result.get(
                'status', 'computing' if self.show_full and self.full_service else 'sampled'
            )
            bunch.full = (
                state == 'full'
                and len(result['counts']) == grid.n_bins
                and result.get('grid', grid.binding) == grid.binding
            )
            if bunch.full:
                value = result['counts']
                if (a, b) not in results:
                    value = value[::-1]
                bunch.correlogram = value
                bunch.firing_rate = result.get('firing_rate')
                bunch.data_bounds = (
                    -self.window_size / 2,
                    0,
                    self.window_size / 2,
                    max(1, float(value.max())),
                )
            bunch.centered = len(bunch.correlogram) == grid.n_bins
            if bunch.centered:
                bunch.correlogram = bunch.correlogram.astype(float) * weights
                bunch.data_bounds = (
                    -self.window_size / 2,
                    0,
                    self.window_size / 2,
                    max(1, float(bunch.correlogram.max()), bunch.firing_rate or 0),
                )
            bunch.base_color = bunch.color
            if self.full_service is not None and i != j:
                bunch.base_color = (1.0, 1.0, 1.0, bunch.color[3])
            bunch.color = self._histogram_color(bunch)
            bunch.scope = (
                'F raw'
                if bunch.full
                else ('S sampled / ' + state if state != 'sampled' else 'S sampled')
            )
            self._cell_states[a, b] = bunch.scope
            # Histogram-only bounds, after lattice weighting; the reference
            # never flattens the bars, even when every count is zero.
            peak = float(np.max(bunch.correlogram)) if len(bunch.correlogram) else 0.0
            top = peak if peak > 0 else 1.0
            bunch.data_bounds = (*bunch.data_bounds[:3], top)
        if self.uniform_normalization and bunches:
            maximum = max(b.data_bounds[3] for b in bunches)
            for b in bunches:
                b.data_bounds = (*b.data_bounds[:3], maximum)
        return bunches

    RATE_COLOR = (0.25, 0.25, 0.25, 1.0)
    RATE_OFF_SCALE_COLOR = (0.7, 0.7, 0.7, 1.0)

    def _rate_line(self, bunch, x0, x1):
        """Draw one rate line in front of the histograms.

        A rate above the cell's y range is drawn at the top of the cell in light grey.
        """
        if bunch.firing_rate is None:
            return
        top = bunch.data_bounds[3]
        off_scale = bunch.firing_rate > top
        y = top if off_scale else bunch.firing_rate
        self.rate_visual.add_batch_data(
            x=np.array([[x0, x1]], dtype=np.float64),
            y=np.array([[y, y]], dtype=np.float64),
            color=self.RATE_OFF_SCALE_COLOR if off_scale else self.RATE_COLOR,
            data_bounds=bunch.data_bounds,
            box_index=bunch.pair_index,
        )

    def _plot_pair(self, bunch):
        if not getattr(bunch, 'centered', False) or self.full_service is None:
            self._legacy_color_batch.append(bunch)
            if self.full_service is None:
                super()._plot_pair(bunch)
                return
            rate, bunch.firing_rate = bunch.firing_rate, None
            try:
                super()._plot_pair(bunch)  # histogram and refractory lines, without the rate line
            finally:
                bunch.firing_rate = rate
            self._rate_line(bunch, 0, bunch.data_bounds[2])
        else:
            # Keep cell-sized metadata until one bulk upload; do not expand plot
            # bounds and colors through the generic per-vertex batch accumulator.
            self._centered_batch.append(bunch)
            self._rate_line(bunch, -self.window_size / 2, self.window_size / 2)

    def _upload_centered(self):
        """Normalize once per bin and upload through the existing patch visual.

        Only static x coordinates and subplot indices survive the next frame.
        Fresh positions/colors prevent queued GL uploads from sharing mutable
        scientific buffers. One layout entry bounds retained cache memory.
        """
        bunches = self._centered_batch
        if not bunches:
            self.full_visual.n_vertices = 0
            self._centered_layout = None
            return
        bins = len(bunches[0].correlogram)
        pairs = tuple(b.pair_index for b in bunches)
        key = self.bin_size, self.window_size, bins, pairs
        if self._centered_layout is None or self._centered_layout[0] != key:
            centers = (np.arange(bins) - bins // 2) * self.bin_size
            edges = np.clip(
                np.r_[
                    -self.window_size / 2, (centers[:-1] + centers[1:]) / 2, self.window_size / 2
                ],
                -self.window_size / 2,
                self.window_size / 2,
            )
            # Same arithmetic/order as Range's physical-to-NDC transform.
            edges = (edges + self.window_size / 2) * (2 / self.window_size) - 1
            x = np.stack(
                (edges[:-1], edges[1:], edges[1:], edges[:-1], edges[1:], edges[:-1]), axis=1
            ).astype(np.float32)
            boxes = np.repeat(np.asarray(pairs, dtype=np.float32), 6 * bins, axis=0)
            x.flags.writeable = boxes.flags.writeable = False
            self._centered_layout = key, x, boxes
        _, x, boxes = self._centered_layout
        counts = np.asarray([b.correlogram for b in bunches])
        maximum = np.asarray([b.data_bounds[3] for b in bunches])[:, None]
        height = counts * (2 / maximum) - 1
        positions = np.empty((len(bunches), bins, 6, 2), dtype=np.float32)
        positions[..., 0] = x
        positions[..., 1] = -1
        for vertex in (2, 4, 5):
            positions[:, :, vertex, 1] = height
        colors = np.repeat(
            np.asarray([b.color for b in bunches], dtype=np.float32), 6 * bins, axis=0
        )
        self.canvas.update_visual(
            self.full_visual, pos=positions.reshape(-1, 2), color=colors, box_index=boxes
        )

    def plot(self, **kwargs):
        self._request_full()
        if (
            self.show_full
            and self._full_enabled
            and getattr(self.full_service, 'fast_pending', False)
        ):
            # Keep the entire committed frame, including its labels and grid.
            # Requested IDs/policies may change while this frame remains visible.
            self._frame_pending = True
            self.update_status()
            return
        # Fetch both scientific data and labels before mutating visible layout.
        # Failure keeps the old frame noninteractive and honestly labelled.
        self._frame_pending = True
        old_states = self._cell_states
        try:
            # Only interactive frames defer sampled counts; direct data calls
            # remain synchronous for scripts and plugins.
            self._sampled_deferrable = True
            try:
                bunches = self.get_clusters_data()
            finally:
                self._sampled_deferrable = False
            states = self._cell_states
            self._refresh_proposition_annotations(update_legend=False)
        except _SampledPendingError:
            # Delivery replots on the GUI thread; meanwhile the committed frame
            # stays visible and noninteractive, as for a pending full result.
            self._cell_states = old_states
            self.update_status()
            return
        except Exception:
            self._cell_states = old_states
            self.update_status()
            raise
        self._cell_states = old_states
        self._building_frame = True
        try:
            self._commit_frame(bunches)
        finally:
            self._building_frame = False
        self._cell_states = states
        self._frame_pending = False
        self.displayed_cluster_ids = tuple(self.cluster_ids)
        self._displayed_annotations = self._proposition_labels
        self._displayed_status = self.status
        self._proposition_labels_pending = False
        self._update_proposition_legend()
        self.canvas.update()
        self.update_status()

    def _commit_frame(self, bunches):
        """Upload a validated frame on the GUI thread without yielding."""
        self._legacy_color_batch = []
        if self.full_service is not None:
            self.zone_visual.reset_batch()
            self.full_visual.reset_batch()
            self.rate_visual.reset_batch()
            self._centered_batch = []
        self._update_display_scale()
        self.canvas.grid.shape = (len(self.cluster_ids), len(self.cluster_ids))
        for visual in (self.correlogram_visual, self.line_visual, self.text_visual):
            visual.reset_batch()
        for bunch in bunches:
            self._plot_pair(bunch)
        self._plot_labels(refresh=False)
        for visual in (self.correlogram_visual, self.line_visual, self.text_visual):
            self.canvas.update_visual(visual)
        if self.full_service is not None:
            # An empty batch otherwise leaves a previous sampled chance line or
            # legacy histogram visible over the new full/centered frame.
            for visual in (self.correlogram_visual, self.line_visual):
                if not visual._acc.items:
                    visual.n_vertices = 0
            self._upload_centered()
            if self.rate_visual._acc.items.get('y'):
                self.canvas.update_visual(self.rate_visual)
            else:
                self.rate_visual.n_vertices = 0
            self._plotted_full_signature = (
                self._full_result_signature()
                if len(self._centered_batch) == len(self.cluster_ids) ** 2
                and all(b.full for b in self._centered_batch)
                else None
            )

    def on_select(self, cluster_ids=None, **kwargs):
        if cluster_ids:
            return super().on_select(cluster_ids, **kwargs)
        # An explicit empty selection must not retain an interactive old frame.
        self.cluster_ids = []
        self._cancel_sampled()
        self._request_full()
        visuals = [self.correlogram_visual, self.line_visual, self.text_visual]
        if self.full_service is not None:
            visuals += [self.zone_visual, self.full_visual, self.rate_visual]
        for visual in visuals:
            visual.n_vertices = 0
        self._legacy_color_batch = []
        self._centered_batch = []
        self.displayed_cluster_ids = ()
        self._frame_pending = False
        self._displayed_annotations = None
        self._cell_states = {}
        self._plotted_full_signature = None
        self.canvas.update()
        self.update_status()

    def on_select_threaded(self, sender, cluster_ids, gui=None, **kwargs):
        # Base view selection hooks can outlive an accepted GUI close. Its
        # normal empty-selection path returns early; our clearing path must not
        # touch a Qt canvas that the closed window has already destroyed.
        if self._closed or getattr(gui or getattr(self, 'gui', None), '_closed', False):
            return
        if (
            not cluster_ids
            and self.auto_update
            and not self._closed
            and sender.__class__.__name__ not in ('ClusterView', 'SimilarityView')
        ):
            self._pending_selection = None
            # A later "Set max units shown" must not redraw the cleared units.
            self._forget_full_selection()
            return self.on_select([])
        return super().on_select_threaded(sender, cluster_ids, gui=gui, **kwargs)

    def on_mouse_release(self, e):
        # An old visible cell must never transfer a newly requested unit.
        if not self._frame_pending:
            return super().on_mouse_release(e)

    def _update_display_scale(self, *args, **kwargs):
        scale = super()._update_display_scale(*args, **kwargs)
        if hasattr(self, 'zone_visual'):
            for visual in (self.zone_visual, self.full_visual, self.rate_visual):
                visual.program['u_display_scale'] = scale
        return scale

    def on_key_press(self, e):
        # Native window focus may leave QWidget focus in a different dock, so
        # Qt cannot activate WidgetWithChildrenShortcut actions. Handle only
        # keys delivered to this focused native canvas; Qt-consumed shortcuts
        # never reach this callback.
        if (
            isinstance(self.canvas, QWidget)
            or QApplication.focusWindow() != self.canvas
            or not hasattr(self, 'actions')
            or e.key is None
        ):
            return
        modifiers = ['Ctrl' if name == 'Control' else name for name in e.modifiers]
        sequence = QKeySequence('+'.join([*modifiers, e.key]))
        for name in ('toggle_auto_exclusion', 'toggle_cross_exclusion'):
            action = self.actions.get(name)
            if action is not None and action.isEnabled() and sequence in action.shortcuts():
                action.trigger()
                return

    def _refresh_proposition_annotations(self, update_legend=True):
        catalog, active_keys, visible_keys = (
            self.proposition_context()
            if self.proposition_context is not None
            else (None, (), None)
        )
        workspace = tuple(active_keys)
        color_keys = (
            self._proposition_color_keys if workspace == self._proposition_workspace else ()
        )
        labels = project_proposition_labels(catalog, self.cluster_ids, workspace, color_keys)
        visible = None if visible_keys is None else set(visible_keys)
        self._proposition_workspace = workspace
        self._proposition_labels = labels
        self._proposition_color_keys = labels.color_keys
        self._proposition_visible_keys = visible
        if update_legend:
            self._update_proposition_legend()

    def _update_proposition_legend(self):
        legend = self.proposition_legend
        if legend is None:
            return
        groups = self._proposition_labels.groups
        # Pending SLAY groups keep their colors on their IDs; with curator
        # colors, the other IDs show the curator's label (white or grey).
        curator = self._curator_colors_enabled
        items, details = (
            [],
            ['SLAY source membership; pending now, not a guarantee of future review.'],
        )
        for group in groups:
            rgb = ','.join(str(round(component * 255)) for component in group.color[:3])
            suffix = ' (active)' if group.active else ''
            if len(items) < 4:
                items.append(f'<span style="color:rgb({rgb})">{group.display_id}{suffix}</span>')
            hidden = (
                self._proposition_visible_keys is not None
                and group.key not in self._proposition_visible_keys
            )
            units = [
                str(unit)
                for unit, annotation in self._proposition_labels.annotations.items()
                if group in annotation.groups
            ]
            details.append(
                f'{group.display_id}: pending{suffix}'
                f'{"; hidden by proposition filter" if hidden else ""}; displayed IDs: '
                + ', '.join(units)
            )
        if len(groups) > 4:
            items.append(f'+{len(groups) - 4} groups (details)')
        overlapping = [
            annotation
            for annotation in self._proposition_labels.annotations.values()
            if len(annotation.groups) > 1
        ]
        if overlapping:
            items.append('* multiple groups')
            details.append(
                'Overlapping IDs use their first listed color (active groups first); '
                '* retains all groups.'
            )
            details.extend(
                f'{annotation.text}: ' + ', '.join(group.display_id for group in annotation.groups)
                for annotation in overlapping
            )
        if curator:
            legend.setText(
                'SLAY IDs: '
                + ' · '.join(items)
                + ' — other IDs: your label (white: not labelled or good; grey: MUA/noise)'
            )
            details.append(
                'IDs in a pending SLAY group take its color, even when labelled MUA or noise. '
                'Other IDs show your own label: white if not labelled yet (or good), grey if '
                'labelled MUA or noise.'
            )
        else:
            legend.setText('SLAY IDs: ' + ' · '.join(items))
            details.append('White IDs have no current pending source-proposition membership.')
        legend.setToolTip('\n'.join(details))
        legend.setVisible(bool(groups))

    # Curator-rejected units outside pending proposition groups: greys darker
    # than the Cluster View's row shades, so MUA stands out from white IDs.
    _CURATOR_GROUP_LABEL_COLORS = {
        'mua': (0x80 / 255, 0x80 / 255, 0x80 / 255, 1.0),  # 50% of white
        'noise': (0x59 / 255, 0x59 / 255, 0x59 / 255, 1.0),  # 35% of white
    }

    # Optional ``cluster_id -> group`` callable (the bounded GUI sets it to the
    # Supervisor's cluster metadata). When set, edge IDs outside every pending
    # proposition group show the curator's own labels; pending group members
    # keep their proposition colors.
    cluster_group = None

    @property
    def _curator_colors_enabled(self):
        return callable(self.cluster_group)

    def _curator_label_colors(self, cluster_ids):
        """Return the edge-ID color of every unit from the curator's label.

        With a ``cluster_group`` provider, IDs labelled MUA or noise are grey and
        all others (not labelled yet, or good) are white. ``_plot_labels`` uses
        these only for IDs outside every pending proposition group, whose colors
        take precedence. Without a provider, the mapping is empty and IDs keep
        their proposition colors. Lookups are O(displayed labels): no table or
        spike data is read.
        """
        provider = self.cluster_group
        if not callable(provider):
            return {}
        return {
            cluster_id: self._CURATOR_GROUP_LABEL_COLORS.get(provider(cluster_id), WHITE)
            for cluster_id in cluster_ids
        }

    def _plot_labels(self, refresh=True):
        if refresh:
            self._refresh_proposition_annotations()
        self._update_display_scale()
        n = len(self.cluster_ids)
        curator_colors = self._curator_label_colors(self.cluster_ids)
        for k, cluster_id in enumerate(self.cluster_ids):
            annotation = self._proposition_labels.annotations[cluster_id]
            # A pending SLAY group's color takes precedence over the curator's grey.
            color = (
                annotation.color
                if annotation.groups
                else curator_colors.get(cluster_id, annotation.color)
            )
            for pos, anchor, box_index in (
                ([-1, 0], [-1, 0], (k, 0)),
                ([0, -1], [0, -1], (n - 1, k)),
            ):
                self.text_visual.add_batch_data(
                    pos=pos,
                    text=annotation.text,
                    color=color,
                    anchor=anchor,
                    data_bounds=None,
                    box_index=box_index,
                )

    def _display_scale_for_size(self, width, height):
        displayed = bool(self.displayed_cluster_ids) and not self._building_frame
        ids = self.displayed_cluster_ids if displayed else self.cluster_ids
        requested = self.cluster_ids
        # The base method sizes its gutter from cluster_ids. During a pending
        # replacement, resize must still respect the labels actually on screen.
        try:
            self.cluster_ids = ids
            sx, sy = super()._display_scale_for_size(width, height)
        finally:
            self.cluster_ids = requested
        labels = self._displayed_annotations if displayed else self._proposition_labels
        annotations = labels.annotations
        max_chars = max((len(str(unit)) for unit in ids), default=1)
        label_chars = max((len(item.text) for item in annotations.values()), default=max_chars)
        glyph_width = self.text_visual._tex.shape[1] // 16 * self.text_visual.font_size / 12
        return max(0.5, sx - 2 * max(0, label_chars - max_chars) * glyph_width / max(width, 1)), sy

    def refresh_proposition_labels(self):
        """Refresh only label buffers after catalog/review changes, never pair counts."""
        if self._closed:
            return
        if self._frame_pending:
            self._proposition_labels_pending = True
            return
        self._refresh_proposition_annotations()
        if not self.cluster_ids or not self._dock_visible:
            self._proposition_labels_pending = bool(self.cluster_ids)
            return
        self._proposition_labels_pending = False
        self.text_visual.reset_batch()
        self._building_frame = True
        try:
            self._plot_labels(refresh=False)
        finally:
            self._building_frame = False
        self.canvas.update_visual(self.text_visual)
        self._displayed_annotations = self._proposition_labels
        self.canvas.update()

    def _on_proposition_visibility_changed(self, visible):
        if visible and self._proposition_labels_pending:
            self.refresh_proposition_labels()

    def _on_proposition_close(self, sender, gui):
        self._cleanup_proposition_labels()

    def _on_proposition_gui_closed(self, sender):
        self._cleanup_proposition_labels()

    def _cleanup_proposition_labels(self):
        if not self._proposition_connections:
            return
        self._proposition_connections = False
        self.dock.visibilityChanged.disconnect(self._on_proposition_visibility_changed)
        unconnect(self._on_proposition_close, self._on_proposition_gui_closed)

    @property
    def exclusion_ms(self):
        return self._exclusion_ms

    @exclusion_ms.setter
    def exclusion_ms(self, value):
        value = float(value)
        if not np.isfinite(value) or value < 0:
            raise ValueError('Exclusion half-width must be finite and nonnegative.')
        self._exclusion_ms = value

    @property
    def status(self):
        if self._frame_pending and self.displayed_cluster_ids:
            return 'Updating; showing previous frame | ' + self._displayed_status
        status = super().status
        if self.window_size != self.requested_window_size:
            status += f'; cropped from requested {1000 * self.requested_window_size:g} ms'
        if self.full_service is not None:
            full = sum(s.startswith('F') for s in self._cell_states.values())
            status = (
                f'Full {full}/{len(self._cell_states)}; pale blue=sampled, normal=full; '
                f'normalized pair counts; {self.grid_mode} grid | {self.full_service.message} | {status}'
            )
        if self.exclusion_correlograms is not None:
            enabled = [
                name
                for name, value in (('auto', self.exclude_auto), ('cross', self.exclude_cross))
                if value
            ]
            if enabled:
                # Dock status text is elided in the middle. Keep every active
                # switch and the width in the visible prefix.
                status = f'EXCL {"+".join(enabled)} ±{self.exclusion_ms:g} ms | {status}'
        return status

    def _get_correlograms_data(self):
        if self.full_service is not None and self.show_full and self.cluster_ids:
            grid = CorrelogramGrid(self.sample_rate, self.bin_size, self.window_size)
            rows = []
            for a in self.cluster_ids:
                row = []
                for b in self.cluster_ids:
                    result = self.full_service.results.get((a, b))
                    reverse = result is None
                    if reverse:
                        result = self.full_service.results.get((b, a))
                    if result is None or result.get('status') != 'full':
                        break
                    value = result['counts']
                    if (
                        len(value) != grid.n_bins
                        or result.get('grid', grid.binding) != grid.binding
                    ):
                        break
                    row.append(value[::-1] if reverse else value)
                if len(row) != len(self.cluster_ids):
                    break
                rows.append(row)
            if len(rows) == len(self.cluster_ids):
                return np.asarray(rows), None
        # Progress and full-cell deliveries must not repeat the expensive
        # sampled provider for an unchanged membership/configuration.
        controller = getattr(self.full_service, 'controller', None)
        session = getattr(controller, 'bounded_session', None)
        key = None
        if session is not None:
            from .source import hash_json

            key = hash_json(
                [
                    session.membership_snapshot(self.cluster_ids),
                    list(self.cluster_ids),
                    self.bin_size,
                    self.window_size,
                    self.exclusion_ms,
                    self.exclude_auto,
                    self.exclude_cross,
                ]
            )
        if key is not None and self._sampled_data_cache is not None:
            if self._sampled_data_cache[0] == key:
                return self._sampled_data_cache[1]
        if key is not None and self._sampled_failure is not None:
            failed, self._sampled_failure = self._sampled_failure, None
            if failed[0] == key:
                raise failed[1]
        if key is not None and self._submit_sampled(key):
            raise _SampledPendingError()
        if self.exclusion_correlograms is not None:
            data = self.exclusion_correlograms(
                self.cluster_ids,
                self.bin_size,
                self.window_size,
                exclusion_ms=self.exclusion_ms,
                exclude_auto=self.exclude_auto,
                exclude_cross=self.exclude_cross,
            )
        else:
            data = self.correlograms(self.cluster_ids, self.bin_size, self.window_size)
        if key is not None:
            size = sum(value.nbytes for value in data if isinstance(value, np.ndarray))
            self._sampled_data_cache = (key, data) if size <= 16 * 1024**2 else None
        return data

    def _submit_sampled(self, key):
        """Start (or keep) the background computation for ``key``; False if synchronous."""
        if self.sampled_async is None or self._closed or not self._sampled_deferrable:
            return False
        runner, factory = self.sampled_async
        if runner.closed:
            return False
        if self._sampled_request is not None and self._sampled_request[0] == key:
            return True  # Already computing exactly this frame.
        job, current = factory(
            list(self.cluster_ids),
            self.bin_size,
            self.window_size,
            exclusion_ms=self.exclusion_ms,
            exclude_auto=self.exclude_auto,
            exclude_cross=self.exclude_cross,
        )
        self._sampled_request = (key, current)
        runner.submit(key, job, self._sampled_delivered)
        return True

    def _cancel_sampled(self):
        if self._sampled_request is not None and self.sampled_async is not None:
            self.sampled_async[0].cancel()
        self._sampled_request = None

    def _sampled_delivered(self, key, data, error):
        """GUI thread: accept only the latest request, on unchanged memberships."""
        request = self._sampled_request
        if request is None or request[0] != key:
            return
        self._sampled_request = None
        if self._closed:
            return
        if not request[1]():
            # Memberships changed after capture: never draw counts for old rows.
            if self.cluster_ids:
                self.plot()
            return
        if error is not None:
            # Raised by the next plot on the GUI thread, as a synchronous
            # provider failure would be: the old frame remains, honestly labelled.
            self._sampled_failure = (key, error)
        else:
            # One displayed entry is retained regardless of size: the frame
            # holds these arrays anyway, and progress replots must not recompute.
            self._sampled_data_cache = (key, data)
        if self.cluster_ids:
            try:
                self.plot()
            except Exception as e:
                logger.warning('Sampled correlograms failed: %s', e)

    def _update_exclusion(self):
        if hasattr(self, 'actions'):
            for name, checked in (
                ('toggle_auto_exclusion', self.exclude_auto),
                ('toggle_cross_exclusion', self.exclude_cross),
            ):
                action = self.actions.get(name)
                if action is not None:
                    action.setChecked(checked)
        self.update_status()
        if self.cluster_ids:
            self.plot()

    def set_exclusion_zone(self, value):
        """Set the near-zero pair exclusion half-width in milliseconds.

        Zero excludes exact-time pairs when the corresponding switch is enabled.
        Only displayed pair counts change; spike trains and assignments are retained.
        """
        self.exclusion_ms = value
        self._update_exclusion()

    def toggle_auto_exclusion(self, checked):
        """Exclude near-zero pairs from autocorrelograms (sampled or full)."""
        self.exclude_auto = bool(checked)
        self._update_exclusion()

    def toggle_cross_exclusion(self, checked):
        """Exclude near-zero pairs from cross-correlograms (sampled or full)."""
        self.exclude_cross = bool(checked)
        self._update_exclusion()

    def attach(self, gui):
        super().attach(gui)
        if self.full_service is not None:
            self.actions.add(self.toggle_full_recording, checkable=True, checked=self.show_full)
            self.actions.add(self.use_prepared_grid)
            self.actions.add(self.set_sampled_tint, prompt=True)
            self.actions.add(
                self.set_rate_line_width,
                prompt=True,
                prompt_default=lambda: self.rate_line_width,
            )
            self.dock.visibilityChanged.connect(self._full_visibility)
            connect(self._close_full, event='close_view', sender=self)
            connect(self._close_full, event='closed', sender=gui)
        if self.proposition_context is not None:
            self.proposition_legend = QLabel()
            self.proposition_legend.setWordWrap(True)
            self.proposition_legend.setTextFormat(Qt.RichText)
            self.proposition_legend.setStyleSheet('color: white; background: black; padding: 2px;')
            self.dock.widget().layout().addWidget(self.proposition_legend)
            self.dock.visibilityChanged.connect(self._on_proposition_visibility_changed)
            connect(self._on_proposition_close, event='close_view', sender=self)
            connect(self._on_proposition_gui_closed, event='closed', sender=gui)
            self._proposition_connections = True
            self._refresh_proposition_annotations()
        if self.exclusion_correlograms is None:
            return
        self.actions.separator()
        self.actions.add(
            self.set_exclusion_zone,
            prompt=True,
            prompt_default=lambda: self.exclusion_ms,
        )
        self.actions.add(self.toggle_auto_exclusion, checkable=True, checked=self.exclude_auto)
        self.actions.add(self.toggle_cross_exclusion, checkable=True, checked=self.exclude_cross)
        # Other view shortcuts are window-wide. Scope these two to this dock so
        # typing in a table/filter cannot silently change the displayed counts.
        self.dock._widget.setFocusPolicy(Qt.StrongFocus)
        if isinstance(self.canvas, QWidget):
            # The QWidget canvas backend otherwise inherits NoFocus. Give a
            # clicked canvas the same dock-scoped keyboard behavior as native GL.
            self.canvas.setFocusPolicy(Qt.StrongFocus)
        for name in ('toggle_auto_exclusion', 'toggle_cross_exclusion'):
            action = self.actions.get(name)
            gui.removeAction(action)
            self.dock.addAction(action)
            action.setShortcutContext(Qt.WidgetWithChildrenShortcut)
        self.update_status()

    def _full_visibility(self, visible):
        self._full_enabled = visible
        self._request_full()
        if visible and self.cluster_ids:
            self.plot()

    def _close_full(self, *args):
        self._cancel_sampled()
        self._full_enabled = False
        if self.full_service:
            self.full_service.close()
        unconnect(self._close_full)


class EvidenceAmplitudeView(AmplitudeView):
    """Sampled source amplitudes with a full-recording clock or local window."""

    def __init__(self, *args, **kwargs):
        self._amplitude_scope = 'overview'
        super().__init__(*args, **kwargs)
        self.state_attrs += ('amplitude_scope',)

    @property
    def amplitude_scope(self):
        return self._amplitude_scope

    @amplitude_scope.setter
    def amplitude_scope(self, scope):
        if scope not in ('overview', 'window'):
            raise ValueError('Amplitude scope must be overview or window.')
        self.clear_amplitude_split_threshold()
        self._amplitude_scope = scope
        if hasattr(self, '_controller'):
            self._controller._update_amplitude_scope(self)

    def toggle_amplitude_scope(self):
        """Toggle the full recording overview and current evidence window."""
        self.amplitude_scope = 'window' if self.amplitude_scope == 'overview' else 'overview'

    def on_request_split(self, sender=None):
        # Bounded commits consume a semantic predicate, never sampled row IDs.
        return np.array([], dtype=np.int64)

    window_caption = 'Recording time unavailable'

    def set_window_context(self, index, start_seconds, end_seconds):
        self.window_caption = (
            f'Evidence window {index} | Recording time: {start_seconds:.3f}–{end_seconds:.3f} s'
        )
        if hasattr(self, 'window_label'):
            self.window_label.setText(self.window_caption)

    def attach(self, gui):
        super().attach(gui)
        self.actions.add(self.toggle_amplitude_scope, show_shortcut=False)
        layout = self.dock.widget().layout()
        self.window_label = QLabel(self.window_caption)
        self.window_label.setWordWrap(True)
        self.time_axis_label = QLabel(
            'Recording time (seconds)'
            if self.amplitude_scope == 'overview'
            else 'Seconds from window start'
        )
        for label in (self.window_label, self.time_axis_label):
            label.setAlignment(Qt.AlignCenter)
            label.setStyleSheet('color: white; background-color: black; padding: 4px;')
        layout.insertWidget(0, self.window_label)
        layout.insertWidget(layout.count() - 1, self.time_axis_label)

    def _get_data_bounds(self, bunchs):
        if not any(len(bunch.amplitudes) for bunch in bunchs):
            return (0, 0, self.duration, 1)
        xmin, ymin, xmax, ymax = super()._get_data_bounds(bunchs)
        if ymin == ymax:
            ymin, ymax = ymin - 0.5, ymax + 0.5
        return xmin, ymin, xmax, ymax
