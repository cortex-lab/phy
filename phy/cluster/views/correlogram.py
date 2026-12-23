"""Correlogram view."""


# -----------------------------------------------------------------------------
# Imports
# -----------------------------------------------------------------------------

import logging
import math

import numpy as np
from phylib.io.array import _clip
from phylib.utils import Bunch, connect, emit, unconnect

from phy.plot.transform import Scale
from phy.plot.visuals import HistogramVisual, LineVisual, TextVisual
from phy.utils.color import _override_hsv, add_alpha, selected_cluster_color

from .base import ManualClusteringView, ScalingMixin

logger = logging.getLogger(__name__)


class _SelectionReplay:
    """Sender redrawing a retained selection with its accepted color slots."""

    def __init__(self, color_indices):
        # Without a mapping, the view keeps positional colors (standalone use).
        if color_indices:
            self.selection_color_indices = color_indices


# -----------------------------------------------------------------------------
# Correlogram view
# -----------------------------------------------------------------------------


class CorrelogramView(ScalingMixin, ManualClusteringView):
    """A view showing the autocorrelogram of the selected clusters, and all cross-correlograms
    of cluster pairs.

    Constructor
    -----------

    correlograms : function
        Maps `(cluster_ids, bin_size, window_size)` to an `(n_clusters, n_clusters, n_bins) array`.

    firing_rate : function
        Maps `(cluster_ids, bin_size)` to an `(n_clusters, n_clusters) array`

    """

    # Do not show too many clusters (default; the menu's "Set max units shown" changes it).
    max_n_clusters = 20
    _max_n_clusters_range = (1, 64)
    defer_hidden_updates = True

    _default_position = 'left'
    cluster_ids = ()

    # Bin size, in seconds.
    bin_size = 1e-3

    # Window size, in seconds.
    window_size = 50e-3

    # Refactory period, in seconds
    refractory_period = 2e-3

    # Whether the normalization is uniform across entire rows or not.
    uniform_normalization = False

    default_shortcuts = {
        'change_window_size': 'ctrl+wheel',
        'change_bin_size': 'alt+wheel',
        'transfer_cluster': 'right click',
    }

    default_snippets = {
        'set_bin': 'cb',
        'set_window': 'cw',
        'set_refractory_period': 'cr',
    }

    def __init__(self, correlograms=None, firing_rate=None, sample_rate=None, **kwargs):
        super().__init__(**kwargs)
        self.state_attrs += (
            'bin_size',
            'window_size',
            'refractory_period',
            'uniform_normalization',
            'max_n_clusters',
        )
        # The last accepted selection before truncation to max_n_clusters, so that
        # a new maximum applies to the units already selected. Only the first
        # ``_max_n_clusters_range[1]`` IDs and the (immutable) color mapping are
        # kept: never the sender, so no Supervisor or dataset is retained.
        self._full_selection = None
        self.local_state_attrs += ('bin_size', 'window_size', 'refractory_period')
        self.canvas.set_layout(layout='grid')

        # Responsive outside gutters show pixel-sized labels without clipping.
        # Mouse hit-testing inverts the same current transform below.
        self._display_scale = Scale((0.9, 0.9), gpu_var='u_display_scale')
        self.canvas.inserter.insert_vert('uniform vec2 u_display_scale;', 'header')
        self.canvas.gpu_transforms.add(self._display_scale)

        assert sample_rate > 0
        self.sample_rate = float(sample_rate)

        # Function clusters => CCGs.
        self.correlograms = correlograms

        # Function clusters => firing rates (same unit as CCG).
        self.firing_rate = firing_rate

        # Set the default bin and window size.
        self._set_bin_window(bin_size=self.bin_size, window_size=self.window_size)

        self.correlogram_visual = HistogramVisual()
        self.canvas.add_visual(self.correlogram_visual)

        self.line_visual = LineVisual()
        self.canvas.add_visual(self.line_visual)

        self.text_visual = TextVisual(color=(1.0, 1.0, 1.0, 1.0))
        self.canvas.add_visual(self.text_visual)
        connect(self._on_canvas_resize, event='resize', sender=self.canvas)

    # -------------------------------------------------------------------------
    # Internal methods
    # -------------------------------------------------------------------------

    def _iter_subplots(self, n_clusters):
        for i in range(n_clusters):
            for j in range(n_clusters):
                yield i, j

    def _display_scale_for_size(self, width, height):
        """Return independent plot scales leaving enough room for current labels."""
        width, height = max(int(width), 1), max(int(height), 1)
        tex = self.text_visual._tex
        glyph_width = tex.shape[1] // 16 * self.text_visual.font_size / 12
        glyph_height = tex.shape[0] // 6 * self.text_visual.font_size / 12
        max_chars = max((len(str(cluster_id)) for cluster_id in self.cluster_ids), default=1)
        # A Scale maps each outer edge inward by half of ``1 - scale``.
        # Keep a small pixel gap between the labels and the first/bottom cells.
        horizontal_gutter = max_chars * glyph_width + 4
        vertical_gutter = glyph_height + 4
        sx = np.clip(1 - 2 * horizontal_gutter / width, 0.5, 0.98)
        sy = np.clip(1 - 2 * vertical_gutter / height, 0.5, 0.98)
        return float(sx), float(sy)

    def _update_display_scale(self, width=None, height=None):
        width, height = (width, height) if width is not None else self.canvas.get_size()
        scale = self._display_scale_for_size(width, height)
        self._display_scale.amount = scale
        for visual in (self.correlogram_visual, self.line_visual, self.text_visual):
            visual.program['u_display_scale'] = scale
        return scale

    def _on_canvas_resize(self, sender, width, height):
        self._update_display_scale(width, height)

    def _get_correlograms_data(self):
        """Return pair counts and an optional baseline in the same count units."""
        ccg = self.correlograms(self.cluster_ids, self.bin_size, self.window_size)
        fr = self.firing_rate(self.cluster_ids, self.bin_size) if self.firing_rate else None
        return ccg, fr

    def get_clusters_data(self, load_all=None):
        ccg, fr = self._get_correlograms_data()
        assert ccg.ndim == 3
        n_bins = ccg.shape[2]
        bunchs = []
        row_colors = {}
        m = max(ccg.max(), fr.max() if fr is not None else 0)
        for i, j in self._iter_subplots(len(self.cluster_ids)):
            b = Bunch()
            b.correlogram = ccg[i, j, :]
            if not self.uniform_normalization:
                # Normalization row per row.
                m = max(ccg[i, j, :].max(), fr[i, j] if fr is not None else 0)
            b.firing_rate = fr[i, j] if fr is not None else None
            b.data_bounds = (0, 0, n_bins, m)
            b.pair_index = i, j
            if i not in row_colors:
                color_index = self.cluster_color_index(self.cluster_ids[i], i)
                color = selected_cluster_color(color_index, 1)
                cross = add_alpha(_override_hsv(color[:3], s=0.1, v=1))
                row_colors[i] = color, cross
            # The color API returns immutable tuples, reusable across the row.
            b.color = row_colors[i][i != j]
            bunchs.append(b)
        return bunchs

    def _plot_pair(self, bunch):
        # Plot the histogram.
        self.correlogram_visual.add_batch_data(
            hist=bunch.correlogram,
            color=bunch.color,
            ylim=bunch.data_bounds[3],
            box_index=bunch.pair_index,
        )

        # Plot the firing rate.
        gray = (0.25, 0.25, 0.25, 1.0)
        if bunch.firing_rate is not None:
            # Line.
            pos = np.array([[0, bunch.firing_rate, bunch.data_bounds[2], bunch.firing_rate]])
            self.line_visual.add_batch_data(
                pos=pos, color=gray, data_bounds=bunch.data_bounds, box_index=bunch.pair_index
            )
            # # Text.
            # self.text_visual.add_batch_data(
            #     pos=[bunch.data_bounds[2], bunch.firing_rate],
            #     text='%.2f' % bunch.firing_rate,
            #     anchor=(-1, 0),
            #     box_index=bunch.pair_index,
            #     data_bounds=bunch.data_bounds,
            # )

        # Refractory period.
        xrp0 = round((self.window_size * 0.5 - self.refractory_period) / self.bin_size)
        xrp1 = round((self.window_size * 0.5 + self.refractory_period) / self.bin_size) + 1
        ylim = bunch.data_bounds[3]
        pos = np.array([[xrp0, 0, xrp0, ylim], [xrp1, 0, xrp1, ylim]])
        self.line_visual.add_batch_data(
            pos=pos, color=gray, data_bounds=bunch.data_bounds, box_index=bunch.pair_index
        )

    def _plot_labels(self):
        n = len(self.cluster_ids)

        # Display the cluster ids in the subplots.
        for k in range(n):
            self.text_visual.add_batch_data(
                pos=[-1, 0],
                text=str(self.cluster_ids[k]),
                anchor=[-1, 0],
                data_bounds=None,
                box_index=(k, 0),
            )
            self.text_visual.add_batch_data(
                pos=[0, -1],
                text=str(self.cluster_ids[k]),
                anchor=[0, -1],
                data_bounds=None,
                box_index=(n - 1, k),
            )

        # # Display the window size in the bottom right subplot.
        # self.text_visual.add_batch_data(
        #     pos=[1, -1],
        #     anchor=[1.25, 1],
        #     text='%.1f ms' % (1000 * .5 * self.window_size),
        #     box_index=(n - 1, n - 1),
        # )

    def plot(self, **kwargs):
        """Update the view with the current cluster selection."""
        self._update_display_scale()
        self.canvas.grid.shape = (len(self.cluster_ids), len(self.cluster_ids))

        bunchs = self.get_clusters_data()

        self.correlogram_visual.reset_batch()
        self.line_visual.reset_batch()
        self.text_visual.reset_batch()

        for bunch in bunchs:
            self._plot_pair(bunch)
        self._plot_labels()

        self.canvas.update_visual(self.correlogram_visual)
        self.canvas.update_visual(self.line_visual)
        self.canvas.update_visual(self.text_visual)

        self.canvas.update()

    # -------------------------------------------------------------------------
    # Public methods
    # -------------------------------------------------------------------------

    def toggle_normalization(self, checked):
        """Change the normalization of the correlograms."""
        self.uniform_normalization = checked
        self.plot()

    def toggle_labels(self, checked):
        """Show or hide all labels."""
        if checked:
            self.text_visual.show()
        else:
            self.text_visual.hide()
        self.canvas.update()

    def on_mouse_release(self, e):
        """Request a row-cluster transfer after a stationary secondary click."""
        if e.modifiers or e.button != 'Right' or not self.cluster_ids:
            return
        press_pos = self.canvas._mouse_press_position
        if press_pos is None or np.linalg.norm(np.asarray(e.pos) - press_pos) > 5:
            return
        ndc = self.canvas.window_to_ndc(e.pos)
        grid_ndc = self._display_scale.inverse().apply(ndc)[0]
        i, j = self.canvas.grid.get_closest_box(grid_ndc)
        emit(
            'request_correlogram_transfer',
            self,
            self.cluster_ids[i],
            self.cluster_ids[j],
        )

    def attach(self, gui):
        """Attach the view to the GUI."""
        super().attach(gui)

        self.actions.add(
            self.set_max_units_shown, prompt=True, prompt_default=lambda: self.max_n_clusters
        )
        self.actions.add(self.toggle_normalization, shortcut='n', checkable=True)
        self.actions.add(self.toggle_labels, checkable=True, checked=True)
        self.actions.separator()
        connect(self._on_close_max_units, event='close_view', sender=self)
        connect(self._on_close_max_units, event='closed', sender=gui)

        self.actions.add(self.set_bin, prompt=True, prompt_default=lambda: self.bin_size * 1000)
        self.actions.add(
            self.set_window, prompt=True, prompt_default=lambda: self.window_size * 1000
        )
        self.actions.add(
            self.set_refractory_period,
            prompt=True,
            prompt_default=lambda: self.refractory_period * 1000,
        )
        self.actions.separator()

    # -------------------------------------------------------------------------
    # Methods for changing the parameters
    # -------------------------------------------------------------------------

    @classmethod
    def _valid_max_units(cls, n):
        """Return `n` as an int within the allowed range, or raise ValueError."""
        lo, hi = cls._max_n_clusters_range
        try:
            value = float(n)
        except (TypeError, ValueError):
            raise ValueError(f'Invalid number of units shown: {n!r}.') from None
        if not math.isfinite(value) or not lo <= round(value) <= hi:
            raise ValueError(f'The number of units shown must be between {lo} and {hi}.')
        return int(round(value))

    def set_state(self, state):
        state = dict(state)
        if 'max_n_clusters' in state:
            try:
                state['max_n_clusters'] = self._valid_max_units(state['max_n_clusters'])
            except ValueError:
                # Keep the default rather than an invalid or legacy persisted value.
                logger.debug('Ignore invalid max_n_clusters %r.', state['max_n_clusters'])
                del state['max_n_clusters']
        super().set_state(state)

    def _forget_full_selection(self, *args):
        """Drop the retained selection (empty selection or closed view)."""
        self._full_selection = None

    def _on_close_max_units(self, *args):
        self._forget_full_selection()
        # Do not let the event registry keep a closed view alive.
        unconnect(self._on_close_max_units)

    def on_select_threaded(self, sender, cluster_ids, gui=None, **kwargs):
        result = super().on_select_threaded(sender, cluster_ids, gui=gui, **kwargs)
        # Record only selections the base view accepted, and never its own replays
        # or deferred flushes (whose IDs are already truncated).
        if (
            sender is not self
            and not isinstance(sender, _SelectionReplay)
            and self.auto_update
            and not self._closed
            and sender.__class__.__name__ not in ('ClusterView', 'SimilarityView')
        ):
            if cluster_ids:
                hi = self._max_n_clusters_range[1]
                self._full_selection = (tuple(cluster_ids[:hi]), dict(kwargs))
            else:
                self._forget_full_selection()
        return result

    def _replay_full_selection(self):
        """Redraw the retained selection with the current maximum."""
        if self._full_selection is None or self._closed or not self.cluster_ids:
            return
        cluster_ids, kwargs = self._full_selection
        cluster_ids = list(cluster_ids[: self.max_n_clusters])
        if list(self.cluster_ids) == cluster_ids:
            return
        # Reuse the color slots of the accepted selection (validated for all of
        # its IDs) without asking the sender, which may have moved on.
        sender = _SelectionReplay(self._cluster_color_index_by_id)
        self.on_select_threaded(sender, cluster_ids, gui=self.gui, **kwargs)

    def set_max_units_shown(self, n):
        """Set the maximum number of selected units shown in the grid (1-64).

        Example: `32`

        """
        self.max_n_clusters = self._valid_max_units(n)
        # Redraw the current selection with the new maximum. A frozen view
        # (auto update off) keeps its units until the next accepted selection;
        # a hidden view defers the redraw until it is shown.
        self._replay_full_selection()

    def _set_bin_window(self, bin_size=None, window_size=None):
        """Set the bin and window sizes (in seconds)."""
        bin_size = bin_size or self.bin_size
        window_size = window_size or self.window_size
        bin_size = _clip(bin_size, 1e-6, 1e3)
        window_size = _clip(window_size, 1e-6, 1e3)
        assert 1e-6 <= bin_size <= 1e3
        assert 1e-6 <= window_size <= 1e3
        assert bin_size < window_size
        self.bin_size = bin_size
        self.window_size = window_size
        self.update_status()

    @property
    def status(self):
        b, w = self.bin_size * 1000, self.window_size * 1000
        return f'{w:.1f} ms ({b:.1f} ms)'

    def set_refractory_period(self, value):
        """Set the refractory period (in milliseconds)."""
        self.refractory_period = _clip(value, 0.1, 100) * 1e-3
        self.plot()

    def set_bin(self, bin_size):
        """Set the correlogram bin size (in milliseconds).

        Example: `1`

        """
        self._set_bin_window(bin_size=bin_size * 1e-3)
        self.plot()

    def set_window(self, window_size):
        """Set the correlogram window size (in milliseconds).

        Example: `100`

        """
        self._set_bin_window(window_size=window_size * 1e-3)
        self.plot()

    def increase(self):
        """Increase the window size."""
        self.set_window(1000 * self.window_size * 1.1)

    def decrease(self):
        """Decrease the window size."""
        self.set_window(1000 * self.window_size / 1.1)

    def on_mouse_wheel(self, e):  # pragma: no cover
        """Change the scaling with the wheel."""
        super().on_mouse_wheel(e)
        if e.modifiers == ('Alt',):
            self._set_bin_window(bin_size=self.bin_size * 1.1**e.delta)
            self.plot()
