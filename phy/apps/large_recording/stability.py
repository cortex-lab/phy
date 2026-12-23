"""Selected-unit full-duration evidence with explicit acquisition exposure."""

from collections import OrderedDict
from sys import getsizeof

import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.layout_engine import LayoutEngine
from phylib.utils import Bunch, connect, unconnect

from phy.cluster.views import ManualClusteringView
from phy.gui.qt import screenshot, screenshot_default_path
from phy.plot.plot import PlotCanvasMpl
from phy.utils.color import selected_cluster_color

from .refractory_service import RefractoryService


class _StabilityCanvas(PlotCanvasMpl):
    # Opt out before even the initial default axis is configured.
    legacy_navigation = False


class _StabilityLayout(LayoutEngine):
    """Measure decorations before rendering, without scheduling another draw."""

    _adjust_compatible = False
    _colorbar_gridspec = False

    def __init__(self, view):
        super().__init__()
        self.view = view

    def execute(self, figure):
        self.view._fit_layout(figure.canvas.get_renderer())


def _gap_hours(common):
    """Unrecorded spans (outside the valid intervals) up to the last edge, in hours."""
    gaps, previous = [], 0
    for start, end in common.intervals:
        if start > previous:
            gaps.append((previous / 3600, start / 3600))
        previous = end
    if previous < common.edges[-1]:
        gaps.append((previous / 3600, common.edges[-1] / 3600))
    return gaps


def _shade(ax, spans, color, alpha):
    """Full-height vertical bands, as one collection rather than one patch per span.

    Draws like one `axvspan` per span: same extents, colour, alpha and z-order,
    and only the x data limits are updated.
    """
    spans = [(start, end) for start, end in spans]
    if not spans:
        return
    verts = [[(x0, 0), (x0, 1), (x1, 1), (x1, 0)] for x0, x1 in spans]
    bands = PolyCollection(verts, transform=ax.get_xaxis_transform(), color=color, alpha=alpha)
    ax.add_collection(bands, autolim=False)
    xs = np.asarray(spans, dtype=float).ravel()
    ax.update_datalim(np.column_stack((xs, np.zeros_like(xs))), updatex=True, updatey=False)
    ax.autoscale_view(scaley=False)


class UnitStabilityView(ManualClusteringView):
    """Compare exact rates and available source trends for selected units."""

    plot_canvas_class = _StabilityCanvas
    # Apply the display limit locally, retaining the full presentation selection.
    max_n_clusters = 0
    defer_hidden_updates = True
    display_limit = 32
    rate_line_width = 0.6
    display_bin_seconds = 0.0
    summary_cache_bytes = 64 * 1024 * 1024
    # A display convention, not a confidence or physiological rate threshold.
    _min_rate_coverage = 0.001
    _default_position = 'right'
    ex_status = 'Full-duration evidence; sampling cannot establish chronic unit identity.'
    _metrics = ('firing_rate', 'amplitude', 'depth', 'refractory')
    # Contamination curve choices: menu text, axis label and title of each.
    _contamination_options = {
        'rp': (
            'RP contamination',
            'RP contamination (%)',
            '≤1 ms; 0.3 ms diagnostic dedup; 6 h windows every 1 h',
        ),
        'jitter': (
            'jitter-adjusted contamination',
            'Jitter-adjusted\ncontamination (%)',
            '0.3–1 ms pairs vs ±20 ms jitter; ▲ above 100%; 6 h windows every 1 h',
        ),
        'both': (
            'RP and jitter-adjusted contamination',
            'Contamination (%)',
            'RP solid, jitter-adjusted dashed (▲ above 100%); 6 h windows every 1 h',
        ),
    }

    def __init__(self, controller):
        super().__init__()
        self.controller = controller
        self.canvas.subplots(4, 1, sharex=True)
        self.show_firing_rate = self.show_amplitude = self.show_depth = True
        self.show_refractory = True
        # Which contamination curve(s) the RP panel plots; one exact job feeds both.
        self.contamination_curves = 'rp'
        self._rp = RefractoryService(controller)
        self._rp.changed.connect(self._update_refractory)
        self._rp_lines = {}
        self._jitter_lines = {}
        self._jitter_markers = {}
        self._rp_reference = None
        self._rp_style = None
        self._rp_note = None
        self._rp_background = None
        self._rp_blit = self.canvas.canvas.supports_blit
        self._rp_draw_connection = self.canvas.canvas.mpl_connect(
            'draw_event', self._capture_refractory_background
        )
        self.state_attrs += tuple(f'show_{metric}' for metric in self._metrics)
        self.state_attrs += ('display_limit', 'rate_line_width', 'contamination_curves')
        self.local_state_attrs += ('display_bin_seconds',)
        self._summary_arrays = {}
        self._selected_summaries = OrderedDict()
        # The drawn notes text, its lines, and the line of each pending unit, so
        # that progress on pending units updates the text without a replot.
        self._pending_notes = None
        self._common_data = None
        self._attaching = False
        self._bounded_membership_dirty = False
        self._bounded_revision = getattr(
            getattr(controller, 'bounded_session', None), 'membership_revision', None
        )
        self._footer = self.canvas.figure.text(0, 0, '', fontsize=8, va='bottom')
        self._home = {}
        self._navigated = False
        self._drag = None
        self._navigation_connections = [
            self.canvas.canvas.mpl_connect(event, handler)
            for event, handler in (
                ('scroll_event', self._scroll),
                ('button_press_event', self._press),
                ('motion_notify_event', self._motion),
                ('button_release_event', self._release),
                ('close_event', self._disconnect_navigation),
            )
        ]
        self.canvas.figure.set_layout_engine(_StabilityLayout(self))

    def _limits(self):
        return {ax: (ax.get_xlim(), ax.get_ylim()) for ax in self.canvas.iter_ax()}

    def _restore_limits(self, limits):
        axes = list(self.canvas.iter_ax())
        axes[0].set_xlim(limits[axes[0]][0])
        for ax in axes:
            ax.set_ylim(limits[ax][1])

    def _navigation_draw(self):
        self._rp_background = None
        self.canvas.canvas.draw_idle()

    def _event_axis(self, event):
        ax = event.inaxes
        return (
            ax
            if not self._closed
            and not event.key
            and ax in self.canvas.axes.flat
            and ax.get_visible()
            and ax.axison
            and event.xdata is not None
            and event.ydata is not None
            else None
        )

    @staticmethod
    def _scaled(limits, anchor, scale):
        return anchor + (np.asarray(limits) - anchor) * scale

    def _scroll(self, event):
        ax = self._event_axis(event)
        if ax is None or not np.isfinite(event.step) or not event.step:
            return
        self._drag = None
        self._navigated = True
        scale = 1.3 ** -np.clip(event.step, -20, 20)
        ax.set_xlim(self._scaled(ax.get_xlim(), event.xdata, scale))
        ax.set_ylim(self._scaled(ax.get_ylim(), event.ydata, scale))
        self._navigation_draw()

    def _press(self, event):
        self._drag = None
        ax = self._event_axis(event)
        if ax is None or event.button not in (1, 3):
            return
        if event.dblclick:
            if self._home:
                ax.set_xlim(self._home[ax][0])
                ax.set_ylim(self._home[ax][1])
                self._navigated = any(
                    other.get_ylim() != self._home[other][1] for other in self.canvas.iter_ax()
                )
                self._navigation_draw()
            return
        self._drag = Bunch(
            ax=ax,
            button=event.button,
            x=event.x,
            y=event.y,
            anchor=(event.xdata, event.ydata),
            limits=(ax.get_xlim(), ax.get_ylim()),
            size=(ax.bbox.width, ax.bbox.height),
        )

    def _motion(self, event):
        drag = self._drag
        if drag is None:
            return
        if self._closed or event.key or not drag.ax.get_visible():
            self._drag = None
            return
        if event.x is None or event.y is None:
            return
        delta = np.array([event.x - drag.x, event.y - drag.y]) / drag.size
        if not np.all(np.isfinite(delta)):
            return
        self._navigated = True
        for index, setter in enumerate((drag.ax.set_xlim, drag.ax.set_ylim)):
            limits = drag.limits[index]
            if drag.button == 1:
                setter(np.asarray(limits) - delta[index] * np.diff(limits)[0])
            else:
                setter(
                    self._scaled(
                        limits, drag.anchor[index], np.exp(np.clip(-2 * delta[index], -20, 20))
                    )
                )
        self._navigation_draw()

    def _release(self, event):
        self._drag = None

    def _disconnect_navigation(self, event=None):
        self._drag = None
        for connection in self._navigation_connections:
            self.canvas.canvas.mpl_disconnect(connection)
        self._navigation_connections.clear()

    _WRAP_CACHE_MAX = 4096

    @staticmethod
    def _font_key(prop):
        """Every font property that affects measurement, as an exact, hashable key."""
        return (
            tuple(prop.get_family()),
            prop.get_slant(),
            prop.get_variant(),
            prop.get_weight(),
            prop.get_stretch(),
            prop.get_size(),
            prop.get_file(),
            prop.get_math_fontfamily(),
        )

    def _wrap_text(self, text, width, renderer):
        """Wrap using font measurements, retaining explicit line breaks.

        The view redraws on every summary update; wrapping is cached per source
        text, exact width and font, for the current renderer only.
        """
        current = text.get_text()
        source = (
            getattr(text, '_stability_source', current)
            if current == getattr(text, '_stability_wrapped', None)
            else current
        )
        text._stability_source = source
        if self.__dict__.get('_wrap_renderer') is not renderer:
            self._wrap_renderer = renderer
            self._wrap_cache = OrderedDict()
        cache = self._wrap_cache
        key = (source, float(width), self._font_key(text.get_fontproperties()))
        wrapped = cache.get(key)
        if wrapped is not None:
            cache.move_to_end(key)
            text._stability_wrapped = wrapped
            text.set_text(wrapped)
            return
        lines = []
        for paragraph in source.split('\n'):
            line = ''
            for word in paragraph.split():
                candidate = f'{line} {word}'.strip()
                measured = renderer.get_text_width_height_descent(
                    candidate, text.get_fontproperties(), ismath=False
                )[0]
                if line and measured > width:
                    lines.append(line)
                    line = word
                else:
                    line = candidate
            lines.append(line)
        text._stability_wrapped = '\n'.join(lines)
        cache[key] = text._stability_wrapped
        while len(cache) > self._WRAP_CACHE_MAX:
            cache.popitem(last=False)
        text.set_text(text._stability_wrapped)

    def _fit_layout(self, renderer):
        """Use physical margins and measured tick/label/title extents on existing axes."""
        figure = self.canvas.figure
        width, height = figure.bbox.size
        pad = renderer.points_to_pixels(4)
        axes = [ax for ax in self.canvas.iter_ax() if ax.get_visible()]
        if not axes or min(width, height) <= 2 * pad:
            return
        self._rp_background = None
        # Re-measure after position changes: tick locators can change with panel size.
        for _ in range(3):
            left = right = pad
            below, above = [], []
            for ax in axes:
                box = ax.bbox
                decorations = [axis.get_tightbbox(renderer) for axis in (ax.xaxis, ax.yaxis)]
                decorations += [ax.title.get_window_extent(renderer)] if ax.get_title() else []
                decorations = [bbox for bbox in decorations if bbox is not None]
                horizontal = decorations[:2]
                left = max([left] + [box.x0 - bbox.x0 + pad for bbox in horizontal])
                right = max([right] + [bbox.x1 - box.x1 + pad for bbox in horizontal])
                below.append(max([pad] + [box.y0 - b.y0 for b in decorations]))
                above.append(max([pad] + [b.y1 - box.y1 for b in decorations]))
            # Keep a usable panel even in a dock smaller than its decorations.
            left = min(left, width * 0.45)
            right = min(right, width * 0.25)
            available_width = max(1, width - left - right)
            for ax in axes:
                self._wrap_text(ax.title, available_width, renderer)
                for text in ax.texts:
                    self._wrap_text(text, available_width * 0.96, renderer)
            self._wrap_text(self._footer, width - 2 * pad, renderer)
            footer_height = (
                self._footer.get_window_extent(renderer).height + pad
                if self._footer.get_text()
                else 0
            )
            self._footer.set_position((pad / width, pad / height))
            panel_height = max(
                1,
                (
                    height
                    - 2 * pad
                    - footer_height
                    - sum(below)
                    - sum(above)
                    - pad * (len(axes) - 1)
                )
                / len(axes),
            )
            top = height - pad
            for ax, bottom_margin, top_margin in zip(axes, below, above):
                top -= top_margin
                ax.set_position(
                    (
                        left / width,
                        (top - panel_height) / height,
                        available_width / width,
                        panel_height / height,
                    )
                )
                top -= panel_height + bottom_margin + pad

    def _array(self, name):
        if name not in self._summary_arrays:
            self._summary_arrays[name] = np.load(self.controller.dir_path / name, mmap_mode='r')
        return self._summary_arrays[name]

    def _common(self):
        if self._common_data is not None:
            return self._common_data
        controller = self.controller
        session = getattr(controller, 'bounded_session', None)
        if session is None:
            edges = np.linspace(0, controller.model.duration, 101)
            self._common_data = Bunch(
                edges=edges,
                exposure=np.diff(edges),
                windows=[],
                intervals=[[0, controller.model.duration]],
                footer='',
            )
        else:
            manifest = session.manifest
            summary = manifest.get('summaries', manifest)
            edges = self._array(summary['edges_file']) / controller.model.sample_rate
            missing = [c for c, n in zip(session.unit_ids, manifest['bounded_counts']) if not n]
            footer = ''
            if missing:
                footer = (
                    f'{len(missing)} source units without evidence: '
                    f'{", ".join(map(str, missing[:12]))}' + (' …' if len(missing) > 12 else '')
                )
            self._common_data = Bunch(
                edges=edges,
                exposure=self._array(summary['exposure_file']),
                windows=controller.evidence_windows / controller.model.sample_rate,
                intervals=np.asarray(manifest['valid_intervals']) / controller.model.sample_rate,
                summary=summary,
                lookup={int(c): i for i, c in enumerate(session.unit_ids)},
                footer=footer,
            )
        return self._common_data

    def get_data(self, cluster_id, metrics=None):
        """Load only requested metrics, caching bounded selected-unit summary rows.

        Counts share the manifest's exposure. Trend sums are combined with their
        finite-value counts, never averaged as equally weighted unit means.
        """
        metrics = [m for m in (self._metrics if metrics is None else metrics) if m != 'refractory']
        common = self._common()
        data = self._selected_summaries.get(cluster_id)
        controller = self.controller
        session = getattr(controller, 'bounded_session', None)
        if data is None:
            data = Bunch(common.copy())
            data.update(
                counts=None,
                trends={},
                trend_sums={},
                trend_counts={},
                loaded=set(),
                pending=False,
                display=None,
            )
            if session is None:
                data.provenance = 'Loaded recording; continuous acquisition assumed.'
            else:
                units = controller._source_units(cluster_id)
                get_live = getattr(controller, 'get_live_summary', lambda c: None)
                data.live_summary = get_live(cluster_id) if units is None else None
                data.pending = units is None and data.live_summary is None
                data.rows = [] if units is None else [common.lookup[c] for c in units]
                get_status = getattr(
                    controller,
                    'get_summary_status',
                    lambda c: 'Split evidence pending full-data replay.',
                )
                data.provenance = (
                    get_status(cluster_id)
                    if data.pending
                    else 'Complete source sorting; exact counts and finite-value means.'
                )
            self._selected_summaries[cluster_id] = data
        else:
            self._selected_summaries.move_to_end(cluster_id)
        if data.pending:
            self._trim_cache()
            return data
        for metric in metrics:
            if metric in data.loaded:
                continue
            if metric == 'firing_rate':
                if session is None:
                    data.counts = np.histogram(controller.get_spike_times(cluster_id), data.edges)[
                        0
                    ]
                else:
                    if data.live_summary is not None:
                        counts = data.live_summary['counts']
                    else:
                        counts = np.zeros(len(data.exposure), dtype=np.int64)
                        grid = self._array(common.summary['counts_file'])
                        for row in data.rows:
                            counts += grid[row]
                    data.counts = counts
                data.rates = np.full(len(data.exposure), np.nan)
                np.divide(data.counts, data.exposure, out=data.rates, where=data.exposure > 0)
            elif session is not None:
                sum_file, count_file = f'{metric}_sum_file', f'{metric}_count_file'
                if sum_file in common.summary and count_file in common.summary:
                    if data.live_summary is not None:
                        total = data.live_summary['trend_sums'][metric]
                        valid = data.live_summary['trend_counts'][metric]
                    else:
                        total = np.zeros(len(data.exposure))
                        valid = np.zeros(len(data.exposure), dtype=np.int64)
                        sums = self._array(common.summary[sum_file])
                        counts = self._array(common.summary[count_file])
                        for row in data.rows:
                            total += sums[row]
                            valid += counts[row]
                    mean = np.full(len(data.exposure), np.nan)
                    np.divide(total, valid, out=mean, where=(valid > 0) & (data.exposure > 0))
                    data.trend_sums[metric] = total
                    data.trend_counts[metric] = valid
                    data.trends[metric] = mean
            data.loaded.add(metric)
            data.display = None
        self._trim_cache()
        return data

    @property
    def displayed_ids(self):
        """Presentation subset; the supervisor selection remains authoritative."""
        return self.cluster_ids[: self.display_limit] if self.display_limit else self.cluster_ids

    @staticmethod
    def _data_bytes(data):
        # Common arrays are shared/mapped, and are deliberately outside the row cache.
        overhead = getsizeof(data) + getsizeof(data.loaded)
        rows = data.get('rows', [])
        overhead += getsizeof(rows) + sum(map(getsizeof, rows))
        arrays = [data.get('counts'), data.get('rates')]
        for key in ('trends', 'trend_sums', 'trend_counts'):
            overhead += getsizeof(data.get(key, {}))
            arrays.extend(data.get(key, {}).values())
        display = data.get('display')
        if display is not None:
            overhead += getsizeof(display) + getsizeof(display.trends)
            arrays.extend([display.edges, display.exposure, display.counts, display.rates])
            arrays.extend(display.trends.values())
        return overhead + sum(
            a.nbytes + getsizeof(a) - (a.nbytes if a.flags.owndata else 0)
            for a in arrays
            if isinstance(a, np.ndarray)
        )

    def _trim_cache(self):
        total = sum(self._data_bytes(data) for data in self._selected_summaries.values())
        while self._selected_summaries and total > self.summary_cache_bytes:
            _, data = self._selected_summaries.popitem(last=False)
            total -= self._data_bytes(data)

    def _display_factor(self, seconds=None):
        seconds = self.display_bin_seconds if seconds is None else float(seconds)
        if not np.isfinite(seconds) or seconds < 0:
            raise ValueError('Display bin size must be zero (native) or finite and positive.')
        if seconds == 0:
            return 1
        widths = np.diff(self._common().edges)
        native = widths[0] if len(widths) else np.nan
        if (
            not np.all(np.isfinite(widths))
            or not np.isfinite(native)
            or native <= 0
            or not np.allclose(widths[:-1], native, rtol=1e-10, atol=1e-10)
            or widths[-1] <= 0
            or (widths[-1] > native and not np.isclose(widths[-1], native, rtol=1e-10, atol=1e-10))
        ):
            raise ValueError(
                'Display bin size in seconds requires uniform native bins, '
                'with an optional shorter final bin. Use 0 for native bins.'
            )
        factor = seconds / native
        if (
            not np.isfinite(factor)
            or factor < 1
            or not np.isclose(factor, round(factor), rtol=1e-10, atol=1e-10)
        ):
            raise ValueError(
                'Display bin size must be an integer multiple of the native bin size.'
            )
        return int(round(factor))

    def get_display_data(self, cluster_id, metrics=None):
        """Group adjacent native bins using additive evidence, without accessing spikes."""
        data = self.get_data(cluster_id, metrics)
        factor = self._display_factor()
        if data.pending or factor == 1:
            return data
        if data.display is None or data.display.factor != factor:
            starts = np.arange(0, len(data.exposure), min(factor, len(data.exposure)))
            exposure = np.add.reduceat(data.exposure, starts)
            counts = None if data.counts is None else np.add.reduceat(data.counts, starts)
            rates = np.full(len(starts), np.nan)
            if counts is not None:
                np.divide(counts, exposure, out=rates, where=exposure > 0)
            trends = {}
            for metric, total in data.trend_sums.items():
                sums = np.add.reduceat(total, starts)
                valid = np.add.reduceat(data.trend_counts[metric], starts)
                mean = np.full(len(starts), np.nan)
                np.divide(sums, valid, out=mean, where=(valid > 0) & (exposure > 0))
                trends[metric] = mean
            data.display = Bunch(
                factor=factor,
                edges=np.r_[data.edges[starts], data.edges[-1]],
                exposure=exposure,
                counts=counts,
                rates=rates,
                trends=trends,
                pending=False,
                provenance=data.provenance,
            )
        display = data.display
        self._trim_cache()
        return display

    def set_display_limit(self, value):
        """Set maximum displayed units (0 for all; otherwise a positive integer)."""
        number = float(value)
        if not np.isfinite(number) or number != int(number) or number < 0:
            raise ValueError('Display limit must be an nonnegative integer (0 shows all).')
        self.display_limit = int(number)
        self.plot()

    def set_rate_line_width(self, value):
        """Set rate line width in points (finite and positive)."""
        number = float(value)
        if not np.isfinite(number) or number <= 0:
            raise ValueError('Rate line width must be finite and positive.')
        self.rate_line_width = number
        self.plot()

    def set_display_bin_seconds(self, value):
        """Set display bin size in seconds (0 uses native prepared bins)."""
        self._display_factor(value)
        self.display_bin_seconds = float(value)
        for data in self._selected_summaries.values():
            data.display = None
        self.plot()

    def set_state(self, state):
        state = dict(state)
        for key, default in (
            ('display_limit', 32),
            ('rate_line_width', 0.6),
            ('display_bin_seconds', 0.0),
        ):
            if key not in state:
                continue
            try:
                number = float(state[key])
                valid = np.isfinite(number)
                if key == 'display_limit':
                    valid = valid and number.is_integer() and number >= 0
                elif key == 'rate_line_width':
                    valid = valid and number > 0
                else:
                    self._display_factor(number)
                state[key] = int(number) if key == 'display_limit' and valid else number
                if not valid:
                    state[key] = default
            except (ValueError, TypeError, OverflowError):
                state[key] = default
        curves = state.get('contamination_curves', 'rp')
        if 'contamination_curves' in state and (
            not isinstance(curves, str) or curves not in self._contamination_options
        ):
            state['contamination_curves'] = 'rp'
        super().set_state(state)

    def screenshot(self, dir=None):
        """Save the actual Matplotlib Qt canvas using normal screenshot naming."""
        path = screenshot_default_path(self, dir=dir)
        return screenshot(self.canvas.canvas, path=path)

    @property
    def status(self):
        n = len(self.cluster_ids)
        return (
            f'Showing first {self.display_limit} of {n} selected units; '
            'display truncation does not change the selection or merge operation.'
            if self.display_limit and n > self.display_limit
            else ''
        )

    def _layout_axes(self, visible):
        self._rp_background = None
        axes = list(self.canvas.iter_ax())
        for metric, ax in zip(self._metrics, axes):
            if metric != 'refractory':
                ax.clear()
            ax.set_visible(metric in visible)
        self._drag = None
        for index, metric in enumerate(visible):
            ax = axes[self._metrics.index(metric)]
            ax.set_xlabel('Elapsed acquisition clock (hours)' if index == len(visible) - 1 else '')
            ax.tick_params(axis='x', labelbottom=index == len(visible) - 1)
        return axes

    def plot(self, **kwargs):
        saved = self._limits() if self._navigated else None
        previous_home = self._home
        previously_visible = {ax for ax in self.canvas.iter_ax() if ax.get_visible()}
        visible = [metric for metric in self._metrics if getattr(self, f'show_{metric}')]
        axes = self._layout_axes(visible)
        self._footer.set_text('')
        self._footer._stability_source = ''
        self._pending_notes = None
        pending_lines = {}
        # Reuse an existing axis for the explicitly empty panel.
        if not visible:
            axes[0].set_visible(True)
            axes[0].set_axis_off()
            axes[0].text(
                0.02,
                0.6,
                'No metrics enabled.\nUse the Show metric controls.',
                transform=axes[0].transAxes,
            )
        else:
            common = self._common()
            self._footer.set_text(common.footer)
            first_ax = axes[self._metrics.index(visible[0])]
            notes = []
            evidence = [m for m in visible if m != 'refractory']
            unavailable = {metric: [] for metric in evidence}
            low_rate_coverage = None
            rate_plotted = False
            if not self.cluster_ids:
                notes.append('Select a unit to inspect full-duration evidence.')
            for index, cluster_id in enumerate(self.displayed_ids):
                data = self.get_display_data(cluster_id, evidence)
                if data.pending:
                    pending_lines[cluster_id] = len(notes)
                    notes.append(f'Unit {cluster_id}: {data.provenance}')
                    continue
                color = selected_cluster_color(self.cluster_color_index(cluster_id, index))
                x = (data.edges[:-1] + data.edges[1:]) / 7200
                for metric in evidence:
                    ax = axes[self._metrics.index(metric)]
                    values = data.rates if metric == 'firing_rate' else data.trends.get(metric)
                    rate_markers = {}
                    if metric == 'firing_rate':
                        if low_rate_coverage is None:
                            low_rate_coverage = (data.exposure > 0) & (
                                data.exposure < self._min_rate_coverage * np.diff(data.edges)
                            )
                        # Keep exact cached rates available; only the trace is masked.
                        values = np.where(low_rate_coverage, np.nan, values)
                        finite = np.isfinite(values)
                        isolated = finite & ~np.r_[False, finite[:-1]] & ~np.r_[finite[1:], False]
                        if np.any(isolated):
                            rate_markers = {
                                'marker': '.',
                                'markersize': 3,
                                'markevery': np.flatnonzero(isolated).tolist(),
                            }
                    if values is not None and np.any(np.isfinite(values)):
                        rate_plotted |= metric == 'firing_rate'
                        ax.plot(
                            x,
                            values,
                            color=color,
                            label=str(cluster_id),
                            linewidth=self.rate_line_width if metric == 'firing_rate' else 1.5,
                            **rate_markers,
                        )
                    elif metric != 'firing_rate':
                        unavailable[metric].append(cluster_id)
            if low_rate_coverage is not None and np.any(low_rate_coverage):
                ax = axes[0]
                n_omitted = np.count_nonzero(low_rate_coverage)
                # Axes-relative y coordinates cannot inflate the firing-rate scale.
                ax.plot(
                    x[low_rate_coverage],
                    np.full(n_omitted, 0.02),
                    transform=ax.get_xaxis_transform(),
                    linestyle='none',
                    marker='|',
                    color='0.5',
                    label='_low_acquisition_coverage',
                )
                self._footer.set_text(
                    '\n'.join(
                        filter(
                            None,
                            (
                                common.footer,
                                f'{n_omitted} rate bin{"s" if n_omitted != 1 else ""} omitted: '
                                'too little recorded time.',
                            ),
                        )
                    )
                )
                if not rate_plotted:
                    ax.text(
                        0.02,
                        0.85,
                        'No rate bins with sufficient recorded time.',
                        transform=ax.transAxes,
                        va='top',
                        fontsize=8,
                    )
            labels = ('Rate (Hz)', 'Mean amplitude\n(source units)', 'Mean depth\n(source units)')
            for metric in evidence:
                ax = axes[self._metrics.index(metric)]
                ax.set_axis_on()
                ax.set_ylabel(labels[self._metrics.index(metric)])
                if unavailable[metric]:
                    missing = ', '.join(map(str, unavailable[metric]))
                    message = (
                        f'{metric.title()} measurement unavailable.'
                        if not ax.lines
                        else f'{metric.title()} measurement unavailable for units: {missing}.'
                    )
                    ax.text(0.02, 0.96, message, transform=ax.transAxes, va='top', fontsize=8)
                _shade(ax, [(s / 3600, e / 3600) for s, e in common.windows], 'cyan', 0.15)
                _shade(ax, _gap_hours(common), 'gray', 0.4)
                ax.set_xlim(common.edges[0] / 3600, common.edges[-1] / 3600)
            provenance = (
                'Complete source sorting; exact counts and finite-value means.'
                if getattr(self.controller, 'bounded_session', None) is not None
                else 'Loaded recording; continuous acquisition assumed.'
            )
            if visible[0] != 'refractory':
                first_ax.set_title(provenance, fontsize=9)
                first_ax.title._stability_source = provenance
            if notes and visible[0] != 'refractory':
                artist = first_ax.text(
                    0.02,
                    0.96,
                    '\n'.join(notes),
                    transform=first_ax.transAxes,
                    va='top',
                    fontsize=8,
                )
                self._pending_notes = (artist, notes, pending_lines)
        self._footer._stability_source = self._footer.get_text()
        self.update_status()
        self._rp.request(
            self.displayed_ids,
            enabled=self.show_refractory and self._dock_visible and self.auto_update,
        )
        if self.show_refractory:
            axes[3].set_xlim(*self._refractory_xlim())
            axes[3].set_ylim(0, 100)
        self._update_refractory(draw=False)
        self._home = self._limits()
        for ax in axes:
            if saved is not None and ax in previous_home:
                # Plot may temporarily clear pending RP evidence. Keep the latest
                # home received from async results until selection changes.
                new_y = self._home[ax][1]
                self._home[ax] = previous_home[ax]
                if ax not in previously_visible and ax.get_visible() and ax is not axes[3]:
                    self._home[ax] = (previous_home[ax][0], new_y)
        if saved is not None:
            self._restore_limits(saved)
        self.canvas.update()

    def _refractory_xlim(self):
        common = self._common()
        fs = getattr(self.controller.model, 'sample_rate', None)
        if fs is None or not np.isfinite(fs) or fs <= 0:
            return common.edges[0] / 3600, common.edges[-1] / 3600
        session = getattr(self.controller, 'bounded_session', None)
        num_samples = (
            getattr(session, 'manifest', {}).get('num_samples') if session is not None else None
        )
        if num_samples is None:
            num_samples = round(common.edges[-1] * fs)
        bin_samples = max(1, round(1800 * fs))
        n_bins = (num_samples + bin_samples - 1) // bin_samples
        return common.edges[0] / 3600, max(common.edges[-1] / 3600, n_bins // 2)

    @staticmethod
    def _jitter_curve(result):
        """The jitter index curve of a ready result, None when not computed."""
        if result is None or result.get('jitter_status') == 'unavailable':
            return None
        curve = result.get('jitter_contamination')
        if curve is None or len(curve) != len(result['window_centres_h']):
            return None
        return np.asarray(curve)

    def set_contamination_curves(self, curves):
        """Plot the RP contamination, the jitter-adjusted contamination, or both."""
        if curves not in self._contamination_options:
            raise ValueError('Contamination curves must be one of: rp, jitter, both.')
        self.contamination_curves = curves
        actions = getattr(self, 'actions', None)
        for option in self._contamination_options:
            action = actions.get(f'show_{option}_contamination') if actions else None
            if action is not None:
                action.setChecked(option == curves)
        if not self._closed:
            self._update_refractory()

    def show_rp_contamination(self, checked=True):
        """Plot the RP contamination curve."""
        self.set_contamination_curves('rp')

    def show_jitter_contamination(self, checked=True):
        """Plot the jitter-adjusted contamination curve."""
        self.set_contamination_curves('jitter')

    def show_both_contamination(self, checked=True):
        """Plot the RP and jitter-adjusted contamination curves."""
        self.set_contamination_curves('both')

    def _update_refractory(self, draw=True):
        """Update persistent RP artists without rebuilding tables or other axes."""
        if (
            self._closed
            or not self.show_refractory
            or not self._dock_visible
            or not self.auto_update
        ):
            return
        ax = list(self.canvas.iter_ax())[3]
        if self._rp_note is None:
            self._rp_reference = ax.axhline(10, color='0.65', linestyle='--', linewidth=0.8)
            ax.set_ylim(0, 100)
            self._rp_note = ax.text(
                0.02,
                0.96,
                '',
                transform=ax.transAxes,
                va='top',
                fontsize=8,
                animated=self._rp_blit,
                clip_on=True,
            )
            common = self._common()
            gaps = _gap_hours(common)
            if self._refractory_xlim()[1] > common.edges[-1] / 3600:
                gaps.append((common.edges[-1] / 3600, self._refractory_xlim()[1]))
            _shade(ax, gaps, 'gray', 0.4)
        curves = self.contamination_curves
        show_rp, show_jitter = curves in ('rp', 'both'), curves in ('jitter', 'both')
        if self._rp_style != curves:
            # Static styling changes need a full draw; curve data stays blitted.
            _, label, title = self._contamination_options[curves]
            ax.set_ylabel(label)
            ax.set_title(title, fontsize=8)
            # Our figures plot the jitter index without a reference line.
            self._rp_reference.set_visible(show_rp)
            self._rp_style = curves
            self._rp_background = None
        selected = set(self.displayed_ids)
        for artists in (self._rp_lines, self._jitter_lines, self._jitter_markers):
            for unit in list(artists):
                if unit not in selected:
                    artists.pop(unit).remove()
        for index, unit in enumerate(self.displayed_ids):
            if unit not in self._rp_lines:
                (self._rp_lines[unit],) = ax.plot(
                    [], [], label=str(unit), linewidth=1.2, animated=self._rp_blit
                )
                (self._jitter_lines[unit],) = ax.plot(
                    [],
                    [],
                    label=f'_jitter_{unit}',
                    linewidth=1.2,
                    linestyle='--',
                    animated=self._rp_blit,
                )
                # Windows above 100% at the top of the axis, in axes coordinates.
                (self._jitter_markers[unit],) = ax.plot(
                    [],
                    [],
                    label=f'_jitter_above_{unit}',
                    linestyle='none',
                    marker='^',
                    markersize=5,
                    markeredgecolor='tab:red',
                    transform=ax.get_xaxis_transform(),
                    clip_on=False,
                    animated=self._rp_blit,
                )
            color = selected_cluster_color(self.cluster_color_index(unit, index))
            data = self._rp.results.get(unit)
            if data is not None and data.get('status') == 'unavailable':
                data = None
            line = self._rp_lines[unit]
            line.set_color(color)
            line.set_visible(show_rp)
            line.set_data(
                data['window_centres_h'] if data is not None else [],
                data['contamination'] * 100 if data is not None else [],
            )
            jitter = self._jitter_curve(data)
            centres = data['window_centres_h'] if jitter is not None else np.empty(0)
            jitter = jitter if jitter is not None else np.empty(0)
            above = jitter > 1
            self._jitter_lines[unit].set_color(color)
            self._jitter_lines[unit].set_visible(show_jitter)
            self._jitter_lines[unit].set_data(centres, np.where(above, np.nan, jitter * 100))
            self._jitter_markers[unit].set_color(color)
            self._jitter_markers[unit].set_markeredgecolor('tab:red')
            self._jitter_markers[unit].set_visible(show_jitter)
            self._jitter_markers[unit].set_data(centres[above], np.full(above.sum(), 0.97))
        note = self._rp.message
        ready = [r for r in self._rp.results.values() if r.get('status') != 'unavailable']
        shown = [
            curve
            for r in ready
            for curve in (
                r['contamination'] if show_rp else None,
                self._jitter_curve(r) if show_jitter else None,
            )
            if curve is not None
        ]
        if ready:
            right = max(self._refractory_xlim()[1], max(r['window_centres_h'][-1] for r in ready))
            limits = (self._common().edges[0] / 3600, right)
            if (not self._navigated or not draw) and ax.get_xlim() != limits:
                ax.set_xlim(*limits)
                self._rp_background = None
            finite_min = min(
                (float(np.nanmin(c)) for c in shown if np.isfinite(c).any()),
                default=0,
            )
            limits = (min(0, 100 * finite_min), 100)
            if (not self._navigated or not draw) and ax.get_ylim() != limits:
                ax.set_ylim(*limits)
                self._rp_background = None
        failures = [
            f'Unit {u}: {r["message"]}'
            for u, r in self._rp.results.items()
            if r.get('status') == 'unavailable'
        ]
        messages = []
        if failures:
            messages.append(
                ('Contamination' if show_jitter else 'RP')
                + ' unavailable. '
                + '; '.join(failures[:3])
            )
        else:
            if show_rp and ready and all(not np.isfinite(r['contamination']).any() for r in ready):
                messages.append(
                    'RP unavailable in windows with fewer than 1,000 post-dedup spikes.'
                )
            if show_jitter and ready:
                missing = [
                    f'Unit {u}: {r.get("jitter_message", "jitter counters unavailable")}'
                    for u, r in self._rp.results.items()
                    if r.get('status') != 'unavailable' and self._jitter_curve(r) is None
                ]
                curves_ready = [c for r in ready if (c := self._jitter_curve(r)) is not None]
                if missing:
                    messages.append('Jitter unavailable. ' + '; '.join(missing[:3]))
                elif all(not np.isfinite(c).any() for c in curves_ready):
                    messages.append(
                        'Jitter unavailable in windows with fewer than 4.6 expected pairs.'
                    )
        if messages:
            note = '\n'.join(messages)
        self._rp_note.set_text(note)
        if draw:
            # Refresh home from async evidence without adopting the user's zoom.
            if ready:
                for other in self._home:
                    self._home[other] = (
                        (self._common().edges[0] / 3600, right),
                        (min(0, 100 * finite_min), 100) if other is ax else self._home[other][1],
                    )
            if self._rp_background is not None:
                self._draw_refractory_artists()
            else:
                self.canvas.canvas.draw_idle()

    def _capture_refractory_background(self, event):
        if self._rp_blit and not self._closed and self.show_refractory and self._dock_visible:
            ax = list(self.canvas.iter_ax())[3]
            self._rp_background = self.canvas.canvas.copy_from_bbox(ax.bbox)
            self._draw_refractory_artists()

    def _draw_refractory_artists(self):
        ax = list(self.canvas.iter_ax())[3]
        self.canvas.canvas.restore_region(self._rp_background)
        for artists in (self._rp_lines, self._jitter_lines, self._jitter_markers):
            for line in artists.values():
                ax.draw_artist(line)
        if self._rp_note is not None:
            ax.draw_artist(self._rp_note)
        self.canvas.canvas.blit(ax.bbox)

    def on_select(self, cluster_ids=None, **kwargs):
        if self._attaching:
            supervisor = self.controller.supervisor
            cluster_ids = supervisor.selected
            self._update_cluster_color_indices(supervisor, cluster_ids)
        if tuple(cluster_ids or ()) != tuple(self.cluster_ids):
            self._navigated = False
            self._drag = None
        self.cluster_ids = tuple(cluster_ids or ())
        selected = set(self.displayed_ids)
        self._selected_summaries = OrderedDict(
            (c, d) for c, d in self._selected_summaries.items() if c in selected
        )
        self.plot(**kwargs)

    def _update_cluster_color_indices(self, sender, cluster_ids):
        # Hidden-view replay already adopted the authoritative palette at receipt.
        if sender is not self:
            super()._update_cluster_color_indices(sender, cluster_ids)

    def on_select_threaded(self, sender, cluster_ids, gui=None, **kwargs):
        # The base intentionally ignores empty selections; this evidence panel must clear.
        if not cluster_ids:
            if (
                not self.auto_update
                or self._closed
                or sender.__class__.__name__ in ('ClusterView', 'SimilarityView')
            ):
                return
            self._update_cluster_color_indices(sender, cluster_ids)
            if self.defer_hidden_updates and not self._dock_visible:
                self.cluster_ids = ()
                self._pending_selection = ([], dict(kwargs))
                return
            self._pending_selection = None
            self.on_select([], **kwargs)
            return
        result = super().on_select_threaded(sender, cluster_ids, gui=gui, **kwargs)
        self.cluster_ids = tuple(self.cluster_ids)
        return result

    def _toggle_metric(self, metric, checked):
        setattr(self, f'show_{metric}', bool(checked))
        if hasattr(self, 'actions'):
            self.actions.get(f'toggle_{metric}').setChecked(bool(checked))
        if not self._closed:
            self.plot()

    def toggle_firing_rate(self, checked):
        """Show firing rate."""
        self._toggle_metric('firing_rate', checked)

    def toggle_amplitude(self, checked):
        """Show amplitude."""
        self._toggle_metric('amplitude', checked)

    def toggle_depth(self, checked):
        """Show depth."""
        self._toggle_metric('depth', checked)

    def toggle_refractory(self, checked):
        """Show refractory-period contamination."""
        self._toggle_metric('refractory', checked)

    def toggle_auto_update(self, checked):
        """Freeze pending RP work along with the other selected-unit evidence."""
        super().toggle_auto_update(checked)
        if not checked:
            self._rp.request((), enabled=False)
        elif not self._closed:
            supervisor = getattr(self.controller, 'supervisor', None)
            if supervisor is not None:
                ids = list(supervisor.selected)
                self._update_cluster_color_indices(supervisor, ids)
                self.on_select(ids)
            else:
                self.plot()

    def _update_pending_notes(self, pending):
        """Refresh only the status lines when the same shown units are all still pending."""
        if (
            self._pending_notes is None
            or self._closed
            or not self.auto_update
            or (self.defer_hidden_updates and not self._dock_visible)
        ):
            return False
        artist, notes, lines = self._pending_notes
        shown = set(self.displayed_ids)
        if shown.intersection(pending) != set(lines) or not shown <= set(self._selected_summaries):
            return False
        get_live = getattr(self.controller, 'get_live_summary', lambda c: None)
        if any(get_live(c) is not None for c in lines):
            return False  # a shown unit became ready: replot
        get_status = getattr(self.controller, 'get_summary_status', None)
        if get_status is None:
            return False
        for cluster_id, index in lines.items():
            status = get_status(cluster_id)
            self._selected_summaries[cluster_id].provenance = status
            notes[index] = f'Unit {cluster_id}: {status}'
        text = '\n'.join(notes)
        if text != artist.get_text() and text != getattr(artist, '_stability_source', None):
            artist.set_text(text)
            self.canvas.canvas.draw_idle()
        return True

    def _invalidate(self):
        self._selected_summaries.clear()

    def _release_cache(self):
        self._disconnect_navigation()
        self.canvas.figure.set_layout_engine(None)
        self._rp.close()
        self.canvas.canvas.mpl_disconnect(self._rp_draw_connection)
        self._rp_background = None
        self._summary_arrays.clear()
        self._selected_summaries.clear()
        self._common_data = None

    def close(self):
        """Release mapped summary references and cached rows, including unattached views."""
        result = super().close()
        self._release_cache()
        return result

    def attach(self, gui):
        self._attaching = True
        try:
            super().attach(gui)
        finally:
            self._attaching = False

        def on_rp_visibility(visible):
            if not visible:
                self._rp.request((), enabled=False)
            elif not self._closed:
                self._rp.request(
                    self.displayed_ids, enabled=self.show_refractory and self.auto_update
                )
                self._update_refractory()

        self.dock.visibilityChanged.connect(on_rp_visibility)
        for metric in self._metrics:
            self.actions.add(
                getattr(self, f'toggle_{metric}'),
                checkable=True,
                checked=getattr(self, f'show_{metric}'),
                docstring=f'Show {metric.replace("_", " ")}.',
            )
            self.actions.get(f'toggle_{metric}').setText(f'Show {metric.replace("_", " ")}')

        # Exclusive choice of the contamination curve(s) in the RP panel.
        self.actions.separator()
        for option, (text, _, _) in self._contamination_options.items():
            name = f'show_{option}_contamination'
            self.actions.add(
                getattr(self, name),
                checkable=True,
                checked=self.contamination_curves == option,
                docstring=f'Plot the {text}.',
            )
            self.actions.get(name).setText(f'Plot {text}')

        for action in (
            self.set_display_limit,
            self.set_rate_line_width,
            self.set_display_bin_seconds,
        ):
            self.actions.add(action, prompt=True)

        @self.actions.add(prompt=True)
        def show_source_unit(cluster_id):
            """Inspect a full source unit, including one without sampled evidence."""
            session = getattr(self.controller, 'bounded_session', None)
            if session is not None and int(cluster_id) not in session.unit_ids:
                raise ValueError('Unknown source unit ID.')
            self._cluster_color_index_by_id = {}
            self.on_select([int(cluster_id)])

        @connect(event='bounded_state_changed', sender=self.controller.supervisor)
        def on_state(sender):
            session = getattr(self.controller, 'bounded_session', None)
            revision = getattr(session, 'membership_revision', None)
            if (
                revision is not None
                and revision is self._bounded_revision
                and not self._bounded_membership_dirty
            ):
                return
            self._bounded_revision = revision
            self._bounded_membership_dirty = False
            self._invalidate()
            if not self._closed:
                self.plot()

        @connect(event='cluster', sender=self.controller.supervisor)
        def on_cluster(sender, up):
            if up.description.startswith('metadata_'):
                return
            # Native notifications precede semantic commit. A later exception
            # may restore the old token; its rollback still needs a refresh.
            self._bounded_membership_dirty = True
            self._invalidate()
            # Supervisor selection callbacks may precede this listener. Refresh
            # ordinary data after invalidation even if the selected IDs stayed put.
            if (
                getattr(self.controller, 'bounded_session', None) is None
                and self.auto_update
                and not self._closed
                and not (self.defer_hidden_updates and not self._dock_visible)
            ):
                self.plot()

        @connect(event='bounded_summary_changed', sender=self.controller.supervisor)
        def on_summary(sender):
            # Only pending entries can change: a ready unit's summary is final
            # for its ID (membership changes invalidate through on_state and
            # on_cluster). Replot only when a shown unit was pending or is not
            # cached.
            pending = [c for c, data in self._selected_summaries.items() if data.pending]
            shown = set(self.cluster_ids)
            if not shown.intersection(pending) and shown <= set(self._selected_summaries):
                for cluster_id in pending:
                    del self._selected_summaries[cluster_id]
                return
            if self._update_pending_notes(pending):
                return
            for cluster_id in pending:
                del self._selected_summaries[cluster_id]
            if self.auto_update and not self._closed:
                if self.defer_hidden_updates and not self._dock_visible:
                    if self._pending_selection is None:
                        self._pending_selection = (list(self.cluster_ids), {})
                else:
                    self.plot()

        @connect(event='close_view', sender=self)
        def on_close(sender, *args):
            unconnect(on_state, on_cluster, on_summary, on_close)
            self._release_cache()
