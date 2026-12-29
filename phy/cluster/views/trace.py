"""Trace view."""


# -----------------------------------------------------------------------------
# Imports
# -----------------------------------------------------------------------------

import logging

import numpy as np
from phylib.utils import Bunch, emit

from phy.plot.interact import Stacked
from phy.plot.transform import NDC, Range, _fix_coordinate_in_visual
from phy.plot.visuals import ImageVisual, PlotVisual, TextVisual, UniformPlotVisual
from phy.utils.color import (
    _continuous_colormap,
    add_alpha,
    colormaps,
    selected_cluster_color,
)

from .base import BaseColorView, ManualClusteringView, ScalingMixin

logger = logging.getLogger(__name__)


# -----------------------------------------------------------------------------
# Trace view
# -----------------------------------------------------------------------------


def _next_short_isi(spike_times, time, refractory_period, sample_rate, block_size=10000):
    """Return the leading spike time of the next short-ISI pair, wrapping once.

    Spike times must be sorted. Scan in bounded blocks rather than allocating
    interspike intervals for the full cluster on each navigation action. Compare
    sample gaps to avoid cancellation errors at the refractory-period boundary.
    """
    if spike_times is None or len(spike_times) < 2:
        return
    if not np.isfinite(refractory_period) or refractory_period <= 0:
        return
    sample_limit = refractory_period * sample_rate
    nearest_sample = np.rint(sample_limit)
    # Converting a millisecond threshold to seconds can put an integral sample
    # boundary a few ulps above the integer (e.g. 1.3 ms at 30 kHz).
    if np.isclose(sample_limit, nearest_sample, rtol=0, atol=2 * np.spacing(sample_limit)):
        sample_limit = nearest_sample
    n_pairs = len(spike_times) - 1
    start = min(np.searchsorted(spike_times, time, side='right'), n_pairs)
    for first, stop in ((start, n_pairs), (0, start)):
        for lo in range(first, stop, block_size):
            hi = min(lo + block_size, stop)
            samples = np.rint(spike_times[lo : hi + 1] * sample_rate)
            intervals = np.diff(samples)
            matches = np.flatnonzero(intervals < sample_limit)
            if matches.size:
                return spike_times[lo + matches[0]]


def select_traces(traces, interval, sample_rate=None):
    """Load traces in an interval (in seconds)."""
    start, end = interval
    i, j = round(sample_rate * start), round(sample_rate * end)
    i, j = int(i), int(j)
    traces = traces[i:j]
    traces = traces - np.median(traces, axis=0)
    return traces


def _iter_spike_waveforms(
    interval=None,
    traces_interval=None,
    model=None,
    supervisor=None,
    n_samples_waveforms=None,
    get_best_channels=None,
    show_all_spikes=False,
):
    """Iterate through the spike waveforms belonging in the current trace view."""
    m = model
    p = supervisor
    sr = m.sample_rate
    a, b = m.spike_times.searchsorted(interval)
    s0, s1 = int(round(interval[0] * sr)), int(round(interval[1] * sr))
    ns = n_samples_waveforms
    k = ns // 2
    # The same clusters come back for many spikes of the interval.
    best_channels = {}
    for show_selected in (False, True):
        for i in range(a, b):
            t = m.spike_times[i]
            c = m.spike_clusters[i]
            is_selected = c in p.selected
            # Show non selected spikes first, then selected spikes so that they appear on top.
            if is_selected is not show_selected:
                continue
            # Skip non-selected spikes if requested.
            if not show_all_spikes and c not in supervisor.selected:
                continue
            # cg = p.cluster_meta.get('group', c)
            if c not in best_channels:
                best_channels[c] = get_best_channels(c)
            channel_ids, channel_amps = best_channels[c]
            s = int(round(t * sr)) - s0
            # Skip partial spikes.
            if s - k < 0 or s + k >= (s1 - s0):  # pragma: no cover
                continue
            # Extract the waveform.
            wave = Bunch(
                data=traces_interval[s - k : s + ns - k, channel_ids],
                channel_ids=channel_ids,
                start_time=(s + s0 - k) / sr,
                spike_id=i,
                spike_time=t,
                spike_cluster=c,
                channel_amps=channel_amps,  # for each of the channel_ids, the relative amp
                select_index=p.selected.index(c) if c in p.selected else None,
            )
            assert wave.data.shape == (ns, len(channel_ids))
            yield wave


class TraceView(ScalingMixin, BaseColorView, ManualClusteringView):
    """This view shows the raw traces along with spike waveforms.

    Constructor
    -----------

    traces : function
        Maps a time interval `(t0, t1)` to a `Bunch(data, color, waveforms)` where
        * `data` is an `(n_samples, n_channels)` array
        * `waveforms` is a list of bunchs with the following attributes:
            * `data`
            * `color`
            * `channel_ids`
            * `start_time`
            * `spike_id`
            * `spike_cluster`

    spike_times : function
        Teturns the list of relevant spike times.
    sample_rate : float
    duration : float
    n_channels : int
    channel_positions : array-like
        Positions of the channels, used for displaying the channels in the right y order
    channel_labels : list
        Labels of all shown channels. By default, this is just the channel ids.

    """

    _default_position = 'left'
    auto_update = True
    auto_scale = True
    interval_duration = 0.25  # default duration of the interval
    shift_amount = 0.1
    scaling_coeff_x = 1.25
    trace_quantile = 0.01  # quantile for auto-scaling
    default_trace_color = (0.5, 0.5, 0.5, 1)
    trace_color_0 = (0.353, 0.161, 0.443)
    trace_color_1 = (0.133, 0.404, 0.396)
    default_shortcuts = {
        'change_trace_size': 'ctrl+wheel',
        'switch_color_scheme': 'shift+wheel',
        'navigate': 'alt+wheel',
        'decrease': 'ctrl+alt+down',
        'increase': 'ctrl+alt+up',
        'go_left': 'alt+left',
        'go_right': 'alt+right',
        'jump_left': 'shift+alt+left',
        'jump_right': 'shift+alt+right',
        'go_to_start': 'alt+home',
        'go_to_end': 'alt+end',
        'go_to': 'alt+t',
        'go_to_next_spike': 'alt+pgdown',
        'go_to_previous_spike': 'alt+pgup',
        'go_to_next_short_isi': 'shift+alt+pgdown',
        'narrow': 'alt++',
        'select_spike': 'ctrl+click',
        'select_channel_pcA': 'shift+left click',
        'select_channel_pcB': 'shift+right click',
        'switch_origin': 'alt+o',
        'toggle_highlighted_spikes': 'alt+s',
        'toggle_show_labels': 'alt+l',
        'widen': 'alt+-',
    }
    default_snippets = {
        'go_to': 'tg',
        'shift': 'ts',
    }

    def __init__(
        self,
        traces=None,
        sample_rate=None,
        spike_times=None,
        duration=None,
        n_channels=None,
        channel_positions=None,
        channel_labels=None,
        **kwargs,
    ):
        self.do_show_labels = True
        self.show_all_spikes = False
        # Worker-thread access is explicit permission for this view and this session only.
        self.background_prefetch = False
        self._prefetch_available = False
        self._navigation_serial = 0

        self.get_spike_times = spike_times
        self._short_isi_time = None
        self._short_isi_period = None

        # Sample rate.
        assert sample_rate > 0
        self.sample_rate = float(sample_rate)
        self.dt = 1.0 / self.sample_rate

        # Traces and spikes.
        assert callable(traces)
        self.traces = traces
        # self.waveforms = None

        assert duration >= 0
        self.duration = duration

        assert n_channels >= 0
        self.n_channels = n_channels

        # Channel y ranking.
        self.channel_positions = (
            channel_positions
            if channel_positions is not None
            else np.c_[np.zeros(n_channels), np.arange(n_channels)]
        )
        # channel_y_ranks[i] is the position of channel #i in the trace view.
        self.channel_y_ranks = np.argsort(np.argsort(self.channel_positions[:, 1]))
        assert self.channel_y_ranks.shape == (n_channels,)

        # Channel labels.
        self.channel_labels = (
            channel_labels if channel_labels is not None else [f'{ch}' for ch in range(n_channels)]
        )
        assert len(self.channel_labels) == self.n_channels

        # Initialize the view.
        super().__init__(**kwargs)
        self.state_attrs += (
            'origin',
            'do_show_labels',
            'show_all_spikes',
            'auto_scale',
        )
        self.local_state_attrs += (
            'interval',
            'scaling',
        )

        # Visuals.
        self._create_visuals()

        # Initial interval.
        self._interval = None
        self.go_to(duration / 2.0)

        self._waveform_times = []
        self.canvas.panzoom.set_constrain_bounds((-1, -2, +1, +2))

    def _create_visuals(self):
        self.canvas.set_layout('stacked', n_plots=self.n_channels)
        self.canvas.enable_axes(show_y=False)

        self.trace_visual = UniformPlotVisual()
        # Gradient of color for the traces.
        if self.trace_color_0 and self.trace_color_1:
            self.trace_visual.inserter.insert_frag(
                f'gl_FragColor.rgb = mix(vec3{self.trace_color_0}, '
                f'vec3{self.trace_color_1}, (v_signal_index / {self.n_channels}));',
                'end',
            )
        self.canvas.add_visual(self.trace_visual)

        self.waveform_visual = PlotVisual()
        self.canvas.add_visual(self.waveform_visual)

        self.text_visual = TextVisual()
        _fix_coordinate_in_visual(self.text_visual, 'x')
        self.text_visual.inserter.add_varying(
            'float',
            'v_discard',
            'float((n_boxes >= 50 * u_zoom.y) && '
            '(mod(int(a_box_index), int(n_boxes / (50 * u_zoom.y))) >= 1))',
        )
        self.text_visual.inserter.insert_frag('if (v_discard > 0) discard;', 'end')
        self.canvas.add_visual(self.text_visual)

    @property
    def stacked(self):
        return self.canvas.stacked

    # Internal methods
    # -------------------------------------------------------------------------

    def _plot_traces(self, traces, color=None):
        traces = traces.T
        n_samples = traces.shape[1]
        n_ch = self.n_channels
        assert traces.shape == (n_ch, n_samples)
        color = color or self.default_trace_color

        t = self._interval[0] + np.arange(n_samples) * self.dt
        t = np.tile(t, (n_ch, 1))

        box_index = self.channel_y_ranks
        box_index = np.repeat(box_index[:, np.newaxis], n_samples, axis=1)

        assert t.shape == (n_ch, n_samples)
        assert traces.shape == (n_ch, n_samples)
        assert box_index.shape == (n_ch, n_samples)

        self.trace_visual.color = color
        self.canvas.update_visual(
            self.trace_visual,
            t,
            traces,
            data_bounds=self.data_bounds,
            box_index=box_index.ravel(),
        )

    def _spike_color(self, cluster_id, select_index):
        """Return the color of the waveforms of a cluster."""
        cs = self.color_schemes.get()
        color_index = (
            self.cluster_color_index(cluster_id, select_index)
            if select_index is not None
            else None
        )
        return (
            selected_cluster_color(color_index, alpha=1)
            if color_index is not None
            else cs.get(cluster_id, alpha=1)
        )

    def _add_spikes(self, waveforms):
        """Add the waveforms of all spikes to the visual in a single batch."""
        x, y, color, box_index = [], [], [], []
        colors = {}
        for bunch in waveforms:
            n_samples, n_channels = bunch.data.shape
            assert len(bunch.channel_ids) == n_channels

            # The spike time corresponds to the first sample of the waveform.
            t = bunch.start_time + self.dt * np.arange(n_samples)
            x.extend([t] * n_channels)
            y.extend(bunch.data.T)

            # Determine the spike color.
            key = (bunch.spike_cluster, bunch.select_index)
            if key not in colors:
                colors[key] = np.asarray(self._spike_color(*key), dtype=np.float32)
            color.append(np.tile(colors[key], (n_channels, 1)))
            # We could tweak the color of each spike waveform depending on the template amplitude
            # on each of its best channels: color[-1][:, 3] = bunch.channel_amps

            # The box index depends on the channel.
            box_index.append(np.repeat(self.channel_y_ranks[bunch.channel_ids], n_samples))

        self.waveform_visual.add_batch_data(
            box_index=np.concatenate(box_index)[:, np.newaxis],
            x=x,
            y=y,
            color=np.concatenate(color),
            data_bounds=self.data_bounds,
        )

    def _plot_waveforms(self, waveforms, **kwargs):
        """Plot the waveforms."""
        # waveforms = self.waveforms
        assert isinstance(waveforms, list)
        if waveforms:
            self.waveform_visual.show()
            self.waveform_visual.reset_batch()
            self._add_spikes(waveforms)
            for w in waveforms:
                self._waveform_times.append(
                    (
                        w.start_time,
                        w.spike_id,
                        w.spike_cluster,
                        w.get('channel_ids', None),
                    )
                )
            self.canvas.update_visual(self.waveform_visual)
        else:  # pragma: no cover
            self.waveform_visual.hide()

    def _plot_labels(self, traces):
        self.text_visual.reset_batch()
        for ch in range(self.n_channels):
            bi = self.channel_y_ranks[ch]
            ch_label = self.channel_labels[ch]
            self.text_visual.add_batch_data(
                pos=[self.data_bounds[0], 0],
                text=ch_label,
                anchor=[+1.0, 0],
                data_bounds=self.data_bounds,
                box_index=bi,
            )
        self.canvas.update_visual(self.text_visual)

    # Public methods
    # -------------------------------------------------------------------------

    def _restrict_interval(self, interval):
        start, end = interval
        # Round the times to full samples to avoid subsampling shifts
        # in the traces.
        start = int(round(start * self.sample_rate)) / self.sample_rate
        end = int(round(end * self.sample_rate)) / self.sample_rate
        # Restrict the interval to the boundaries of the traces.
        if start < 0:
            end += -start
            start = 0
        elif end >= self.duration:
            start -= end - self.duration
            end = self.duration
        start = np.clip(start, 0, end)
        end = np.clip(end, start, self.duration)
        assert 0 <= start < end <= self.duration
        return start, end

    def plot(self, update_traces=True, update_waveforms=True):
        if update_waveforms:
            # Load the traces in the interval.
            traces = self.traces(self._interval)

        if update_traces:
            logger.log(5, 'Redraw the entire trace view.')
            start, end = self._interval

            # Find the data bounds.
            if self.auto_scale or getattr(self, 'data_bounds', NDC) == NDC:
                ymin = np.quantile(traces.data, self.trace_quantile)
                ymax = np.quantile(traces.data, 1.0 - self.trace_quantile)
            else:
                ymin, ymax = self.data_bounds[1], self.data_bounds[3]
            self.data_bounds = (start, ymin, end, ymax)

            # Used for spike click.
            self._waveform_times = []

            # Plot the traces.
            self._plot_traces(traces.data, color=traces.get('color', None))

            # Plot the labels.
            if self.do_show_labels:
                self._plot_labels(traces.data)

        if update_waveforms:
            self._plot_waveforms(traces.get('waveforms', []))

        self._update_axes()
        self.canvas.update()

    def set_interval(self, interval=None, *, navigation=None):
        """Display the traces and spikes in a given interval."""
        requested = interval is not None
        if interval is not None:
            self._short_isi_time = None
        if interval is None:
            interval = self._interval
        interval = self._restrict_interval(interval)

        # Redraws have no navigation intent. Discrete moves withdraw old lookahead,
        # while continuous navigation can explicitly request a new directional hint.
        navigating = requested and (navigation is None or interval != self._interval)
        if navigating:
            self._navigation_serial += 1
            serial = self._navigation_serial
            emit('trace_navigation', self, interval, navigation, 'before', serial)

        try:
            if interval != self._interval:
                logger.log(5, 'Redraw the entire trace view.')
                self._interval = interval
                emit('is_busy', self, True)
                try:
                    self.plot(update_traces=True, update_waveforms=True)
                finally:
                    emit('is_busy', self, False)
                emit('time_range_selected', self, interval)
                self.update_status()
            else:
                self.plot(update_traces=False, update_waveforms=True)
        except Exception:
            if navigating:
                emit('trace_navigation', self, interval, navigation, 'failed', serial)
            raise
        if navigating:
            emit('trace_navigation', self, interval, navigation, 'after', serial)

    def _add_prefetch_action(self):
        if self._prefetch_available:
            self.actions.add(
                self.toggle_background_prefetch,
                name='Background prefetch',
                checkable=True,
                checked=False,
                show_shortcut=False,
            )

    def toggle_background_prefetch(self, checked):
        """Allow background lookahead for this view until the GUI is closed."""
        self.background_prefetch = bool(checked)
        emit('trace_prefetch_changed', self, self.background_prefetch)

    def on_select(self, cluster_ids=None, **kwargs):
        self._short_isi_time = None
        self.cluster_ids = cluster_ids
        if not cluster_ids:
            return
        # Make sure we call again self.traces() when the cluster selection changes.
        self.set_interval()

    def attach(self, gui):
        """Attach the view to the GUI."""
        super().attach(gui)
        self._add_prefetch_action()

        self.actions.add(self.toggle_show_labels, checkable=True, checked=self.do_show_labels)
        self.actions.add(
            self.toggle_highlighted_spikes, checkable=True, checked=self.show_all_spikes
        )
        self.actions.add(self.toggle_auto_scale, checkable=True, checked=self.auto_scale)
        self.actions.add(self.switch_origin)
        self.actions.separator()

        self.actions.add(self.go_to, prompt=True, prompt_default=lambda: str(self.time))
        self.actions.separator()

        self.actions.add(self.go_to_start)
        self.actions.add(self.go_to_end)
        self.actions.separator()

        self.actions.add(self.shift, prompt=True)
        self.actions.add(self.go_right)
        self.actions.add(self.go_left)
        self.actions.add(self.jump_right)
        self.actions.add(self.jump_left)
        self.actions.separator()

        self.actions.add(self.widen)
        self.actions.add(self.narrow)
        self.actions.separator()

        self.actions.add(self.go_to_next_spike)
        self.actions.add(self.go_to_previous_spike)
        self.actions.add(self.go_to_next_short_isi)
        self.actions.separator()

        self.set_interval()

    @property
    def status(self):
        a, b = self._interval
        return f'[{a:.2f}s - {b:.2f}s]. Color scheme: {self.color_scheme}.'

    # Origin
    # -------------------------------------------------------------------------

    @property
    def origin(self):
        """Whether to show the channels from top to bottom (`top` option, the default), or from
        bottom to top (`bottom`)."""
        return getattr(self.canvas.layout, 'origin', Stacked._origin)

    @origin.setter
    def origin(self, value):
        if value is None:
            return
        if self.canvas.layout:
            self.canvas.layout.origin = value
        else:  # pragma: no cover
            logger.warning(
                'Could not set origin to %s because the layout instance was not initialized yet.',
                value,
            )

    def switch_origin(self):
        """Switch between top and bottom origin for the channels."""
        self.origin = 'bottom' if self.origin == 'top' else 'top'

    # Navigation
    # -------------------------------------------------------------------------

    @property
    def time(self):
        """Time at the center of the window."""
        return sum(self._interval) * 0.5

    @property
    def interval(self):
        """Interval as `(tmin, tmax)`."""
        return self._interval

    @interval.setter
    def interval(self, value):
        self.set_interval(value)

    @property
    def half_duration(self):
        """Half of the duration of the current interval."""
        if self._interval is not None:
            a, b = self._interval
            return (b - a) * 0.5
        else:
            return self.interval_duration * 0.5

    def go_to(self, time):
        """Go to a specific time (in seconds)."""
        half_dur = self.half_duration
        self.set_interval((time - half_dur, time + half_dur))

    def shift(self, delay):
        """Shift the interval by a given delay (in seconds)."""
        self.go_to(self.time + delay)

    def go_to_start(self):
        """Go to the start of the recording."""
        self.go_to(0)

    def go_to_end(self):
        """Go to end of the recording."""
        self.go_to(self.duration)

    def go_right(self):
        """Go to right."""
        start, end = self._interval
        delay = (end - start) * 0.1
        self._scroll(delay)

    def go_left(self):
        """Go to left."""
        start, end = self._interval
        delay = (end - start) * 0.1
        self._scroll(-delay)

    def _scroll(self, delay):
        if delay:
            start, end = self._interval
            self.set_interval((start + delay, end + delay), navigation=1 if delay > 0 else -1)

    def jump_right(self):
        """Jump to right."""
        delay = self.duration * 0.1
        self.shift(delay)

    def jump_left(self):
        """Jump to left."""
        delay = self.duration * 0.1
        self.shift(-delay)

    def _jump_to_spike(self, delta=+1):
        """Jump to next or previous spike from the selected clusters."""
        spike_times = self.get_spike_times()
        if spike_times is not None and len(spike_times):
            ind = np.searchsorted(spike_times, self.time)
            n = len(spike_times)
            self.go_to(spike_times[(ind + delta) % n])

    def go_to_next_spike(
        self,
    ):
        """Jump to the next spike from the first selected cluster."""
        self._jump_to_spike(+1)

    def go_to_previous_spike(
        self,
    ):
        """Jump to the previous spike from the first selected cluster."""
        self._jump_to_spike(-1)

    def go_to_next_short_isi(self):
        """Jump to the next short-ISI pair in the first selected cluster.

        Use the first open CorrelogramView's refractory period. Jump to the first
        spike of a pair with a strictly shorter interval, wrapping at the end.
        """
        correlogram = self.gui.get_view('CorrelogramView') if self.gui is not None else None
        if correlogram is None:
            logger.info('Open a CorrelogramView to choose the refractory period.')
            return
        period = correlogram.refractory_period
        # Near the recording edges the display center is clipped. Continue from
        # the requested spike, not that clipped center, to avoid repeating it.
        start = self._short_isi_time if self._short_isi_period == period else None
        spike_times = self.get_spike_times() if self.get_spike_times is not None else None
        time = _next_short_isi(
            spike_times, self.time if start is None else start, period, self.sample_rate
        )
        if time is None:
            logger.info(
                'No spike pair is shorter than the refractory period in the selected cluster.'
            )
            return
        self.go_to(time)
        self._short_isi_time = time
        self._short_isi_period = period

    def toggle_highlighted_spikes(self, checked):
        """Toggle between showing all spikes or selected spikes."""
        self.show_all_spikes = checked
        self.set_interval()

    def widen(self):
        """Increase the interval size."""
        t, h = self.time, self.half_duration
        h *= self.scaling_coeff_x
        self.set_interval((t - h, t + h))

    def narrow(self):
        """Decrease the interval size."""
        t, h = self.time, self.half_duration
        h /= self.scaling_coeff_x
        self.set_interval((t - h, t + h))

    # Misc
    # -------------------------------------------------------------------------

    def toggle_show_labels(self, checked):
        """Toggle the display of the channel ids."""
        logger.debug('Set show labels to %s.', checked)
        self.do_show_labels = checked
        self.text_visual.toggle()
        self.canvas.update()

    def toggle_auto_scale(self, checked):
        """Toggle automatic scaling of the traces."""
        logger.debug('Set auto scale to %s.', checked)
        self.auto_scale = checked

    def update_color(self):
        """Update the view when the color scheme changes."""
        self.plot(update_traces=False, update_waveforms=True)

    # Scaling
    # -------------------------------------------------------------------------

    @property
    def scaling(self):
        """Scaling of the channel boxes."""
        return self.stacked._box_scaling[1]

    @scaling.setter
    def scaling(self, value):
        self.stacked._box_scaling = (self.stacked._box_scaling[0], value)

    def _get_scaling_value(self):
        return self.scaling

    def _set_scaling_value(self, value):
        self.scaling = value
        self.stacked.update()

    # Spike selection
    # -------------------------------------------------------------------------

    def on_mouse_click(self, e):
        """Select a cluster by clicking on a spike."""
        if 'Control' in e.modifiers:
            # Get mouse position in NDC.
            box_id, _ = self.canvas.stacked.box_map(e.pos)
            channel_id = np.nonzero(self.channel_y_ranks == box_id)[0]
            # Find the spike and cluster closest to the mouse.
            db = self.data_bounds
            # Get the information about the displayed spikes.
            wt = [(t, s, c, ch) for t, s, c, ch in self._waveform_times if channel_id in ch]
            if not wt:
                return
            # Get the time coordinate of the mouse position.
            mouse_pos = self.canvas.panzoom.window_to_ndc(e.pos)
            mouse_time = Range(NDC, db).apply(mouse_pos)[0][0]
            # Get the closest spike id.
            times, spike_ids, spike_clusters, channel_ids = zip(*wt)
            i = np.argmin(np.abs(np.array(times) - mouse_time))
            # Raise the select_spike event.
            spike_id = spike_ids[i]
            cluster_id = spike_clusters[i]
            emit(
                'select_spike',
                self,
                channel_id=channel_id,
                spike_id=spike_id,
                cluster_id=cluster_id,
            )

        if 'Shift' in e.modifiers:
            # Get mouse position in NDC.
            box_id, _ = self.canvas.stacked.box_map(e.pos)
            channel_id = int(np.nonzero(self.channel_y_ranks == box_id)[0][0])
            emit('select_channel', self, channel_id=channel_id, button=e.button)

    def on_mouse_wheel(self, e):  # pragma: no cover
        """Scroll through the data with alt+wheel."""
        super().on_mouse_wheel(e)
        if e.modifiers == ('Alt',):
            start, end = self._interval
            delay = e.delta * (end - start) * 0.1
            self._scroll(-delay)


# -----------------------------------------------------------------------------
# Trace Image view
# -----------------------------------------------------------------------------


class TraceImageView(TraceView):
    """This view shows the raw traces as an image

    Constructor
    -----------

    traces : function
        Maps a time interval `(t0, t1)` to a `Bunch(data, color, waveforms)` where
        * `data` is an `(n_samples, n_channels)` array
        * `waveforms` is a list of bunchs with the following attributes:
            * `data`
            * `color`
            * `channel_ids`
            * `start_time`

    sample_rate : float
    duration : float
    n_channels : int
    channel_positions : array-like
        Positions of the channels, used for displaying the channels in the right y order
    channel_labels : list
        Labels of all shown channels. By default, this is just the channel ids.

    """

    default_shortcuts = {
        'change_trace_size': 'ctrl+wheel',
        'decrease': 'ctrl+alt+down',
        'increase': 'ctrl+alt+up',
        'go_left': 'ctrl+alt+left',
        'go_right': 'ctrl+alt+right',
        'jump_left': 'ctrl+shift+alt+left',
        'jump_right': 'ctrl+shift+alt+right',
        'go_to_start': 'ctrl+alt+home',
        'go_to_end': 'ctrl+alt+end',
        'go_to': 'ctrl+alt+t',
        'narrow': 'ctrl+alt+shift++',
        'widen': 'ctrl+alt+shift+-',
        'switch_origin': 'ctrl+alt+o',
    }
    default_snippets = {
        'go_to': 'tig',
        'shift': 'tis',
    }

    def __init__(self, **kwargs):
        self._origin = 'bottom'
        self._scaling = 1
        self.vrange = (0, 1)

        super().__init__(**kwargs)

        self.state_attrs += ('origin', 'auto_scale')
        self.local_state_attrs += (
            'interval',
            'scaling',
        )

    def _create_visuals(self):
        self.trace_visual = ImageVisual()
        self.canvas.add_visual(self.trace_visual)

    # Internal methods
    # -------------------------------------------------------------------------

    def _plot_traces(self, traces, color=None):
        traces = traces.T
        n_samples = traces.shape[1]
        n_ch = self.n_channels
        assert traces.shape == (n_ch, n_samples)

        # Match TraceView's physical channel order before applying the image origin.
        traces = traces[np.argsort(self.channel_y_ranks)]

        if self.origin == 'bottom':
            traces = traces[::-1, ...]

        vmin, vmax = self.vrange
        image = _continuous_colormap(colormaps.diverging, traces, vmin=vmin, vmax=vmax)
        image = add_alpha(image, alpha=1.0)
        self.trace_visual.set_data(image=image)

    # Public methods
    # -------------------------------------------------------------------------

    def plot(self, update_traces=True, **kwargs):
        if update_traces:
            logger.log(5, 'Redraw the entire trace view.')
            traces = self.traces(self._interval)

            # Find the data bounds.
            if self.auto_scale or self.vrange == (0, 1):
                vmin = np.quantile(traces.data, self.trace_quantile)
                vmax = np.quantile(traces.data, 1.0 - self.trace_quantile)
            else:  # pragma: no cover
                vmin, vmax = self.vrange

            self.vrange = (vmin * self.scaling, vmax * self.scaling)

            # Plot the traces.
            self._plot_traces(traces.data, color=traces.get('color', None))

        self.canvas.update()

    def attach(self, gui):
        """Attach the view to the GUI."""
        ManualClusteringView.attach(self, gui)
        self._add_prefetch_action()
        # ScalingMixin.attach(self, gui)

        # self.actions.add(self.toggle_show_labels, checkable=True, checked=self.do_show_labels)
        # self.actions.add(self.toggle_auto_scale, checkable=True, checked=self.auto_scale)
        self.actions.add(self.switch_origin)
        self.actions.separator()

        self.actions.add(self.go_to, prompt=True, prompt_default=lambda: str(self.time))
        self.actions.separator()

        self.actions.add(self.go_to_start)
        self.actions.add(self.go_to_end)
        self.actions.separator()

        self.actions.add(self.shift, prompt=True)
        self.actions.add(self.go_right)
        self.actions.add(self.go_left)
        self.actions.add(self.jump_right)
        self.actions.add(self.jump_left)
        self.actions.separator()

        self.actions.add(self.widen)
        self.actions.add(self.narrow)
        self.actions.separator()

        self.set_interval()

    # Origin
    # -------------------------------------------------------------------------

    @property
    def origin(self):
        """Whether to show the channels from top to bottom (`top` option, the default), or from
        bottom to top (`bottom`)."""
        return self._origin

    @origin.setter
    def origin(self, value):
        if value is None:
            return
        self._origin = value
        self.plot(update_traces=True)

    # Navigation
    # -------------------------------------------------------------------------

    @property
    def scaling(self):
        """Scaling of the colormap vrange."""
        return self._scaling

    @scaling.setter
    def scaling(self, value):
        self._scaling = value

    def _get_scaling_value(self):
        return self.scaling

    def _set_scaling_value(self, value):
        self.scaling = value
        self.plot(update_traces=True)
