"""Jitter-adjusted refractory contamination, exact and streaming.

The chance level follows DARTsort's ``cluster_util.violation_statistics``
"weighted" method: the expected number of violating pairs if every spike of the
unit were moved by an independent uniform offset in ``±jitter``. It is a closed
form over the unit's own pairs closer than ``2 * jitter + viol`` samples.

Each pair is counted once, in the fixed time bin of its earlier spike, so the
observed and expected counts of any window are sums over bins. Expected counts
are kept as exact integers scaled by ``(2 * jitter + 1) ** 2``: accumulation is
order independent across chunks, workers and recomputations.

The statistic uses the raw spike train of the unit. The censor (0.3 ms) matches
the 0.3 ms within-unit de-duplication of the RP contamination instead of
removing spikes, as in the reference implementation.
"""

from functools import lru_cache

import numpy as np

try:
    from ._correlograms import _jitter_groups, _jitter_pairs
except ImportError:
    _jitter_groups = _jitter_pairs = None

VERSION = 1
CENSOR_MS = 0.3
VIOLATION_MS = 1.0
JITTER_MS = 20.0
# DARTsort's ``min_jitter``: windows with a smaller expected count are NaN.
MIN_EXPECTED = 4.6
# Window convention shared with the RP curve: 6 h windows centred on every hour.
WINDOW_HALF_BINS = 6
CENTRE_STEP_BINS = 2
# Earlier spikes paired per vectorized block; bounds per-call scratch memory.
BLOCK_SPIKES = 1 << 20
FIELD = 'jitter_contamination_6h_median'


class JitterUnavailable(ValueError):  # noqa: N818
    """The jitter statistic cannot be computed exactly within its budget."""


def _samples(ms, fs):
    # Truncated like DARTsort, robust to float rounding just below an integer.
    return int(np.floor(ms * float(fs) / 1000.0 + 1e-9))


def parameters(fs):
    """Return ``(censor, viol, jitter)`` in samples for a sample rate."""
    fs = float(fs)
    if not np.isfinite(fs) or fs <= 0:
        raise JitterUnavailable('Unsupported jitter sample rate.')
    censor, viol, jitter = (_samples(ms, fs) for ms in (CENSOR_MS, VIOLATION_MS, JITTER_MS))
    if viol <= 0 or viol < censor or jitter <= 0:
        raise JitterUnavailable('Unsupported jitter sample rate.')
    return censor, viol, jitter


def weights(censor, viol, jitter):
    """Float weights ``w[dt]`` for ``dt = 0 .. 2 * jitter + viol`` (reference form)."""
    m = 2 * jitter + 1
    shifts = np.arange(-2 * jitter, 2 * jitter + 1)
    probs = (m - np.abs(shifts)) / (m * m)
    offsets = np.arange(-viol, viol + 1)
    violates = (np.abs(offsets) >= censor).astype(float)
    conv = np.convolve(probs, violates)
    return conv[2 * jitter + viol :]


def integer_weights(censor, viol, jitter):
    """Exact ``w[dt] * (2 * jitter + 1) ** 2`` as int64, and that scale."""
    m = 2 * jitter + 1
    shifts = np.arange(-2 * jitter, 2 * jitter + 1, dtype=np.int64)
    # Partial sums of the triangle instead of np.convolve: integer exact.
    triangle = m - np.abs(shifts)
    cumulative = np.r_[0, np.cumsum(triangle)]
    dt = np.arange(0, 2 * jitter + viol + 1, dtype=np.int64)
    # w[dt] = sum over violating offsets o of triangle[dt - o] (shift dt - o).
    total = np.zeros(len(dt), dtype=np.int64)
    # Violating offsets form two runs: [-viol, -censor] and [censor, viol].
    runs = [(-viol, -censor), (censor, viol)] if censor > 0 else [(-viol, viol)]
    for lo, hi in runs:
        # Shifts dt - hi .. dt - lo, clipped to the triangle's support.
        first = np.clip(dt - hi + 2 * jitter, 0, 4 * jitter + 1)
        last = np.clip(dt - lo + 2 * jitter + 1, 0, 4 * jitter + 1)
        total += cumulative[last] - cumulative[first]
    return total, m * m


@lru_cache(maxsize=16)
def _shared_weights(censor, viol, jitter):
    # One readonly table per geometry, shared by every unit's accumulator.
    table, scale = integer_weights(censor, viol, jitter)
    table.flags.writeable = False
    return table, scale


def pair_counts(
    ticks, done, censor, viol, reach, table, bin_samples, n_bins, observed=None, expected=None
):
    """Per-bin observed and scaled expected counts of pairs whose earlier spike is in
    ``ticks[:done]``. ``ticks`` is sorted and holds every partner of those spikes.

    Work is proportional to the number of pairs closer than ``reach``, vectorized
    over lag ranks; scratch memory is bounded by ``BLOCK_SPIKES``. Counts are
    added to ``observed`` and ``expected`` when given.
    """
    if observed is None:
        observed = np.zeros(n_bins, dtype=np.int64)
    if expected is None:
        expected = np.zeros(n_bins, dtype=np.int64)
    if _jitter_pairs is not None and done and reach == len(table) - 1:
        # Return only the touched time span, even on a multi-year recording.
        first = int(ticks[0]) // bin_samples
        stop = int(ticks[done - 1]) // bin_samples + 1
        if not 0 <= first < stop <= n_bins:
            raise JitterUnavailable('Jitter spike outside the recording grid.')
        rows = _jitter_pairs(
            np.require(ticks, dtype=np.int64, requirements=['C', 'A']),
            done,
            table,
            censor,
            viol,
            bin_samples,
            stop - first,
        )
        obs, exp = np.frombuffer(rows, dtype=np.int64).reshape(2, stop - first)
        if np.any(expected[first:stop] > np.iinfo(np.int64).max - exp):
            raise OverflowError('Jitter expected counter overflow; discard job.')
        observed[first:stop] += obs
        expected[first:stop] += exp
        return observed, expected
    for start in range(0, done, BLOCK_SPIKES):
        stop = min(done, start + BLOCK_SPIKES)
        earlier = np.arange(start, stop, dtype=np.int64)
        obs, exp = _pair_sums(ticks, earlier, censor, viol, reach, table)
        bins = ticks[start:stop] // bin_samples
        if len(bins) and (bins[0] < 0 or bins[-1] >= n_bins):
            raise JitterUnavailable('Jitter spike outside the recording grid.')
        _add_sorted(observed, expected, bins, obs, exp)
    return observed, expected


def _pair_sums(ticks, earlier, censor, viol, reach, table, groups=None):
    """Observed and scaled expected sums over the later partners of each earlier spike.

    ``ticks`` is sorted within each run of equal ``groups`` (one run without groups),
    and ``earlier`` holds sorted positions. Pairs never cross a group boundary.
    """
    n = len(ticks)
    obs = np.zeros(len(earlier), dtype=np.int64)
    exp = np.zeros(len(earlier), dtype=np.int64)
    local = np.arange(len(earlier))
    lag = 1
    # The k-th later spike is farther than the (k-1)-th: the active set of
    # earlier spikes only shrinks, so total work is O(spikes + pairs).
    while len(earlier):
        later = earlier + lag
        inside = later < n
        earlier, later, local = earlier[inside], later[inside], local[inside]
        dt = ticks[later] - ticks[earlier]
        close = dt <= reach
        if groups is not None:
            close &= groups[later] == groups[earlier]
        earlier, dt, local = earlier[close], dt[close], local[close]
        if not len(earlier):
            break
        exp[local] += table[dt]
        obs[local] += (dt >= censor) & (dt <= viol)
        lag += 1
    return obs, exp


def _add_sorted(observed, expected, keys, obs, exp):
    """Add per-spike sums into flat counters at nondecreasing keys, exactly."""
    if not len(keys):
        return
    edges = np.r_[0, np.flatnonzero(np.diff(keys)) + 1]
    indices = keys[edges]
    observed[indices] += np.add.reduceat(obs, edges)
    increments = np.add.reduceat(exp, edges)
    if np.any(expected[indices] > np.iinfo(np.int64).max - increments):
        raise OverflowError('Jitter expected counter overflow; discard job.')
    expected[indices] += increments


class GroupedJitterAccumulator:
    """Counters of many units from one globally time-ordered stream of all spikes.

    Each batch is grouped by unit with one stable sort, then paired in one
    vectorized pass: the per-batch work never loops over units in Python.
    Pending spikes are those within the reach of the last tick, over all units.
    """

    def __init__(self, fs, bin_samples, n_bins, n_units, max_pending=4000000):
        self.censor, self.viol, self.jitter = parameters(fs)
        self.reach = 2 * self.jitter + self.viol
        self.table, self.scale = _shared_weights(self.censor, self.viol, self.jitter)
        self.bin_samples, self.n_bins = int(bin_samples), int(n_bins)
        self.n_units, self.max_pending = int(n_units), int(max_pending)
        self.observed = np.zeros((self.n_units, self.n_bins), dtype=np.int64)
        self.expected = np.zeros((self.n_units, self.n_bins), dtype=np.int64)
        self.pending_ticks = np.empty(0, dtype=np.int64)
        self.pending_units = np.empty(0, dtype=np.int64)
        self.finalized = False

    def feed(self, ticks, units, final=False):
        """Feed spikes in global time order; ``units`` are indices in ``range(n_units)``."""
        if self.finalized:
            raise ValueError('Jitter accumulator finalized twice.')
        ticks, units = np.asarray(ticks), np.asarray(units)
        if ticks.shape != units.shape or ticks.ndim != 1:
            raise JitterUnavailable('Spike ticks and unit indices must align.')
        if len(ticks) and (ticks.dtype.kind not in 'iu' or units.dtype.kind not in 'iu'):
            raise JitterUnavailable('Integer spike ticks and unit indices required.')
        ticks = ticks.astype(np.int64, copy=False)
        units = units.astype(np.int64, copy=False)
        if len(units) and (units.min() < 0 or units.max() >= self.n_units):
            raise JitterUnavailable('Jitter unit index outside the catalog.')
        if len(ticks) and (
            (len(self.pending_ticks) and ticks[0] < self.pending_ticks[-1])
            or np.any(ticks[1:] < ticks[:-1])
        ):
            raise JitterUnavailable('Jitter spike ticks must be monotonic.')
        t = np.concatenate((self.pending_ticks, ticks))
        u = np.concatenate((self.pending_units, units))
        if final:
            done = len(t)
        elif len(t):
            done = int(np.searchsorted(t, t[-1] - self.reach, side='left'))
        else:
            done = 0
        for start in range(0, done, BLOCK_SPIKES):
            # Each block of earlier spikes is paired with all later candidates.
            stop = min(done, start + BLOCK_SPIKES)
            self._count(t[start:], u[start:], stop - start)
        self.pending_ticks, self.pending_units = t[done:].copy(), u[done:].copy()
        if len(self.pending_ticks) > self.max_pending:
            raise JitterUnavailable('Jitter pending spikes exceed memory budget.')
        self.finalized = final

    def _count(self, t, u, done):
        first = int(t[0]) // self.bin_samples
        stop = int(t[done - 1]) // self.bin_samples + 1
        if not 0 <= first < stop <= self.n_bins:
            raise JitterUnavailable('Jitter spike outside the recording grid.')
        span = stop - first
        if _jitter_groups is not None and self.n_units * span <= 1048576:
            # One linear counting sort and a sweep per unit, with scratch
            # restricted to the bins touched by this replay chunk.
            rows = _jitter_groups(
                t,
                u,
                done,
                self.table,
                self.censor,
                self.viol,
                self.bin_samples,
                span,
                self.n_units,
            )
            obs, exp = np.frombuffer(rows, dtype=np.int64).reshape(2, self.n_units, span)
            if np.any(self.expected[:, first:stop] > np.iinfo(np.int64).max - exp):
                raise OverflowError('Jitter expected counter overflow; discard job.')
            self.observed[:, first:stop] += obs
            self.expected[:, first:stop] += exp
            return
        # Candidates are the done spikes and every spike within the reach after them.
        stop = int(np.searchsorted(t, t[done - 1] + self.reach, side='right'))
        t, u = t[:stop], u[:stop]
        order = np.argsort(u, kind='stable')  # Time order within each unit.
        ts, us = t[order], u[order]
        earlier = np.flatnonzero(order < done)
        obs, exp = _pair_sums(
            ts, earlier, self.censor, self.viol, self.reach, self.table, groups=us
        )
        bins = ts[earlier] // self.bin_samples
        if len(bins) and (bins.min() < 0 or bins.max() >= self.n_bins):
            raise JitterUnavailable('Jitter spike outside the recording grid.')
        keys = us[earlier] * self.n_bins + bins
        _add_sorted(self.observed.reshape(-1), self.expected.reshape(-1), keys, obs, exp)

    def finish(self):
        if not self.finalized:
            self.feed(np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), final=True)
        return self.observed, self.expected


class JitterAccumulator:
    """Bounded streaming per-bin counters for one globally ordered spike train."""

    def __init__(self, fs, bin_samples, n_bins, max_pending=1000000):
        self.censor, self.viol, self.jitter = parameters(fs)
        self.reach = 2 * self.jitter + self.viol
        self.table, self.scale = _shared_weights(self.censor, self.viol, self.jitter)
        self.bin_samples, self.n_bins = int(bin_samples), int(n_bins)
        self.max_pending = int(max_pending)
        self.observed = np.zeros(self.n_bins, dtype=np.int64)
        self.expected = np.zeros(self.n_bins, dtype=np.int64)
        self.pending = np.empty(0, dtype=np.int64)
        self.finalized = False

    def feed(self, ticks, final=False):
        if self.finalized:
            raise ValueError('Jitter accumulator finalized twice.')
        ticks = np.asarray(ticks)
        if ticks.ndim != 1 or (len(ticks) and ticks.dtype.kind not in 'iu'):
            raise JitterUnavailable('Integer spike ticks required.')
        ticks = ticks.astype(np.int64, copy=False)
        t = np.concatenate((self.pending, ticks)) if len(self.pending) else ticks
        if len(ticks) and (
            (len(self.pending) and ticks[0] < self.pending[-1]) or np.any(ticks[1:] < ticks[:-1])
        ):
            raise JitterUnavailable('Jitter spike ticks must be monotonic.')
        if final:
            done = len(t)
        elif len(t):
            # Future ticks are >= the last one: earlier spikes farther than the
            # reach from it already have every partner.
            done = int(np.searchsorted(t, t[-1] - self.reach, side='left'))
        else:
            done = 0
        if done:
            pair_counts(
                t,
                done,
                self.censor,
                self.viol,
                self.reach,
                self.table,
                self.bin_samples,
                self.n_bins,
                self.observed,
                self.expected,
            )
        self.pending = t[done:].copy()
        if len(self.pending) > self.max_pending:
            raise JitterUnavailable('Jitter pending spikes exceed memory budget.')
        self.finalized = final

    def finish(self):
        if not self.finalized:
            self.feed(np.empty(0, dtype=np.int64), final=True)
        return self.observed, self.expected


def window_curve(observed, expected, scale):
    """Jitter index in the RP windows: 6 h centred on every hour, NaN below 4.6."""
    observed, expected = np.asarray(observed), np.asarray(expected)
    n_bins = len(observed)
    centres = np.arange(0, n_bins + 1, CENTRE_STEP_BINS)
    lo = np.clip(centres - WINDOW_HALF_BINS, 0, n_bins)
    hi = np.clip(centres + WINDOW_HALF_BINS, 0, n_bins)
    co = np.r_[0, np.cumsum(observed, dtype=np.int64)]
    ce = np.r_[0, np.cumsum(expected, dtype=np.int64)]
    o = (co[hi] - co[lo]).astype(np.float64)
    e = (ce[hi] - ce[lo]) / float(scale)
    valid = e >= MIN_EXPECTED
    with np.errstate(invalid='ignore', divide='ignore'):
        index = np.where(valid, o / np.where(valid, e, 1.0), np.nan)
    return centres / 2, index


def _finite_or_none(value):
    value = float(value)
    return value if np.isfinite(value) else None


def summary_scalars(observed, expected, scale):
    """JSON-safe scalars: totals, whole-recording index and the windowed median."""
    _, curve = window_curve(observed, expected, scale)
    finite = curve[np.isfinite(curve)]
    total_observed = int(np.sum(observed, dtype=np.int64))
    total_expected = int(np.sum(expected, dtype=np.int64)) / float(scale)
    return {
        'jitter_observed_total': total_observed,
        'jitter_expected_total': total_expected,
        'jitter_index': _finite_or_none(total_observed / total_expected)
        if total_expected >= MIN_EXPECTED
        else None,
        'jitter_median': _finite_or_none(np.median(finite)) if len(finite) else None,
    }


def jitter_binding(fs):
    """Scientific parameters that make stored jitter counters comparable."""
    censor, viol, jitter = parameters(fs)
    return {
        'version': VERSION,
        'censor_samples': censor,
        'violation_samples': viol,
        'jitter_samples': jitter,
        'min_expected': MIN_EXPECTED,
        'scale': (2 * jitter + 1) ** 2,
    }


SIDECAR = '_phy_jitter_contamination.json'
SIDECAR_FORMAT = 'phy_jitter_contamination'
SIDECAR_MAX_BYTES = 16777216


def sidecar_document(units, observed, expected, fs, revision, identity):
    """Derived per-unit medians of a complete sorting, bound to its revision.

    Not curation metadata: labels, lineage and the assignment revision ignore it.
    """
    from .source import hash_json

    binding = jitter_binding(fs)
    document = {
        'format': SIDECAR_FORMAT,
        'format_version': 1,
        'revision': revision,
        'coordinate_sha256': identity,
        'parameters': binding,
        'field': FIELD,
        'units': {
            str(int(unit)): summary_scalars(observed[i], expected[i], binding['scale'])[
                'jitter_median'
            ]
            for i, unit in enumerate(units)
        },
    }
    document['sha256'] = hash_json(document)
    return document


def read_sidecar(directory, fs, revision, identity):
    """``{unit: median or None}`` of a sorting's sidecar, or None if absent or stale."""
    import json
    from pathlib import Path

    from .source import hash_json

    path = Path(directory) / SIDECAR
    try:
        if not path.is_file() or path.stat().st_size > SIDECAR_MAX_BYTES:
            return None
        document = json.loads(path.read_text(encoding='utf-8'))
        if (
            not isinstance(document, dict)
            or document.get('format') != SIDECAR_FORMAT
            or document.get('format_version') != 1
            or document.get('revision') != revision
            or document.get('field') != FIELD
            or document.get('coordinate_sha256') != identity
            or document.pop('sha256', None) != hash_json(document)
            or document.get('parameters') != jitter_binding(fs)
            or not isinstance(document.get('units'), dict)
        ):
            return None
        values = {}
        for key, value in document['units'].items():
            unit = int(key)
            if str(unit) != key or unit < 0:
                return None
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not np.isfinite(value)
                or value < 0
            ):
                return None
            values[unit] = None if value is None else float(value)
        return values
    except (OSError, ValueError, TypeError, RecursionError, OverflowError):
        return None


def attach_curve(result, fs):
    """Add the readonly curve and scalars to a result with jitter counters."""
    scale = jitter_binding(fs)['scale']
    centres, curve = window_curve(result['jitter_observed'], result['jitter_expected'], scale)
    curve.flags.writeable = False
    result.update(summary_scalars(result['jitter_observed'], result['jitter_expected'], scale))
    result['jitter_contamination'] = curve
    return result
