"""Cached per-unit table values in bounded mode equal their uncached definitions."""

from types import SimpleNamespace

import numpy as np
from matplotlib.font_manager import FontProperties

from phy.apps.large_recording.stability import UnitStabilityView
from phy.apps.large_recording.tests.test_adapter import make_controller


def _sorting_main_template(controller, cluster_id):
    rows = controller.supervisor.clustering.spikes_per_cluster[cluster_id]
    template_ids, counts = np.unique(controller.model.spike_templates[rows], return_counts=True)
    return template_ids[np.argmax(counts)]


def _check_all(controller):
    for unit in controller.supervisor.clustering.cluster_ids:
        expected = _sorting_main_template(controller, unit)
        for _ in range(2):  # cold, then cached
            got = controller.get_template_for_cluster(unit)
            assert got == expected and type(got) is type(expected)


def test_template_for_cluster_follows_membership_through_merge_split_undo(tmp_path):
    _, controller = make_controller(tmp_path)
    supervisor = controller.supervisor
    clustering = supervisor.clustering
    try:
        _check_all(controller)
        cache = controller._derived_cache('template_for_cluster')
        unit = int(clustering.cluster_ids[0])
        identity = cache[unit][0]
        assert identity() is clustering.spikes_per_cluster[unit]

        supervisor.merge([0, 1], to=100)
        _check_all(controller)
        supervisor.split_source_amplitude(2, 4)
        _check_all(controller)
        supervisor.undo()
        _check_all(controller)
        supervisor.redo()
        _check_all(controller)
        supervisor.restore_parents(100)
        _check_all(controller)
        supervisor.undo()
        _check_all(controller)
    finally:
        controller.close()


def test_bincount_and_sorting_agree_on_ties():
    st = np.array([5, 2, 5, 2, 9], dtype=np.uint32)
    template_ids, counts = np.unique(st, return_counts=True)
    assert np.argmax(np.bincount(st)) == template_ids[np.argmax(counts)] == 2


def test_best_channels_and_amplitude_are_cached_copies(tmp_path):
    _, controller = make_controller(tmp_path)
    try:
        unit = int(controller.supervisor.clustering.cluster_ids[0])
        template_id = controller.get_template_for_cluster(unit)
        expected = np.array(controller.model.get_template(template_id).channel_ids)
        first = controller.get_best_channels(unit)
        np.testing.assert_array_equal(first, expected)
        first[...] = -1  # a caller mutating its result must not affect others
        np.testing.assert_array_equal(controller.get_best_channels(unit), expected)

        amplitude = controller.get_template_amplitude(template_id)
        waveforms = controller.model.get_template_waveforms(template_id)
        assert amplitude == (waveforms.max(axis=0) - waveforms.min(axis=0)).max()
        assert controller.get_template_amplitude(template_id) == amplitude
    finally:
        controller.close()


class _Renderer:
    def __init__(self):
        self.calls = 0

    def get_text_width_height_descent(self, s, prop, ismath=False):
        self.calls += 1
        return 7.0 * len(s) * prop.get_size() / 10, 10.0, 2.0


class _Text:
    def __init__(self, s, size=10):
        self.s = s
        self.prop = FontProperties(size=size)

    def get_text(self):
        return self.s

    def set_text(self, s):
        self.s = s

    def get_fontproperties(self):
        return self.prop


def _wrap(view, text, width, renderer):
    UnitStabilityView._wrap_text(view, text, width, renderer)
    return text.get_text()


def test_wrap_cache_is_exact_per_width_font_and_renderer():
    view = SimpleNamespace(_font_key=UnitStabilityView._font_key, _WRAP_CACHE_MAX=4096)
    words = 'refractory period contamination over the last six hours of recording'
    renderer = _Renderer()
    first = _wrap(view, _Text(words), 150, renderer)
    assert '\n' in first
    n = renderer.calls
    assert _wrap(view, _Text(words), 150, renderer) == first and renderer.calls == n

    # Rewrapping an already wrapped text starts from its source.
    text = _Text(words)
    _wrap(view, text, 150, renderer)
    assert _wrap(view, text, 400, renderer) == _wrap(view, _Text(words), 400, _Renderer())

    # Widths that round alike but wrap differently are separate entries.
    a = _Text('ab cd')
    b = _Text('ab cd')
    assert _wrap(view, a, 35.04, renderer) != _wrap(view, b, 34.96, renderer)

    # A different font size or renderer measures again.
    n = renderer.calls
    _wrap(view, _Text(words, size=12), 150, renderer)
    assert renderer.calls > n
    other = _Renderer()
    _wrap(view, _Text(words), 150, other)
    assert other.calls > 0
