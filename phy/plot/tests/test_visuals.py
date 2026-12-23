"""Test visuals."""


# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import os

import numpy as np

from phy.utils.color import _random_color

from ..transform import NDC, Rotate, range_transform
from ..visuals import (
    HistogramVisual,
    ImageVisual,
    LineAggGeomVisual,
    LineVisual,
    PatchVisual,
    PlotAggVisual,
    PlotVisual,
    PolygonVisual,
    ScatterVisual,
    TextVisual,
    UniformPlotVisual,
    UniformScatterVisual,
)
from . import show_and_wait

# ------------------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------------------


def _test_visual(qtbot, c, v, stop=False, **kwargs):
    c.add_visual(v)
    data = v.validate(**kwargs)
    assert v.vertex_count(**data) >= 0
    v.set_data(**kwargs)
    show_and_wait(qtbot, c)
    if os.environ.get('PHY_TEST_STOP', None) or stop:  # pragma: no cover
        qtbot.stop()
    v.close()
    c.close()


# ------------------------------------------------------------------------------
# Test scatter visual
# ------------------------------------------------------------------------------


def test_scatter_empty(qtbot, canvas):
    _test_visual(qtbot, canvas, ScatterVisual(), x=np.zeros(0), y=np.zeros(0))


def test_scatter_markers(qtbot, canvas_pz):
    n = 100
    x = 0.2 * np.random.randn(n)
    y = 0.2 * np.random.randn(n)

    _test_visual(qtbot, canvas_pz, ScatterVisual(marker='vbar'), x=x, y=y, data_bounds='auto')


def test_scatter_custom(qtbot, canvas_pz):
    n = 100

    # Random position.
    pos = 0.2 * np.random.randn(n, 2)

    # Random colors.
    c = np.random.uniform(0.4, 0.7, size=(n, 4))
    c[:, -1] = 0.5

    # Random sizes
    s = 5 + 20 * np.random.rand(n)

    _test_visual(qtbot, canvas_pz, ScatterVisual(), pos=pos, color=c, size=s)


# ------------------------------------------------------------------------------
# Test patch visual
# ------------------------------------------------------------------------------


def test_patch_empty(qtbot, canvas):
    _test_visual(qtbot, canvas, PatchVisual(), x=np.zeros(0), y=np.zeros(0))


def test_patch_1(qtbot, canvas_pz):
    n = 100
    x = 0.2 * np.random.randn(n)
    y = 0.2 * np.random.randn(n)

    _test_visual(qtbot, canvas_pz, PatchVisual(), x=x, y=y, data_bounds='auto')


def test_patch_2(qtbot, canvas_pz):
    n = 100

    # Random position.
    pos = 0.2 * np.random.randn(n, 2)

    # Random colors.
    c = np.random.uniform(0.4, 0.7, size=(n, 4))
    c[:, -1] = 0.5

    v = PatchVisual(primitive_type='triangles')
    canvas_pz.add_visual(v)
    v.set_data(pos=pos, color=c)
    show_and_wait(qtbot, canvas_pz)
    v.set_color((1, 1, 0, 1))
    canvas_pz.update()
    if os.environ.get('PHY_TEST_STOP', None):  # pragma: no cover
        qtbot.stop()
    v.close()
    canvas_pz.close()


# ------------------------------------------------------------------------------
# Test uniform scatter visual
# ------------------------------------------------------------------------------


def test_uniform_scatter_empty(qtbot, canvas):
    _test_visual(qtbot, canvas, UniformScatterVisual(), x=np.zeros(0), y=np.zeros(0))


def test_uniform_scatter_markers(qtbot, canvas_pz):
    n = 100
    x = 0.2 * np.random.randn(n)
    y = 0.2 * np.random.randn(n)

    _test_visual(
        qtbot, canvas_pz, UniformScatterVisual(marker='vbar'), x=x, y=y, data_bounds='auto'
    )


def test_uniform_scatter_custom(qtbot, canvas_pz):
    n = 100

    # Random position.
    pos = 0.2 * np.random.randn(n, 2)

    _test_visual(
        qtbot,
        canvas_pz,
        UniformScatterVisual(
            color=_random_color() + (0.5,),
            size=10.0,
        ),
        pos=pos,
        masks=np.linspace(0.0, 1.0, n),
        data_bounds=None,
    )


# ------------------------------------------------------------------------------
# Test plot visual
# ------------------------------------------------------------------------------


def test_plot_empty(qtbot, canvas):
    y = np.zeros((1, 0))
    _test_visual(qtbot, canvas, PlotVisual(), y=y)


def test_plot_0(qtbot, canvas_pz):
    y = np.zeros((1, 10))
    _test_visual(qtbot, canvas_pz, PlotVisual(), y=y)


def test_plot_1(qtbot, canvas_pz):
    y = 0.2 * np.random.randn(10)
    _test_visual(qtbot, canvas_pz, PlotVisual(), y=y, data_bounds='auto')


def test_plot_color(qtbot, canvas_pz):
    v = PlotVisual()
    canvas_pz.add_visual(v)
    data = v.validate(y=0.2 * np.random.randn(10), data_bounds='auto')
    assert v.vertex_count(**data) >= 0
    v.set_data(**data)
    v.set_color(np.random.uniform(low=0.5, high=0.9, size=(10, 4)))
    show_and_wait(qtbot, canvas_pz)
    canvas_pz.close()


def test_plot_2(qtbot, canvas_pz):
    n_signals = 50
    n_samples = 10
    y = 20 * np.random.randn(n_signals, n_samples)

    # Signal colors.
    c = np.random.uniform(0.5, 1, size=(n_signals, 4))
    c[:, 3] = 0.5

    # Depth.
    depth = np.linspace(0.0, -1.0, n_signals)

    _test_visual(
        qtbot, canvas_pz, PlotVisual(), y=y, depth=depth, data_bounds=[-1, -50, 1, 50], color=c
    )


def test_plot_shared_data_bounds_are_broadcast(qtbot, canvas_pz):
    n_signals = 5
    n_samples = 10
    visual = PlotVisual()
    canvas_pz.add_visual(visual)

    visual.set_data(
        y=np.random.randn(n_signals, n_samples),
        data_bounds=[-1, -2, 1, 2],
    )
    assert visual.data_range.from_bounds.shape == (1, 4)

    data_bounds = np.tile([-1.0, -2.0, 1.0, 2.0], (n_signals, 1))
    data_bounds[:, 3] += np.arange(n_signals)
    visual.set_data(
        y=np.random.randn(n_signals, n_samples),
        data_bounds=data_bounds,
    )
    assert visual.data_range.from_bounds.shape == (n_signals * n_samples, 4)

    show_and_wait(qtbot, canvas_pz)
    canvas_pz.close()


def test_plot_gpu_attributes_preserve_values(qtbot, canvas_pz):
    x = [np.array([-1.0, 1.0]), np.array([-1.0, 0.0, 1.0])]
    y = [np.array([0.0, 0.5]), np.array([-0.5, 0.0, 0.5])]
    color = np.array([[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 0.5]])
    masks = np.array([0.25, 0.75])
    depth = np.array([-0.25, -0.75])
    counts = [len(values) for values in y]

    visual = PlotVisual()
    canvas_pz.add_visual(visual)
    visual.set_data(
        x=x,
        y=y,
        color=color,
        masks=masks,
        depth=depth,
        data_bounds=NDC,
    )

    def attribute(name):
        return np.asarray(visual.program._attributes[name]._data)[name]

    expected_position = np.c_[
        np.concatenate(x),
        np.concatenate(y),
        np.repeat(depth, counts),
    ].astype(np.float32)
    expected_color = np.repeat(color.astype(np.float32), counts, axis=0)
    expected_signal_index = np.repeat(np.arange(len(y), dtype=np.float32), counts).reshape((-1, 1))
    expected_masks = np.repeat(masks.astype(np.float32)[:, np.newaxis] * 0.99999, counts, axis=0)

    np.testing.assert_array_equal(attribute('a_position'), expected_position)
    np.testing.assert_array_equal(attribute('a_color'), expected_color)
    np.testing.assert_array_equal(attribute('a_signal_index'), expected_signal_index)
    np.testing.assert_allclose(attribute('a_mask'), expected_masks)

    show_and_wait(qtbot, canvas_pz)
    canvas_pz.close()


def test_plot_shared_x_axis(qtbot, canvas_pz):
    x = np.array([-1.0, 0.0, 1.0])
    y = np.array([[0.0, 0.5, 1.0], [1.0, 0.5, 0.0]])
    visual = PlotVisual()
    canvas_pz.add_visual(visual)

    data = visual.validate(x=x, y=y, data_bounds=NDC)
    assert len(data.x) == len(y)
    assert all(row is x for row in data.x)
    visual.set_data(x=x, y=y, data_bounds=NDC)

    position = np.asarray(visual.program._attributes['a_position']._data)['a_position']
    expected = np.c_[
        np.tile(x, len(y)),
        y.ravel(),
        np.zeros(y.size),
    ].astype(np.float32)
    np.testing.assert_array_equal(position, expected)

    show_and_wait(qtbot, canvas_pz)
    canvas_pz.close()


def test_plot_list(qtbot, canvas_pz):
    y = [0.25 * np.random.randn(i) for i in (5, 20, 50)]
    c = [[0, 0, 1, 1], [0, 0, 1, 1], [0, 0, 1, 1]]
    masks = [0.0, 0.5, 1.0]

    _test_visual(qtbot, canvas_pz, PlotVisual(), y=y, color=c, masks=masks)


# ------------------------------------------------------------------------------
# Test uniform plot visual
# ------------------------------------------------------------------------------


def test_uniform_plot_empty(qtbot, canvas):
    y = np.zeros((1, 0))
    _test_visual(qtbot, canvas, UniformPlotVisual(), y=y)


def test_uniform_plot_0(qtbot, canvas_pz):
    y = np.zeros((1, 10))
    _test_visual(qtbot, canvas_pz, UniformPlotVisual(), y=y)


def test_uniform_plot_1(qtbot, canvas_pz):
    y = 0.2 * np.random.randn(10)
    _test_visual(qtbot, canvas_pz, UniformPlotVisual(), y=y, masks=0.5, data_bounds=NDC)


def test_uniform_plot_2(qtbot, canvas_pz):
    y = 0.2 * np.random.randn(10)
    _test_visual(qtbot, canvas_pz, UniformPlotVisual(), y=y, masks=0.5, data_bounds='auto')


def test_uniform_plot_list(qtbot, canvas_pz):
    y = [np.random.randn(i) for i in (5, 20)]

    _test_visual(
        qtbot, canvas_pz, UniformPlotVisual(color=(1.0, 0.0, 0.0, 1.0)), y=y, masks=[0.1, 0.9]
    )


# ------------------------------------------------------------------------------
# Test histogram visual
# ------------------------------------------------------------------------------


def test_grid_positions_match_transformed_histograms():
    from ..utils import _tesselate_histogram

    visual = HistogramVisual()
    hist = np.random.default_rng(42).random((5, 501))
    ylim = np.array([0.0, 1e-12, 0.1, 1.0, 9.0])[:, None]
    bounds = np.c_[np.zeros((5, 2)), np.full(5, 501), ylim]
    positions = np.vstack([_tesselate_histogram(row) for row in hist])
    expected = range_transform(np.repeat(bounds, 501 * 6, axis=0), np.atleast_2d(NDC), positions)
    np.testing.assert_array_equal(visual._grid_positions(hist, ylim), expected.astype(np.float32))


def test_histogram_empty(qtbot, canvas):
    hist = np.zeros((1, 0))
    _test_visual(qtbot, canvas, HistogramVisual(), hist=hist)


def test_histogram_0(qtbot, canvas_pz):
    hist = np.zeros((10,))
    _test_visual(qtbot, canvas_pz, HistogramVisual(), hist=hist)


def test_histogram_1(qtbot, canvas_pz):
    hist = np.random.rand(1, 10)
    _test_visual(qtbot, canvas_pz, HistogramVisual(), hist=hist)


def test_histogram_2(qtbot, canvas_pz):
    n_hists = 5
    hist = np.random.rand(n_hists, 21)

    # Histogram colors.
    c = np.random.uniform(0.3, 0.6, size=(n_hists, 4))
    c[:, 3] = 1

    _test_visual(
        qtbot, canvas_pz, HistogramVisual(), hist=hist, color=c, ylim=2 * np.ones(n_hists)
    )


def test_histogram_3(qtbot, canvas_pz):
    hist = np.random.rand(1, 100)
    visual = HistogramVisual()
    visual.transforms.add(Rotate())
    _test_visual(qtbot, canvas_pz, visual, hist=hist)


# ------------------------------------------------------------------------------
# Test image visual
# ------------------------------------------------------------------------------


def test_image_empty(qtbot, canvas):
    image = np.zeros((0, 0, 4))
    _test_visual(qtbot, canvas, ImageVisual(), image=image)


def test_image_1(qtbot, canvas):
    image = np.zeros((2, 2, 4))
    image[0, 0, 0] = 1
    image[1, 1, 1] = 2
    image[..., 3] = 1
    _test_visual(qtbot, canvas, ImageVisual(), image=image)


def test_image_2(qtbot, canvas):
    n = 100
    _test_visual(
        qtbot, canvas, ImageVisual(), image=np.random.uniform(low=0.5, high=0.9, size=(n, n, 4))
    )


# ------------------------------------------------------------------------------
# Test line visual
# ------------------------------------------------------------------------------


def test_line_empty(qtbot, canvas):
    pos = np.zeros((0, 4))
    _test_visual(qtbot, canvas, LineVisual(), pos=pos)


def test_line_0(qtbot, canvas_pz):
    n = 10
    y = np.linspace(-0.5, 0.5, 10)
    pos = np.c_[-np.ones(n), y, np.ones(n), y]
    color = np.random.uniform(0.5, 0.9, (n, 4))
    _test_visual(qtbot, canvas_pz, LineVisual(), pos=pos, color=color, data_bounds=[-1, -1, 1, 1])


# ------------------------------------------------------------------------------
# Test line agg geom
# ------------------------------------------------------------------------------


def test_line_agg_geom_0(qtbot, canvas_pz):
    n = 1024
    T = np.linspace(0, 10 * 2 * np.pi, n)
    R = np.linspace(0, 0.5, n)
    P = np.zeros((n, 2), dtype=np.float64)
    P[:, 0] = np.cos(T) * R
    P[:, 1] = np.sin(T) * R
    P = range_transform([NDC], [[0, 0, 1034, 1034]], P)

    color = np.random.uniform(0.5, 0.9, 4)
    _test_visual(qtbot, canvas_pz, LineAggGeomVisual(), pos=P, color=color)


# ------------------------------------------------------------------------------
# Test plot agg
# ------------------------------------------------------------------------------


def test_plot_agg_empty(qtbot, canvas_pz):
    _test_visual(qtbot, canvas_pz, PlotAggVisual(), y=[])


def test_plot_agg_1(qtbot, canvas_pz):
    t = np.linspace(-np.pi, np.pi, 8)
    t = t[:-1]
    x = 0.5 * np.cos(t)
    y = 0.5 * np.sin(t)

    _test_visual(qtbot, canvas_pz, PlotAggVisual(closed=True), x=x, y=y, data_bounds='auto')


def test_plot_agg_2(qtbot, canvas_pz):
    n_signals = 100
    n_samples = 1000

    x = np.linspace(-1.0, 1.0, n_samples)
    y = np.sin(10 * x) * 0.1

    x = np.tile(x, (n_signals, 1))
    y = np.tile(y, (n_signals, 1))
    y -= np.linspace(-1, 1, n_signals)[:, np.newaxis]

    color = np.random.uniform(low=0.5, high=0.9, size=(n_signals, 4))
    depth = np.random.uniform(low=0, high=1, size=n_signals)
    masks = np.random.uniform(low=0, high=1, size=n_signals)

    _test_visual(
        qtbot,
        canvas_pz,
        PlotAggVisual(),
        x=x,
        y=y,
        color=color,
        depth=depth,
        masks=masks,
        data_bounds=NDC,
    )


# ------------------------------------------------------------------------------
# Test polygon visual
# ------------------------------------------------------------------------------


def test_polygon_empty(qtbot, canvas):
    pos = np.zeros((0, 2))
    _test_visual(qtbot, canvas, PolygonVisual(), pos=pos)


def test_polygon_0(qtbot, canvas_pz):
    n = 9
    x = 0.5 * np.cos(np.linspace(0.0, 2 * np.pi, n))
    y = 0.5 * np.sin(np.linspace(0.0, 2 * np.pi, n))
    pos = np.c_[x, y]
    _test_visual(qtbot, canvas_pz, PolygonVisual(), pos=pos)


# ------------------------------------------------------------------------------
# Test text visual
# ------------------------------------------------------------------------------


def test_text_empty(qtbot, canvas):
    pos = np.zeros((0, 2))
    _test_visual(qtbot, canvas, TextVisual(), pos=pos, text=[])
    _test_visual(qtbot, canvas, TextVisual())


def test_text_0(qtbot, canvas_pz):
    _test_visual(qtbot, canvas_pz, TextVisual(), text='hello')


def test_text_1(qtbot, canvas_pz):
    text = '0123456789'
    text = [text[:n] for n in range(1, 11)]

    pos = np.c_[np.linspace(-0.5, 0.5, 10), np.linspace(-0.5, 0.5, 10)]
    color = np.ones((10, 4))
    color[:, 2] = 0

    _test_visual(qtbot, canvas_pz, TextVisual(font_size=32), pos=pos, text=text, color=color)


def test_text_2(qtbot, canvas_pz):
    c = canvas_pz

    text = ['12345'] * 5
    pos = [[0, 0], [-0.5, +0.5], [+0.5, +0.5], [-0.5, -0.5], [+0.5, -0.5]]
    anchor = [[0, 0], [-1, +1], [+1, +1], [-1, -1], [+1, -1]]

    v = TextVisual()
    c.add_visual(v)
    v.set_data(pos=pos, text=text, anchor=anchor, data_bounds=NDC)

    v = ScatterVisual()
    c.add_visual(v)
    v.set_data(pos=pos, data_bounds=None)

    v.set_marker_size(10)
    v.set_color(np.random.uniform(low=0.5, high=0.9, size=(v.n_vertices, 4)))

    show_and_wait(qtbot, c)

    if os.environ.get('PHY_TEST_STOP', None):  # pragma: no cover
        qtbot.stop()
    c.close()


def test_text_3(qtbot, canvas_pz):
    text = '0123456789'
    text = [text] * 10

    _test_visual(
        qtbot,
        canvas_pz,
        TextVisual(color=(1, 1, 0, 1)),
        pos=[(0, 0)] * 10,
        text=text,
        anchor=[(1, -1 - 2 * i) for i in range(5)] + [(-1 - 2 * i, 1) for i in range(5)],
    )
