"""Test plotting utilities."""


# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import numpy as np
from numpy.testing import assert_allclose as ac
from numpy.testing import assert_array_equal as ae
from pytest import raises

from ..utils import BatchAccumulator, _in_polygon, _load_shader, _tesselate_histogram

# ------------------------------------------------------------------------------
# Test utilities
# ------------------------------------------------------------------------------


def test_load_shader():
    assert 'main()' in _load_shader('simple.vert')


def test_tesselate_histogram():
    n = 7
    hist = np.arange(n)
    t_hist = _tesselate_histogram(hist)
    assert t_hist.shape == (6 * n, 2)
    ac(t_hist[0], [0, 0])
    ac(t_hist[-3], [n, n - 1])
    ac(t_hist[-1], [n, 0])


def test_accumulator():
    b = BatchAccumulator()
    with raises(AttributeError):
        b.doesnotexist
    b.add({'x': np.ones(4), 'y': 2}, n_items=4)
    b.add({'x': np.zeros(2), 'y': 1}, n_items=2)
    x = np.array([[1, 1, 1, 1, 0, 0]]).T
    y = np.array([[2, 2, 2, 2, 1, 1]]).T
    ae(b.x, x)
    ae(b.y, y)
    assert tuple(b.data.keys()) == ('x', 'y')
    ae(b.data.x, x)
    ae(b.data.y, y)


def test_in_polygon():
    polygon = [[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]
    points = np.random.uniform(size=(100, 2), low=-1, high=1)
    idx_expected = np.nonzero(
        (points[:, 0] > 0) & (points[:, 1] > 0) & (points[:, 0] < 1) & (points[:, 1] < 1)
    )[0]
    idx = np.nonzero(_in_polygon(points, polygon))[0]
    ae(idx, idx_expected)


def test_grid_indices_share_storage_until_upload():
    from phylib.utils import Bunch

    batch = BatchAccumulator()
    for pair in [(1, 2), (3, 4)]:
        batch.add(Bunch(), n_items=1, n_vertices=42, box_index=pair)
    assert batch.items['box_index'][0].strides[0] == 0
    np.testing.assert_array_equal(batch.box_index, np.repeat([[1, 2], [3, 4]], 42, axis=0))
