"""Owned VBO capacity, deferred retirement and borrowed-buffer isolation."""

import os

import numpy as np
import pytest

from phy.plot.gloo import VertexBuffer, gl
from phy.plot.gloo.variable import Attribute


def values(attribute):
    return np.asarray(attribute.data).view(np.float32).reshape(-1, 2)


def test_owned_capacity_reuses_exact_logical_prefix_and_copies_input():
    attribute = Attribute(None, 'a_value', gl.GL_FLOAT_VEC2)
    source = np.arange(10, dtype=np.float32).reshape(5, 2)
    attribute.set_data(source)
    owned = attribute._owned_buffer
    assert attribute.size == 5
    source[:] = -1
    np.testing.assert_array_equal(values(attribute), np.arange(10).reshape(5, 2))
    owned._pending_data = None
    short = np.arange(6, dtype=np.float32).reshape(3, 2) + 100
    attribute.set_data(short)
    assert attribute._owned_buffer is owned and len(owned) == 5
    assert attribute.size == 3 and attribute.data.stride == 8 and attribute.data.offset == 0
    assert owned.pending_data == (0, 24)
    np.testing.assert_array_equal(values(attribute), short)
    owned._pending_data = None
    attribute.set_data(np.zeros((0, 2), dtype=np.float32))
    assert attribute.size == 0 and attribute._owned_buffer is owned
    attribute.set_data(np.ones((5, 2), dtype=np.float64))
    assert attribute.size == 5 and attribute._owned_buffer is owned
    np.testing.assert_array_equal(values(attribute), np.ones((5, 2)))


def test_growing_retirement_occurs_at_activation_and_never_queues_uncreated_buffers(monkeypatch):
    attribute = Attribute(None, 'a_value', gl.GL_FLOAT_VEC2)
    attribute.set_data(np.zeros((2, 2), dtype=np.float32))
    first = attribute._owned_buffer
    first._handle = 17  # Simulate one completed GPU allocation.
    deleted = []
    context = [False]

    def delete(buffer):
        assert context[0]
        deleted.append(buffer.handle)

    monkeypatch.setattr(VertexBuffer, '_delete', delete)
    monkeypatch.setattr(VertexBuffer, 'activate', lambda buffer: None)
    monkeypatch.setattr(gl, 'glEnableVertexAttribArray', lambda *a: None)
    monkeypatch.setattr(gl, 'glVertexAttribPointer', lambda *a: None)
    attribute.set_data(np.ones((3, 2), dtype=np.float32))
    attribute.set_data(np.ones((4, 2), dtype=np.float32))
    assert len(attribute._retired_buffers) == 1 and attribute._retired_buffers[0] is first
    assert not deleted
    context[0] = True  # Attribute activation is called inside the render context.
    attribute._activate()
    assert deleted == [17] and not attribute._retired_buffers
    assert first.handle == -1
    attribute._activate()
    assert deleted == [17]


def test_borrowed_buffer_is_neither_mutated_nor_retired_by_array_assignment():
    attribute = Attribute(None, 'a_value', gl.GL_FLOAT_VEC2)
    borrowed = np.zeros(3, dtype=[('a_value', np.float32, (2,))]).view(VertexBuffer)
    borrowed._handle = 19
    attribute.set_data(borrowed)
    assert attribute.data is borrowed and attribute._owned_buffer is None
    attribute.set_data(np.ones((3, 2), dtype=np.float32))
    assert attribute._owned_buffer is not borrowed and not attribute._retired_buffers
    assert borrowed.handle == 19
    np.testing.assert_array_equal(np.asarray(borrowed)['a_value'], np.zeros((3, 2)))


def test_explicit_view_of_owned_storage_keeps_owner_and_generic_switch_retires_it():
    attribute = Attribute(None, 'a_value', gl.GL_FLOAT_VEC2)
    attribute.set_data(np.zeros((5, 2), dtype=np.float32))
    owned = attribute._owned_buffer
    owned._handle = 23
    view = owned[:2]
    attribute.set_data(view)
    assert attribute.data is view and attribute._owned_buffer is owned
    assert not attribute._retired_buffers
    attribute.set_data(np.ones((1, 2), dtype=np.float32))
    assert attribute._owned_buffer is owned and attribute.size == 1
    attribute.set_data((0.5, 0.7))
    assert attribute._generic and attribute._owned_buffer is None
    assert len(attribute._retired_buffers) == 1 and attribute._retired_buffers[0] is owned


@pytest.mark.skipif(
    os.environ.get('QT_QPA_PLATFORM', 'offscreen') == 'offscreen',
    reason='Requires a real native OpenGL context.',
)
def test_native_buffer_handles_reuse_shrink_and_retire_on_growth(qtbot, tmp_path):
    from phy.gui import GUI
    from phy.plot import PlotCanvas
    from phy.plot.visuals import PatchVisual

    gui = GUI(config_dir=tmp_path / 'config')
    qtbot.addWidget(gui)
    gui.resize(400, 300)
    canvas = PlotCanvas()
    gui.add_view(canvas)
    visual = PatchVisual(primitive_type='triangles')
    canvas.add_visual(visual)

    def upload(rows):
        canvas.update_visual(visual, pos=np.zeros((rows, 2), dtype=np.float32))
        canvas.update()
        attribute = visual.program._attributes['a_position']
        qtbot.waitUntil(
            lambda: (
                attribute._owned_buffer.handle > 0
                and attribute._owned_buffer.pending_data is None
                and not attribute._retired_buffers
            )
        )
        frame = canvas.grabFramebuffer()
        assert not frame.isNull()

    try:
        gui.show()
        qtbot.waitExposed(gui)
        upload(6)
        attribute = visual.program._attributes['a_position']
        first = attribute._owned_buffer
        handle = first.handle
        assert handle > 0
        upload(3)
        assert attribute._owned_buffer is first and first.handle == handle
        assert attribute.size == 3 and first.pending_data is None
        upload(12)
        assert attribute._owned_buffer is not first and attribute._owned_buffer.handle > 0
        assert first.handle == -1 and not attribute._retired_buffers
        assert attribute.size == 12
    finally:
        gui.close()
