"""Test gui."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import logging

import pytest
from phylib.utils import connect, emit, unconnect
from pytest import raises

from phy.plot import BaseCanvas

from ..gui import (
    GUI,
    Actions,
    _try_get_matplotlib_canvas,
    _try_get_opengl_canvas,
)
from ..qt import QApplication, QDockWidget, QLabel, QMessageBox, QSizePolicy, Qt, QWidget
from . import show_and_wait

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------------------
# Utilities and fixtures
# ------------------------------------------------------------------------------


def _create_canvas():
    """Create a GL view."""
    c = BaseCanvas()
    return c


# ------------------------------------------------------------------------------
# Test views
# ------------------------------------------------------------------------------


def test_matplotlib_view():
    from matplotlib.pyplot import Figure

    assert isinstance(_try_get_matplotlib_canvas(Figure()), QWidget)
    assert isinstance(_try_get_opengl_canvas(Figure()), Figure)

    class MyFigure:
        figure = Figure()

    assert isinstance(_try_get_matplotlib_canvas(MyFigure()), QWidget)

    class Canvas:
        figure = Figure()

    class MyFigure:
        canvas = Canvas()

    assert isinstance(_try_get_matplotlib_canvas(MyFigure()), QWidget)


def test_opengl_view():
    from phy.plot.base import BaseCanvas

    assert isinstance(_try_get_opengl_canvas(BaseCanvas()), QWidget)
    assert isinstance(_try_get_matplotlib_canvas(BaseCanvas()), BaseCanvas)

    class MyFigure:
        canvas = BaseCanvas()

    assert isinstance(_try_get_opengl_canvas(MyFigure()), QWidget)


# ------------------------------------------------------------------------------
# Test GUI
# ------------------------------------------------------------------------------


def test_closed_notification_follows_accepted_close(qtbot, tmp_path):
    gui = GUI(config_dir=tmp_path)
    qtbot.addWidget(gui)
    closed = []

    @connect(event='close', sender=gui)
    def reject(sender):
        return False

    @connect(event='closed', sender=gui)
    def accepted(sender):
        assert sender._closed
        closed.append(sender)

    try:
        gui.show()
        assert not gui.close()
        assert not gui._closed and not closed
        unconnect(reject)
        assert gui.close()
        assert closed == [gui]
        gui.close()
        assert closed == [gui]
    finally:
        unconnect(reject, accepted)


def test_closed_notification_survives_geometry_save_failure(qtbot, tmp_path, monkeypatch):
    from PyQt5.QtGui import QCloseEvent

    gui = GUI(config_dir=tmp_path)
    qtbot.addWidget(gui)
    closed = []

    @connect(event='closed', sender=gui)
    def accepted(sender):
        closed.append(sender)

    def fail():
        raise OSError('cannot save geometry')

    monkeypatch.setattr(gui, 'save_geometry_state', fail)
    try:
        with raises(OSError, match='cannot save geometry'):
            gui.closeEvent(QCloseEvent())
        assert gui._closed and closed == [gui]
        gui.closeEvent(QCloseEvent())
        assert closed == [gui]
    finally:
        unconnect(accepted)


def test_gui_noapp(tempdir):
    if not QApplication.instance():
        with raises(RuntimeError):  # pragma: no cover
            GUI(config_dir=tempdir)


def test_gui_1(tempdir, qtbot):
    gui = GUI(position=(200, 100), size=(100, 100), config_dir=tempdir)
    gui.set_default_actions()
    qtbot.addWidget(gui)

    assert gui.name == 'GUI'

    # Increase coverage.
    @connect(sender=gui)
    def on_show():
        pass

    unconnect(on_show)
    qtbot.keyPress(gui, Qt.Key_Control)
    qtbot.keyRelease(gui, Qt.Key_Control)

    assert isinstance(gui.dialog('Hello'), QMessageBox)

    dock_view = gui.add_view(_create_canvas(), floating=True, closable=True)
    gui.add_view(_create_canvas())
    dock_view.setFloating(False)
    gui.show()

    assert gui.get_view(BaseCanvas)
    assert len(gui.list_views(BaseCanvas)) == 2

    # Check that the close_widget event is fired when the gui widget is
    # closed.
    _close = []

    @connect(sender=dock_view)
    def on_close_dock_widget(sender):
        _close.append(0)

    @connect(sender=dock_view.view)
    def on_close_view(view_, gui):
        _close.append(1)

    dock_view.close()
    assert _close == [1, 0]

    reference = gui.help_actions.show_all_shortcuts()
    assert reference.isVisible()
    assert reference.entries.columnCount() == 5
    assert any(
        reference.entries.item(row, 1).text() == 'About'
        for row in range(reference.entries.rowCount())
    )
    qtbot.keyClick(reference.search, Qt.Key_Escape)
    assert not reference.isVisible()
    assert gui.help_actions.get('show_all_shortcuts').text() == 'Show shortcuts and commands'

    gui.close()

    assert gui.state.geometry_state['geometry']
    assert gui.state.geometry_state['state']

    gui.file_actions.save()
    gui.file_actions.exit()


def test_gui_shortcut_reference_refreshes_plugin_actions(gui, qtbot):
    plugin_actions = Actions(gui, name='Plugin')

    @plugin_actions.add(shortcut='ctrl+alt+p', alias='plugin')
    def plugin_action():
        """Run the plugin action."""

    reference = gui.show_shortcuts_and_commands()
    assert any(
        reference.entries.item(row, 1).text() == 'Plugin action'
        for row in range(reference.entries.rowCount())
    )

    qtbot.keyClicks(reference.search, 'plugin')
    assert reference.entries.rowCount() == 1
    assert reference.entries.item(0, 4).text() == 'Run the plugin action.'


def test_gui_creator(tempdir, qtbot):
    class MyCanvas(BaseCanvas):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.actions = Actions(gui, menu='MyCanvas', name='actions')

        def attach(self, gui):
            gui.add_view(self)

    class UnusedClass(BaseCanvas):
        pass

    def _create_my_canvas():
        return MyCanvas()

    # View creator.
    vc = {'BaseCanvas': _create_canvas, 'MyCanvas': _create_my_canvas}

    gui = GUI(position=(200, 100), size=(100, 100), config_dir=tempdir, view_creator=vc)
    gui.set_default_actions()
    qtbot.addWidget(gui)

    # Automatically create the views with the view counts.
    gui._requested_view_count = {'BaseCanvas': 1, 'MyCanvas': 2, 'UnusedClass': 0}
    gui.create_views()
    show_and_wait(qtbot, gui)

    assert gui.view_count == {'BaseCanvas': 1, 'MyCanvas': 2}
    assert len(gui.list_views(BaseCanvas)) == 1

    # Two MyCanvas views.
    views = gui.list_views('MyCanvas')
    assert len(views) == 2

    add_action = gui.view_actions.get('Add MyCanvas')
    view_menu = gui.get_menu('&View')
    add_view_menu = next(
        action.menu() for action in view_menu.actions() if action.text() == 'Add view'
    )
    assert add_action in add_view_menu.actions()

    # Close the first dock widget.
    views[0].dock.toggleViewAction().activate(0)
    gui.remove_menu('&File')

    # One remaining MyCanvas view.
    views = gui.list_views(MyCanvas)
    assert len(views) == 1
    assert views[0].name == 'MyCanvas (1)'
    assert gui.view_count == {'BaseCanvas': 1, 'MyCanvas': 1}

    # Add a new MyCanvas.
    add_action.activate(0)
    views = gui.list_views(MyCanvas)
    assert len(views) == 2
    assert views[0].name == 'MyCanvas (1)'
    assert views[1].name == 'MyCanvas (2)'
    assert gui.view_count == {'BaseCanvas': 1, 'MyCanvas': 2}

    # qtbot.stop()
    gui.close()


def test_gui_dock_widget_1(qtbot, gui):
    gui.show()

    v = _create_canvas()
    gui.add_view(v)

    def callback(checked):
        pass

    # Add 2 buttons.
    v.dock.add_button(name='b1', text='hello world', callback=callback)

    @v.dock.add_button(
        name='b2', checkable=True, checked=True, icon='f15c', event='button_clicked'
    )
    def callback_1(checked):
        pass

    # Add a checkbox.
    @v.dock.add_checkbox(name='c1', text='checkbox', checked=True)
    def callback_2(checked):
        pass

    # Make sure the second button reacts to events.
    b2 = v.dock.get_widget('b2')
    assert b2.isChecked()
    emit('button_clicked', v, False)
    assert not b2.isChecked()

    # Set and check the title bar status text.
    v.dock.set_status('this is a status')
    assert v.dock.status == 'this is a status'

    # Set and check the title bar status text.
    full_status = f'---very long---{"------" * 10}'
    v.dock.set_status(full_status)
    assert len(v.dock.status) <= v.dock.max_status_length + 5
    assert v.dock._status.toolTip() == full_status
    assert v.dock._status.sizePolicy().horizontalPolicy() == QSizePolicy.Ignored
    title = v.dock.titleBarWidget().findChild(QLabel)
    assert title.toolTip() == v.dock.windowTitle()
    assert title.sizePolicy().horizontalPolicy() == QSizePolicy.Ignored

    b2.click()
    v.dock.get_widget('b1').click()
    v.dock.get_widget('c1').click()


def test_gui_dock_buttons_with_unavailable_font(qtbot, gui, tmp_path, monkeypatch):
    from .. import qt

    monkeypatch.setattr(qt, '_FONTS', {})
    monkeypatch.setattr(qt, '_static_abs_path', lambda name: tmp_path / name)
    view = QWidget()
    gui.add_view(view)
    gui.show()
    calls = []
    button = view.dock.add_button(
        name='custom_action', icon='ffff', checkable=True, callback=calls.append
    )
    named_button = view.dock.add_button(
        name='other_action', text='Run', icon='ffff', callback=calls.append
    )

    assert button.text() == 'custom action'
    assert named_button.text() == 'Run'
    qtbot.mouseClick(button, Qt.LeftButton)
    assert button.isChecked()
    assert calls == [True]
    assert view.dock.get_widget('close').isEnabled()
    view.dock.get_widget('close').click()
    assert gui.list_views() == []


def test_gui_view_action(qtbot, gui):
    gui.show()

    v = _create_canvas()
    gui.add_view(v)

    actions = gui.view_actions

    @actions.add(view=v)
    def my_action_1():
        pass

    @actions.add(view=v, view_submenu='view submenu')
    def my_action_2():
        pass

    actions.my_action_1()
    actions.my_action_2()


def test_gui_menu(qtbot, gui):
    gui.get_menu('&File')
    gui.get_submenu('&File', 'Submenu')

    @gui.file_actions.add(menu='Submenu')
    def my_action():
        pass

    gui.get_menu('&Edit', '&File')


def test_gui_status_message(gui):
    assert gui.status_message == ''
    gui.status_message = ':hello world!'
    assert gui.status_message == ':hello world!'

    gui.lock_status()
    gui.status_message = ''
    assert gui.status_message == ':hello world!'
    gui.unlock_status()
    gui.status_message = ''
    assert gui.status_message == ''


def test_gui_geometry_state(tempdir, qtbot):
    _gs = []
    gui = GUI(size=(800, 600), config_dir=tempdir)
    gui.set_default_actions()
    qtbot.addWidget(gui)

    @connect(sender=gui)
    def on_close(sender):
        _gs.append(gui.save_geometry_state())

    gui.add_view(_create_canvas())
    gui.add_view(_create_canvas())
    gui.add_view(_create_canvas())

    assert len(gui.list_views(BaseCanvas)) == 3

    gui.close()

    # Recreate the GUI with the saved state.
    gui = GUI(config_dir=tempdir)
    gui.set_default_actions()

    gui.add_view(_create_canvas())
    gui.add_view(_create_canvas())
    gui.add_view(_create_canvas())

    @connect(sender=gui)
    def on_show(sender):
        gui.restore_geometry_state(_gs[0])

    assert gui.restore_geometry_state(None) is None

    assert len(gui.list_views(BaseCanvas)) == 3

    gui.show()
    gui.close()


def test_gui_dock_state_settles_after_window_growth(tempdir, qtbot):
    """A maximized window grows to its final size only after on_show: the saved dock sizes are
    applied again once the window's size settles, and no longer after _DOCK_SETTLE_MS."""

    def make(size, name):  # own config dirs: no saved geometry restored on show
        gui = GUI(size=size, config_dir=tempdir / name)
        qtbot.addWidget(gui)
        for _ in range(3):
            gui.add_view(_create_canvas())
        gui.show()
        qtbot.waitExposed(gui)
        return gui

    def widths(gui):
        return [d.width() for d in gui.findChildren(QDockWidget) if d.isVisible()]

    gui = make((1600, 900), 'saved')
    docks = [d for d in gui.findChildren(QDockWidget) if d.isVisible()]
    gui.resizeDocks(docks[:1], [300], Qt.Horizontal)
    qtbot.wait(50)
    saved, saved_widths = gui.save_geometry_state()['state'], widths(gui)
    gui.close()

    gui = make((1200, 700), 'restored')
    gui.restoreState(saved)
    gui._settle_dock_state(saved)
    applied = []
    gui.restoreState = lambda state, _orig=gui.restoreState: applied.append(state) or _orig(state)
    gui.resize(1600, 900)  # the window manager's growth
    qtbot.waitUntil(lambda: bool(applied), timeout=1500)  # re-applied once the size settled
    qtbot.wait(gui._DOCK_SETTLE_MS + 100)
    assert gui._dock_state_pending is None and widths(gui) == saved_widths
    n = len(applied)
    gui.resize(1500, 850)  # later resizes (the user's) are left alone
    qtbot.wait(gui._DOCK_QUIET_MS + 200)
    assert len(applied) == n
    gui.close()


@pytest.mark.parametrize('mode', ['normal', 'maximized', 'fullscreen'])
def test_gui_restore_geometry_starts_and_cancels_settling(tempdir, qtbot, mode):
    gui = GUI(config_dir=tempdir)
    qtbot.addWidget(gui)
    gui.add_view(_create_canvas())
    gui.show()
    if mode == 'maximized':
        gui.showMaximized()
    elif mode == 'fullscreen':
        gui.showFullScreen()
    qtbot.waitExposed(gui)
    saved = gui.save_geometry_state()
    gui.restore_geometry_state(saved)
    if mode == 'normal':
        assert getattr(gui, '_dock_state_pending', None) is None
    else:
        assert gui._dock_state_pending == saved['state']
        old = gui._dock_deadline_timer
        gui.restore_geometry_state(saved)
        assert not old.isActive()
        assert gui._dock_deadline_timer.isActive()
    gui.close()
    assert gui._dock_state_pending is None
    assert getattr(gui, '_dock_quiet_timer', None) is None
    assert getattr(gui, '_dock_deadline_timer', None) is None


def test_gui_maximized_dock_widths_roundtrip(tempdir, qtbot):
    def make():
        gui = GUI(config_dir=tempdir)
        qtbot.addWidget(gui)
        for _ in range(3):
            gui.add_view(_create_canvas())
        return gui

    def widths(gui):
        return [d.width() for d in gui.findChildren(QDockWidget) if d.isVisible()]

    saved = make()
    saved.showMaximized()
    qtbot.waitExposed(saved)
    qtbot.wait(250)
    docks = [d for d in saved.findChildren(QDockWidget) if d.isVisible()]
    saved.resizeDocks(docks[:1], [150], Qt.Horizontal)
    qtbot.wait(100)
    expected = widths(saved)
    saved.close()
    restored = make()
    restored.show()
    qtbot.waitExposed(restored)
    qtbot.waitUntil(lambda: getattr(restored, '_dock_state_pending', None) is None, timeout=4000)
    assert restored.isMaximized()
    assert widths(restored) == expected
    restored.close()
