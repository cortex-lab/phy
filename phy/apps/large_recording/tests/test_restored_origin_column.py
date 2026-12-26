"""Restored units with fresh IDs show their original ID in the bounded tables."""

import logging

from phy.apps.template.gui import TemplateController

from .test_adapter import make_controller


def _origins(supervisor, ids):
    return {unit: (supervisor.cluster_view.get(unit) or {}).get('parent_origin') for unit in ids}


def test_bounded_restore_shows_original_ids_and_survives_reopen(qtbot, tmp_path, caplog):
    _, controller = make_controller(tmp_path)
    path = controller.dir_path
    gui = controller.create_gui(default_views=[], do_prompt_save=False)
    qtbot.addWidget(gui)
    try:
        supervisor = controller.supervisor
        supervisor.merge([0, 1], to=100)
        supervisor.block()
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger='phy.cluster.supervisor'):
            out = supervisor.restore_parents(100)
            supervisor.block()
        a, b = out.added
        assert dict(out.parent_restore_origins) == {a: 0, b: 1}
        assert supervisor.session.restored_parent_ids == {a: 0, b: 1}
        assert 'The last primary cluster cannot be transferred' not in caplog.text
        assert _origins(supervisor, (a, b, 2)) == {a: 'was 0', b: 'was 1', 2: None}
        assert supervisor.cluster_view.column_order()[:2] == ['id', 'parent_origin']
        assert supervisor.merge_view.get(a)['parent_origin'] == 'was 0'

        supervisor.undo()
        supervisor.block()
        assert supervisor.cluster_view.get(a) is None
        supervisor.redo()
        supervisor.block()
        assert _origins(supervisor, (a, b)) == {a: 'was 0', b: 'was 1'}
        supervisor.toggle_merge_mode()
        supervisor.save()
    finally:
        gui.close()
        controller.close()

    # The session's restore events, not the GUI, are the source after reopening.
    reopened = TemplateController(dir_path=path, config_dir=tmp_path / 'reopened', plugins=[])
    gui = reopened.create_gui(default_views=[], do_prompt_save=False)
    qtbot.addWidget(gui)
    try:
        assert _origins(reopened.supervisor, (a, b)) == {a: 'was 0', b: 'was 1'}
    finally:
        gui.close()
        reopened.close()
