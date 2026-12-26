"""Explicit historical-parent choice and recursive restoration dispatch."""

from types import SimpleNamespace

from phy.apps._parent_review import ParentInspection
from phy.gui.qt import QInputDialog


def inspection(supervisor):
    value = object.__new__(ParentInspection)
    value.controller = SimpleNamespace(supervisor=supervisor)
    value.window = None
    value._gui = None
    return value


def test_earlier_parent_choice_does_not_restore_on_cancel(monkeypatch):
    calls = []
    supervisor = SimpleNamespace(
        selected=[20],
        earlier_parent_partitions=lambda target: [
            {'node': 'old', 'parents': [{'unit': 1}, {'unit': 2}]}
        ],
        restore_earlier_parents=lambda *args: calls.append(args),
    )
    monkeypatch.setattr(QInputDialog, 'getItem', lambda *args: ('', False))
    inspection(supervisor).restore_earlier_parents()
    assert calls == []


def test_earlier_parent_choices_keep_the_selected_origin(monkeypatch):
    calls = []
    supervisor = SimpleNamespace(
        selected=[20],
        earlier_parent_partitions=lambda target: [
            {'node': 'first', 'parents': [{'unit': 1}, {'unit': 2}]},
            {'node': 'second', 'parents': [{'unit': 3}, {'unit': 4}]},
        ],
        restore_earlier_parents=lambda *args: calls.append(args),
    )
    monkeypatch.setattr(QInputDialog, 'getItem', lambda *args: (args[3][1], True))
    inspection(supervisor).restore_earlier_parents()
    assert calls == [(20, 'second')]


def test_rejected_stale_partition_does_not_fall_back_to_another(monkeypatch, caplog):
    calls = []

    def stale(*args):
        calls.append(args)
        raise ValueError('Membership changed; earlier partition is no longer certified.')

    supervisor = SimpleNamespace(
        selected=[20],
        earlier_parent_partitions=lambda target: [
            {'node': 'old', 'parents': [{'unit': 1}, {'unit': 2}]}
        ],
        restore_earlier_parents=stale,
    )
    monkeypatch.setattr(QInputDialog, 'getItem', lambda *args: (args[3][0], True))
    inspection(supervisor).restore_earlier_parents()
    assert calls == [(20, 'old')]
    assert 'Membership changed' in caplog.text


def test_recursive_is_an_explicit_action():
    calls = []
    supervisor = SimpleNamespace(
        selected=[20], restore_parents_recursive=lambda target: calls.append(target)
    )
    inspection(supervisor).restore_parents_recursive()
    assert calls == [20]
