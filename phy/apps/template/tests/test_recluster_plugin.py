"""Tests for the example reclustering plugin."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest
from phylib.utils import Bunch, emit, unconnect

from phy.cluster.supervisor import Supervisor
from phy.gui import GUI
from phy.gui.actions import Actions
from plugins import recluster


@pytest.fixture
def small_controller(monkeypatch):
    spike_ids = np.arange(4)
    split_calls = []
    controller = SimpleNamespace(
        model=SimpleNamespace(features=object(), features_rows=None),
        supervisor=SimpleNamespace(
            selected=[7],
            clustering=SimpleNamespace(spikes_in_clusters=lambda cluster_ids: spike_ids),
            actions=SimpleNamespace(
                split=lambda selected_spikes, labels: split_calls.append((selected_spikes, labels))
            ),
        ),
        get_best_channels=lambda cluster_id: np.array([2, 3]),
        _get_spike_features=lambda selected_spikes, channel_ids: SimpleNamespace(
            data=np.arange(16, dtype=float).reshape(4, 2, 2)
        ),
    )
    monkeypatch.setattr(recluster, '_reduce', lambda x: x)
    monkeypatch.setattr(
        recluster, '_isosplit', lambda x, dip_threshold=None: np.array([0, 0, 1, 1])
    )

    controller.split_calls = split_calls
    return controller


def test_recluster_splits_selected_spikes(small_controller):
    recluster._recluster(small_controller)

    assert len(small_controller.split_calls) == 1
    np.testing.assert_array_equal(small_controller.split_calls[0][0], np.arange(4))
    np.testing.assert_array_equal(small_controller.split_calls[0][1], [0, 0, 1, 1])


@pytest.mark.parametrize('value', [0, 1, 5, 2.5, '2.5', 'bad', np.inf, np.nan])
def test_recluster_rejects_invalid_cluster_count(small_controller, value):
    recluster._recluster(small_controller, n_clusters=value)
    assert small_controller.split_calls == []


@pytest.mark.parametrize('value', [0, -1, 'bad', np.inf, np.nan])
def test_recluster_rejects_invalid_dip_threshold(small_controller, value):
    recluster._recluster(small_controller, dip_threshold=value)
    assert small_controller.split_calls == []


@pytest.mark.parametrize(
    'labels', [[0, 1], [0, 0, -1, 1], [0.0, 0.0, 1.0, 1.0], ['a', 'a', 'b', 'b']]
)
def test_recluster_rejects_invalid_assignments(small_controller, monkeypatch, labels):
    monkeypatch.setattr(recluster, '_isosplit', lambda *a, **kw: np.asarray(labels))
    recluster._recluster(small_controller)
    assert small_controller.split_calls == []


def test_recluster_compacts_large_unsigned_assignments(small_controller, monkeypatch):
    labels = np.array([2**63, 2**63, 2**63 + 1, 2**63 + 1], dtype=np.uint64)
    monkeypatch.setattr(recluster, '_isosplit', lambda *a, **kw: labels)
    recluster._recluster(small_controller)
    np.testing.assert_array_equal(small_controller.split_calls[0][1], [0, 0, 1, 1])


@pytest.mark.parametrize('data', [np.ones((2, 2, 2)), np.full((4, 2, 2), np.inf)])
def test_recluster_rejects_invalid_features(small_controller, data):
    small_controller._get_spike_features = lambda *a: Bunch(data=data)
    recluster._recluster(small_controller)
    assert small_controller.split_calls == []


def test_recluster_budget_rejects_before_loading_features(small_controller):
    small_controller.supervisor.clustering.spikes_in_clusters = lambda ids: np.arange(
        recluster.MAX_SPIKES_RECLUSTER + 1
    )
    small_controller.get_best_channels = lambda *a: pytest.fail('Loaded oversized selection')
    recluster._recluster(small_controller)
    assert small_controller.split_calls == []


def test_recluster_missing_features_or_empty_selection(small_controller):
    small_controller.model.features = None
    recluster._recluster(small_controller)
    small_controller.model.features = object()
    small_controller.supervisor.selected = []
    recluster._recluster(small_controller)
    assert small_controller.split_calls == []


@pytest.fixture
def supervised_controller(qtbot, tmp_path):
    rng = np.random.default_rng(42)
    features = np.vstack(
        (rng.normal(-5, 0.2, (60, 2)), rng.normal(5, 0.2, (60, 2)), rng.normal(15, 0.2, (8, 2)))
    )[:, :, None]
    supervisor = Supervisor(
        spike_clusters=np.repeat([0, 1, 2], [60, 60, 8]), similarity=lambda cluster_id: []
    )
    gui = GUI(config_dir=tmp_path)
    qtbot.addWidget(gui)
    gui.set_default_actions()
    supervisor.attach(gui)
    gui.show()
    supervisor.select([0, 1])
    supervisor.block()
    controller = SimpleNamespace(
        supervisor=supervisor,
        model=SimpleNamespace(features=features, features_rows=None),
        get_best_channels=lambda cluster_id: np.array([0, 1]),
        _get_spike_features=lambda spike_ids, channels: Bunch(
            data=features[spike_ids][:, channels]
        ),
    )
    recluster.ExampleReclusterPlugin().attach_to_controller(controller)
    emit('gui_ready', controller, gui)
    try:
        yield controller
    finally:
        gui.close()
        unconnect(controller)


@pytest.mark.parametrize(
    'algorithm,partial',
    [
        ('iso', False),
        ('iso', True),
        ('gmm', False),
        ('gmm', True),
        ('fallback', False),
    ],
)
def test_real_reclustering_split_undo_redo(supervised_controller, monkeypatch, algorithm, partial):
    pytest.importorskip('sklearn')
    if algorithm == 'iso':
        pytest.importorskip('isosplit')
    elif algorithm == 'fallback':
        monkeypatch.setitem(sys.modules, 'isosplit', None)
    controller = supervised_controller
    supervisor = controller.supervisor
    before = supervisor.clustering.spike_clusters.copy()
    if partial:
        controller.model.features_rows = np.r_[np.arange(40), np.arange(60, 100)]
    evidence_ids = controller.model.features_rows if partial else np.arange(120)
    if algorithm == 'gmm':
        supervisor.actions.recluster_n(2)
    else:
        supervisor.actions.recluster()
    supervisor.block()
    after = supervisor.clustering.spike_clusters.copy()
    assert not np.array_equal(after[evidence_ids], before[evidence_ids])
    groups = np.unique(after[evidence_ids])
    assert len(groups) == 2
    assert len(np.unique(after[evidence_ids[evidence_ids < 60]])) == 1
    assert len(np.unique(after[evidence_ids[evidence_ids >= 60]])) == 1
    np.testing.assert_array_equal(after[before == 2], before[before == 2])
    if partial:
        # Standard split operations give each parent's unselected remainder a fresh ID.
        remaining = np.ones(len(before), dtype=bool)
        remaining[evidence_ids] = False
        remainders = []
        for parent in (0, 1):
            remainder = np.unique(after[remaining & (before == parent)])
            assert len(remainder) == 1
            assert remainder[0] not in groups
            remainders.append(remainder[0])
        assert remainders[0] != remainders[1]
    supervisor.undo()
    np.testing.assert_array_equal(supervisor.clustering.spike_clusters, before)
    supervisor.redo()
    np.testing.assert_array_equal(supervisor.clustering.spike_clusters, after)


def test_recluster_actions_belong_to_their_controller(qtbot, tmp_path):
    gui = GUI(config_dir=tmp_path)
    qtbot.addWidget(gui)
    actions = Actions(gui, name='Recluster test')
    controller = SimpleNamespace(supervisor=SimpleNamespace(actions=actions))
    recluster.ExampleReclusterPlugin().attach_to_controller(controller)
    try:
        emit('gui_ready', object(), gui)
        assert 'recluster' not in actions
        emit('gui_ready', controller, gui)
        assert 'recluster' in actions
        assert 'recluster_n' in actions
        assert 'recluster_dip' in actions
    finally:
        gui.close()
        unconnect(controller)
