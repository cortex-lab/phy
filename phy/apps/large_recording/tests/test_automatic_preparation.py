"""No-option CLI admission and explicit overrides on large and constrained hosts."""

import json
from collections import namedtuple
from itertools import islice

import numpy as np
import pytest
from click.testing import CliRunner

from phy.apps import phycli
from phy.apps.large_recording import automatic_preparation as automatic
from phy.apps.large_recording.correlograms import CorrelogramGrid
from phy.apps.large_recording.preparation_resources import plan_preparation


@pytest.fixture
def workstation(monkeypatch):
    monkeypatch.setattr(automatic, 'available_resources', lambda: (32, 160 * automatic.GIB))
    disk = namedtuple('Disk', 'total used free')
    monkeypatch.setattr(
        automatic.shutil, 'disk_usage', lambda path: disk(0, 0, 1000 * automatic.GIB)
    )


@pytest.mark.parametrize(
    'command,module,function',
    [
        ('build-correlogram-summaries', 'correlogram_store', 'build_correlogram_store'),
        ('build-rp-summaries', 'refractory_store', 'build_refractory_summaries'),
    ],
)
def test_no_options_dispatch_four_workers_and_admit_carl_geometry(
    tmp_path, monkeypatch, workstation, command, module, function
):
    from importlib import import_module

    rows, units = 8_963_543_371, 1055
    counts = [rows // units + (i < rows % units) for i in range(units)]
    manifest = {
        'sample_rate': 30000.0,
        'num_samples': 1171 * 3600 * 30000,
        'num_spikes': rows,
        'unit_ids': list(range(units)),
        'counts': counts,
        'valid_intervals': [[0, 1171 * 3600 * 30000]],
    }
    (tmp_path / '_phy_curation_manifest.json').write_text(json.dumps(manifest))
    calls = []
    target = import_module('phy.apps.large_recording.' + module)
    monkeypatch.setattr(target, function, lambda path, **kwargs: calls.append(kwargs) or path)
    result = CliRunner().invoke(phycli, [command, str(tmp_path)])
    assert result.exit_code == 0, result.output
    settings = {key: calls[0][key] for key in ('workers', 'memory_bytes', 'temp_bytes')}
    assert settings == {
        'workers': 4,
        'memory_bytes': 8 * automatic.GIB,
        'temp_bytes': 8 * automatic.GIB,
    }
    assert '4 worker(s)' in result.stderr
    # Actual resource planner, full graph geometry, without allocating spike rows.
    pairs = np.asarray(
        list(islice(((i, j) for i in range(units) for j in range(i, units)), 92147))
    )
    plan = plan_preparation(manifest, pairs, CorrelogramGrid(30000), **settings)
    assert plan.workers == 4
    assert plan.memory_bytes <= settings['memory_bytes']
    assert plan.temp_bytes <= settings['temp_bytes']


def test_small_jobs_limits_and_explicit_overrides(tmp_path, monkeypatch, workstation):
    assert automatic.defaults(tmp_path, rows=10000)['workers'] == 1
    assert automatic.defaults(tmp_path, memory_bytes=automatic.GIB)['workers'] == 1
    monkeypatch.setattr(automatic, 'available_resources', lambda: (2, 160 * automatic.GIB))
    assert automatic.defaults(tmp_path)['workers'] == 2
    assert automatic.defaults(tmp_path, workers=7, memory_bytes=123, temp_bytes=456) == {
        'workers': 7,
        'memory_bytes': 123,
        'temp_bytes': 456,
    }
    monkeypatch.setattr(automatic, 'available_resources', lambda: (32, None))
    assert automatic.defaults(tmp_path)['workers'] == 1
    assert automatic.defaults(tmp_path)['memory_bytes'] == automatic.GIB // 2


def test_prepare_large_uses_same_policy_and_honors_each_explicit_limit(tmp_path, workstation):
    np.save(tmp_path / 'spike_times.npy', np.zeros(2_000_000, dtype=np.int64))
    options = {}
    automatic.for_prepare(tmp_path / 'params.py', tmp_path / 'new', options)
    assert options['workers'] == 4
    assert options['rp_summary_memory_bytes'] == 8 * automatic.GIB
    assert options['correlogram_memory_bytes'] == 8 * automatic.GIB
    explicit = {
        'workers': 3,
        'rp_summary_memory_bytes': 64,
        'correlogram_memory_bytes': 128,
        'preparation_temp_bytes': 256,
    }
    before = explicit.copy()
    automatic.for_prepare(tmp_path / 'params.py', tmp_path / 'new', explicit)
    assert explicit == before


def test_cgroup_limits_constrain_host_resources(tmp_path, monkeypatch):
    (tmp_path / 'memory.max').write_text(str(automatic.GIB))
    (tmp_path / 'memory.current').write_text(str(automatic.GIB // 4))
    (tmp_path / 'cpu.max').write_text('200000 100000')
    monkeypatch.setattr(automatic, '_cgroups', lambda: iter([tmp_path]))
    cpus, available = automatic.available_resources()
    assert cpus <= 2
    assert available <= 3 * automatic.GIB // 4
    settings = automatic.defaults(tmp_path)
    assert settings['workers'] == 1
    assert settings['memory_bytes'] <= 3 * automatic.GIB // 32


def test_unreadable_or_legacy_controller_does_not_use_host_ram(tmp_path, monkeypatch):
    monkeypatch.setattr(automatic, '_cgroups', lambda: iter([tmp_path]))
    assert automatic.available_resources()[1] is None
    settings = automatic.defaults(tmp_path)
    assert settings['workers'] == 1
    assert settings['memory_bytes'] == automatic.GIB // 2


def test_v2_root_without_local_limit_preserves_available_memory(tmp_path, monkeypatch):
    read_text = automatic.Path.read_text

    def controlled_memory(path, *args, **kwargs):
        if path == automatic.Path('/proc/meminfo'):
            return f'MemAvailable: {16 * 1024**2} kB\n'
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(automatic.Path, 'read_text', controlled_memory)
    (tmp_path / 'cgroup.controllers').write_text('cpu memory pids')
    monkeypatch.setattr(automatic, '_cgroups', lambda: iter([tmp_path]))
    assert automatic.available_resources()[1] == 16 * automatic.GIB
