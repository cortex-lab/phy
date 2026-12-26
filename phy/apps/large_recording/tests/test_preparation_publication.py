"""Standalone RP publication owns worker lifetimes through serialization errors."""

import json

import numpy as np
import pytest

from phy.apps.large_recording import parallel_preparation
from phy.apps.large_recording.refractory_store import build_refractory_summaries
from phy.apps.large_recording.tests.test_refractory_engine import make_package


def contents(package):
    root = package / '.phy' / 'refractory-summaries'
    catalog = json.loads((root / 'index.json').read_text())
    result = {}
    for unit, item in catalog['units'].items():
        item = item.copy()
        filename = item.pop('file', None)
        item.pop('sha256', None)
        if filename:
            with np.load(root / filename) as arrays:
                item.update({k: v.tolist() for k, v in arrays.items()})
        result[unit] = item
    return result


def test_standalone_rp_workers_preserve_numeric_artifacts(tmp_path):
    expected = None
    for workers in (1, 2, 4):
        (tmp_path / str(workers)).mkdir()
        _, package = make_package(tmp_path / str(workers))
        build_refractory_summaries(package, workers=workers, batch_size=2)
        actual = contents(package)
        if expected is None:
            expected = actual
        else:
            assert actual == expected


def test_serialization_failure_reaps_workers_with_retained_traceback(tmp_path, monkeypatch):
    _, package = make_package(tmp_path)
    processes = []
    original = parallel_preparation._Worker.__init__

    def track(worker, *args, **kwargs):
        original(worker, *args, **kwargs)
        processes.append(worker.process)

    def fail(*args, **kwargs):
        raise OSError('injected counter serialization failure')

    monkeypatch.setattr(parallel_preparation._Worker, '__init__', track)
    monkeypatch.setattr(np, 'savez', fail)
    with pytest.raises(OSError, match='serialization') as error:
        build_refractory_summaries(package, workers=2, batch_size=2)
    assert error.traceback  # Keep the publisher frame alive until checks finish.
    assert len(processes) == 2
    assert all(process.poll() is not None for process in processes)
    assert not (package / '.phy' / 'refractory-summaries').exists()
    assert not list((package / '.phy').glob('.rp-building-*'))
    assert not list((package / '.phy').glob('.compute-*'))
