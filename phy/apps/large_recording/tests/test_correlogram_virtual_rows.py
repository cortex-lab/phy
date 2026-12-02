"""Source-row alignment when exact CCG input includes compressed attributes."""

import numpy as np
import pytest

from phy.apps.large_recording.correlogram_engine import source_batches
from phy.apps.large_recording.live_summaries import LiveSummaryEngine
from phy.apps.large_recording.tests.test_refractory_engine import make_package


def test_virtual_attributes_share_original_global_coordinates(tmp_path, monkeypatch):
    source, package = make_package(tmp_path)
    expected = np.load(source / 'spike_times.npy').reshape(-1)
    virtual = '_virtual_history_slot'
    calls = []
    with LiveSummaryEngine(package, batch_size=2) as reader:
        open_source = reader._open
        monkeypatch.setattr(reader, '_required', lambda expression: {virtual})
        monkeypatch.setattr(
            reader,
            '_open',
            lambda names, cancel, progress: open_source(names - {virtual}, cancel, progress),
        )

        def decode(names, start, stop):
            assert names == {virtual}
            assert stop - start <= 2
            calls.append((start, stop))
            return {virtual: np.arange(start, stop, dtype=np.uint64) % 3}

        monkeypatch.setattr(reader, '_read_batch', decode, raising=False)
        batches = list(source_batches(reader, {0: {'kind': 'source', 'unit': 0}}))
        np.testing.assert_array_equal(
            np.concatenate([batch['spike_times.npy'] for batch in batches]), expected
        )
        np.testing.assert_array_equal(
            np.concatenate([batch[virtual] for batch in batches]), np.arange(len(expected)) % 3
        )
        assert calls == [(batch['start'], batch['stop']) for batch in batches]


def test_virtual_reader_is_required_instead_of_fabricating_rows(tmp_path, monkeypatch):
    _, package = make_package(tmp_path)
    with LiveSummaryEngine(package, batch_size=2) as reader:
        open_source = reader._open
        virtual = '_virtual_history_slot'
        monkeypatch.setattr(reader, '_required', lambda expression: {virtual})
        monkeypatch.setattr(
            reader,
            '_open',
            lambda names, cancel, progress: open_source(names - {virtual}, cancel, progress),
        )
        monkeypatch.setattr(reader, '_read_batch', None, raising=False)
        with pytest.raises(ValueError, match='history row decoder'):
            list(source_batches(reader, {0: {'kind': 'source', 'unit': 0}}))
