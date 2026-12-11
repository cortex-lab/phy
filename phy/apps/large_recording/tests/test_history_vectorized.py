"""The vectorised history writer helpers match their row-by-row definitions."""

import numpy as np
import pytest

from phy.apps.large_recording import history_frames
from phy.apps.large_recording.history_v2 import _first_occurrence


@pytest.mark.parametrize('two_columns', [False, True])
def test_first_occurrence_matches_a_row_by_row_pass(two_columns):
    rng = np.random.default_rng(1)
    values = rng.integers(0, 7, size=(500, 2) if two_columns else 500)
    distinct, first, inverse, counts = _first_occurrence(values)
    seen = {}
    for i, value in enumerate(tuple(np.atleast_1d(v)) for v in values):
        seen.setdefault(value, i)
    order = sorted(seen, key=seen.get)
    assert [tuple(np.atleast_1d(v)) for v in distinct] == order
    assert first.tolist() == [seen[v] for v in order]
    rebuilt = distinct[inverse]
    assert np.array_equal(rebuilt, values)
    assert counts.sum() == len(values)
    empty = _first_occurrence(np.zeros(0, dtype=np.int64))
    assert all(len(part) == 0 for part in empty)


def _reference_encode(values, anchors):
    # The structured-array version that the packed pairs replaced.
    values = np.asarray(values, dtype=np.uint32)
    out = {}
    for name, anchor in anchors.items():
        keys, inverse = np.unique(anchor, return_inverse=True)
        pairs = np.empty(len(values), dtype=[('anchor', '<u4'), ('slot', '<u4')])
        pairs['anchor'], pairs['slot'] = inverse, values
        distinct, counts = np.unique(pairs, return_counts=True)
        ranked = distinct[np.lexsort((distinct['slot'], -counts, distinct['anchor']))]
        first = np.r_[True, ranked['anchor'][1:] != ranked['anchor'][:-1]]
        out[name] = ranked['slot'][first]
    return out


def test_frame_defaults_are_unchanged_by_packing_pairs(monkeypatch):
    rng = np.random.default_rng(2)
    values = rng.integers(0, 40, size=5000).astype(np.uint32)
    anchors = {'spike_clusters.npy': rng.integers(-3, 25, size=5000)}
    values[:2500] = anchors['spike_clusters.npy'][:2500] % 40  # ties and dominant slots
    captured = []
    real = np.flatnonzero

    def flatnonzero(mask):
        captured.append(mask)
        return real(mask)

    monkeypatch.setattr(history_frames.np, 'flatnonzero', flatnonzero)
    history_frames.encode(values, anchors)
    keys, inverse = np.unique(anchors['spike_clusters.npy'], return_inverse=True)
    defaults = _reference_encode(values, anchors)['spike_clusters.npy']
    assert np.array_equal(captured[-1], values != defaults[inverse])
