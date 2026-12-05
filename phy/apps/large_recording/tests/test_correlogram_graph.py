"""Prepared coverage includes candidate cliques and uses bounded base evidence."""

import json

import numpy as np
import pytest

from phy.apps.large_recording.correlogram_graph import build_pair_graph


def _package(path):
    path.mkdir()
    (path / '_phy_curation_manifest.json').write_text(
        json.dumps({'unit_ids': list(range(6)) + [99], 'base_assignments_file': 'base.npy'})
    )
    np.save(path / 'base.npy', np.arange(6))
    np.save(path / 'spike_templates.npy', np.arange(6))
    np.save(path / 'spike_clusters.npy', np.full(6, 123))  # Live edits are not the base snapshot.
    matrix = np.eye(6)
    for group in ([0, 2, 4], [1, 3, 5]):
        for a in group:
            for b in group:
                if a != b:
                    matrix[a, b] = 0.9
    matrix[0, 2], matrix[1, 3] = 0.99, 0.995
    np.save(path / 'similar_templates.npy', matrix)
    return path


def test_proposition_candidates_include_candidate_candidate_pairs(tmp_path):
    path = _package(tmp_path / 'bounded')
    ordinary, _ = build_pair_graph(path, neighbors=2)
    assert (2, 3) not in set(map(tuple, ordinary))
    (path / 'curation.json').write_text(json.dumps({'merges': [{'unit_ids': [0, 1]}]}))
    pairs, binding = build_pair_graph(path, neighbors=2)
    assert (2, 3) in set(map(tuple, pairs))
    assert (99, 99) in set(map(tuple, pairs))  # Full original-unit ACG despite absent evidence.
    assert not np.any(pairs == 123)
    assert binding['ranking'] == 'bounded-top100-union-v1'
    assert binding['selections'] == 7
    with pytest.raises(ValueError, match='pair budget'):
        build_pair_graph(path, neighbors=2, max_pairs=12)


def test_acg_only_does_not_require_template_matrix(tmp_path):
    path = _package(tmp_path / 'bounded')
    (path / 'similar_templates.npy').unlink()
    pairs, binding = build_pair_graph(path, neighbors=0)
    assert pairs.tolist() == [[u, u] for u in list(range(6)) + [99]]
    assert binding['neighbors'] == 0


def test_misaligned_template_evidence_is_rejected(tmp_path):
    path = _package(tmp_path / 'bounded')
    np.save(path / 'spike_templates.npy', np.arange(7))
    with pytest.raises(ValueError, match='not aligned'):
        build_pair_graph(path)
