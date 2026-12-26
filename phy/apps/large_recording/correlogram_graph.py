"""Prepared pair coverage from the original bounded similarity snapshot."""

import json
from itertools import combinations
from pathlib import Path

import numpy as np

from phy.cluster.similarity import (
    combined_similarity,
    ranked_template_similarity,
    template_similarity_scores,
)

from .history_memory import read_manifest
from .live_summaries import _check_cancel, _signature
from .source import hash_file


def build_pair_graph(package, neighbors=50, max_pairs=100000, cancel=None, progress=None):
    """Union selection/candidate cliques, not just seed-to-candidate edges.

    Original base assignments are intentional: saving curation must not silently
    redefine an attachment's initial coverage. Changed selections use demand
    computation. The returned graph always includes every source unit's auto.
    """
    package = Path(package)
    if neighbors < 0 or max_pairs <= 0:
        raise ValueError('Nonnegative neighbor count and positive pair budget required.')
    manifest_path = package / '_phy_curation_manifest.json'
    manifest = read_manifest(manifest_path)
    units = sorted(manifest['unit_ids'])
    pairs = {(unit, unit) for unit in units}
    if len(pairs) > max_pairs:
        raise ValueError('Original-unit ACGs exceed correlogram pair budget.')
    files = [manifest_path]
    if not neighbors:
        return np.asarray(sorted(pairs), dtype=np.int64).reshape(-1, 2), {
            'neighbors': 0,
            'files': {p.name: hash_file(p) for p in files},
        }
    files += [
        package / manifest['base_assignments_file'],
        package / 'spike_templates.npy',
        package / 'similar_templates.npy',
    ]
    proposition_path = package / 'curation.json'
    if proposition_path.exists():
        files.append(proposition_path)
    signatures = {p: _signature(p.stat()) for p in files}
    base = np.load(files[1], mmap_mode='r', allow_pickle=False).reshape(-1)
    templates = np.load(files[2], mmap_mode='r', allow_pickle=False).reshape(-1)
    matrix = np.load(files[3], mmap_mode='r', allow_pickle=False)
    if len(base) != len(templates) or matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError('Bounded template evidence is not aligned with its similarity matrix.')
    memberships = {}
    for start in range(0, len(base), 100000):
        _check_cancel(cancel)
        assignments, indices = base[start : start + 100000], templates[start : start + 100000]
        if indices.dtype.kind not in 'iu' or np.any(indices < 0) or np.any(indices >= len(matrix)):
            raise ValueError('Bounded template indices are outside the similarity matrix.')
        for unit, template in np.unique(np.column_stack((assignments, indices)), axis=0):
            memberships.setdefault(int(unit), set()).add(int(template))
    live = sorted(memberships)
    templates_by_unit = {u: np.asarray(sorted(t), dtype=np.int64) for u, t in memberships.items()}
    template_ids = templates_by_unit.__getitem__
    cache = {}

    def provider(seed):
        if seed not in cache:
            cache[seed] = ranked_template_similarity(matrix, template_ids, live, seed)
        return cache[seed]

    def scorer(seed, candidates):
        return template_similarity_scores(matrix, template_ids, seed, candidates)

    selections = [[unit] for unit in live]
    if proposition_path.exists():
        document = json.loads(proposition_path.read_text())
        selections += [
            [u for u in group['unit_ids'] if u in memberships]
            for group in document.get('merges', ())
        ]
    for index, selection in enumerate(selections):
        _check_cancel(cancel)
        ranked = combined_similarity(selection, provider, live_ids=live, score_candidates=scorer)
        comparison = sorted(set(selection) | {u for u, _, _ in ranked[:neighbors]})
        # Bound before allocating a potentially quadratic clique/set.
        if len(comparison) * (len(comparison) - 1) // 2 > max_pairs:
            raise ValueError('Selection clique exceeds correlogram pair budget.')
        for pair in combinations(comparison, 2):
            pairs.add(pair)
            if len(pairs) > max_pairs:
                raise ValueError('Required correlogram graph exceeds pair budget.')
        if progress:
            progress('planning correlogram pairs', index + 1, len(selections))
    hashes = {p.name: hash_file(p) for p in files}
    if any(_signature(p.stat()) != signature for p, signature in signatures.items()):
        raise ValueError('Bounded similarity evidence changed while planning correlograms.')
    return np.asarray(sorted(pairs), dtype=np.int64).reshape(-1, 2), {
        'neighbors': neighbors,
        'ranking': 'bounded-top100-union-v1',
        'files': hashes,
        'selections': len(selections),
    }
