"""Bounded similarity ranking shared by the GUI and offline preparation.

Providers consume scalar seed IDs. Preparation must bind the original bounded
cluster/template membership and similarity matrix, rather than a full-source
catalog or a controller whose assignments can subsequently change.
"""

from math import isfinite

import numpy as np


def combined_similarity(seed_ids, provider, *, live_ids=None, score_candidates=None):
    """Return (candidate, raw score, closest seed) from the supplied neighbor union.

    Singleton provider order and extent are preserved. For multiple seeds, rank
    by maximum score then candidate ID, and break closest-seed ties by seed ID.
    Missing plugin scores are unknown; only supplied finite scores participate.
    An optional scalar scorer rescores the discovered union against every seed.
    """
    seeds = list(dict.fromkeys(seed_ids))
    excluded = set(seeds)
    live = None if live_ids is None else set(live_ids)
    supplied = {}
    for seed in seeds:
        pairs = []
        for candidate, value in provider(seed) or ():
            if candidate in excluded or (live is not None and candidate not in live):
                continue
            try:
                score = float(value)
            except (TypeError, ValueError):
                continue
            if isfinite(score):
                pairs.append((candidate, score))
        supplied[seed] = pairs
    if len(seeds) == 1:
        # A scalar plugin's ordering is authoritative, including duplicate handling.
        seen = set()
        rows = []
        for candidate, score in supplied[seeds[0]]:
            if candidate not in seen:
                rows.append((candidate, score, seeds[0]))
                seen.add(candidate)
        return rows
    if score_candidates is not None:
        candidates = sorted({candidate for pairs in supplied.values() for candidate, _ in pairs})
        supplied = {seed: score_candidates(seed, candidates) for seed in seeds}
    best = {}
    for seed, pairs in supplied.items():
        for candidate, score in pairs:
            score = float(score)
            if not isfinite(score):
                continue
            previous = best.get(candidate)
            if previous is None or (-score, seed) < (-previous[0], previous[1]):
                best[candidate] = (score, seed)
    return sorted(
        [(candidate, score, seed) for candidate, (score, seed) in best.items()],
        key=lambda item: (-item[1], item[0]),
    )


def template_similarity_scores(similar_templates, template_ids, seed, candidates):
    """Score candidates using only the supplied bounded template membership.

    ``template_ids(id)`` returns the nonzero template indices in that snapshot.
    Binding this function to the original matrix and membership lets preparation
    use exactly the GUI's evidence, including the existing per-seed top-100 cap.
    """
    sims = np.max(similar_templates[template_ids(seed), :], axis=0)
    return [(candidate, float(np.max(sims[template_ids(candidate)]))) for candidate in candidates]


def ranked_template_similarity(similar_templates, template_ids, live_ids, seed):
    """Return the original stable top-100 list from a bounded template snapshot."""
    pairs = template_similarity_scores(similar_templates, template_ids, seed, live_ids)
    return sorted(pairs, key=lambda pair: pair[1], reverse=True)[:100]


def rank_template_selection(similar_templates, template_ids, seeds, check_cancel):
    """Rank cached nonempty template sets without a seeds-by-clusters score matrix."""
    if not seeds:
        return []
    check_cancel()
    live_ids = tuple(template_ids)
    positions = {unit: i for i, unit in enumerate(live_ids)}
    offsets = np.concatenate(([0], np.cumsum([len(ids) for ids in template_ids.values()])))
    flat_ids = np.concatenate(tuple(template_ids.values()))

    def scores(seed):
        check_cancel()
        best_by_template = np.max(similar_templates[template_ids[seed], :], axis=0)
        return np.maximum.reduceat(best_by_template[flat_ids], offsets[:-1])

    def discover(seed):
        pairs = zip(live_ids, scores(seed).tolist())
        return sorted(pairs, key=lambda pair: pair[1], reverse=True)[:100]

    def rescore(seed, candidates):
        values = scores(seed)
        for unit in candidates:
            yield unit, values[positions[unit]]

    return combined_similarity(seeds, discover, live_ids=live_ids, score_candidates=rescore)


class SimilarityRows(list):
    """Scalar default response carrying its optional exact union scorer."""

    def __init__(self, rows, score_candidates=None):
        super().__init__(rows)
        self.score_candidates = score_candidates
