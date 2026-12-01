"""Full precision ranking and reuse of the original bounded template evidence."""

from functools import partial

import numpy as np

from phy.cluster.similarity import (
    combined_similarity,
    ranked_template_similarity,
    template_similarity_scores,
)


def test_partial_provider_union_and_ties():
    pairs = {
        10: [(10, 1), (20, 1), (3, 0.90041), (4, -0.10041), (6, 0.5), (9, float('nan'))],
        20: [(2, 0.90049), (3, 0.90040), (5, -0.10049), (6, 0.5), (8, float('inf'))],
    }
    expected = [
        (2, 0.90049, 20),
        (3, 0.90041, 10),
        (6, 0.5, 10),
        (4, -0.10041, 10),
        (5, -0.10049, 20),
    ]
    assert combined_similarity([10, 20], pairs.get) == expected
    assert combined_similarity([20, 10], pairs.get) == expected
    assert combined_similarity([10, 20], pairs.get, live_ids=[2, 6]) == [expected[0], expected[2]]
    # Singleton preserves provider ordering and does not apply the union scorer.
    assert combined_similarity([20], pairs.get) == [
        (2, 0.90049, 20),
        (3, 0.9004, 20),
        (5, -0.10049, 20),
        (6, 0.5, 20),
    ]


def test_singleton_provider_order_deduplication_and_live_ids():
    pairs = [(8, -0.5), (3, 0.9), (8, 1), (10, 1), (99, 1), (4, None)]
    assert combined_similarity([10, 10], lambda seed: pairs, live_ids=[3, 8, 10]) == [
        (8, -0.5, 10),
        (3, 0.9, 10),
    ]
    assert combined_similarity([], lambda seed: pairs) == []


def test_many_seeds_keep_disjoint_neighbors_and_exclude_all_seeds():
    seeds = list(range(120))
    rows = combined_similarity(
        seeds,
        lambda seed: [(seed, 1), ((seed + 1) % 120, 0.99), (seed + 120, 0.8)],
    )
    assert rows == [(seed + 120, 0.8, seed) for seed in seeds]


def test_instance_scalar_template_plugin_keeps_partial_score_semantics():
    from phy.apps.template.gui import TemplateController

    controller = TemplateController.__new__(TemplateController)
    pairs = {0: [(2, 0.5)], 1: [(3, 0.7)]}
    controller.template_similarity = pairs.get
    controller._set_similarity_functions()
    provider = controller.similarity_functions['template']
    assert not hasattr(provider, 'score_candidates')
    assert combined_similarity([0, 1], provider) == [(3, 0.7, 1), (2, 0.5, 0)]


def test_bounded_snapshot_union_rescoring_matches_controller():
    from phylib.utils import Bunch

    from phy.apps.template.gui import TemplateController

    # Candidate 102 is absent from seed 0's top100, but its best match is seed 0.
    # Template 103 occurs only outside evidence windows and must never contribute.
    matrix = np.zeros((104, 104))
    matrix[0, :101] = 0.95
    matrix[0, 102] = 0.9
    matrix[1, 102] = 0.8
    matrix[0, 103] = 1.0
    membership = {cluster: np.array([cluster]) for cluster in range(103)}
    counts = lambda cluster: np.bincount(membership[cluster], minlength=104)
    controller = TemplateController.__new__(TemplateController)
    controller.model = Bunch(similar_templates=matrix)
    controller.supervisor = Bunch(clustering=Bunch(cluster_ids=list(membership)))
    controller.get_template_counts = counts
    controller.similarity_functions = {}
    controller._set_similarity_functions()
    provider = controller.similarity_functions['template']
    assert len(provider(0)) == 100
    assert 102 not in dict(provider(0))
    assert dict(provider(1))[102] == 0.8
    gui = combined_similarity([0, 1], provider, score_candidates=provider.score_candidates)
    # Prepared graph binds the exact original bounded snapshot, including live ID order.
    offline_provider = partial(
        ranked_template_similarity, matrix.copy(), membership.__getitem__, list(membership)
    )
    offline_scorer = partial(template_similarity_scores, matrix.copy(), membership.__getitem__)
    prepared = combined_similarity([0, 1], offline_provider, score_candidates=offline_scorer)
    assert gui == prepared
    assert gui[:50] == prepared[:50]
    assert (102, 0.9, 0) in gui
    assert all(score != 1.0 for _, score, _ in gui)
    # Reading bounded membership never incorporates the outside-only template.
    assert all(103 not in templates for templates in membership.values())
    assert combined_similarity([0], provider) == [
        (candidate, score, 0) for candidate, score in provider(0) if candidate != 0
    ]
