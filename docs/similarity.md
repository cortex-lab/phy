# Cluster similarity

The Similarity View ranks clusters that may be useful to compare with the
clusters selected in the Cluster View or staged in Merge Mode. It is a navigation aid: a high score is
not, by itself, evidence that two clusters should be merged. Always inspect the
waveforms, correlograms, amplitudes, firing stability, and refractory-period
violations before merging.

## Default in the Template GUI

The Template GUI uses **template similarity** by default. The sorter normally
writes an `n_templates × n_templates` matrix to
`similar_templates.npy`; larger values mean that the sorter considered two
templates more similar. The numerical scale and the way the matrix was computed
depend on the sorter, so phy does not define a universal score threshold for a
merge.

For a cluster containing one original template, phy reads the corresponding
row of this matrix. Manual merges and splits may make a cluster contain spikes
from several original templates. In that case, the score between clusters \(A\)
and \(B\) is:

```text
max(similar_templates[i, j] for i in templates(A) for j in templates(B))
```

In other words, one strongly matching pair of constituent templates determines
the cluster-to-cluster score. The template membership is computed from the live
spike clustering, so it follows merges and splits made during the current
session.

The default function sorts by decreasing score and returns at most 100
clusters. Sorting and filtering in the Similarity View can further change which
rows are visible.

## Comparing several selected clusters

For several primary or staged clusters, phy combines each cluster's candidate
list and removes the selected clusters themselves. A candidate's score is its
best similarity to any selected member; the **Closest to** column identifies
that member. The built-in template metric rescores the combined candidates
before ranking them, using the full numeric scores rather than the rounded
values shown in the table. Equal scores use cluster ID order; a closest-member
tie uses the smaller member ID.

One selected cluster retains the existing candidate list and order. The combined
template list covers the union of each member's first 100 candidates, rather
than every possible cluster. Custom scalar similarity plugins remain supported;
their combined scores use the finite values the plugin supplies.

Ctrl+Space selects from the currently visible list, respecting the chosen sort,
filters, and noise/MUA skipping. Selecting Similarity rows for comparison does
not expand discovery again: they become discovery members when moved into the
Merge workspace. The explicit reference and its color remain unchanged.

In a bounded recording, template membership comes from retained evidence, as
before. Full-recording spike counts or correlograms do not change the similarity
metric into a full-source template estimate.

If `similar_templates.npy` is absent, phylib supplies an all-zero matrix. The
Similarity View can still open, but the tied zero scores provide no meaningful
ranking. Generate the file with the sorter or install a custom metric if you
need useful similarity navigation.

## Other controllers

The base controller's fallback is **peak-channel similarity**. It returns every
cluster whose best-channel set includes the reference cluster's peak channel,
with a score of `1.0`. The Template GUI overrides this fallback with template
similarity.

## Changing the metric

A plugin can add a function to `controller.similarity_functions` and select it
through `controller.similarity` before the supervisor is created. The function
takes one cluster ID and returns `(cluster_id, score)` pairs in decreasing score
order.

See [Writing a custom cluster similarity metric](plugins.md#writing-a-custom-cluster-similarity-metrics)
for a complete mean-waveform example. Keep custom metric code in a plugin
rather than editing phy: it remains separate from the curation workflow and is
easier to reuse across datasets.

When designing a metric:

- define whether larger values always mean “more similar”;
- document its scale and whether a threshold has a scientific meaning;
- use the live clustering if the result should follow manual merges and splits;
- return a bounded candidate list if computing or displaying every pair is
  expensive;
- invalidate any plugin cache when the metric or its inputs change.
