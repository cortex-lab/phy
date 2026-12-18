# Manual clustering

phy lets you classify, merge, split clusters manually if the output of the automatic spike sorting algorithms are not satisfactory.

## Merging clusters

When multiple clusters seem to correspond to the same unit, select them and press `G` ("group") to merge them into a new cluster.

![image](https://user-images.githubusercontent.com/1942359/58953841-ded7b200-8797-11e9-9b2c-0b352c62999a.png)

All spikes belonging to either of the selected clusters will be assigned to that new cluster.

![image](https://user-images.githubusercontent.com/1942359/58953860-eac37400-8797-11e9-962d-2cf79ea55853.png)

### Staging candidates in Merge View

Press `V` with at least one Cluster View row selected to open **MERGE MODE**. phy stages the blue
reference first, followed by the other Cluster View selections and the current Similarity View
selection. Cluster View is dimmed and read-only while the workspace is active, but it remains
scrollable; its overlay reminds you that `V` returns to the normal workflow.

Every row in Merge View is part of the pending merge. Continue exploring Similarity View, where
sorting, filtering, `Control+Space`, `Control+Shift+Space`, and multi-selection remain available.
The Merge View status shows the number of staged clusters, selected similar clusters, and the total that `G` will merge.

Move candidates between the two views with right-click or drag-and-drop. Drag within
Merge View to reorder any staged row, including the blue reference. Reordering preserves the
reference identity and color. The reference can be transferred when another staged row remains.
The first remaining staged row then becomes the blue reference and
the old reference remains selected in Similarity. The final staged row cannot be transferred, and
the selection order shown by scientific views is always the Merge View order followed by selected
Similarity View rows in visible table order. Transfers, table sorting, and Merge reordering redraw
order-dependent views, while each cluster keeps the same color across tables and scientific views
for the entire Merge session. Press `Backspace` to clear only the Similarity View selection when the
merge should contain only the staged rows.

Press `G` to commit the staged clusters plus all selected Similarity candidates, including selected
rows currently hidden by a filter. The resulting
unit becomes the sole Cluster View selection, Merge mode closes, and Similarity View is recomputed
around the result. phy clears the Cluster View filter, keeps its sort, brings the result into view,
and leaves it ready for immediate quality assignment. Press `V` again to stage it for another
merge. Group and metadata changes remain unavailable only while Merge mode is active.

Before a merge is committed, pressing `V`, using **Cancel Merge Mode**, or closing Merge View
cancels and restores the exact state from before entry. Undoing a committed Merge-mode merge
directly restores the complete workspace as it appeared just before `G`; Redo reapplies the merge
and returns to Normal mode with the result selected. The Merge View dock is reused throughout the dataset session:
proposition changes do not move it, and reopening restores its previous docked extent or floating
position and size without resetting neighboring docks.

### Reviewing merge propositions

For Template GUI datasets, phy can also review automatic merge propositions from a
dataset-local AIND/SpikeInterface format-version 2 `curation.json`. When the file
contains valid `merges`, the persistent **Merge Propositions** view labels source
entries `P1`, `P2`, and so on in their original file order, then shows a compact
ordered unit list: all IDs for four or fewer units, or the first two,
an ellipsis, the last, and the total count for larger propositions. A supplied
`new_unit_id` follows `⇒`; it is provenance only because phy allocates the result
through its ordinary merge model. There are no row action buttons. Hover a row
for its full IDs, key, status, reference, and any reason. Row colors identify
accepted, accepted-modified, rejected, stale, and invalid lifecycle states. The
selected-row background alone identifies the active review, leaving blue text
reserved for the merge reference cluster.

The `P` label is intended for navigation and discussion; filtering and status
changes do not renumber it. Review persistence continues to use the internal
stable key. Labels such as `P12.1` are reserved for future persisted propositions
derived from `P12`; this release does not generate derived proposition rows.

Click a pending row to stage it in Merge View immediately; this atomically
replaces any manual or proposition workspace already open in the same dock.
Clicking a completed, stale, or invalid row cancels any active workspace and only highlights that row.

Use **Ctrl+left-click** to add or remove pending suggestions from the selection.
Their units appear together in one Merge workspace, with shared units included
once and the first selected suggestion supplying the reference order. Plain
click selects one suggestion again. Selecting suggestions only changes the
comparison; it does not modify spike assignments or mark reviews accepted.
Clearing the selection or cancelling restores the Normal selection from before
review. Completed or stale suggestions cannot be mixed into a combined review.

Pressing `G` explicitly merges the displayed combined set and records each
selected suggestion's acceptance in one undoable operation; a changed candidate
set is marked `accepted_modified`. Unselected suggestions are never accepted
automatically. Reject and reset shortcuts require a single selected suggestion.
You can still add, remove, and reorder candidates in a pending review. `Alt+Down`
and `Alt+Up` replace the current workspace with the next or previous pending
proposition in the current visible table order, wrapping at either end.
`Alt+Backspace` rejects the active proposition and advances; `Alt+Shift+Backspace`
resets the highlighted completed review and reopens it when reviewable.
These shortcuts do nothing while a text input has focus.

Press `G` to accept only after the ordinary merge succeeds; an edited set of
candidates is marked `accepted_modified`. A successful proposition merge closes
Merge View and reveals the result in Cluster View for quality assignment. Press
`Alt+Down` or `Alt+Up` when ready to open the next or previous pending proposition.
Failed merges do not advance proposition review. Press `V`, use Cancel, or close
Merge View to leave the current proposition pending. Reject and reset are undoable,
and undo/redo restore the exact before/after proposition workspaces. Overlapping
propositions are allowed, but one whose source cluster no longer exists after a
merge or split becomes stale and is never automatically remapped.

phy never overwrites producer-owned `curation.json`. It stores accepted and
rejected decisions in dataset-local `curation_review.json`, atomically after the
ordinary clustering files have been saved. Undo and redo restore both the
clustering result and the associated proposition review state.


## Splitting clusters

You can create a new cluster by drawing a polygon around a set of spikes in the feature view, the amplitude view, the template amplitude view, or the spike attribute views (**Control+click** to add points to the polygon).

![image](https://user-images.githubusercontent.com/1942359/58953705-8d2f2780-8797-11e9-8cca-e64567b9bb1b.png)

Then, press `k` ("kluster"). All spikes within the polygon are assigned to a new cluster.

![image](https://user-images.githubusercontent.com/1942359/58953725-9a4c1680-8797-11e9-9932-ad4ef57150d2.png)

Remaining clusters, i.e. spikes outside the polygon, are also assigned to new cluster ids. Remember that **cluster ids are unique** and are not reused when the clusters change.

Note: if not all spikes are displayed (there is a limit to the number of spikes displayed in each view), then all spikes are loaded before computing which spikes belong to the drawn polygon.

When exactly one cluster is selected in Normal mode, the Amplitude View also
supports a threshold split. Hold **Alt** and right-drag to place a horizontal
threshold, then press `K` to split the finite-amplitude spikes strictly below
it. The preview is sampled for responsiveness, but the committed split is
evaluated over every eligible spike in the cluster. Use
**Control+right-click** or **View > Clear amplitude split threshold** to clear
the threshold; an empty or whole-cluster threshold is not committed.


## Wizard

The **wizard** is a way to quickly get to pairs of clusters that might require merging.

You can move up and down in the **cluster view** with the `Up` and `Down` arrows. When using the wizard, the cluster selected in the cluster view is called the **best cluster**.

You can move up and down in the **similarity view** with the `Space` and `Shift-space` arrows. The cluster selected in the similarity view is called the **similar cluster**. The idea is to go through every "best cluster" in the cluster view, and review the "similar clusters" in the similarity view (sorted by decreasing similarity with the best cluster).

In Normal mode, ordinary single-row selection and wizard navigation both replace
the current similar cluster. With one blue reference, the replacement candidate
therefore remains red whether you click it or move with `Space`/`Shift+Space`.
Extending a selection with Control or Shift keeps existing cluster colors;
Control-deselecting and reselecting a row restores its reserved color. Backspace
clears those Normal-mode candidate reservations, so the next candidate starts
red again. Merge-mode colors remain fixed for the entire Merge session.

Press `Control+Space` to select the first 15 eligible clusters currently shown in Similarity View
while preserving the Cluster View selection. Repeat it to select the next batch.
`Control+Shift+Space` selects the preceding batch; with no eligible candidate selected, it starts
from the final batch. Both shortcuts use the current sorting, filtering, and saved batch size.
To choose a different number, use **Select > Select N Similar**; the preference is remembered
across sessions. When no primary reference remains, Similarity View and batch selection are empty.

Wizard navigation skips clusters labeled `noise` or `mua` by default, with one switch per table. **Select > Skip Noise and MUA in the Cluster View** applies to moving through the Cluster View. **Select > Skip Noise and MUA in the Similarity View** applies to moving through the Similarity View and to selecting N similar clusters (`Control+Space`, `Control+Shift+Space`); turn it off to keep candidates already labeled `mua` or `noise` among the closest ones, for example a fragment of the unit you are curating. Both preferences are remembered across sessions; a session saved with the former single switch starts both from its value. Direct selection with the mouse, a cluster ID, or a snippet can always select these clusters. Code that creates a `Supervisor` can choose the initial behavior with `skip_masked_clusters=False` and `skip_masked_similar=False`; saved GUI state takes precedence when present.

The **label** column of the Cluster View, Similarity View and Merge View shows each cluster's group (`good`, `mua`, `noise`, or `unsorted` before assignment). Sort by it to bring good units together, see what is still unassigned, or review noise units in one block, and filter on it like any column, for example `label == 'unsorted'`. Row colors still follow the group. If the dataset already has its own `label` field, that column keeps its name and the group column is called `curation_label`.

On macOS, both batch shortcuts use the physical Control key. If `Control+Space` is assigned to
switching input sources in macOS System Settings, disable or remap that system shortcut so that
phy can receive it.

In Normal mode, scientific views follow the selected Cluster and Similarity rows in their visible
table order, with the blue Similarity reference first. Sorting or filtering either table updates
that presentation without recoloring existing table selections. Colors follow the selection
operation rather than incidental row order: replacement starts from the first candidate color,
while Control/Shift multi-selection preserves existing assignments. Selecting a new reference
starts a new color sequence. Use Merge mode when you need to collect or explicitly order candidates.

For each similar cluster, you can either:

* Press `space` to do nothing and go to the next similar cluster.
* Press `g` to merge the best and similar clusters, and go to the next similar cluster.
* Press one of the keyboard shortcuts to move either the similar cluster, the best cluster, or both clusters, to either the `good`, `mua`, or `noise` group (there are nine keyboard shortcuts for nine possibilities, see below). The best and/or similar clusters change automatically afterwards.
* Press `backspace` to unselect all similar clusters, and keep only best clusters (in the cluster view) selected.


## Moving clusters to different groups

Depending on the quality of the clusters, you can move them to the `good`, `mua`, or `noise` groups.

```
- move                                     - (:move)
- move_all_to_good                         ctrl+alt+g
- move_all_to_mua                          ctrl+alt+m
- move_all_to_noise                        ctrl+alt+n
- move_all_to_unsorted                     ctrl+alt+u
- move_best_to_good                        alt+g
- move_best_to_mua                         alt+m
- move_best_to_noise                       alt+n
- move_best_to_unsorted                    alt+u
- move_similar_to_good                     ctrl+g
- move_similar_to_mua                      ctrl+m
- move_similar_to_noise                    ctrl+n
- move_similar_to_unsorted                 ctrl+u
```


## Using cluster labels

phy supports custom cluster labels.

### Cluster label files

Cluster labels are saved in TSV (tab-separated values) files:

* Filename: `cluster_somename.tsv`
* Header: `cluster_id	somename` on the first line (there is a tab character between)
* Rows: `cluster_id	value` (for example, `47	good`)

A new column is automatically added for every cluster label TSV file found in the directory.

Cluster groups are saved in the same file format (`cluster_group.tsv`).

### Using labels in the GUI

You can also add cluster labels in the GUI. For example, to add a new label `neurontype` and assign the value `interneuron` to selected clusters:

* Select one or several clusters
* Press `:l neurontype interneuron` (this is the lowercase L snippet)
* Press `Enter`
* Save with **Control+S**

![image](https://user-images.githubusercontent.com/1942359/58955810-290f6200-879d-11e9-9fb0-06feb1268787.png)

A column is automatically added, and a `cluster_neurontype.tsv` file is automatically created with the following contents:

```
cluster_id	neurontype
299	interneuron
```


## Undo and redo

You can undo and redo clustering actions (merge, split, move, label) with the **Control+Z** and **Control+Y** keyboard shortcuts.

## Restore a merged unit's parents

Select a merged unit and choose **Restore parents in Merge Mode** from its
Cluster View context menu or the View menu. One action restores all recorded
merge levels and stages the components in Merge View. For example,
`1 + 2 → 100`, then `100 + 3 → 101`: restoring `101` stages `1`, `2`, and `3`.
The context menu shows a disabled **No recorded parents** for units without
recorded merge ancestry. Restoration preserves unrelated later edits.

Phy automatically follows the oldest certified earlier merge routes, including
alternative routes inside nested components. It stops at genuine splits unless
an exact earlier whole-unit identity is certified. A known merge with missing
or inconsistent descendants rejects the entire action before changing assignments.
Matching samples or counts never proves equality over the complete recording.

An unchanged historical component returns with its original ID, recorded labels,
producer metrics, and applicable SLAY review state. Review decisions remain
recorded; their live applicability is recomputed from their original membership
scope. Changed components receive fresh IDs, start unlabelled, and show **was N**
in the **Parent** column of Cluster View, Similarity View and Merge View. For
example, a row with ID 629 and **was 605** came from unit 605. Leave Merge
mode before starting a second restoration. The merged unit's labels are not
copied to its parents.
An original ID already occupied by another live unit causes an atomic rejection.

New histories retain metadata snapshots alongside certified membership. Older
histories can restore exact IDs when their membership is certified, but attributes
that were never saved cannot be recovered. Phy leaves those attributes unavailable
rather than inferring them from another unit. Existing saved restoration events
keep their original fresh-ID and metadata behaviour; the new command writes a
new event version that requires an updated client.

Compare the parents, add further Similarity candidates, and press `G` to merge
the chosen combination. To leave a parent separate, click its Merge row and use
**Exclude current row**. Right-click transfers a row to Similarity and leaves it
selected; `G` includes selected Similarity rows as well as staged rows.

Restoration is one undoable action. Undo restores the merged unit and its
metadata; Redo restores the components and their Merge workspace. Pressing `V`,
cancelling, or closing Merge View leaves restored clusters intact and returns to
Normal mode. Saving stores the curation; transient staging is not reopened.
To inspect parents, restore them in the real views and then Undo.

Ordinary datasets save recorded partitions and available identity snapshots in
`_phy_merge_parents.npz`; keep it with the dataset. Earlier merges without saved
lineage remain unavailable. Bounded datasets use the validated curation journal
and require retained evidence for every restored component. Restoration has no
16-parent comparison limit and never substitutes retained evidence for complete
source membership.

Use [`apply-curation --keep-parent-history`](long-recordings.md#retaining-parents-for-the-next-round)
and inherit it during preparation to preserve available ancestry and identity
snapshots across rounds. The resulting output is self-contained; earlier folders
are not needed. Keep older folders until you have verified the new output.
