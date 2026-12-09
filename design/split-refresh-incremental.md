# Incremental refresh after splits and live-summary updates (PR 1428, step 2)

Status: design draft for review, 9 December 2026. Step 1 (per-unit template
caches, c8b3933a) is in. This note covers what remains of Carl Schoonover's
split-freeze report (8 December, item 1, request 2).

## Problem

After an amplitude split on a 743-unit bounded package, the GUI thread is busy
for about 5 s with step 1 (8.8 s before): 1-2 s right after the split, then
0.5-1 s bursts over about 10 s while the split's full summaries compute.
Carl's trace of that remainder: `_remember_totals` 32 %, stability-view
redraw 13 %, window correlograms of the new units 6 %, Qt and drawing ~21 %.

Local benchmark (`tools/benchmark_split_refresh.py`: synthetic 750 units,
20 M spikes, 1 M retained rows, 64 channels, offscreen GUI with default
views; 5 splits of the largest unit, two alternating rounds, no profiler):

| Version | split call | GUI busy until summaries settle (median) | rows rebuilt per split |
| --- | --- | --- | --- |
| 03d3dfe | 1.18 s | 6.2 s | ~6,800 |
| + step 1 (c8b3933a) | 0.82 s | 4.5 s | ~9,000 |

Step 1 makes each row about 9× cheaper (profiled), but each split still
rebuilds every row 9-12 times, and more often than before because faster
refreshes let more progress ticks through. GUI busy time ≈ settle time in
both versions: the GUI thread is saturated for the whole summary job. The
profile (03d3dfe) also shows thousands of matplotlib `axvspan` patches
per split from the stability view (see E).

## What happens today, per split

1. Native split → base `Supervisor` `on_cluster` → `_update_cluster_view`:
   `add_remove(added rows, removed ids)` on the three tables. Correct and
   already incremental.
2. `BoundedSupervisor._capture` → `_refresh_bounded`
   (`phy/apps/large_recording/supervisor.py:574`): membership revision
   changed, so it rebuilds `cluster_info` for **every** unit and calls
   `view.change(all rows)` on the three tables (`metadata_only` is false).
3. `bounded_state_changed` → `LiveSummaryService.synchronize` → `_synchronize`
   emits `changed` when expressions change and again when the job starts.
4. During the job, `_progress` emits `changed` up to 4 times a second
   (worker throttle 250 ms, `summary_service.py:67`) only to update the
   progress text of the running units.
5. `_completed` emits `changed` once more.

Every `changed` runs `refresh_summaries` (`adapter.py:185`): full
`cluster_info` (every row, every metric) pushed to the three tables, then
`bounded_summary_changed` → `UnitStabilityView.on_summary`
(`stability.py:1089`): `_invalidate()` clears all selected summaries and the
view replots.

Per row, the summary-dependent metrics (`full_count`, `fr`, `evidence`;
`adapter.py:303-307`) call `get_full_count` up to three times. For units not
expressible as source-unit sums (split children and their descendants) this
goes to `get_live_summary` → `service.get_summary` → `_cached` →
`engine.cached` + `engine.remember` + `_remember_totals`, which re-sums the
counts array on every call. That is Carl's 32 %.

The stability view draws one `axvspan` per evidence window and per gap, on
each of 3 axes, on every replot (`stability.py:739-746, 832-839`); a
1,000-hour recording with hourly windows means thousands of patches per
redraw.

## Proposal (revised after review)

Reviewed independently by Codex (plan) and Fable (this note), 9 December.
The first draft's typed per-event unit sets (old section A) are dropped:
they missed units that become ready by derivation (a union resolved from its
parts' summaries, `live_summaries.py:784-792`, with no job and no emission
from `_synchronize`, `summary_service.py:284-292`), needed the expression
diff against `_announced_expressions`, a new emission on `resume()` and
careful timer ordering. The invariant below makes them unnecessary.

**Invariant.** A unit ID's membership never changes, so once its
`full_count` is known, `full_count`, `fr` and `evidence` ('sampled
windows', `adapter.py:306`) are final for that ID. Summary-dependent table
cells can change only for units whose `full_count` is still `None`.

### 1. Summary totals computed once (`summary_service.py`, `adapter.py`)

- `_remember_totals`: skip keys already in `_totals` (results are immutable
  per key).
- `_cached`: skip `engine.remember` when the key is already resident.
- `get_full_count`: ask `service.total_count` (scalar) before
  `get_live_summary` (arrays).

### 2. Progress de-duplication (`summary_service.py`)

`_progress` emits `changed` only when the displayed text changes.

### 3. Patch only unsettled rows on summary changes (`adapter.py`)

- Keep `_unsettled`: IDs whose `full_count` is `None`. Rebuilt on every full
  path; updated by the structural path (4) for changed units.
- `refresh_summaries`: recompute `full_count`, `fr`, `evidence` for
  `_unsettled` only, `view.change` the values that differ
  (`_table_values_equal`) in the three tables, drop IDs that settle, emit
  `bounded_summary_changed`.
- Full path (today's) when any metric provider differs from
  `_metadata_independent_metrics` (plugins).

### 4. Structural refresh only for changed units (`supervisor.py` `_refresh_bounded`)

- Keep a baseline of `spikes_per_cluster` array identities, updated only
  inside `_refresh_bounded`.
- On a membership change, build `cluster_info` for
  `identity diff ∪ _metadata_refresh_ids()`; this includes natively added
  rows, which arrive through `add_remove` before the journal commit with
  stale `full_count`/`evidence`/`parent_origin`.
- Full path on: missing baseline, plugin metrics, rollback
  (`supervisor.py:341-350`), recovery adoption (`:914`), reset.

### 5. Stability view (`stability.py`)

- `on_summary`: pop only entries of `_selected_summaries` that are
  `pending` (`stability.py:387`); replot only if a displayed unit was
  pending. Membership changes keep invalidating everything via
  `on_state`/`on_cluster`.
- Draw evidence windows and gaps with one `broken_barh(xranges, (0, 1),
  transform=ax.get_xaxis_transform())` per kind and axis (takes
  `(xmin, width)`); checked pixel-identical to `axvspan` (limits, zorder,
  linewidth).

### 6. Measure, then decide

`Table.change` emits `dataChanged` over the min..max changed rows and
re-sorts the whole proxy (`widgets.py:1626-1636`). Measure its residual
cost with the benchmark before touching shared widget code.

## Outcome (9 December)

Implemented: 1 (c6e58a3e), 2 (c6e58a3e), 3 (dbe63eb5), 5 (this change),
with one addition to 5 found by measurement: after a split the new children
are selected and stay pending for the whole job, so each progress tick
replotted the stability view (15 full replots per split). Progress on shown
pending units now rewrites only their status lines (`_update_pending_notes`);
a replot happens when a shown unit becomes ready or the pending set changes.

| Version | split call | GUI busy (median) | settle | rows rebuilt | stability replots |
| --- | --- | --- | --- | --- | --- |
| 03d3dfe | 1.18 s | 6.2 s | 6.2 s | ~6,800 | – |
| + step 1 | 0.82 s | 4.5 s | 4.5 s | ~9,000 | – |
| + 2.1-2.3 | 0.83 s | 3.9 s | 3.9 s | ~755 | 15 |
| + 2.5 | 0.53 s | 1.2 s | 1.9 s | ~755 | 3 |

Not done: 4 (structural refresh for changed units only). The remaining
full rebuild after each split costs about 50 ms at 750 units (profiled) and
the change needs several fallbacks (rollback, recovery adoption, reset,
metadata diff); not worth the risk now. 6: `Table.change` costs about 0.1 s
per split (profiled, 3 tables); left as is.

## Acceptance

- `tools/benchmark_split_refresh.py` at 750 units: GUI busy per split at
  most a third of the step-1 figure; profile shows no full `cluster_info`
  during summary progress; unchanged units are not rescanned (count calls to
  `get_cluster_info`/`get_full_count` per split: O(changed units), not
  O(all units)).
- Tests:
  - table rows equal a full `cluster_info` rebuild after: split, merge,
    undo, redo, restore parents, label change, summary progress/completion,
    error, retry, eviction, suspend/resume (compare every column of every
    table against a fresh full rebuild);
  - a delivery for a unit undone before completion patches nothing;
  - sort by `full_count`/`fr` stays sorted after patches; selection kept;
  - stability view: no replot for summaries of non-displayed units; hidden
    view replots once when shown; spans drawn as collections, same extents;
  - a plugin metric forces the full path;
  - merge a split child with another unit while the split's job runs: the
    merged row settles at completion;
  - a multi-batch job (small engine `max_bytes`): all rows settle;
  - pause then resume with an errored unit: status text updates;
  - retry after eviction with the unit displayed in the stability view;
  - rollback of a failed command; a membership change and a label change in
    one undo step.
- `make test-full` passes.

## Risks
- The invariant fails if an ID's membership can change: guarded by step 1's
  identity tests and the rebuild-equivalence tests.

- C depends on every membership change replacing arrays (true for supported
  operations; asserted by step 1's tests).
- Order of `add_remove` (native) and the bounded patch: patches for units not
  yet in a table are skipped by `Table.change`, so a later full or targeted
  refresh must cover them; test split → immediate summary completion.
