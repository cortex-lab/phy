Found **two blocking regressions** in pinned `e47e3668c2f9ee3b8979adeef969b9a1720a263d`.

1. **P1 — Restoring a local merge loses recoverable current-round ancestry when the source has inherited history.**  
   [parent_history.py:48](https://github.com/cortex-lab/phy/blob/e47e3668c2f9ee3b8979adeef969b9a1720a263d/phy/apps/large_recording/parent_history.py#L48) treats every version-5 restore as fresh indivisible leaves. Version 5 also represents restores of merges created during the current round.

   Minimal reproduction with an authenticated inherited catalog and live units `10,11,12`:

   - Merge `11+12 → 20`.
   - Merge `20+10 → 21`.
   - Restore immediate parents of `21 → 22,23`.
   - Export with parent-history preservation, then prepare the next round.

   The actual runtime correctly retains `22`’s recoverable parents `11,12`. However, `_round_lineage()` returns both children with `parts=None`; [HistoryWriter:479](https://github.com/cortex-lab/phy/blob/e47e3668c2f9ee3b8979adeef969b9a1720a263d/phy/apps/large_recording/parent_history.py#L479) consequently retains **no roots**. The next round silently loses restoration of `22`.

   Reproduced in memory using the actual catalog validator, runtime transitions and export-lineage function. This concerns current-round ancestry, independent of the known public-validator compatibility gap.

2. **P1 — A late fast-lane completion can republish full evidence after a terminal integrity failure.**  
   [correlogram_service.py:214](https://github.com/cortex-lab/phy/blob/e47e3668c2f9ee3b8979adeef969b9a1720a263d/phy/apps/large_recording/correlogram_service.py#L214) accepts fast results whenever their cells are absent. A demand error clears results at line 220 without retiring the generation or rejecting subsequent fast deliveries.

   Minimal reproduction using the same generation and cancellation token:

   - Deliver a demand completion reporting a payload/signature integrity error: results become empty and the error appears.
   - Deliver a delayed fast completion containing a full cell.
   - The cell is accepted again, and the error message becomes empty.

   Executing the actual `_completed` method reproduced this transition. Independent worker completion ordering permits it; generation and membership checks alone do not prevent it. An integrity-failed generation needs a terminal delivery barrier.

**Checked areas:** centered-zero counting, outward ties, canonical CCG orientation, merged-ACG central algebra, duplicate suppression across chunk boundaries, inherited masks and offline token timestamps, resource admission, authentication through iterator exhaustion, cache binding, publication checks, cancellation and worker shutdown. Similarity and stability received a lighter review.

Read-only numerical probes passed **27 independent oracle/chunk cases** across three sample rates and three grids, plus explicit center/tie/raw-merge/exclusion checks and four duplicate-chain chunk cases. No additional numerical defect emerged. These probes exercised the NumPy backend.

**Optional improvement / performance risk:** [the native sweep’s validation loops](https://github.com/cortex-lab/phy/blob/e47e3668c2f9ee3b8979adeef969b9a1720a263d/phy/apps/large_recording/_correlograms.c#L67) scan the entire lookup and histogram buffers on every feed before releasing the GIL. Large-graph throughput and GUI responsiveness therefore remain measurement questions, even with bounded pair comparisons.

**Justified limits:** explicit resource refusal, unavailable deduplication without valid amplitudes, grouped demand completion, disabled full-recording normalization, and opaque ancestry beyond the supported predecessor round are reasonable limits.

**Unverified:** native execution—the extension was unavailable—real Qt delivery/cleanup timing, large-recording performance and peak memory, biological replication, and pending full gates. The owner’s `140 passed / 1 skipped` and CLI `2 passed` remain supplied evidence, not independently rerun results. System Python lacked phylib; probes loaded pinned local modules directly, with an unused legacy statistics import isolated.

The checkout remained clean. No edits, implementation, full tests, lab-data scans, GitHub actions or subagents were used.

Owner resolution and final-source checks are recorded in `implementation-validation.md`.
