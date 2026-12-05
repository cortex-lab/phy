**Not ready for implementation as a complete design.** The architecture is plausible, and adaptive admission can proceed independently, but history identity/refinement, bitmap production, offline ordering and resource admission need concrete amendments first.

I reviewed `AGENTS.md`, both design documents, the prototype/script, Carl’s extracted requests and relevant application code at `ffcaaf41029bc428eca73e121a66b21bce756d7a`. I ran only tiny in-memory checks and arithmetic. No files were changed, tests run, benchmarks launched or external actions taken.

The central counting decomposition is sound: complete unit ownership resolves arbitrarily long duplicate chains; subsequently, globally finalized decisions allow fixed-lag CCG shards. Later-global-row ownership with inclusive left context counts each eligible pair exactly once, including timestamp ties. An independent enumeration passed 224 small tied-timestamp/boundary cases. This verifies the ownership rule, not its eventual implementation.

The following are blocking amendments.

1. **Define streaming refinement before freezing history v2.**

   The plan says both “refine atoms that cross splits” and “assign frontier slots as refinement keys appear.” An atom can appear homogeneous in early blocks and cross a split only later. Previously emitted codes must still resolve to final leaf atoms, never to an internal atom whose descendants require another row-level decision.

   Specify either a bounded provisional-key scheme with final slot-to-leaf resolution, or a bounded discovery pass followed by encoding. State its extra reads, staging and dictionary/spill costs.

   Keys must preserve the chronological outcomes of every applicable split, including splits erased by later remerges. Final assignments are insufficient. Bound key length, refinement records, spill indexes and caches—not just the number of final slots. Define zero-based compact codes explicitly; `ceil(log2(A))` does not apply unchanged to legacy one-based tokens or sparse slot numbers.

   Touch points: `parent_history.HistoryWriter`, `replay_program.AssignmentProgram`, `replay.py`.

2. **Resolve archived history versus reachable restoration after reassembly.**

   Retaining retired records is necessary. It does not alone make every retained partition reachable through normal Restore parents.

   Example: `M=merge(A,B)`; split M into X/Y; remerge X/Y into R. The storage review says R’s immediate parents are X/Y. Restoring R therefore exposes X/Y, neither of which may restore the historical superset M. Merely archiving M does not provide access to A/B.

   Preserve normal immediate-parent semantics and explicitly define how a complete, membership-equivalent R can access M’s archived partition. Require exact full-source membership equivalence; counts, selected evidence and numeric IDs are insufficient. Partial fragments must continue refusing superset restoration. Replace “may reuse” with a deterministic rule, including the case of several historical nodes with equal membership but different parent partitions.

   Also define v1 import precisely: namespace references by authenticated catalog binding, retain available provenance, distinguish token-zero rows using the current baseline, and mark unrecoverable ancestry unknown. A stored journal does not prove that every retired membership remains reconstructible.

   Touch points: `parent_history.py`, `runtime.py`, `curation.py`, `live_summaries.py`, and [the supervisor restore call](/home/cyrille/GIT/IBL/phy/phy/cluster/supervisor.py:2362).

3. **Specify a construction order that actually prevents identity hash cycles.**

   The proposed round identity hashes the journal; node identities contain the round identity. A merge followed by a same-round v6 restore creates a cycle if the canonical journal embeds those finalized node identities.

   Define same-round references as local ordinals during canonical hashing; imported references remain stable namespaced identities. Then finalize assignment revision, round identity, node/atom identities, tables and attachment binding in an explicit order. The new attachment’s own binding must not enter its identity inputs.

   Freeze v6 validation and replay behavior alongside this rule. Keep v3–v5 interpretation unchanged, and test restored aliases after saving, reopening and exporting.

4. **Add a source-row-preserving deduplication interface.**

   Existing `DuplicateFilter.feed()` returns retained **timestamps**, and `RefractoryAccumulator` independently resolves duplicates. Neither currently supplies the exact source-row decisions required by the bitmap.

   Introduce a shared complete-component resolver that preserves original global row IDs through pending components, stable amplitude ties and finalization, and returns bounded keep/remove decisions. Never recover row identity by matching timestamps.

   The finite-halo concern is real: with radius one, ticks `0…7` and increasing amplitudes retain `1,3,5,7`; truncating at tick six retains `0,2,4,6`. A distant component endpoint can change the earliest decision.

   Define late-invalid-amplitude handling too: previously written decisions for that unit must become unusable through an authenticated unit-status table. Shards must skip its dedup ACG rather than interpret default-kept bits as valid evidence. RP counters for that unit must likewise remain unavailable.

   Touch points: `refractory.deduplicate`, `RefractoryAccumulator`, `DuplicateFilter`, both builders.

5. **Make bitmap completion and memory admission enforceable.**

   Coordinating byte updates is correct: unit ownership does not imply byte ownership. Add these contracts:

   - Every required unit finalizes exactly once before CCG tasks start.
   - Completion certifies complete source coverage and statuses, not merely receipt of removal messages.
   - Row IDs remain available for unresolved components; output queues cannot accumulate their decisions without bounds.
   - Bitmap bit order, initialization, padding, dirty-page eviction and update persistence are specified.
   - Aggregate component/partner storage, input copies, IPC slots, decision queues and bitmap caches share one admitted budget.

   A per-unit component cap multiplied independently across units/workers would defeat the total budget. Distinguish application-controlled buffers/mappings from reclaimable kernel page cache; RSS/PSS observation alone cannot enforce the promised allocation ceiling.

6. **Specify context loading separately from counting.**

   Later-row ownership requires the complete preceding interval `[first_owned_tick−max_lag, first_owned_row)`, including all earlier equal-tick rows. It must exclude future tied rows.

   Do not initialize a shard by normally feeding its context: that counts context-context pairs. Add a validated context-seeding/owned-offset interface for both native and NumPy paths.

   Adaptive admission must validate inputs and calculate work—including retained context—before changing timestamps, tails or counters. Check retained-memory limits at intermediate piece boundaries. Native overflow/cancellation still invalidates the computation; only admission refusal is safely splittable.

   Whole-unit RP ownership correctly preserves earlier-kept-spike bin attribution and partners through inclusive 1 ms. Keep exposure separate, preserve per-unit statuses and reduce maxima/removals according to their meanings.

   Touch points: `PairAccumulator`, `_correlograms.c`, `correlogram_engine.py`, `refractory_resources.py`.

7. **Freeze v4’s global tie-order representation and merge algorithm.**

   “Sort timestamps, slots, amplitudes and original-row tie order together” needs a stored ordering field or an equivalent lossless representation. Current timestamp rows lack global row IDs.

   Sorting each emitted chunk is insufficient. A merge can emit tied rows with global IDs `[0,2]`, then discover ID `1` in the next chunk. Define a bounded merge ordered by `(tick, original_row)` across chunk boundaries, without buffering an unlimited tied run.

   Storing uint64 global IDs directly adds **66.78 GiB** at Carl’s scale. Include that in summary-store admission or specify a compact exact alternative.

   Explicitly update `_unit_batches`, `_chronological`, timestamp reconstruction, inherited-membership readers, range indexes and independent output-contract validation. Require source-absent v4 equality; older incapable stores must report unavailable or use verified source fallback.

8. **Bound cumulative I/O, not only live result files.**

   One raw histogram is **281.91 MiB**. At 100,000 owned rows per shard, Carl’s recording yields 89,636 tasks and approximately **24.10 TiB of histogram writes**, before reduction reads and hashing. Even five-million-row shards produce about **0.482 TiB** of result writes. Capping simultaneously live files does not solve this.

   Freeze a strategy and cost formula: sufficiently coarse shards, persistent worker accumulation, or another exact bounded reduction scheme. Specify validation/reset rules for reused buffers and failure recovery. Nonnegative integer addition permits deterministic final reduction without requiring a full dense file after every tiny task.

   Also specify the shared preparation context: today RP, summary-store and CCG preparation are separate builder calls. Sharing authentication and the temporary decisions pass requires explicit lifetime and cleanup ownership across those phases. A completed RP attachment alone cannot substitute for the decisions bitmap.

The numerical claims are otherwise broadly correct. Correct **34,193 blocks to 34,194**. The bitmap needs `ceil(N/8)=1,120,442,922` payload bytes; five raw histogram arrays occupy **1.3765 GiB**, before lookup tables, dedup histograms, scratch and result residency. RP’s two counters alone occupy about **37.70 MiB** for 1,055 units × 2,342 bins. These belong in executable estimators, not a blanket “4 GiB should suffice.”

Rare-parent coverage is correctly recognized, but make it constructive: retain a representative per nonempty frontier atom, map it to a valid complete evidence window, deduplicate overlapping windows, then recheck waveform, selected-row, metadata and catalog budgets. Fail atomically when coverage cannot be supplied. Cap predicate compilation, membership caches and graph traversals as well as serialized tables.

The codec evidence establishes feasibility only. Its recorded script hash matches and all 12 cases report exact decoding, but template and cluster slice hashes are identical; its splits are synthetic amplitude cuts in one contiguous 500,000-row slice. It does not establish independent multi-round refinement compression, production metadata cost or bounded production memory. Likewise, multicore performance remains unproven.

Amend the sequence to: freeze these contracts and tiny independent oracles; implement adaptive admission separately; prove complete decisions and shard ownership sequentially; add workers and executable resource/I/O admission; integrate cumulative history and offline v4; then run the proposed representative and full-source gates. Keep the final draft gate dependent on Carl’s completed full-sized validation.

Optional optimizations can follow: alternate compression, persistent dedup caches, thread/native alternatives and more elaborate scheduling. They should not delay resolving the blocking contracts above.
