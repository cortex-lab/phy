**Not quite ready: seven frozen contracts resolve the earlier blockers; contract 2 still needs one narrow amendment concerning equivalence after an in-session split.** After that amendment, the revised sequence is ready for gated implementation.

This was a delta review of the revised plan at unchanged application revision `ffcaaf41`. I wrote no files and ran only tiny in-memory probes.

The resolved contracts are coherent:

- **Refinement:** Complete row-local journal projection before code emission fixes late-discovered splits. Fixed-size prefix records preserve erased split decisions without copying whole paths. Unary nodes preserve membership without inventing merge ancestry. The essential invariant is explicit: emitted terminal keys cannot subsequently become internal refinement nodes. A two-block probe with later branch discovery and split/remerge decisions preserved this invariant without changing earlier codes.
- **Identity:** Canonical local backward references remove the same-round journal/round-ID cycle. Computing the assignment revision and local journal digest before qualifying identities gives a workable finalization order.
- **Resolver and bitmap:** Original row IDs survive unresolved components and amplitude ties. Late invalid evidence invalidates the whole unit through finalized statuses. Complete routing, exactly-once unit finalization, drained decisions and authenticated certification precede bitmap use. Aggregate accounting and the shared preparation lifetime address the earlier ownership gaps.
- **Context:** No-count seeding, later-row ownership and temporal-state resets are compatible with persistent histograms. Admission subdivision remains separate from failures that invalidate accumulated results.
- **v4 ordering:** Incremental row-ID deltas with raw-u64 fallback provide an exact, bounded representation without assuming compression. Revealing the popped stream’s next heap head before selecting another row fixes cross-chunk ties; a small tied-stream probe confirmed the ordering rule.
- **Reduction:** Persistent per-worker accumulation removes the per-task dense-file explosion. Final worker-ID reduction is exact for nonnegative integer counters, subject to checked overflow. Aborting after worker death avoids ambiguous replay.
- **Migration:** Explicit backfill from verified available ancestor evidence is consistent with automatic future retention. Missing evidence remains an unknown boundary rather than invented ancestry.

The remaining contradiction is in [contract 2](/home/cyrille/GIT/IBL/phy/design/carl-dec1-followup-plan.md:330): it promises access to every equivalent archived partition, while its proof mechanism uses canonical sets of the existing frontier and certificates built during offline export/preparation.

That mechanism covers prepared memberships and unions of complete frontier atoms. **A newly edited predicate split can cut an existing frontier atom**, so its live membership is not necessarily representable as a set of those atoms.

For example, let archived `A=merge(A1,A2)` later be merged with B. An in-session threshold split produces X. X might equal all of A, or might exclude an unsampled row of A2. Selected evidence cannot distinguish those cases, and the prepared frontier has not yet been refined by that new predicate. Counts and hashes can locate candidates but cannot prove the required equality. Issuing the certificate would be unsound; refusing it contradicts the unconditional accessibility promise.

Add this precise rule:

> Offer an archived partition only when a certificate applies to the exact current membership, or a bounded structural proof establishes equality from already certified memberships and recorded complete partitions. Predicate fragments that cut existing frontier atoms remain uncertified unless such a proof succeeds. Certify additional equivalences through explicit offline refinement/export and preparation; never infer equality from selected evidence or perform an implicit full-source GUI scan.

Bind certificates to the exact membership expression or immutable node, history binding and relevant predicate provenance—not merely a reusable live cluster ID. Ordinary merges and recorded split/remerge complements can preserve or derive certificates where their algebra proves equality. Other cases explicitly defer certification.

This preserves the requested cross-round guarantee: after export/preparation, the refined frontier supports exact comparison and self-contained restoration. It only clarifies what can be offered immediately during new edits.

The seven-step sequence is otherwise appropriate. Add the certified-versus-uncertified split example to step 1’s oracle gate, and resolve this rule before step 2 freezes v6/certificate semantics. No further architectural blocker emerged from this delta review. Compression, memory and scaling remain implementation acceptance gates, as the revised plan correctly states.
