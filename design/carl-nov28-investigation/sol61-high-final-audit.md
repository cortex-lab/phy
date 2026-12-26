**Suitable as a gated implementation roadmap, with two contract clarifications before the affected schemas are frozen.** This does not establish implementation correctness, scientific clock provenance, or performance acceptance.

I confirmed checkout `e670a9a701fd881255e66f12d1572a3d4251a12b`, read the previous verdict, revised plan and indexed-baseline artifact, and checked only relevant code points. No agents, data scans, tests, edits or account changes.

The six previous objections are substantially addressed at roadmap level. Bounded similarity now has an explicit candidate universe and evidence snapshot; centered401 defines reflection, endpoints and merge algebra; restoration requires recoverable row membership; publication has dependency and trust barriers; admission has conservative limits and refusal behavior; display and stability controls have concrete contracts. I found no reason to repeat the earlier broad investigation.

Two remaining gaps need explicit text:

1. **One token per row requires a common partition across retained historical events.**

   Immediate parents are disjoint *within one merge*, but historical parent components can overlap across nested merges. For example, `A+B→M`, then `M+C→N`, gives overlapping historical components `A` and `M`. Assigning each component its own token cannot represent both with one token per row. Token-set expressions can solve this, but the catalog contract should say how.

   Current [`_merge_lineage()`](/tmp/phy-carl-nov28-investigation/phy/apps/large_recording/curation.py:264) retains nested merge topology and restore aliases. The new representation must preserve its supported equivalent behavior.

   **Suggested correction:**

   > For each final output unit, assign row tokens to disjoint atoms of the common refinement of all retained historical parent predicates. Record every recoverable parent as a token set, with the merge topology and split boundaries needed for supported restoration. Never overwrite an earlier component’s token when processing a later merge. Preflight atom/catalog size and reject unsupported histories before publication.

   Require a small independent nested-merge/split fixture before finalizing the sidecar schema. This concerns nested events within the supported predecessor round; it does not require deeper cross-round history.

2. **Exact visual exclusion cannot generally be derived from the proposed raw histogram.**

   With centered401 bins, the ±0.3 ms cutoff lies inside a bin. Stored bin totals cannot distinguish excluded from retained pairs within that bin. Existing [`_excluded_positive_correlograms()`](/tmp/phy-carl-nov28-investigation/phy/apps/large_recording/statistics.py:103) filters individual delays before accumulation.

   The plan’s policy-aware keys and timestamp fallback provide the necessary route, but should expressly prohibit whole-bin masking.

   **Suggested correction:**

   > A prepared histogram is usable only for its recorded pair-exclusion policy, or when an exact transformation is demonstrable. If a cutoff intersects a bin, compute the requested variant from authenticated timestamps or an explicitly stored sufficient representation. Do not mask, prorate or interpolate whole bins. Until that result is available, retain labelled sampled evidence.

   Consequently, “no source opens for prepared hits” applies only to a matching prepared variant.

The new indexed baseline is appropriately limited. Its reported full-unit reads and legacy raw kernel timings provide feasibility evidence. They do not establish centered401, deduplication, bounded streaming, service latency or GUI performance. I did not rerun or independently authenticate those measurements. Timestamp-store checksum completion also does not settle the documented original-clock provenance concern.

The following gates must remain:

- **Scientific contracts:** independent all-pairs oracle; rational edges and reflection; zero/coincident/self pairs; corrected merge center; overflow; exclusion cutoffs inside bins; RP rounding versus visual rounding; complete duplicate chains and chunk/worker invariance.
- **Ranking and lineage:** original-snapshot GUI/offline equality within the bounded union; singleton/plugin compatibility; independently derived full assignments through split/merge/restore/undo/reopen; token/catalog tampering, relocation, wrong predecessor and evidence-free-parent rejection.
- **Scheduling and integrity:** cache hits bypass blocked demand; one-read shared-root batching; exhausted-root digest barriers and final stamp checks; stale-result rejection, cancellation, close, bounded queues/cache and failure atomicity.
- **Resource/performance:** measured scratch, RSS, graph/output/disk bounds and refusal; kernel comparisons before accelerator selection; representative preparation and demand measurements including authentication, reconstruction, deduplication and publication; GUI latency and lifecycle measurements.
- **Final integration:** exact-source `make test-full`, applicable `make doc-check` and `uv build`, stability interaction/limit-preservation checks, source immutability and clock-provenance validation. Carl’s unavailable biological examples remain explicitly unreplicated.

The integration owner can proceed through these bounded stages after incorporating the two clarifications. Full preparation and implementation acceptance remain conditional on their stated gates.