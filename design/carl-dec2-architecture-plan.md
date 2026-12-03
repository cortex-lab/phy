# Correlogram architecture: December 2 feedback and long-term plan

Status: implementation authorized by the user's December 3 “ok proceed unattended”.
This is the retained audited plan; implementation and exact-source validation are
recorded separately in [integration evidence](dec2-correlogram-integration/README.md).
The implementation starts from `0c771d6b` (integrated CPU counter `52212cea`).
A GPT-6.1 Sol subagent at high reasoning reviewed the latest PDF, current code,
previous audits and proposed next steps. One integration owner; no new ongoing
workflows or services. No merge or release is authorized.

Sources: Carl's seven-page `phy_PR1428_requests_2026-12-02.pdf`, the
[December 2 audit](carl-dec2-performance-audit.md), and the
[integrated CPU evidence](cpu-correlogram-integration/README.md).

## Decision and intended outcome

Treat prepared histograms as immutable scientific evidence supporting inexpensive
queries, rather than as one saved rendering of one combination of view settings.
That gives exclusion, consistent binning, caching, background delivery and future
backends a common boundary. Strengthen existing modules; do not build a plugin
framework or migrate the renderer to solve this request.

Carl needs readable, correctly binned full-recording correlograms that stay fast
with D/Shift+D enabled. The completed CPU work improves counting, but does not
repair the prepared-exclusion bypass or guarantee responsive GUI delivery.

```mermaid
flowchart TD
    S[Canonical scientific specification] --> C[CPU native or NumPy producer]
    C --> E[Immutable versioned evidence]
    S --> W[Window-local sampled producer]
    E --> Q[Capability-aware query planner and exact composition]
    W --> Q
    Q --> D[Bounded demand cohorts for missing evidence]
    D --> R[Authenticated result delivery]
    Q --> R
    R --> V[Display transform and coalesced rendering]
```

## Audit findings that must shape implementation

1. `correlogram_engine.py:resolve` bypasses prepared records under exclusion and
   keys caches by both exclusion switches. A CCG-only switch consequently changes
   ACG cache identity. This couples evidence to irrelevant policy.
2. `statistics.py` floors lags; `CorrelogramGrid` uses centered outward ties.
   A five-sample pair at 30 kHz/0.2 ms still lands in different bins. Changing only
   the default does not establish alignment. The sampled baseline also assumes
   the old geometry.
3. Missing correction data is not zero correction. At 30 kHz/0.2 ms the inclusive
   nine-sample cutoff reaches offsets -2 through +2: five bins, not three.
4. Old stored grids and saved view settings can mismatch a new default and
   silently recreate the expensive demand path.
5. `_demand` shares one root-union scan and authenticates to exhaustion. Independent
   per-cell scans would multiply input work; most full-span units cannot produce
   certified early results before that shared scan finishes.
6. Demand admission reserves a fixed 4,096-row feed per missing cell. The retained
   probe rejects 32 units/528 cells despite the nominal 1,024-cell limit. Admission
   must describe executable requests rather than advertise a cell count alone.
7. `CorrelogramStore.check()` rereads the complete index, and each service change
   currently causes a full matrix plot. Naive per-cell progress could multiply
   catalog reads and redraw work even after counting is fixed.

## 1. One scientific specification

Keep one immutable, serializable specification for:

- Exact sample clock, bin width and window; grid semantics/version.
- Centered outward ties, inclusive endpoints, canonical orientation and reversal.
- No self-row pairing; folded ACG center and canonical CCG center conventions.
- Source identity/revision, membership identity and observation scope/windows.
- Dedup algorithm/version, integer radius, amplitude authority and row tie-breaking.
- Pair-exclusion semantics and inclusive integer radius.

Separate scientific semantics, storage schema and producer versions. An optimized
implementation is not a new scientific method merely because its code changed.

Keep the internal types small and domain-specific:

| Type | Fields that affect it |
| --- | --- |
| Grid specification | Clock, effective bin/window, tie/endpoint/center conventions |
| Evidence identity | Source/partition, membership, scope and applicable dedup semantics |
| Product specification | Raw, dedup or near-correction kind; correction radius where applicable |
| Cell query | Requested pair kind and relevant exclusion policy |
| Display policy | Normalization, brightness and annotation choices |

These are not all hashed together indiscriminately: for example, changing a near
radius does not redefine the underlying raw product, and brightness changes no
scientific identity.

Canonicalize widths at input boundaries before floating-point unit conversion:
for example, parse a decimal millisecond value exactly before dividing by 1,000.
Equivalent CLI/view/preparation requests must produce the same grid identity.
Unsupported precision or arithmetic bounds must produce an explicit result, not
an unnoticed approximation or silently mismatched grid. Any snapping must expose
the effective width and become part of the scientific specification.

Extend the existing grid with closed-form integer lag intervals/cardinalities.
Counting, correction support, drawing edges, lattice normalization and sampled
baseline calculations must consume that geometry. Do not enumerate an arbitrarily
large sample-clock range to construct display weights.

Scope the sampled change to the bounded large-recording provider. Ordinary phylib
behavior need not change. Equal geometry does not equate sampled and full count
magnitudes: sampled windows omit spikes and pairs across window boundaries.

## 2. Store reusable products, derive exclusion later

For each covered primitive pair, prepare:

- The raw int64 histogram.
- A compact int64 correction slice for one explicitly declared inclusive radius.
- The existing original-unit dedup ACG where certified and available.
- A spacing proof allowing a known-zero correction for compatible dedup evidence.

Compute raw and near-lag contributions in the existing traversal, alongside the
recently fused raw/dedup CPU path. Do not add a recording pass to new preparation
or undo the native state's validation/constant-grid gains. Native and NumPy paths
must implement the same required products; stale/incompatible native binaries
must select a correct fallback or fail before expensive work, never omit a product.

An excluded result is a fresh `raw - correction` array. Validate shapes, dtype,
nonnegativity and `correction <= raw`; use checked reduction/composition. Stored
and cached evidence remains immutable. Extend alias/overflow checks to all new
native output buffers before changing any counter for a pair.

A correction at radius nine does **not** generally answer radius eight or ten.
Initial support requires exact radius equality, or a separately proven zero
correction. Do not advertise a continuous supported-radius range from one slice.

### Composition is governed by the requested cell

For disjoint original memberships, compose raw merged ACGs and their corrections
using precisely `merge_raw_acg`, including the folded center. Reverse correction
vectors exactly when reversing CCGs. Apply `exclude_auto` to the final requested
ACG even when some constituent records are original CCGs; use `exclude_cross`
for a requested CCG. Do not select the switch by constituent record kind.

Merged deduplicated ACGs are generally non-additive: combining memberships can
change which spikes survive. Arbitrary splits, overlapping memberships and
history-derived expressions retain generic demand unless exact composition is
explicitly proven.

### A zero correction is evidence, not a missing value

The bound complete-component dedup method keeps spikes strictly farther apart
than its integer radius. Its spacing certificate can prove zero exclusion for a
requested radius no greater than that certified radius. Bind the proof to the
method, membership, source and ready dedup record. A name containing `dedup` is
insufficient. Missing/unavailable dedup evidence cannot acquire a zero certificate.

This gives a useful fast path for compatible existing dedup ACGs without waiting
for a new raw-correction attachment.

## 3. Versioned immutable evidence and capability queries

Retain packed binary payloads, authenticated records and atomic publication.
Extend the existing index rather than introducing a database or a second broad
storage framework. A schema should describe:

```text
schema_version
scientific_binding
graph/provenance
capabilities:
    raw_histograms
    original_dedup_acgs
    near_zero: semantics, inclusive_radius_samples, represented_bin_offsets, kinds
    spacing_proof: dedup_method, excluded_through_sample, authority
records:
    key -> kind, pair/unit, dtype, shape, offset, sha256
```

Use small internal typed records rather than ambiguous arrays-or-None in planning.
Capability outcomes include exact, proven zero, missing record, unsupported policy,
grid mismatch, unavailable amplitudes and invalid evidence. Describe dependencies,
composition and possible demand paths. These queries inspect bounded metadata;
they do not read spikes or silently start a builder.

Cache an authenticated opened-store snapshot/epoch. Authenticate consumed records
and validate the epoch at bounded delivery boundaries. Avoid reparsing or rereading
the whole catalog for every cell. Cheaper revalidation must retain an explicit
mutation model; stat signatures alone do not prove unchanged content.
Share immutable catalog data across lanes, not a mutable seek cursor. Use
reader-owned handles or a tested offset-read mechanism so concurrent fast/demand
reads cannot move each other's file position.

Charge decoded catalogs, product tables, worker replicas, retained buffers,
temporary serialization/reduction copies, queued deliveries and final output.
The five-bin corrections are small compared with the 401-to-501-bin increase,
but neither allocation is free. Preserve current caps and reject before allocation
or expensive input work when admission fails.

## 4. Explicit legacy compatibility and grid preferences

| Existing evidence | Safe behavior |
| --- | --- |
| Matching-grid raw, exclusion off | Use directly |
| Matching-grid dedup with sufficient spacing proof | Use with proven-zero correction |
| Raw with missing correction, exclusion on | Report missing capability; do not invent counts |
| Different grid | Report mismatch; do not reinterpret bins |
| Corrupt evidence | Reject and revoke affected deliveries |

Introduce explicit prepared/automatic versus custom grid modes in future saved
state. Automatic mode follows the attachment's actual grid, so old 0.25 ms stores
remain useful and new preparations can default to 0.2 ms. Custom mode preserves
the user's specified grid. Preserve legacy settings that already match.

Old preferences cannot reliably distinguish intent from an inherited default.
For an ambiguous mismatch, keep sampled evidence and show the reason with a
direct way to use the prepared grid. Do not silently schedule a recording-wide
scan. An explicit compute policy/action can authorize the expensive alternative.
This need not be a modal confirmation flow. Keep ordinary admitted timestamp
demand for intended membership changes distinct from unexpected legacy mismatch.

Legacy raw histograms cannot generally provide partial-bin corrections by
themselves. Rebuilding the correlogram attachment is the simplest complete upgrade
and gives the new default grid plus corrections. History/RP need not be rebuilt
solely for this change. Do not ask Carl to rebuild between internal phases: make
the final schema/grid/policy combination ready before a full-sized lab rebuild.

An optional legacy correction sidecar could make one authenticated narrow-radius
pass, bind to the exact base attachment/source/grid and publish atomically.
It is **not scan-free**, does not regrid old histograms, and adds a lifecycle to
maintain. Implement only if measured savings/user demand justify it; it does not
block the primary solution.

## 5. Separate evidence caching from query and display policy

Use an evidence key based on source, membership, grid, dedup method and authority.
Raw evidence does not depend on either exclusion switch. A correction product also
identifies its radius. Derived results additionally identify only the applicable
exclusion policy. Brightness and display normalization do not invalidate evidence.

For example, Shift+D must reuse ACG evidence; D must reuse CCG evidence. If all
needed products are already cached, reproject the matrix locally without starting
new input jobs. Keep data-request generations and current projection/display
revisions distinct enough to reuse valid in-flight work after a cheap setting change.

Plans classify cells into prepared/cache exact, proven zero, missing demand,
unavailable or incompatible. Deliver prepared/cache results first. Group missing
work by shared input dependencies, retaining one union sweep for an overlapping
cohort. Independent cohorts may complete separately. A stable-looking partial
histogram is not a full result before authentication finishes.

Optionally later, a composite-cell recipe can reuse prepared primitive raw products
and count only absent original-unit edges. This may reduce recounting after merges.
Keep this a measured follow-up; it must not be generalized to non-additive merged
dedup ACGs or unproven membership expressions.

## 6. Generation-safe delivery and bounded demand

Keep the existing fast/demand lanes and recording-I/O lease; do not create a thread
or recording scan per cell. Replace global `_demand_done` precedence with explicit
request/cohort terminal states and per-cell ordered updates.

```text
request: planned -> running -> complete | cancelled | failed
cell: sampled fallback -> pending -> exact | unavailable
      exact -> invalidated when its authority fails
```

Each delivery identifies request/cancel token, membership snapshot, scientific
query, cohort, cell revision and authority epoch. Late fast results cannot overwrite
newer exact results or revive a revoked generation. Initially keep conservative
generation-wide integrity invalidation. Retain unaffected cells after a failure
only when independent dependencies are demonstrably tracked and tested.

Admit the aggregate missing request, then derive feed size/cohort size from the
available memory. Account for masks, memoized memberships, duplicate components,
tails, corrections and output/delivery copies. The nominal cell limit must not
imply support for a request rejected by hidden fixed feed reservations.

For proven disjoint live memberships, a shared sparse graph counter may later
replace per-cell masks/states. Keep the existing intersection-aware generic path
for overlapping expressions. Profile chronological heap merging and decoding
before introducing new concurrency or shared replay/spooling.

## 7. Keep presentation a pure, cheap transformation

Draw a normalized floating-point copy from immutable integer counts. Derive
weights from exact sample-lattice occupancy, including ties, clipped endpoints,
empty lattice bins and separate auto/cross central conventions. Preserve folded
center meaning explicitly; do not guess a factor of two. Use original grid
occupancy after exclusion, rather than compensating for intentionally removed
lags. Compute display bounds after transformation without casting maxima to int.

Recompute the sampled conditional-uniform baseline using the same actual eligible
integer lags and finite windows. Apply the same display weights before producing
its mean off-center line. Verify with a small exhaustive finite-clock oracle.
Do not introduce a full-recording chance baseline in this work.

Keep sampled histograms visible until verified replacements arrive. Remove scope
text/markers and the requested shaded zone from cells, preserve unit/proposition
annotations, and expose configurable full brightness (95% default) against sampled
100%. Put scope, computation, incompatibility and error explanations outside cells.

Coalesce result notifications with one pending GUI refresh and a bounded latest
result map, provisionally at 30–60 ms intervals plus a terminal flush. Do not
rebuild the entire matrix once per arriving cell. Partial geometry updates are
optional if redraw measurements show that coalescing alone is insufficient.

## Phases, acceptance and stopping points

1. **Scientific/evidence contract and prepared exclusion.** Finalize the schema,
   interval geometry and compatibility decisions first; add corrections to native
   and NumPy traversal, resource accounting, reduction and publication; implement
   typed capability planning, exact composition and reusable evidence caching.
   Accept only when supported prepared toggles do zero timestamp/source reads.
2. **Shared grid and view policy.** Move bounded sampled counting/baseline onto the
   common geometry, set the new-preparation 0.2 ms default, implement preference
   migration, display weights and clean brightness-based presentation. Test both
   old and new grids. No intermediate full-recording lab rebuild is requested.
3. **Delivery and demand admission.** Add explicit cohort/cell delivery state,
   authenticated fast batches, bounded aggregate admission and coalesced rendering.
   Preserve shared input sweeps. Stop before optional demand-kernel redesign.
4. **Exact-source gates and lab acceptance.** Run required repository checks and a
   final safety audit, pin reproducible measurements, update the draft PR and give
   Carl one coherent upgrade/test recipe. Keep readiness conditional on his full
   B01 workflow evidence. No merge or release belongs to this plan.

Small internal commits may implement these boundaries incrementally. They should
not become a requirement to build several new frameworks before shipping the
prepared exclusion fix. Resolve required contract decisions with focused oracles
and prototypes; keep speculative optimizations out of the acceptance backlog.

## Required tests and performance gates

Independent pair oracles must cover sample rates, both main grids and fractional
widths; zero/ties/cutoff/cutoff+1/window endpoints; missing/reversed edges; all four
switch combinations; raw/dedup and merged raw composition; folded center; history,
split and overlapping fallback; spacing-proof equality and unsupported radii;
long duplicate chains; native/NumPy and 1/2/4-worker equality; overflow, truncation,
negative or excessive correction and corrupt receipts.

Test old formats, missing capabilities, saved-state ambiguity, grid mismatches,
replacement after fast delivery, corruption before/after demand completion,
cancellation at count/reduction/publication/delivery, and late result ordering.
Check that irrelevant switches and brightness reuse evidence, while any changed
membership/authority invalidates what depends on it. Raw stored/exported bytes
must be invariant under all presentation transformations.

Measure on this machine with actual Carl AIND slices and explicit synthetic stress:

- Zero spike-input reads for supported prepared toggles; inspect counters, not
  just wall time.
- Warm 16-unit first/last exact latency distribution, targeting comfortably
  subsecond interaction. Separately measure cached projection, cold metadata,
  sampled computation, rendering and full demand.
- Correction-enabled build overhead against the integrated optimized CPU source,
  then 501-bin geometry at 1/2/4 workers. Add eight only if admitted/useful.
- Source bytes, kernel calls, task queue occupancy, GUI redraw count, aggregate
  sampled PSS, pinned/retained allocation and scratch high water. Include catalog
  decoding and queued results in admission.
- Demonstrate grouped missing-cohort reads rather than one scan per cell, and
  stable behavior during rapid selections/toggles/undo/cancellation.

Use serial timed variants, fixed small repeat counts, source/environment/input
pins and exact semantic hashes. Report observed variation and measurement scope;
do not equate allocation caps with RSS or finite engineering slices with B01.

## Long-term seam and deferred work

CPU native and NumPy remain the supported implementations. A future optional GPU
producer must obey the same task ownership, scientific products, certified keep
decisions, budgets and exact output contract. Backend selection stays below query
planning and storage; Datoviz/rendering remains independent.

Optional later work: measured sidecar upgrades, primitive-recipe demand reuse,
shared disjoint-membership counting, native/chunked timestamp merging, finer
dependency-specific invalidation, proven exact grid coarsening and partial renderer
updates. General rebinning, arbitrary dedup composition, per-cell full scans,
unnormalized/partial data labeled full, and new GPU/renderer dependencies are not
shortcuts to the required result.
