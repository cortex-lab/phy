# December 2 feedback: independent performance audit

Audit date: December 3, 2026. Read-only application review by a GPT-6.1 Sol
subagent at high reasoning, integrated with the owner's bounded probes.
Reviewed source: `237c990a`. No application implementation changes are included.

Source: `~/Downloads/phy_PR1428_requests_2026-12-02.pdf`, seven pages. Fresh
text extraction matches the cached extraction byte for byte, SHA-256
`0004c867f0f1d9d00f97072a8958eaeb43b40c4b342091192cc7d3c63d70c14b`.
Pages 1–3 retain the December 1 requests; pages 4–7 add presentation, binning
and prepared-exclusion requirements. This review supplements the December 1
implementation audit; it does not repeat its validation claims.

## What Carl needs

Keep exact historical restoration across rounds and finish preparation faster.
Then make the prepared correlograms useful immediately during curation: no
overlapping cell labels, no alternating-bin comb, instant independent D/Shift+D
switches, and useful results appearing without waiting unnecessarily for a slow
cell. Missing full evidence must remain visibly sampled or unavailable.

The December 1 changes are implemented locally. The December 2 additions remain
implementation work. The proposed direction is sound but requires the following
corrections and performance boundaries.

## 1. Make prepared exclusion cheap and exact

`correlogram_engine.py:275` bypasses prepared records whenever the relevant
exclusion is active. This explains the reported 136 prepared hits with exclusions
off and zero with exclusions on. Faster builders alone cannot fix that wait.

Count the contributions of pairs within the inclusive 0.3 ms cutoff during the
existing native/NumPy traversal. Retain only the affected central slice beside
each raw histogram. The displayed excluded result is raw minus this correction;
do not zero whole bins, scan timestamps again, or allocate a second full-width
histogram. At 30 kHz and 0.2 ms bins, lag nine lies in offset two, so the slice
needs **five** bins. For 93,202 records, five int64 values occupy about 3.55 MiB
before metadata. These are geometry calculations, not measured output sizes.

Keep correction tables cumulative per worker, publish once per worker, and reduce
in bounded rows. Include them in memory, scratch and output admission. Preserve
the existing exact pair ownership and complete-chain deduplication; fixed overlap
alone does not resolve arbitrarily long duplicate chains.

There is an immediate compatibility shortcut: the currently bound prepared
deduplication keeps spikes farther apart than the default pair-exclusion cutoff.
Default D therefore changes nothing in a deduplicated ACG. Existing correctly
bound records can serve that case without rebuilding. The auditor checked spacing
at 20/30/32/44.1 kHz. Require the exact scientific binding and an exclusion radius
strictly below the guaranteed minimum retained separation. This shortcut does
not cover raw ACGs, arbitrary merged deduplicated ACGs or larger requested radii.

Compose corrections using the same rules as their corresponding raw histogram.
For a merged raw ACG, original CCG contributions become part of an ACG: apply the
requested auto switch to the composite, rather than choosing a switch by source
record type. Preserve reversal and the folded central-bin convention of
`merge_raw_acg`. Check nonnegative corrections no larger than raw counts, retain
overflow checks, and subtract once into a fresh array. Never mutate stored/cache
raw evidence.

## 2. Fix the grid, not just its default value

Sampled counting floors delays to bins (`statistics.py:101,119`); full counting
uses centered outward ties (`correlograms.py:61`). The owner verified that spikes
at samples 0 and 5, at 30 kHz with 0.2 ms bins, land in the sampled ACG center
but in full offsets -1/+1. Integer bin width alone does not align these paths.

Use the same exact grid in the bounded sampled and full paths, including zero,
ties, reversal, endpoints, exclusion and central folding. Recalculate the sampled
chance baseline for that geometry, or suppress it explicitly until compatible.
Keep this change scoped to the large-recording provider.

For fractional-sample widths, normalize a display copy using the actual integer
lag occupancy of each rational bin. Handle the folded center and clipped edges
explicitly; a blanket alternating factor is insufficient. Apply normalization
before display limits. Stored/exported counts stay raw. Define the behavior of
bins containing no integer lag.

Changing from 401 to 501 bins raises histogram storage by about 25%, roughly
71.1 MiB for 93,202 int64 records before worker replication and metadata. Recheck
resource admission and timing at this geometry.

## 3. Prevent a compatibility change from recreating the long wait

Existing 0.25 ms stores do not match a 0.2 ms request
(`correlogram_store.py:303–309,351–353`). Saved 0.25 ms view settings can also
override a new default. Define package-grid selection and preference migration
explicitly, respect intentional choices, and show mismatch/fallback reasons
outside cells. Do not silently turn a prepared selection into recording scans.

Version the correction capability, recording grid, integer cutoff and scientific
conventions. Missing capability means unavailable, not zero. Keep old stores
readable and explain when the correlogram attachment needs rebuilding; history
and RP do not require rebuilding solely for these additions.

## 4. Progressive delivery must avoid repeated scans and redraws

`_demand` currently reads the union of roots once and authenticates to exhaustion
(`correlogram_engine.py:362–456`). Resolving every cell separately can multiply
decoding/authentication or full-source reads up to 136 times for Carl's selection.
Most units span the entire recording, so a shared chronological sweep cannot
certify most exact cells substantially before its inputs finish.

Deliver prepared/cache hits immediately in bounded batches. Keep one shared scan
for a connected group of demand cells. Independent input groups can finish
independently; smaller priority groups are a measured read-amplification tradeoff.
Do not promise immediate per-cell completion within a single overlapping group
without budgeting additional replay/spooling machinery. Partial counts are not full.

Coalesce GUI updates, provisionally every 30–60 ms, with one pending update and
the latest result map. `changed` currently causes a full matrix plot
(`views.py:74–76`); one signal per cell could repeatedly rebuild all 256 plotted
cells. Replace global completion precedence with explicit group/terminal state
and per-cell versions. Preserve generation, cancellation, membership, source and
attachment checks, including invalidation after a later integrity failure.

Remove scope text and the shaded scope/exclusion marker from cells. Keep unit and
proposition labels. Apply configurable 95% full brightness to existing colors;
sampled brightness remains 100%. Keep sampled histograms visible until verified
full replacements are ready.

## 5. Profile the remaining costs before increasing concurrency

- The native kernel scans the entire lookup and histogram before every call
  (`_correlograms.c:67–77`). The owner's warmed empty-input probe measured a
  6.372 ms median across 12 calls with a 48,209-by-401 histogram, about 147.49 MiB,
  and a 705-by-705 lookup. This isolates validation, not a full-build speedup.
  Investigate establishing invariants once for privately owned buffers; retain
  public input/buffer validation, bounds checks, touched-counter overflow checks
  and final validation. Do not merely disable checks on mutable external arrays.
- Demand repeatedly builds pair-specific masks/states. The auditor's admission
  probe allowed 16 units/136 missing cells, restricted 24/300 to 966 held rows,
  and rejected 32/528 despite the public 1,024-cell limit. Consider shared counting
  for provably disjoint live memberships and batch sizes derived from admission.
  Keep the generic overlapping-membership path correct.
- `_chronological` uses Python heap operations and scalar-list appends per spike
  (`refractory_store.py:375–405`). Profile this separately; chunked/native merging
  or validated global-row replay may help more than additional pair jobs.
- `CorrelogramStore.check()` rereads the complete index. Do not run that full
  reread once per progressive cell; use a consistent bounded publication strategy
  that retains mutation detection.
- Retained finite-fixture combined times at 1/2/4/8 workers are
  45.95/28.03/20.23/23.05 seconds. Four wins that fixture. Do not extrapolate a
  universal worker default or a full B01 runtime from it.

## Acceptance and stopping point

Implement the prepared fast path and shared grid before optional broader demand
or kernel refactors. Those optimizations need profiling evidence and separate
scope decisions if substantial.

Required correctness checks: literal pair-oracle equality across sample rates,
both grids, cutoff/cutoff+1, ties, zero and window endpoints; raw/dedup modes;
merged/reversed cells; all four exclusion-switch combinations; shard boundaries
and long chains; native/NumPy and 1/2/4-worker equality. Confirm that display
normalization changes no raw stored/exported bytes. Test old-store capability,
saved preferences, corruption, replacement, cancellation and stale deliveries.

Performance gates: supported prepared toggles perform **zero timestamp/source
scans**; target comfortably subsecond warm delivery for 16 units, measuring
latency distribution and first/last full result. Benchmark correction-enabled
builds against the same-source baseline, then the 501-bin geometry at 1/2/4/8
workers. Record wall/CPU time, bytes read, kernel calls, concurrent aggregate PSS,
scratch high water and exact semantic hashes. Investigate material regressions.
Run repository-required validation after implementation. Keep the PR draft until
Carl's full-recording acceptance; no merge or release belongs to this audit.

New measurements here are small grid/spacing/admission/validation probes. No new
full-recording build, aggregate-memory profile or GUI-latency result is claimed.
