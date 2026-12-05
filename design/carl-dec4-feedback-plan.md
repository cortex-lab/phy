# Carl feedback, 4 December 2026: audit and implementation plan

## Scope and evidence

This is a plan, not an implementation or release. Integration owner: the main
agent. Acceptance: address every item in Carl's latest PDF, preserve prior
curation and numerical guarantees, and pass the correctness, GUI and performance
gates below. Stop after the final tested source is pushed and its CI is checked;
do not merge or publish a release as part of this work.

Audited source: `2a7b9e1e4c0bc39628ee13541d7783c23c31050b`, branch
`feature/long-recording-curation`, the current head of draft PR 1428.
PDF: `ssh mba`, `~/Downloads/phy_PR1428_feedback_2026-12-04 1.pdf`;
title *phy PR 1428: feedback on 2a7b9e1*, Carl Schoonover, 4 December 2026.
All four pages were extracted and visually inspected. PDF SHA256:
`dfdaee8896824d0b11744015c1bb4193f1d2d75efc202b576d502fd98696ec3f`.

A read-only GPT-6.1 Sol audit at high reasoning compared the feedback against
the implementation. A second, economical worker mapped regression coverage and
existing benchmark fixtures. No source was changed or tests rerun for this
audit. Existing validation is historical evidence, not validation of future edits.

Carl reports that the earlier requests now work. His B01_1171 group0 contains
8,963,543,371 spikes, 1,055 units and 1,171 hours. On his i9-14900K,
32-thread, 187-GB machine, with four workers and an existing summary store:

| Reported measurement | Result |
| --- | --- |
| Evidence stage | Approximately 7 minutes |
| Shared duplicate/refractory-period stage | Approximately 41 minutes, 3.6 M spikes/s |
| CCG counting stage | Approximately 57 minutes, 2 M spikes/s |
| Complete run | Approximately 1 hour 45 minutes |
| Previous single-worker CCG counting | 9 hours 17 minutes |
| Prepared CCG store | 383 MB |
| GUI memory | Approximately 4 GB |
| Loading/displaying a 136-cell prepared selection | Approximately 1.9 seconds |

These are Carl's measurements, not new local benchmarks. Phase definitions and
settings differ from earlier runs; do not turn these numbers into an unqualified
whole-pipeline speedup claim. His even/odd-bin ratio of 0.997 versus the old
0.873 is valuable confirmation that the grid aliasing fix works.

## What needs to change

1. Restore the full-recording chance/rate line, using complete membership counts
   and valid recording duration. It is currently deliberately absent because the
   sampled-data calculation would be wrong.
2. Admit valid large manifests. The generic 64-MiB decoded-memory budget rejects
   his 3.3-MB new manifest and 4.6-MB later-round manifest. This can fail at the
   final preparation validation after expensive computation. His global 1-GiB
   workaround confirms the diagnosis, but is not the proposed production fix.
3. Use prepared grids at startup and reuse stored counts for narrower windows
   and coarser bins wherever mathematically exact. Avoid accidental recomputation
   because an old 0.25-ms preference wins over the prepared 0.2-ms grid.
4. Default to raw full ACGs. Keep spike deduplication optional and off by default;
   make the existing D pair-exclusion control visibly useful in full mode.
5. After merge/split, prepare the edited unit's ACG and CCGs with its 50 most
   similar units, retaining results for the session within explicit resources.
6. Avoid showing a sampled plot before an already prepared full plot arrives.
7. Leave full plots at normal brightness and distinguish sampled plots with a
   strong, adjustable pale-blue tint.
8. Profile the 1.9-second prepared-selection latency without weakening integrity
   checks or sacrificing the improvements already achieved.

No additional parent-restoration feature is requested here. Preserve all prior
restoration, curation, grid, exclusion and performance fixes.

## Sequence and local commit boundaries

### 1. Freeze a reproducible baseline

Record source, native-extension build, environment, settings and input identity.
Keep original recordings and existing evidence stores read-only. Reuse the
documented 5-M and 20-M local fixtures and indexed 5-M fixture. Record existing
numerical fingerprints before edits. Capture cold and warm timings separately.
Build small-spike fixtures whose manifests and record catalogs have Carl-scale
metadata dimensions; spike count alone does not reproduce this feedback.

Commit: focused fixtures and benchmark instrumentation where needed.

### 2. Fix manifest admission first

Introduce a dedicated, bounded manifest-reading policy. Estimate decoded-memory
requirements conservatively from wire size and structure; constrain admission
by available memory and explicit limits, with an explicit override. Check the
wire-size limit separately and preserve bounded reads and file-change guards.
Audit all manifest readers, including the live-summary path, for consistent
policy. Detect predictable resource rejection before expensive preparation.

Do not globally increase the history DAG's budget. Preserve its protection
against pathological expansion and the earlier duplicate-string memory fix.
The decoder's charge is structure-dependent, not a universal 20-times factor.

Acceptance: representative 3.3-MB and 4.6-MB valid manifests, later-round opening,
and final atomic preparation validation succeed within the declared budget;
malformed/oversized/adversarial inputs and expanded history still fail safely.

Commit: manifest policy and regression tests.

### 3. Restore a scientifically consistent full-data rate line

Make complete spike counts and valid exposure part of authenticated, immutable
CCG evidence. Original raw counts can come from the manifest. Merge counts may
be summed only when membership disjointness is proven. New split counts and
deduplicated retained-spike counts must be accumulated in the existing complete
computation or obtained from already authenticated complete metadata.

Never derive these counts from sampled spikes or histogram totals. Avoid a new
recording-wide scan for each baseline. Existing stores remain readable: use
compatible optional count metadata or a source-bound sidecar, with a precise
fallback when information is absent. Real split membership counts are currently
explicitly unknown in part of the code, so simply removing `firing_rate=None`
would not be a correct fix.

Use the conventional flat reference `N_A * N_B * bin_width / valid_duration`,
with safe floating-point arithmetic before potentially overflowing integer
products. Pair exclusion changes displayed pairs, not spike population counts;
spike deduplication changes the population counts. Apply the same target-grid
display convention as the histogram.

Specify the interpretation precisely: this flat reference is not an exact
finite-sample, gap-dependent null curve. A truly exact curve would account for
lag-dependent overlap of valid intervals, finite ACG population size and folded
center conventions. Do not silently claim exactness or distort counts to make
the center agree with a line. Keep any exposure-curve calculation independent
of spike number and cache it by valid intervals and grid.

Acceptance: original, merged, split and restored memberships; raw and dedup ACG;
cross-correlation; gapped recordings; very large counts; consistent normalization.

Commit: count/exposure evidence and full-rate rendering with regression tests.

### 4. Correct defaults and preference migration

Start full ACGs without spike deduplication. Retain the opt-in menu item and D /
Shift-D pair-exclusion semantics. Prefer the prepared grid, or an exact supported
derivative, over legacy saved defaults. Version the migration so a stale default
is repaired once while later deliberate user choices survive reopening.
Prepared-grid hints must not bypass artifact authentication.

Acceptance: old preferences, new sessions, explicit new preferences, reopening,
all raw/dedup/exclusion combinations, sampled/full switching and shortcut focus.

Commit: defaults and state migration with focused tests.

### 5. Profile prepared access, then remove sampled/full flicker

Measure cold catalog parsing/authentication, warm catalog lookup, record reads,
record checksums, projection, GUI handoff and drawing separately. Reproduce
large record catalogs even with small spike fixtures. The 1.9 seconds could
include cold metadata work; its cause has not yet been established.

Retain an authenticated catalog for the session, reuse verified immutable
records where safe, and keep source/artifact epoch checks. Never remove
integrity checks merely to improve a benchmark or move synchronous disk I/O
onto the GUI thread.

Use explicit per-cell presentation states. For an authenticated prepared hit,
await the asynchronous fast read before presenting that selection's plot.
Sampled placeholders belong to actual computation paths. Coalesce frame updates;
if a read is slow, use an honest pending state rather than misleading old-unit
data. Mixed selections, selection replacement, corruption, closure and late
failure must remain safe. Metadata availability is a hint, not proof of counts.

Acceptance: instrument frame presentations, not just final screenshots; prepared
hits produce no intermediate sampled frame, and rapid selection changes cannot
display stale counts under new labels. Compare cold and warm 16/136-cell and
32/528-cell selections, all exclusion modes.

Commits: measured prepared-access optimization; prepared-first presentation.

### 6. Support derived grids without silently changing counts

The high-reasoning audit found that naive crop/rebin is not generally exact.
At 30 kHz, the prepared 0.2-ms centered bin at positive index 125 contains
lags 747 through 752 samples. A requested +/-25-ms counting window ends at
750. Cropping to the central 251 bins therefore includes two unwanted lags.
Likewise, a 0.4-ms bin contains lags 6 through 17 and cuts through existing
0.2-ms bins. Information already summed together cannot be recovered exactly.

Implement an interval-based compatibility test, not a floating-point ratio
test. Reuse a target bin only when its integer-lag interval is exactly composed
of whole source intervals. Handle cross orientation, outward half ties, inclusive
window endpoints and ACG folding explicitly. Coarsening an ACG center must not
double-count mirrored fine-bin pairs. Transform raw and near-coincidence
correction products consistently, check integer overflow, and apply target-grid
display weights afterward.

For nonrepresentable requests, compute the requested selected pairs once and
retain the exact result in the session cache. This is the compatible first
implementation for existing stores; it cannot promise an instant first switch
for every requested grid.

To accelerate the common incompatible requests, benchmark a separately
authenticated optional projection supplement: half-bin counts for integral
coarsening and explicit edge counts for named narrower windows. Generate only
needed pairs initially, and consider adding it during future preparation if
the measured storage/preparation tradeoff is worthwhile. Existing stores need
no automatic complete rebuild. Arbitrary cutoffs may still require exact
on-demand computation or richer evidence.

A full sample-lag histogram is an option to measure, not the default: roughly
2.21 GB for the raw pair arrays alone at Carl's pair count, versus the existing
383-MB complete store, before near/dedup products, headers and worker memory.
It exceeds the current default 2-GiB artifact cap. Viewport clipping is another
possible presentation feature, but must not be presented as an exact change to
the counting window or silently alter exports.

Acceptance: independent timestamp oracles over all relevant boundaries, auto/
cross direction, exclusions and grids; old stores remain readable; incompatible
requests have an explicit, numerically correct fallback and cached repeat.

Commits: exact projection and fallback; optional supplement only after a
separate measured design checkpoint.

### 7. Replace full brightness with sampled tint

Keep full data at normal colors and brightness. Blend sampled colors toward
Carl's requested pale blue, almost white, with a `Set sampled tint` strength
control. Migrate the old brightness preference. Preserve alpha, labels, selection
colors and normalization. Update cell colors without rebuilding geometry or
introducing work proportional to all recording spikes.

Acceptance: native GUI/color checks, mixed sampled/full cells, preference
round-trip and unchanged scientific arrays and drawing-buffer reuse.

Commit: tint UI, tests and user documentation.

### 8. Add sparse edit prefetch and session retention

Introduce an explicit pair-job API. An edited unit plus 50 neighbors needs
51 products including its ACG. Passing 51 units to the existing all-pairs API
requests 1,326 products and exceeds its 1,024-cell limit. Raising that limit
would compute the wrong workload.

Use the current GUI similarity ranking and current memberships. Schedule bounded,
low-priority prefetch after merge/split; coalesce rapid edits, prioritize visible
requests, share in-flight work, and cancel obsolete work at bounded chunk
boundaries. Selection cancellation and edit-prefetch lifetime need separate
ownership. Stable membership/source/grid/policy identities prevent numeric ID
reuse from returning old results. Undo/redo should reuse matching products.

Retain immutable raw, correction and count evidence in a bounded RAM cache plus
an authenticated session disk store. Write atomically and handle cleanup on
Linux, macOS and Windows. Expose a hard quota and pause proactive work if it is
exhausted; do not claim unlimited retention in the existing 8-MB cache. Fifty-one
501-bin int64 raw arrays are about 204 KB per edited unit, before correction,
other grids and metadata, so long sessions need real storage accounting.

Avoid one whole-recording scan per pair or edit. Reuse timestamp indexes and
shared union sweeps. Also benchmark an anchor-unit strategy: a sparse output
graph can still waste time visiting neighbor-neighbor spike pairs in a generic
sliding window. Add a specialized counter only if profiles show a material win,
with identical halo ownership, exclusion, cancellation and overflow guarantees.

Acceptance: 50-neighbor star, splits with several children, rapid edit bursts,
foreground preemption, undo/redo/restoration, stale completions, quotas and
corruption; count source reads and compare aggregate memory and latency.

Commits: sparse-pair API; bounded priority scheduler; session retention and
end-to-end edit prefetch. Keep each boundary independently tested.

### 9. Final integration, performance and publication gate

Protect all earlier requirements: complete-recording counts, current membership,
merge/split/save/reopen/undo and arbitrary parent restoration; duplicate chains
across chunks, intervals and workers; exact raw/near/dedup/RP products; rational
grid quantization and aliasing; native and fallback paths; source/artifact
authentication; late failure revocation; no cache admission after cancellation;
no interactive all-spike allocations or reads for prepared hotkeys.

Run reproducible, fresh-process 5-M and 20-M benchmarks with source/environment
pins and numerical fingerprints. Measure one/two/four-worker preparation,
cold/warm 16/136 and 32/528 queries, derived-grid first/repeat use, prepared
frame presentation, sparse stars and 10/100/1,000-edit cache pressure. Report
median/tail latency, source passes, disk growth, and parent-plus-worker memory,
not just main-process RSS. Profile separately from timed runs. Require no
material regression against the same-input baseline beyond measured variability;
investigate outliers rather than accepting a faster median alone.

The local 5-M/20-M fixtures do not establish 8.96-billion-spike performance.
Use Carl-scale metadata fixtures locally, and a read-only B01 run if accessible.
Otherwise explicitly label the remaining full-scale acceptance dependency and
provide Carl with reproducible commands. Do not state that B01 was locally
benchmarked. Preserve his existing evidence store and curation directories.

Run the relevant focused checks while implementing, then `make test-full` on
the final source for the broad GUI/model changes, satisfying its included
lint/format checks. Run `make doc-check` for published documentation and
`uv build` for packaging/native-extension changes. Use the CI-matching phylib
recipe and `uv run --no-sync` where required. Complete the cross-platform/
Python-version CI checks and targeted native Qt shortcut/render checks.

Use a final independent high-reasoning Sol 6.1 audit of numerical semantics,
resource ownership and integration. Push only after local implementation,
tests, benchmarks and review are complete. Verify repository-specific GitHub
identity immediately before the final write. GitHub CI necessarily runs after
that push; inspect it and fix failures before declaring the branch ready for
Carl. Do not merge the draft PR automatically.

## Subagent allocation

Use one integration owner and at most two workers, without nested delegation.
The main agent owns evidence/schema decisions, grid math, scheduling integration
and publication. An economical worker can own manifest admission plus its tests.
A second can own independent benchmark/regression fixtures, then defaults/tint
after file ownership is separated from main-agent rate-line changes. Do not
assign concurrent writers to `views.py` or shared engine/schema files.

Use short, task-only briefs with exact files and acceptance checks. Use
GPT-6.1 Sol at high reasoning for the count/grid architecture checkpoint,
prefetch/cache ownership checkpoint, and final cross-feature review, replacing
one worker temporarily rather than adding management layers. Each worker returns
one final result with evidence. Integration owner creates coherent local commits
as stages pass. No intermediate pushes. Existing unrelated untracked work stays
untouched.
