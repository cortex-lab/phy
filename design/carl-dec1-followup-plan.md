# Carl December 1 follow-up: implementation and validation plan

Status: proposed implementation, reviewed against `ffcaaf41`; no application code
changed. Source request: `phy_PR1428_requests_2026-12-01_FNL.pdf`, pages 1–3.
The first high audit required eight amendments. The delta audit resolved seven
and made readiness conditional on one precise certification rule, now included
verbatim in contract 2. This is a ready-for-gated-implementation roadmap, not a
claim of implemented behavior or measured multicore performance. See
[carl-dec1-followup/audit-resolution.md](carl-dec1-followup/audit-resolution.md).
The November 28 implementation is accepted by Carl; this plan covers every new
request, not a repair of all previous features. One integration/publication owner,
at most two independent implementation workers, no nested delegation.

## Required outcome and stopping point

1. `--keep-parent-history` accumulates all available historical merge partitions
   in each new full output. Earlier folders can be deleted. Four/five rounds must
   preserve a round-one merge and unrelated later curation.
2. Normal Restore parents exposes immediate recorded parents, one merge level per
   action, with fresh live IDs and cleared membership metadata. A parent which is
   itself a merge can be restored again. Preserve undo/redo, save/reopen, selection,
   SLAY reconciliation, counts and exact all-source replay.
3. Both `build-correlogram-summaries` and `build-rp-summaries` accept `--workers`.
   `prepare-large --workers` forwards the requested concurrency to those enabled
   phases; phases run sequentially under a single total resource plan.
4. A computationally expensive CCG batch is subdivided automatically without
   losing or approximating pairs. Genuine disk/memory/overflow limits still refuse
   explicitly. Ordinary higher-rate stretches must not destroy a long build.
5. Measured scaling, total memory, storage bytes and bit-identical counts determine
   the recommended worker count. Do not equate 32 logical CPUs with 32 useful
   workers. Stop when exact-source gates and representative benchmark gates pass,
   the PR documents limits, and Carl receives reproducible validation commands.
   Do not merge/release, download lab data or change original sorting files.

## Facts and evidence

Carl reports 8,963,543,371 spikes, 1,055 units, 92,147 pairs and 1,171 hours.
His 100k batch run failed after five minutes; 4.5–5 hours is a throughput projection,
not a completed run. The 20k run projects about 10 hours. RP took about 14 minutes.

Current code confirms: comparison admission at `correlograms.py:feed` is a fixed
20M per-call guard; it mutates `last_tick` before refusal. Both builders are serial.
`_round_lineage` intentionally treats imported ancestry as opaque. Normal GUI
restore currently passes `recursive=True`; retaining more topology alone would
not implement the requested one-level behavior. The current thread-based
`streaming.bounded_map` is not a suitable automatic replacement for CPU workers.

This machine: Intel i9-14900K, 24 physical/32 logical CPUs, about 125.45 GiB RAM,
NVMe/ext4 with about 1.1 TiB free when inspected. This differs from Carl's 187 GB
machine despite the same CPU model. Available engineering data include the
469,725,567-row AIND export (705 units), a prepared bounded snapshot and a v2
exact-timestamp store, plus synthetic long-duration data. The exact B01_1171
recording was not established as available in the bounded inventory search.
Earlier clock/exposure provenance caveats remain.

A bounded codec prototype was run on 500,000 actual ordered rows, with synthetic
merges and amplitude splits. All 12 encode/decode cases were exact, source stats
unchanged, peak process RSS 62.8 MiB. With 262,144-row blocks, a template anchor
needed 4,479 / 11,326 / 197,124 bytes at synthetic split fractions 0 / 1% / 50%,
versus 1,000,000 dense uint16 bytes. Merged-current-unit anchoring needed about
703–742 kB. Encode took about 0.18–0.20 seconds for template anchoring; decode
0.03–0.05 seconds. These are prototype payload+block-header measurements, not
production catalogs, five-round histories, worst-case guarantees or full-data
size estimates. See `carl-dec1-followup/history-codec-prototype.json` and its script.

## Track A: adaptive batches first

Implement in the common accumulator so raw graphs and deduplicated ACGs both
benefit. Treat `batch_size` as an input upper bound and `max_pair_checks` as a
per-kernel-call work bound. Before mutating counters, tails or timestamps, compute
exact near-pair work including the existing tail. Partition incoming rows into
maximal admissible contiguous pieces, keeping large quiet pieces. Feed pieces in
source order; each new later row owns all its pairs with preceding rows. Tied
rows remain distinct events and retain stable source order.

Do not catch an arbitrary `ValueError` after `feed` and retry: state may have
advanced, and native overflow can leave partial counts. Separate validated work
admission from execution. No duplicated prefix counting, dropped halo, resetting
of dedup components, or silent budget increase. Check cancellation between pieces.
Report split counts/minimum effective batch size without flooding progress output.
If even one owned row cannot fit the retained-memory/work bound, report a genuine
resource refusal with a diagnostic; do not loop forever.

Tests: independent brute-force raw/dedup oracles, concentrated/tied bursts just
below/above admission, nonempty old tails, out-of-order inputs, single-row pieces,
empty selections, exclusion grids, overflow and cancellation. Compare hashes
with manually small batches and unsplit safe runs. Performance gate: quiet large
batches retain their throughput; target under 10% single-worker overhead.

## Track B: cumulative logical history and compact storage

Use one cumulative refinement partition, not a dense row array for each round.
Separate immutable historical identities from reusable live integer IDs:
round IDs bind coordinate identity, predecessor history, source/result revisions
and canonical journal without a hash cycle; node/atom IDs include their birth
round and ordinal. Imported v1 references receive an authenticated namespace.
Retain all available historical merge records, including retired records; do not
prune them merely because they are not current roots.

Maintain an atom-refinement tree and a shared membership/merge DAG. Merges only
add immediate-parent edges. Genuine splits refine affected atoms. A historical
atom denotes all descendants; do not copy expanded descendant token lists into
every ancestor. A split fragment cannot restore a historical superset. New
refinement keys must include every applicable split decision, including splits
subsequently remerged; final cluster IDs alone lose that information.

Historical nodes may overlap. Require disjointness for the frontier partition,
current live roots and each merge's immediate parents; check parent union/count
against its target. Keep split provenance distinct from restorable merge edges.
Certified complete reassembly exposes archived equivalent partitions through an
explicit choice; it never silently changes the new merge's immediate parents.
The deterministic equality/selection rule is frozen below.

### Proposed history v2 physical format

A small authenticated catalog references paged node/round/atom/membership tables,
a compact frontier dictionary, current live-root mapping, a fixed-size block
index and independently decodable packed frames. Start with 262,144-row frames;
compare 65,536 in benchmarks. About 34,194 index records cover Carl's recording;
96-byte records would consume about 3.13 MiB. Lengths, offsets, decoded sizes,
required capabilities, checksums and all referenced files are bound and validated.
Use iterative graph traversal and cycle checks, with explicit node/edge/atom caps.

Choose the smallest exact frame among:

- Defaults by immutable `spike_templates.npy` ID plus sorted row exceptions.
- Defaults by the output cluster ID plus sorted exceptions.
- Dense bit-packed local dictionary codes or dense global frontier codes.
- Raw versus independently compressed frames; initially standard-library zlib
  level 1, subject to measured CPU/storage tradeoffs. No new required dependency.

Template anchoring is an optimization, not an equality assumption: templates may
not equal original cluster IDs. Exceptions must encode every disagreement. Bind
anchor file identity; selected packages retain corresponding selected anchors.
If a source lacks a suitable anchor, dense frames remain exact. Current-assignment
anchors bind the output's immutable baseline assignments, never edited GUI labels.
Never reference a predecessor folder's baseline. Avoid aliasing a writable file.

Dense fallback prevents exceptions/dictionaries making storage unbounded. With A
frontier slots, uncompressed global fallback needs at most
`sum_blocks ceil(block_rows * ceil(log2(A))/8)` plus explicit index/graph bytes.
Do not promise 16 GiB for arbitrary histories. One uint16 vector for Carl's N is
16.70 GiB; 11 bits is 11.48 GiB if A really fits 11 bits. Unit count is not A.

Decode through a storage-neutral `HistoryReader` for contiguous blocks and
selected row IDs, with a byte-capped LRU. Compile membership tests against distinct
slots in a frame; do not allocate N-row masks or replay the complete journal on
selection. Update all raw-reader consumers to request decoded virtual attributes;
`source_batches` cannot keep pretending the pack is an offsettable scalar .npy.

Stream export into staged frames while replaying current operations. Assign new
frontier slots deterministically as refinement keys appear; per-frame code widths
avoid needing an N-row dense staging vector merely to discover the final A.
Bound/spill refinement dictionaries and graph builders. Finalize exact counts,
representative global row IDs and hashes, validate, then atomically publish.
Reusing frames requires proof that slots, anchor values and binding remain valid.

Keep the 16 GiB history disk default configurable; count every payload/index/
graph file. Keep a 64 MiB history working-buffer default, distinct from total
interpreter RSS and page cache; bound frame codec/decode scratch, graph cache,
predicate masks, staging and hash buffers together. Keep the 64 MiB selected
history budget explicit. Move large tables out of the JSON header but retain a
separate explicit total metadata/node/atom budget; do not bypass the old 16 MiB
catalog protection by hiding unbounded data in binaries. Retired atom records and
DAG edges need caps in addition to frontier count. Widen legacy's 65,535 frontier
ceiling only through a versioned format and explicit tested policy.

Preflight dense upper bounds and free disk including ordinary replay output.
When compression could fit but the bound does not, an explicitly admitted bounded
staging attempt may enforce actual bytes while encoding. Never silently discard
older history to fit. Failure/cancellation publishes neither assignments nor an
incomplete history attachment.

### Preparation, GUI and compatibility

Prepare inherits the complete available DAG and extracts selected slots/anchors.
Store representative rows during export and rescue bounded complete windows for
nonempty historical components. One sample per frontier atom provides membership
coverage, though waveform/window requirements still apply. If evidence/catalog
budgets cannot support the promised restoration, fail with coverage/cost details;
never silently omit parents. A restore still rejects atomically if any required
nonempty parent lacks retained evidence. No proportional-to-full-source GUI work.

Add a versioned restore event (proposed v6) with stable node references, immediate
parents, source/history bindings and fresh children. Continue interpreting v3–v5
unchanged. Normal GUI action becomes one-level; retain an explicit recursive
option if preserving that earlier workflow, with separate tests/documentation.
Counts, cleared labels, selection, accepted SLAY reconciliation and undo/redo
must follow existing rules. The read-only comparison view is not a substitute.

Read legacy history v1 without rewriting old files. New exports can import every
available v1 node/partition; ancestry already discarded by older exports cannot
be reconstructed. Carry an explicit unknown boundary, never invent parents.

Add summary-store v4 for new history slots/dictionary and binding; preserve reads
of older summary formats. Offline selected packages carry the required graph and
slot interpretation so full/RP/CCG calculations need no predecessor folders.
Sort timestamps, slots, amplitudes and original-row tie order together. Incapable
older stores use verified source fallback or explicit unavailable results. Update
range-index consumers and independent output-contract oracles, not only GUI code.

## Track C: exact multicore RP/dedup, then time-sharded CCGs

### Bounded worker foundation

Use persistent spawn-safe CPU processes, not the existing generic thread pool.
Benchmark threads only as an alternative after native/Python profiling. Children
have minimal imports, no Qt objects, worker-within-worker pools or source-sized
IPC arrays. Pin inner native thread pools when present. Transfer task descriptors
and bounded shared-memory/mmap slots, not Python spike lists. Limit submitted and
completed-but-unreduced tasks; close workers, handles and shared memory on every
success, error and cancellation path, including Windows spawn.

The parent authenticates each required source once, pins descriptors/stat identities
and validates final source signatures before publication. Children open readonly
matching handles, check identity and return verified task IDs/hashes. Do not run
an independent full-file authentication in every child. No trust in partial worker
outputs, cache hits or same-sized replacement files after final validation fails.

`--memory-bytes` is a TOTAL charged working-data budget across parent, all children,
queues, result reduction, shared buffers and file-backed resident caches; shared
bytes count once. Report process baseline RSS/PSS separately. Print an admission
plan before expensive hashing/counting. Requesting more workers than fit fails
before counting with required bytes/options; never silently exceed the budget or
silently change an explicit worker count. Defaults remain one worker and current
budgets. An example 4-worker large-graph run will probably need an explicit 4 GiB
CCG allowance; confirm the exact estimator rather than treating this as a constant.

### Complete duplicate chains and RP

Prefer persistent UNIT ownership for deduplication/RP, avoiding finite time-halo
assumptions. Assign whole unit trajectories to balanced worker groups using full
counts and pilot cost evidence. A single chronological source reader groups each
batch by owner, sends at most one packed batch per owner and uses bounded queues
with backpressure. Every spike is routed once, not every worker scanning N rows.
Complete unit components and RP partner tails persist across batches. Avoid one
IPC message per unit per batch; pack each owner's units together. Ownership stays
fixed; dynamic time tasks are reserved for the later raw-count phase.

Each owner computes exact RP counters and globally consistent duplicate decisions.
RP has spike/violation counters on fixed 30-minute bins, with violations assigned
by EARLIER kept-spike tick and partners through 1 ms. Exposure is computed once,
not summed across workers. Largest component reduces by max, removals by checked
sum; invalid-amplitude/unit status stays explicit. A unit's whole timeline permits
the existing accumulator semantics unchanged apart from bounded streaming transport.

When CCG preparation needs the decisions, create a TEMPORARY bit-packed keep/remove
bitmap aligned to source global rows, N/8 bytes (about 1.04 GiB here), default kept
and cleared only after complete components resolve. A single coordinator performs
bit-byte updates; disjoint unit owners do not own disjoint bitmap bytes. Workers
return bounded removed-row decisions with original global indices and completion
watermarks. Late components may update earlier pages through a bounded page cache;
no source-sized row-ID list or per-worker dense bitmap. An unfinished bitmap is
never trusted. Units lacking valid amplitude evidence get unavailable dedup ACGs;
raw CCGs remain usable. Reserve the entire bitmap plus headers in a separate
reported temporary-disk budget before writing; never call disk-backed data free RAM.

Share this pass with RP when both artifacts are requested in one preparation;
standalone RP need not produce a bitmap. A standalone CCG build runs the pass if
no compatible complete decisions exist. Initially use task-local temporary data;
a persistent authenticated cross-command dedup cache is optional only after
measurements justify another cache lifecycle/format. A completed RP artifact by
itself does NOT contain the individual decisions needed to skip this pass.

This is a deliberate two-pass CCG design: resolve complete-chain semantics first,
then parallelize fixed-lag work. Benchmark extra I/O and routing versus expanding
per-shard component halos. Do not implement fixed .3 ms overlap as a shortcut.
If the unit-owner producer dominates, measured native grouping/filtering work is
next; do not switch to N scans per worker without an explicit cost comparison.

### Time-sharded raw and deduplicated counts

Use many bounded disjoint owned source-row ranges for load balance on mixed P/E
cores; cap queued tasks. Each shard reads 50 ms LEFT context for default CCG grids
(actual configured max lag for other grids). Assign every unordered source pair
to the shard containing its later global row. This is equivalent to Carl's right
halo with earlier ownership; use one convention consistently. Tied ticks use
global row order and remain distinct events. Context-context pairs never count.
Do not split duplicate handling by local halos: the bitmap already resolves it.

Inside each shard compute raw graph cells and grouped original-unit dedup ACGs,
using the same globally decided kept flags and the existing exact grid/central
algebra/exclusion policy. Dedup CCGs remain out of scope. Use overlapping context
for kept ACG partners too, with identical later-row ownership. Temporary bitmap
identity binds source revision, amplitude hash, algorithm/radius and row ordering.

Accumulate all assigned ranges into one persistent histogram per worker. Reduce
checked int64 final histograms in worker-ID order; integer addition is exact and
commutative. Emit one final result file per worker, never one dense file per
range. Descriptors and small completion metadata cross IPC, not 300 MiB pickled
arrays. The coordinator publishes final data only after every range is certified.
For Carl's graph one raw histogram is about 281.9 MiB; four worker histograms plus
a parent reduction already exceed 1.37 GiB BEFORE scratch/imports. Admit memory,
temporary disk, result file residency and hashing explicitly. No unbounded set of
one-output-per-shard files. Adaptive per-call splitting remains enabled in every
worker. Never average worker contamination curves or normalize full CCGs using
sampled-window exposure.

## Frozen contracts after the first high audit

These details are implementation prerequisites, not optional later optimizations.

### 1. Refinement never needs retroactive row decisions

Evaluate the COMPLETE current journal for each row before emitting its final
refinement code. The key starts with its imported frontier atom and records every
applicable genuine split outcome, including a split later erased by remerge.
A split creates child-refinement records even if only one branch is populated;
unary refinement is valid and must not be mistaken for a new restorable merge.
Thus an early block's rows already carry their branch outcome when a different
outcome first appears in a later block. Never emit a provisional old atom merely
because no contrary row has been observed yet.

Implement keys as fixed-size prefix-DAG records `(parent_refinement_id,
local_split_ordinal, branch)`, not unbounded copied path strings. Process the
complete row-local program, then map only final keys to ZERO-BASED compact frontier
codes `0..A-1` in deterministic first-source-row order. Intermediate keys never
enter frames. Assert at finalization that every emitted key is a final leaf;
otherwise invalidate the entire staged output. An in-memory two-block late-split
oracle must establish this before any format freeze.

Enforce separate caps for split-path depth, total refinement records and bytes,
frontier atoms, graph nodes/edges, compilation and caches. A bounded temporary
key index may spill, with explicit file/journal/page-cache accounting. Do not
materialize a dense N-row staging vector. Per-frame bit widths are declared;
legacy one-based/sparse tokens are translated explicitly and never fed into the
zero-based `ceil(log2(A))` storage formula. Add concrete numeric cap defaults to
the schema fixture before coding: start with legacy frontier 65,535 and metadata
16 MiB, split-path depth 1,024; fixed-record/node/edge limits are additionally
bounded by actual serialized metadata bytes and the 64 MiB working allocation.
Raising any limit is explicit and must remain inside total byte/memory admission.

### 2. Archived partition access and migration

A new `R=merge(X,Y)` ALWAYS has immediate parents X/Y, even when R's membership
equals an older `M=merge(A,B)`. Normal Restore parents on R exposes X/Y. Add
**Restore earlier parents…** when exact equivalent historical merge partitions
exist; display provenance/round and parent previews. The user can choose M and
obtain its immediate A/B in one undoable action. Order alternatives by recorded
ancestry/round order, with stable node identity as a tie-breaker; never choose an
arbitrary equal-membership partition silently. This preserves reviewable levels
while making certified retained equivalent partitions accessible; the final
certification rule below governs new in-session predicate fragments.

Build a paged membership-equivalence lookup during offline export/preparation.
Hashes/counts locate candidates; exact canonical frontier-set comparison proves
equality before issuing a cached certificate bound to the exact membership
expression or immutable node, history binding and relevant predicate provenance,
never merely a reusable
live cluster ID. Bound canonical-set construction and spill; no N-row GUI scan,
expanded N-node-by-N-row matrix, or counts-only proof. Partial fragments never
obtain a certificate for a historical superset. A v6 restore records the explicitly
selected origin node and validates this proof; undo restores the entire operation.

Final delta-audit rule (normative):

> Offer an archived partition only when a certificate applies to the exact current
> membership, or a bounded structural proof establishes equality from already
> certified memberships and recorded complete partitions. Predicate fragments that
> cut existing frontier atoms remain uncertified unless such a proof succeeds.
> Certify additional equivalences through explicit offline refinement/export and
> preparation; never infer equality from selected evidence or perform an implicit
> full-source GUI scan.

Ordinary merges and recorded split/remerge complements can derive certificates
when their algebra proves equality. Other new predicate fragments explicitly
defer certification. Test an archived A=merge(A1,A2), later merged with B, where a
new split X equals A in retained samples but may exclude an unsampled A2 row. X
must not obtain A's certificate from those samples/counts. Test a recorded complete
split/remerge complement which DOES have a structural proof. After offline export/
preparation the refined frontier supports exact comparisons and self-contained
restoration; this rule limits claims made immediately during new unscanned edits.

V1 import keys are `(authenticated_v1_binding, reference_kind, unit, event_index)`.
Token-zero rows split into distinct baseline-source-unit atoms, not one shared
unknown atom. Import only stored/reconstructible memberships; a journal entry
alone is not evidence that a retired membership survived. Unknown earlier
ancestry remains explicitly unknown.

For an existing lab project needing older levels already lost by v1 replacement,
provide a separate explicit migration path before deleting old folders: accept
available ancestor catalogs, full assignments and journals, verify the same row
coordinate identity and revision chain, reconstruct exact memberships blockwise,
and produce a NEW self-contained cumulative output. Do not mutate ancestor files,
infer original clusters from template IDs, or claim recovery when the required
baseline/evidence is absent. Charge every input pass and staging byte and test the
migration on tiny independent original-label oracles first. Fresh v2 projects
accumulate automatically and require no ancestor-folder lookups in later rounds.

### 3. Cycle-free identity and v6 construction order

During current-round editing and canonical journal hashing, same-round references
are LOCAL `(event_ordinal, output_ordinal, kind)` records pointing strictly back
to earlier events. Imported references are already namespaced stable IDs.
Source leaves have a stable source-revision/unit namespace. Events bind the INPUT
history, never the attachment being produced. Freeze/replay the journal; compute
assignment/metadata revision; hash the canonical LOCAL-reference journal and
predecessor binding into round_id; then qualify current nodes/atoms with that ID;
write resolved graph tables, counts and frame hashes; finally compute the new
attachment binding and output lineage. The attachment's own binding never enters
its identity inputs. Archive the canonical journal plus its round namespace so
same-round references remain interpretable. Keep v3–v5 semantics unchanged.
Tests must include merge→same-round restore→merge, forks, save/reopen and export.

### 4. Row-preserving shared duplicate resolver

Introduce one complete-component resolver receiving `(tick, raw_amplitude,
original_global_row)` in source order. Carry uint64 row IDs with unresolved
components, scores and tie order. It emits bounded chunks of finalized keep/remove
decisions and completion state, not just timestamps. Both RP and CCG dedup wrappers
use this resolver; legacy timestamp-returning wrappers can remain for callers.
Never recover row identity by matching timestamps. Equal amplitude priorities use
earlier original rows, including identical ticks. Invalid amplitudes discovered
late make the WHOLE unit's RP/dedup ACG unavailable; previously written bitmap
bits for that unit become unusable via the finalized unit-status table. Raw cells
remain valid. Count and bound pending row IDs, sort scratch and emitted decisions.

The bitmap is specific to the prepared original-unit partition and its source
revision. It must NEVER be filtered/reused to deduplicate edited merge/split
memberships; those require a new complete resolver over that exact membership.

### 5. Bitmap certification and shared phase context

Bit i is `(byte=i//8, little-endian bit=i%8)`; initialize valid rows kept and padding
bits zero. One coordinator owns fixed-size read/modify/write pages, dirty eviction
and flush/fsync. Reserve `ceil(N/8)` even if filesystem sparseness lowers physical
allocation. Keep/remove decisions may arrive late; incomplete files carry no
trusted completion marker. Data is read with capped buffers/cache, not by allowing
a whole-source mmap working set to grow without accounting.

The producer certifies contiguous complete source coverage and routes each row
exactly once. Owners acknowledge bounded input slots and processed row counts;
all units, including zero-row and unavailable units, finalize EXACTLY ONCE, and
per-unit counts agree with the authenticated manifest. Drain decision queues,
flush bitmap pages, validate statuses/coverage, hash the bitmap, then finalize a
header binding N, source identity/revision, original-unit partition, raw-amplitude
hash, radius/algorithm and row ordering. Only then start CCG shards. A late missing
ack or mismatched count invalidates the bitmap, not an approximation.

Use a coordinator-owned `PreparationContext` spanning RP and CCG phases when both
are requested. It owns source authentication, processes, queues/slots, completed
decisions, statuses and temp paths. Standalone commands own the same context for
their lifetime; never infer decisions from an existing RP counter attachment.
Phases share a context only when bindings and allocations agree. A complete RP
artifact can remain valid if a later CCG phase fails; incomplete CCG data cannot
be referenced. Cancel/error unwinds workers and unreferenced temporary files. Release RP/component
and routing buffers before allocating the CCG histograms; admission takes the
maximum of proven nonoverlapping phase lifetimes, and sums all live allocations
where lifetimes overlap.

Executable admission charges coordinator reduction, every child histogram/lookup,
RP state, ALL per-unit unresolved components and partner tails across owners,
uint64 row IDs, input copies/shared slots, decision output/ACK queues, bitmap pages,
codec/hash buffers and metadata. No per-unit cap may independently multiply a
global allowance. `pread`/bounded buffers avoid source mmap residency becoming
hidden application memory. OS page cache is reclaimable and reported separately;
RSS/PSS are measurements, not the allocator-enforcement mechanism.

### 6. Context seeding and exact work admission

Add a validated seed-context/owned-offset interface. Context is exactly the
preceding source rows in `[first_owned_tick-max_lag, first_owned_row)`: include ALL
earlier equal-tick rows, exclude future equal-tick rows. Seed tails WITHOUT
counting context-context pairs, on both native and NumPy paths. Each new range
resets only temporal state, never the worker's cumulative histogram. Empty ranges,
lag endpoints, zero tick/underflow and intermediate adaptive-piece tail budgets
have explicit tests. Source ranges form a complete disjoint ownership ledger.
Overflow, cancelled kernel calls and true retained-memory failures invalidate a
job; only pre-execution work admission is subdivided automatically.

### 7. Exact v4 ordering without a mandatory 8-byte ID per row

Add a global-row-order capability to v4. Within each source unit, original global
rows are strictly increasing. Store their first uint64 ID plus unsigned delta
varints in a separate indexed stream, with checkpoints every 65,536 records and
raw uint64 fallback when smaller. Cap frame/checkpoint sizes and declare byte
lengths/counts, checksums and overflow rules. Varints are incrementally decoded
from byte-capped cursor buffers; checkpoint frames are not whole-frame-zlib blobs
that require keeping one large decompressed block per unit. Bound the total cursor
buffer/heap allocation over all active units, including a one-head-per-unit minimum.
No fixed compression ratio is assumed: worst-case row-ID payload is <=8N plus
headers/index, about 66.78 GiB here; include it in v4 disk admission or refuse early.
Optional exact timestamp stores may therefore require a larger explicit disk
budget. This cost does not affect the smaller parent-history attachment itself.

Timestamps, amplitudes, history slots and row-order cursors advance in lockstep.
A heap merges `(tick, global_row)` heads across ALL requested unit streams. On
popping a row, reveal that stream's next head before choosing the next output;
chunk boundaries never license emitting a tie ahead of an unseen smaller row ID.
Do not sort already-emitted chunks to repair order. Authenticate consumed data
and row-order streams before trusting results. Update `_unit_batches`,
`_chronological`, reconstruction, inherited masks and range consumers together.
Offline/source-backed equality includes tied amplitudes, ticks and history slots.

### 8. Bound total I/O with persistent accumulation

Distinguish kernel feed batches (up to 100k rows) from coarse owned time tasks
(initial pilot 5M–20M owned rows, streamed through small feeds). Dynamic tasks
balance mixed P/E cores, but each process keeps ONE cumulative raw/dedup histogram
for its entire job. ACKs contain only range ID/count/digest. The parent records
exactly-once assignments/completions in a compact bounded ledger. A worker resets
lag state between ranges while retaining counts, and writes one final histogram
file at the end. Coordinator reads/reduces each final file once, in worker-ID order.

Result traffic is O(workers*H), not O(tasks*H). For this graph four final raw files
write/read about 1.10 GiB each direction, plus one final output, versus roughly
24.10 TiB of writes for 100k-row result files. Hash scans, halos, bitmap initialization/
updates/final hash and source authentication are included in the I/O estimator.
If a worker dies, abort/discard the incomplete job; do not retry an ambiguous
already-accumulated range into another histogram and risk double counting.
Checkpoint/resume is an optional later feature, not an implicit guarantee.

The initial global-memory example is only illustrative: five raw arrays are
1.3765 GiB; add lookup tables, dedup ACGs, input/halo buffers, pending decisions,
RP's 37.70 MiB of counter arrays if still resident, caches and serialization.
Use separate phase peaks when buffers have been demonstrably released. Freeze actual component
formulas in an executable admission estimator and exercise just-under/over values
before selecting a practical command-line recommendation.

## Step-by-step integration and acceptance

1. Freeze normative contracts and tiny independent identity/refinement,
   complete-decision, certified/uncertified split, ordering and boundary oracles.
   Resolve certificate semantics before freezing v6. Reproduce the failing batch
   workload and land adaptive admission as a small isolated commit.
2. In parallel, freeze history v2/v6/v4 schemas and resource formulas; prototype
   anchored exceptions, packed fallback and graph representation. Choose frame
   size from bytes, decode cost and selected-read amplification, not ratio alone.
3. Prove row-preserving complete decisions, certification and seeded shard
   ownership sequentially. Implement bounded CPU scheduling, shared preparation
   lifetime, authentication and executable resource/I/O admission; add unit-owner
   RP/dedup at workers 2/4 and the certified bitmap.
4. Add persistent-worker CCG accumulation, coarse time tasks and checked final
   reduction. Integrate both CLI worker options/preparation forwarding, cancellation
   and publication. Run scaling gates before extending scheduling complexity.
5. Integrate storage-neutral history readers, v1 migration and validators, then
   cumulative export/import and representative preparation. Add stable identities,
   one-level/earlier-partition UI restoration, v4 offline consumers and independent
   replay/oracles. Validate all source-row memberships across five rounds. This
   track can be developed concurrently after step 2, with shared files owner-held.
6. Run the measurement matrix below; profile C validation loops (currently scan
   full lookup/histograms each feed), NumPy/Python grouping/dedup and IPC. Move
   expensive repeated invariant validation out of hot loops only with an internal
   validated-state contract and unchanged public/native buffer safety. Compare
   one-worker baseline and 2/4/8; retain safe one-worker fallback and recommend the
   measured knee. No promise of linear scaling or cold-cache performance.
7. Integrate both tracks and run exact-source `make test-full` (includes lint and
   format), `make doc-check`, and `uv build` for packaging changes; test compiled
   and compiler-free NumPy fallback. Native-window focused tests, source immutability
   checks and independent high audit of final formats/boundaries precede PR update.
   Keep draft until Carl's full-sized validation returns; no merge/release here.

## Measurement gates and test matrix

Run serial benchmark jobs; no concurrent heavy tests/other benchmark variants.
Use fixed source windows/hashes, exact code revision, uncontrolled-cache disclosure,
per-stage timing, source stats and bounded output directories. Do not sync the
existing uv environment merely to benchmark. Stop two materially identical
failures and diagnose. No whole 9B/synthetic multi-billion scan automatically.

- NOW: the 500k-row codec probe above establishes feasibility only. Before choosing
  production codecs add mixed sparse high IDs, randomized incompressible frames,
  4–5 independent split/remerge rounds and distributed real slices; account for
  dictionaries, graph/index/checksums, anchors, decode caches and temporary bytes.
- Adaptive: synthetic tied/high-rate bursts crossing batches/shards; counts equal
  brute-force and manual small batches. Quiet batch overhead target <=10%.
- Worker prototype: 500k correctness gate, then 5M and optional 20M continuous rows
  from the local 469M export, same graph at workers 1/2/4/8. Include intervals with
  high measured comparison count, not just average rates. Simulate Carl's 1,055-unit,
  92,147-pair geometry for memory admission separately; do not call it biological
  replication. Target >=2x CCG counting speed at four workers on CPU-bound slices;
  if missed, profile bottleneck before selecting architecture. Throughput targets
  are gates for investigation, not unmeasured promises to Carl.
- RP: one-worker existing counters versus unit-owner 1/2/4; include complete chains
  spanning many input chunks, ties, equal amplitudes, acquisition gaps, 30-minute
  boundaries and 1 ms partners. Aim >=1.5x at four when counting dominates; report
  producer/authentication limits and choose fewer workers if end-to-end regresses.
- Parallel equality: bit-for-bit raw/dedup histogram arrays and all RP counters at
  1/2/4 workers, all batch sizes/shard boundaries; exposure once, maxima/status
  reduction correct. Test long dedup chains beyond 50 ms and late bitmap writes,
  source row ties, worker failures and cancellation at every publication boundary.
- Resource gates: total charged memory never exceeds admission; track worker RSS
  and aggregate PSS/shared bytes, peak frame/cache occupancy, max queued tasks and
  temp-disk high water. Test exact just-under/over budgets before and during writes.
  Record actual bytes rather than extrapolating a small slice's compression ratio.
- GUI history: old-merge restoration after 5 rounds with predecessor folders deleted,
  positive-count rare parents/rescue windows, saved/reopened fresh IDs/metadata,
  repeated one-level restore, split/restore/remerge, unrelated later edits, accepted
  SLAY state, duplicate IDs across round namespaces, cycles/tampering, all codecs,
  source-less capable timestamp reconstruction and explicit legacy capability gaps.
  Selection/label actions must not decode the full history or rescan source spikes.
- On this machine, target warm membership/restore planning under 50 ms on a bounded
  representative package; separately measure drawing and cold reads, treating this
  as a provisional gate. Publish bytes decoded/read and query depth/candidate count.
- Final lab acceptance: Carl repeats a completed worker-1 and selected multicore
  build on B01_1171 in independent temporary package copies; compare semantic
  histogram/RP hashes, full wall time including authentication/dedup passes,
  memory/temp storage and completion without manual small-batch adjustment.
  Full-sized historical catalogs, when provided locally, establish whether all
  available ancestry fits 16 GiB; no guaranteed ratio from his assignment deltas.

## Worker ownership during implementation

The owner integrates/publishes and runs end-to-end gates. At most two workers:
A owns history v2 reader/writer, identities, restore/replay and scoped tests;
B owns adaptive/parallel counting, RP/CCG workers and scoped tests. Owner owns CLI,
source-neutral integration, shared membership bridges and docs, agreeing interfaces
before workers edit. Use managed worktrees only for concurrent independent writers,
with exact owner/purpose/cleanup and no overlapping file ownership. Split shared
files into sequential patches rather than mutually editing them.

Use GPT-6.1 Sol medium for ordinary implementation; high for the requested design
and final safety audit, never above high. Cheap/low-effort workers are appropriate
only for a fixed short inventory, bounded benchmark execution or mechanical test
matrix. Give them exact commands and a small final-output limit, not open-ended
architecture/search. One cheap inventory attempt produced read evidence but failed
to emit its report under read-only permissions; the owner verified facts directly
without retrying the denied write. Do not spend another model turn on unchanged
monitoring. Use the user-authorized ibl profile at default tier; no account rotation
on exhaustion. No nested agents or automatic PR/email messages from workers.

This planning turn stops at a checked plan, retained bounded evidence and the
requested independent GPT-6.1 Sol high audit; it does not implement these follow-ups.
