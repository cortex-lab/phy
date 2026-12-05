# Carl's 4 December feedback: implementation and acceptance evidence

Runtime implementation ends at `c97445bc`. This follows the four-page feedback
on `2a7b9e1` and the approved [implementation plan](../carl-dec4-feedback-plan.md).
The draft PR remains unmerged.

## Resulting behavior

- Large valid manifests have their own bounded, resource-aware decoding policy.
  The separate 64-MiB history-expansion protection remains in force. Multi-MB
  session opening, saving/reopening and atomic preparation have regression tests.
- Full CCGs have complete-population rate references, including current merges,
  splits and retained deduplicated populations. Exposure is calculated once per
  source engine. Population metadata shares the histogram's authentication and
  cache identity; legacy RP dependencies are checked on warm hits as well.
- Full ACGs start raw. Old default grid/dedup settings migrate once, while later
  deliberate preferences survive. Full plots have normal colors; sampled plots
  have an adjustable pale-blue tint.
- Covered selections wait for asynchronous prepared lookup and appear directly
  as full data. Selection replacement clears old geometry and labels together.
  Tint changes during loading cannot access obsolete color batches.
- Exact integer-lag interval projection reuses compatible prepared grids, with
  explicit handling of folded ACG centers, corrections and overflow. At 30 kHz,
  0.2-to-1-ms bins over the original 100-ms window are compatible. Some narrower
  windows and 0.4-ms bins cut stored intervals: they need an exact first
  calculation, whose result is retained. Existing stores need no automatic rebuild.
- Edited units prefetch their ACG and up to 50 current-neighbour CCGs as sparse
  stars. Active pending edits survive coalescing; obsolete memberships are
  discarded before dispatch. Shared recording-I/O priority lets visible tasks
  interrupt hidden CCG prefetch, which retries afterward. Queue replacement and
  retry insertion are serialized so a retry cannot discard a newer request.
- Complete authenticated products survive RAM eviction in temporary session
  storage. It has a 512-MiB serialized-data quota and a 100,000-entry index cap;
  filesystem allocation can be larger. A full quota/filesystem pauses optional
  retention without invalidating verified foreground counts. Failed, cancelled
  or changed-source admissions roll back both disk and RAM changes.

The flat full-population line is a conventional off-center reference, not an
exact finite-sample prediction for the folded auto center or a lag-dependent
recording-gap null curve. Legacy dedup stores without population/RP metadata can
fill the scalar once from complete inputs. If those inputs are offline, their
verified prepared histogram remains visible with an unavailable-rate explanation.

## Accepted validation

The final `make test-full` run passed **2,430 tests, with 31 skips**: 775 core and
1,655 application tests. It includes lint and format checks. Native Linux Qt/XCB
validation separately passed **57 tests with no skips**. Published documentation,
source distribution and native wheel builds passed.

GPT-6.1 Sol high reviews covered scientific projection/count semantics, source
dependencies, cancellation/publication, cache ownership, and shared-I/O priority.
Their concrete findings were fixed and received regression coverage before the
final gates. Complete source/environment/check pins are in `validation.json`.

Evidence validity contract: runtime/test checks apply to the pinned `phy/`,
`scripts/tests/`, diagnostic script, Makefile, dependency metadata/lockfile and
native extension. Later documentation/benchmark-report commits retain those
results only while these exact content hashes and the environment remain equal.
Benchmark commands also verify their source pins before and after each run.

## Final performance measurements

Runs are sequential, in fresh processes, after the test activity finished. Host
load and OS caches remain uncontrolled. The 5M/20M inputs are actual finite Carl
AIND engineering copies, with synthetic exposure metadata. They are not B01.

| Probe | Final observation |
| --- | --- |
| 20M preparation, 1 / 2 / 4 workers | 40.62 / 24.10 / 17.51 seconds |
| 5M edited-unit star, 51 populated memberships | 0.775 seconds; 8.770 seconds for separate pair requests |
| 20M edited-unit star | 3.042 seconds |
| Star restored after RAM eviction | Approximately 12.8 ms, with no spike reads |
| Prepared 16 units / 136 cells | Warm median 12.2 ms |
| Prepared 32 units / 528 cells | Warm median 41.5 ms |
| Native 16x16 redraw | First 167 ms; subsequent redraws approximately 70 ms |
| Native 32x32 redraw | First 493 ms; subsequent redraws approximately 249–283 ms |
| Synthetic Carl-sized catalog, 185,349 records | Cold 2.542 seconds versus earlier 3.308 seconds |
| Synthetic retention, 1,000 edits / 51,000 products | 227.6 MB logical disk data; successful reads after eviction |

Rendering includes plot construction, Qt event processing and framebuffer
readback. It is measured separately from worker queries, not as key-to-frame
latency. Prepared queries open no spike inputs. All four policy fingerprints
match the prior engine. Raw 16-membership demand timings remain broadly
comparable to the prior code; the indexed probe improves in these runs.

Raw, near-correction, deduplicated ACG and refractory-period preparation products
are identical across worker counts and to the preceding implementation. A
separate instrumented four-worker run observed approximately 1.17 GB aggregate
PSS and 0.795 GB allocated scratch, within the explicit 4-GiB planning budgets.
Those sampled peaks are lower bounds and are kept separate from timing comparisons.

Catalog/cache probes are explicitly synthetic and establish metadata/storage
scaling, not biological count correctness. The retention probe keeps its RAM LRU
below 8 MiB; the bounded disk index has separate overhead. See
`benchmark-suite.json`, individual `*-final.json` files and the benchmark scripts
for commands, hashes, phase timings and limits.

Carl's reported B01 baseline remains external evidence: 8.96 billion spikes,
1,055 units, 1,171 hours, approximately 1h45 total preparation, 57 minutes in CCG
counting, a 383-MB CCG store, and approximately 4-GB GUI memory. Full B01 timing
and biological/curation acceptance of this update still require Carl's machine.

## Windows test-fixture follow-up

The first remote Windows run exposed four fixture portability assumptions:
oversized generated pytest IDs, renaming a directory with open source files,
same-tick file modifications, and LF-only byte-size expectations for text JSON.
The follow-up changes three test files only. It gives the same scanner inputs
short IDs, releases source handles while preserving the warm engine/cache,
forces an observable modification epoch, and exercises LF and CRLF manifests
explicitly. Actual wire bytes still undergo admission and must exceed the old
64-MiB structural budget. Integrity assertions and production guards remain.

All 67 tests in the affected files, plus lint and formatting, pass locally.
`windows-portability.json` records the changed test hashes and verifies that all
other frozen runtime/test/native pins remain identical. This is the explicit
exception to the exact-pin contract above: the original full gate and benchmark
evidence continue to describe the unchanged runtime; the modified fixture setup
has its own focused validation, with fresh remote CI checked after publication.
