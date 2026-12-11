# December 1 requests: implementation and validation

Carl's requested cumulative parent history, multicore RP/correlogram preparation
and adaptive comparison batches are implemented on `feature/long-recording-curation`.
The integration owner completed the stopped Adikia-profile session, recovered its
exact-source test results and requested the independent final GPT-6.1 Sol high audit.
This report covers the December 1 delta from `ffcaaf41`; PR #1428 remains a draft.

## Resulting behavior

- Retained history accumulates exact recorded partitions across rounds in compressed,
  self-contained outputs. Normal restoration takes one level per action, with fresh
  IDs and cleared membership metadata. Explicit recursion and certified equivalent
  older partitions remain available. Legacy migration authenticates available
  ancestor journals and source coordinates into a new output.
- Timestamp snapshots preserve global source-row order, including ties across units,
  without requiring the original folders for capable offline reads. Membership
  decoding, metadata, frame indexes and cursor state have explicit admission checks.
- Both summary builders accept `--workers`; combined preparation shares complete
  duplicate-chain decisions. CPU workers retain persistent histograms and count
  disjoint ownership ranges with context. Deduplication changes diagnostic counts,
  never assignments. Dense batches split automatically before counter mutation.
- Limits remain explicit: worker count, memory allocations, temporary disk, output
  bytes and history storage. An operation refuses unavailable evidence or an
  exceeded limit rather than dropping history or publishing incomplete results.

## Independent audit and integration correction

The [final audit](sol61-high-final-audit.md) reviewed `d8bb6ce1` and found two related
P1 defects: the v4 writer emitted larger checkpoints than `SummaryStore` accepted,
and the nine-billion-row metadata representation exceeded default admission.
The owner corrected the reader to use the producer's limit and changed checkpoints
to 2,097,152 rows. Streaming readers retain bounded decoder scratch; compaction uses
buffer views and in-place delta subtraction to avoid simultaneous full-frame copies.
Raw fallback descriptors measure bytes rather than array elements.

The [combined metadata probe](metadata-admission.json) admits the actual five-round
1,055-unit catalog plus synthetic nine-billion-row descriptors at 64 MiB. Retained
metadata, cursor state and minimum row scratch total 60,204,421 bytes. This is
metadata admission, not authentication or a scan of nine billion payload rows.

Regression coverage now includes a real 65,537-row single-unit snapshot built and
reopened after deleting its source, the compressed/raw codecs, and metadata-only
9-billion-row/1,055-unit admission with explicit cumulative-history reservations.
The auditor inspected this proposed repair and found no further concrete blocker;
its passing 99-test counting probe does not validate the later reader changes.

## Measurements

[Preparation measurements and hash pins](preparation-benchmarks.json) use a new
20-million-row engineering copy from source rows 100,000,000–120,000,000, 705 units,
48,209 canonical pairs and 401 bins. Exposure is synthetic, OS cache uncontrolled.
Each worker count ran serially in a fresh process. Raw histograms, deduplicated
ACGs and all RP results agree exactly at 1, 2, 4 and 8 workers.

| Workers | Duplicate/RP phase (s) | CCG counting (s) | Combined (s) |
| --- | ---: | ---: | ---: |
| 1 | 20.52 | 25.41 | 45.95 |
| 2 | 12.93 | 15.08 | 28.03 |
| 4 | 9.19 | 11.01 | 20.23 |
| 8 | 8.67 | 14.36 | 23.05 |

Four workers gave the best measured combined time (2.27× the one-worker run).
These are preparation-context measurements, excluding complete full-recording
authentication and final store publication, not full command runtimes or a prediction
for B01_1171. The six executed numerical modules and native binary retain their
recorded hashes; subsequent reader/publication integration has separate test gates.
One worker used a 512 MiB allocation setting, the multicore runs 4 GiB; scratch was
4 GiB. Resource records include charged plans and phase-end RSS/PSS snapshots,
not an aggregate continuously sampled process-memory peak or disk high-water mark.
Allocation caps are not RSS limits.

The [adaptive benchmark](adaptive-batching-benchmark.json) found identical counts
and no quiet-slice overhead regression in six paired 500,000-row native runs.
Dense/tied boundaries, complete chains, seeded ownership, failure and cancellation
are checked with independent small numerical regression tests.

A [five-million-row export](history-benchmark.json) at `f828730d` took 13.43 s,
retaining 731,131 bytes of history. An independent original-label union oracle
verified every output assignment. Original source hashes remained unchanged. This
is one finite merge, not a forecast of compression for full cumulative ancestry.

## Required gates and remaining lab acceptance

Final post-repair source is `f828730d957fd0b3165b8ded0762068c28182d8f`.
Documentation checks and source/native-wheel builds pass. A fresh source-distribution
build with a deliberately missing compiler produced a [working NumPy fallback
wheel](fallback-wheel-validation.json), including a 65,537-row checkpoint roundtrip.
Focused native-window/OpenGL checks pass: **106 passed**, normal exit, on a private
Xvfb display with explicit focus handling in its no-window-manager environment.
The [final gate record](validation-gates.json) records **2,145 passed / 30 skipped**
through `make test-full`: 762 core tests (150.75 s) and 1,383 application tests
(889.46 s), normal exits. The target includes lint and formatting checks.

The recovered pre-repair
`d8bb6ce1` gate passed 762 core and 1,382 application tests, with 30 skips, and 106
focused native-window checks. Those results are historical after the reader repair.

Five-round regression tests delete predecessor folders and compare restored
assignments against original labels, including repeated one-level restoration,
split/remerge, saved state and the independent full-output replay oracle. The
1,055-unit migration case checks linear refinement and several subsequent rounds.
These finite fixtures do not establish that Carl's full ancestry fits 16 GiB.

Carl should compare completed one-worker and four-worker builds on independent
copies of B01_1171, reporting exact semantic counts, full wall time, memory and
temporary storage. Full historical catalogs are needed to measure retained ancestry
storage. The provisional 50 ms GUI planning target, cold I/O latency and continuously
sampled aggregate process memory remain unestablished. Windows and macOS checks
also remain separate acceptance work. No merge or release is included.
