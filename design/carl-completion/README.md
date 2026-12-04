# Carl feature completion and CPU validation

This pass starts at `b3c08696` and follows Carl's clarified order: full-recording
correlograms, computation speed, then defects in existing parent restoration.
Runtime implementation ends at `9957fe8f`; later evidence-only commits do not
change its code or tests. No GPU backend or installation project is included.

## Resulting behavior

- Missing and edited memberships retain authenticated raw counts and compact
  default-radius corrections. Default auto/cross exclusion switches reuse those
  cached products instead of reading recording rows again. Cache eviction or a
  new membership may require another authenticated calculation.
- Proven disjoint memberships count together using one sparse graph. Unknown or
  overlapping relationships keep the generic exact path; runtime overlap checks
  prevent publishing a violated disjointness assumption.
- New native extensions fuse raw and near counts. An older installed extension
  uses its ordinary native sweep plus a bounded short-radius pass, so a plain
  source pull retains fast counting. With no extension, NumPy remains exact.
- The fast service lane shares immutable demand evidence and does not need the
  recording I/O lease. Results, products and provenance share a bounded cache.
  Cancellation and failed authentication cannot commit partial evidence.
- Indexed cells appear after their own required roots authenticate and their
  final rows are counted, including within a connected matrix. Dedup chains
  finalize once. Shared lag context remains available for unfinished cells.
  Later integrity failure revokes earlier results from that request.
- Status explains whether unavailable prepared counts are being recomputed from
  full timestamp rows or the original source. Terminal and stale-generation
  handling prevents a late progress message from reviving old work.
- Ordinary selected-root timestamp merges use bounded array prefixes and stable
  sorting. Batches smaller than 256 rows or more than 64 roots retain the heap;
  synthetic measurements showed substantial regressions without those guards.
- Windows store checks retain separate descriptor and pathname signatures.
  Temporary RP counter files close before yielding to publishers. Loaded parent
  history shares repeated strings through an admitted local pool, preserving
  hashes, membership multiplicity and the existing 64 MiB admission limit.

## Actual data and timing boundary

These runs use existing finite engineering copies of Carl's AIND recording:
5 million or 20 million spikes from source rows 100,000,000 onward. Exposure
metadata is synthetic. This is neither the complete AIND recording nor B01_1171.
Original sorting files and saved curation are unchanged. Timings are local,
warm-cache engineering observations with uncontrolled host load; no workstation,
percentile, cold-disk or total-process memory guarantee follows from them.

The demand probe selects 15 original units with the most copied spikes, splits
one by median amplitude, and requests the resulting 16 memberships / 136 cells.
Its baseline loads the engine at `b3c08696` while sharing current lower-level
readers. Source-path timings therefore compare the unchanged ordinary native
counter against the new shared products. The final indexed baseline also
benefits from the new reader; its engine still repeats policy-specific work.
Every policy's full count fingerprint matches. Warm timings exclude GUI drawing.
Raw-source engine behavior is unchanged by the later timestamp-only merge wiring.

| Probe | Baseline first query | New first query | New warm switches |
| --- | ---: | ---: | ---: |
| 5M raw, two alternating repeats | 18.21–18.42 s | 0.650–0.652 s | 8–10 ms |
| 20M raw, one repeat | 74.10 s | 2.55 s | 8–10 ms |
| 5M indexed, two alternating repeats | 3.84–3.86 s | 0.294–0.296 s | 7–9 ms |
| 5M raw, older-extension simulation | 18.34 s | 0.634 s | 9–11 ms |

See the corresponding JSON files for every policy, digest and read count.
`source-5m-dedup.json` additionally checks the full dedup mode against the old
engine: identical counts, one new source sweep rather than three. That probe ran
with another validation process active and is not a controlled scaling result.

The standalone timestamp merge probe pins the old heap directly at `b3c08696`.
For 633,915 selected rows / 15 roots / batch 4,096, median merge time falls from
0.7873 s to 0.05144 s, with identical per-column digests and complete iterator
exhaustion. `timestamp-merge.json` includes the helper hash and adverse small-chunk
and 1,055-root cases motivating the guarded heap fallback.

A fresh 20M preparation run with four workers finishes in 17.41 s. Raw, near,
dedup ACG and RP fingerprints exactly equal the earlier 16.85 s four-worker run
in `design/dec2-correlogram-integration/preparation.json`. This confirms preserved
products and comparable local throughput; the measurements do not establish a
small timing difference as a regression or gain. Source signatures are unchanged.

Reproduce using `tools/benchmark_correlogram_demand.py`,
`tools/benchmark_chronological_merge.py`, and `tools/benchmark_preparation.py`.
Use fresh report paths and owned copies, never rewrite original sorting inputs.

## Validation

The final full application gate passes: **2,279 passed / 31 skipped** (767 core
and 1,512 application tests). `make test-full` includes required lint and format
checks. `validation.json` pins the runtime/test trees, commands and receipts.
Earlier interrupted gates are not accepted as final evidence.

Additional final-source checks:

- Python 3.10.17: 209 passed / 1 skipped across correlograms, both merge routes and
  history-memory tests. The original 1,055-unit migration/admission regression
  separately passed in that interpreter with the history-memory suite (13 passed).
- Native Qt/Mesa/Xvfb: 27 passed across service, full-cell and exclusion views.
- Compiler-free wheel: 127 passed / 55 skipped, imported from an extracted fresh
  wheel with no native binary; all production module paths were checked. Native
  extension cases are skipped there, and fallback cases remain exercised.
- Native sdist/wheel build succeeds. The pure fallback wheel was built from the
  final sdist with `CC=/nonexistent`, then checked to contain no native binary.
- Published documentation, lint/format and codespell are checked separately.
- GPT-6.1 Sol high reviews found no outstanding implementation blocker, including
  the older-extension compatibility path.

Linux checks do not prove native Windows/macOS behavior. B01_1171 performance and
Carl's biological/curation acceptance remain external checks. The draft PR stays
unmerged; publishing this pass must follow final local validation and review.
