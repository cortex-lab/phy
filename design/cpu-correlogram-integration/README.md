# Integrated CPU correlogram improvement

Source revision: `52212ceabae43e7ae4b46d46ccf4af66777cde64`.
The prepared correlogram worker now fuses raw pair counting and original-unit
deduplicated ACG counting. No GPU runtime or new dependency is required.

## Implementation and safety

- A private native state validates and copies the lookup once and pins both output
  buffers. Every input call still validates ticks, labels, keep flags and bounds.
  Every touched counter is checked for negativity and overflow, including both
  mirrors and the dedup table, before changing that pair's counts. The existing
  public native sweep retains its full validation behavior.
- The common six-sample and 7.5-sample grids use exact constant integer division;
  other grids retain rational integer arithmetic. Binning semantics/defaults do
  not change. Certified CPU keep decisions remain authoritative.
- The existing whole-call comparison admission, adaptive splitting, later-row
  ownership, inclusive seeded context and cancellation boundaries are reused.
  A native state rejects concurrent calls. Any failed job discards partial results.
- Already dense original-unit IDs avoid repeated search mapping. Sparse IDs and
  unknown labels retain the existing selection/mapping behavior.
- Worker serialization and parent reduction use views of bounded blocks, at most
  1 MiB and proportionate to the histogram allocation. Payload/conversion/check
  scratch fits the existing H/8 and per-grid reservations. Both lookup copies
  fit the already charged 16 bytes per unit-pair entry. No memory cap is raised.
- File layout, source authentication, worker receipts, output hashes, checked
  reductions and atomic attachment publication are preserved. The NumPy worker
  remains available when the optional extension is absent or the raw graph does
  not cover the full source-unit partition.

## Real-data measurements

Actual contiguous source rows 100,000,000–120,000,000 from Carl's local AIND
export: 20M spikes, 705 units, 48,209 canonical pairs, 401 bins on the existing
0.25 ms grid. Copied inputs retain original timestamps, amplitudes and assignments;
exposure metadata is synthetic engineering metadata. B01_1171 is not local.
Original sortings are never written.

| Workers | Decision phase | Counting phase | Combined | Previous retained combined |
| --- | ---: | ---: | ---: | ---: |
| 1 | 20.90 s | 16.05 s | 36.98 s | 45.95 s |
| 2 | 12.80 s | 9.60 s | 22.42 s | 28.03 s |
| 4 | 9.62 s | 6.59 s | 16.24 s | 20.23 s |

At four workers, counting elapsed time is about 40% lower than the retained
11.01 s baseline; combined elapsed time is about 20% lower. All raw/dedup
histograms, RP results and unavailable statuses match the previous implementation
and each other exactly at all three worker counts. Inputs' file signatures match
before and after each run. There are 200 native calls across the workers rather
than the previous 136,212 raw/per-unit calls on this slice.

These are one serial fresh-process run per variant, with uncontrolled warm OS
cache and historical baseline measurements, not randomized repeated A/B trials.
The allocation setting was 4 GiB and scratch 4 GiB. The measurement boundary is
`PreparationContext`: it includes authentication of the finite copied input,
but excludes final attachment publication and does not measure authentication of
the original full recording. RSS/PSS evidence is phase-end snapshots, not continuously
sampled aggregate peaks. No full B01 runtime or universal speedup is claimed.

[benchmarks.json](benchmarks.json) retains source/native-binary pins, input hashes,
resource plans, semantic hashes and measured phases. It is intentionally distinct
from the earlier 0.2 ms prototype/GPU harness, which requested additional exclusion
corrections and included different startup/staging costs.

## Validation

[validation.json](validation.json) records the current gate status. Focused
compiled regressions pass: 116 passed, 1 skipped. They include independent literal
pair oracles for common/fractional grids, dense/sparse IDs, missing graph edges,
ties, seeded ownership, adaptive splitting, overflow, negative counts, alias
rejection, immutable lookup copying, cancellation and transport scratch admission.

A compiler-free Python 3.12 wheel built from the source distribution contains no
native library and imports with `_native is None`. Running the copied numerical
tests against that extracted wheel passed 69 tests with 48 native-only skips.
Test helpers were supplied separately from the repository because wheels omit
the test package; application modules came from the wheel, not the checkout.
Documentation checks and source/native-wheel builds pass. The exact-source
`make test-full` gate passes with **2,162 passed / 30 skipped**, normal exit:
762 core tests and 1,400 application tests. It includes lint and formatting checks;
no earlier full-source pass is reused.

The implementation is committed locally. No PR update, push, merge or release
is part of this CPU performance step.
