# Independent final audit: Carl December 1 follow-up

Reviewed commit: `d8bb6ce13cc09976f54ad6a7327095ce07987579`, implementation delta from `ffcaaf41`. Read repository guidance, `design/carl-dec1-followup-plan.md` and `design/carl-dec1-followup/audit-resolution.md`. Scope: cumulative compressed history, exact repeated immediate restoration, migration/offline order, resource admission, persistent RP/CCG workers and adaptive comparisons. No source edits or GitHub writes by this auditor.

Verdict for that commit: **changes required**, for the two related offline-v4 blockers below. I found no additional concrete assignment-integrity or parallel-counting blocker in the inspected paths. This is a bounded audit, not a proof of absence of bugs.

## Findings

### P1: v4 writer output is rejected for any unit with more than 65,536 rows

At the reviewed commit, `global_order.py:13,25-26` defines and emits checkpoints of up to **262,144 rows**, but `summary_store.py:484-492` rejects any checkpoint with `count > 65,536`. Thus a successfully built cumulative-history timestamp store cannot be opened once an individual unit exceeds that threshold. Typical long-recording units do; offline exact timestamps and history restoration summaries become unusable. The lower-level `Cursor` tests do not catch this because they bypass `SummaryStore.__init__`.

Acceptance: use one version-consistent checkpoint limit for producer and reader, and exercise an actual `build_summary_store -> SummaryStore -> source-unavailable replay` path with at least 65,537 rows in one unit. Include raw fallback and compressed checkpoints.

### P1: the nine-billion-row v4 index does not fit the advertised default reader admission

`summary_store.py:382-383` places the complete `global_order` index and complete history catalog in the same JSON object; `summary_store.py:440-443` reads that object through the 64 MiB default history decoder. `history_memory.py:94-116` correctly rejects the expanded representation, but the checkpoint geometry produces an ordinarily unusable artifact before that admission is checked by the reader.

A bounded metadata-only probe used N=8,963,543,371, 1,055 evenly populated units, the reviewed 262,144-row checkpoint size, ordinary block descriptors and the available five-round 1,055-unit migration test catalog. Measurements:

| Object | Compact JSON bytes | Retained Python bytes | 64 MiB decode admission |
| --- | ---: | ---: | --- |
| Global-order index alone | 5,813,851 | 12,163,522 | rejected |
| Index plus actual five-round catalog | 7,861,367 | 16,931,824 | rejected |

This is the actual physical nesting used by the v4 catalog, not an unrelated combination of files. It does not allocate or assume nine billion spike arrays. The probe checks the admission failure, rather than claiming its synthetic descriptor hashes authenticate real payloads.

There is a second coupled gate: `refractory_store.py:362-370` charges one 48 KiB cursor per selected unit plus the retained entire index. For all 1,055 units, cursors alone cost 51,855,360 bytes. With the combined retained object above, the required fixed allocation is 68,787,184 bytes before the minimum 540,160 bytes of row scratch, exceeding 67,108,864 bytes. Merely relaxing JSON decode would leave this replay refusal.

Acceptance: verify the **combined** real catalog and nine-billion-row index through both predecode admission and `_chronological` admission. Include retained metadata, all cursor states and minimum row scratch. Keep the explicit memory cap; change representation/checkpoint geometry rather than suppressing admission. Validate the actual producer-to-reader path as well as a geometry-only test.

## Owner's in-progress repair

During the audit, the integration owner changed `global_order.py`, `summary_store.py` and their focused tests to address both findings. Those uncommitted changes are outside the reviewed commit. I inspected the final proposed diff: checkpoints become 2,097,152 rows, the reader imports the producer limit, codec input copies are reduced, and tests cover an actual greater-than-65,536-row snapshot plus nine-billion-row decoder and chronological admission with explicit history reservations. This addresses the identified mechanisms on static inspection; I found no remaining concrete blocker in that proposed repair. Passing focused validation and exact-source full gates remain the owner's responsibility.

I also caught and reported a transient repair regression: `memoryview(values)` has `len == rows`, while `stream.write` writes `nbytes`; using that view as a raw fallback with `size=len(payload)` records one eighth of the payload length. The owner corrected it to `memoryview(values).cast('B')`, which I verified in the final proposed diff.

## Probes and reviewed evidence

- `uv run --no-sync pytest -q -o addopts='' phy/apps/large_recording/tests/test_parallel_preparation.py phy/apps/large_recording/tests/test_correlograms.py`: **99 passed, 1 skipped in 16.38 seconds**. This covered literal row-decision/RP/CCG parity, seeded context ownership, worker cancellation/failure, empty units, global admission, native/NumPy paths and adaptive comparisons. No phylib override or profile was changed.
- Started a larger history/cursor/parallel test collection, then terminated it at the integration owner's request to avoid duplicating their focused history/cursor suite. It produced no conclusive result and is not counted as passing evidence.
- Independently ran the metadata admission probe above and inspected the exact committed producer/reader limits with `git show d8bb6ce1:...`.
- Static review covered the complete-component uint64 row resolver, bitmap completion/certification, cumulative worker histograms and final reduction, inclusive preceding-row contexts, later-row ownership, admission before adaptive counter mutation, frame codec fallback/authentication, bounded cursor progression, one-level restoration/certification, and cumulative/migration catalog construction.
- Existing five-round tests explicitly delete predecessor folders and compare restored assignments against original labels; the v6 independent output oracle validates all-source replay. Certification tests reject predicate cuts based only on retained samples and accept recorded complete complements. These are relevant regression evidence; this auditor did not rerun every history test to completion in this resumed turn.

## Acceptance limitations

- No full GUI/application gate, lab dataset build, or full nine-billion-row payload was run by this auditor. The target recording was not supplied in this audit.
- This resumed audit does not establish a recommended multicore worker count, representative full-build scaling, aggregate concurrent PSS, temporal peak scratch occupancy, temporary-disk high water, or the provisional 50 ms warm-history query gate. Worker phase-end snapshots and small exact-count tests do not establish those measurements. Review the owner's retained benchmark and exact-source full-gate evidence separately, and keep final lab acceptance conditional where the plan requires it.
- The new repair must be rechecked at its final source revision. Passing evidence for the original counting paths should not be represented as validating changed index/codec code.
