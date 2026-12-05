# Carl November 28 implementation validation

Final checked source: `a7615f21`; application runtime: `2cb4d589`. Subsequent
changes keep the independent assignment oracle compatible with sources lacking
the optional ancestry capability and explicitly warm lineage before its cache
retention regression. Later report-only commits do not change code.
Integration/publication owner: the main agent. Implementation workers owned
independent similarity, stability, counting, storage/display and lineage changes;
the owner checked the composed paths. A separate worker checked downstream output
contracts. Independent GPT-6.1 Sol high review used the authorized `ibl` profile,
default service tier, a pinned read-only checkout, and no nested delegation.

## Audit resolution

The [implementation audit](implementation-audit.md) reviewed `e47e3668` and found
two P1 issues. Both were reproduced before correction:

- `168f7229` retains locally created merge subtrees when a version-5 immediate
  restore exposes them. Imported ancestry remains opaque at the next round
  boundary. A three-round regression checks actual export, preparation,
  restoration and every final original-label assignment.
- `2cb4d589` treats demand completion as terminal for fast-lane delivery. A late
  fast result cannot revive evidence or erase an integrity error. The regression
  delivers the messages in that order using the real service completion method.

The independent review's 27 numerical oracle/chunk cases and explicit center,
tie, merge, exclusion and duplicate-chain probes found no other numerical defect.
The [follow-up audit](implementation-audit-verification.md) independently
verified both original reproductions are resolved in `2cb4d589`, with no residual
blocker within those fixes. These independent probes exercised NumPy; the owner's regressions and measured
backend equivalence also exercise the compiled kernel.

## Final checks

`make test-full UV_RUN="uv run --no-sync"` passed at `a7615f21`, including
`make lint` and `make format-check`: **755 core passed / 13 skipped**, then
**1,227 application passed / 7 skipped**, with normal process exits (144.80 and
571.64 seconds). Total: **1,982 passed / 20 skipped**. Native XCB/OpenGL checks: **48 passed** in
25.26 seconds with normal exit, covering exclusion shortcuts, full correlogram
rendering, adapters, asynchronous service and proposition labels. A focus helper
was confined to the private X server; no application focus behavior was modified.
Focused composed checks after
the audit fixes: **89 passed**. Downstream output-contract checks: **60 passed**.
The output validator requires the authenticated immediate predecessor for v5;
it refuses unsupported arbitrary original-source cumulative reconstruction.

`make doc-check` passed with a temporary site directory, preserving the existing
untracked `site/`. `uv build` produced the source distribution and native Linux
wheel. Building that source distribution with `CC=/bin/false` also succeeded;
inspection confirmed the resulting wheel contains no extension, and importing
that wheel directly exercised correct NumPy fallback counts without installation.

Environment: Linux, Python 3.12.3, phylib 2.7.1, NumPy 2.4.3, Matplotlib 3.10.9,
PyQt5 5.15.11, PyQt5-sip 12.20.1, PyOpenGL 3.1.10, pytest 9.1.1. The existing
environment was preserved using `uv run --no-sync`; this does not assert a fresh
lockfile installation or cross-platform CI result.

## Final-source lab-slice benchmarks

The available AIND export has 469,725,567 source rows and 705 units. These
measurements read rows `[100000000, 105000000)` without modifying the source.
The bounded evidence yields **48,209 canonical pairs**, **401 bins**, and a
**154,654,472-byte** raw histogram. Measurements used one counting worker, serial
variants and uncontrolled OS page caches, without concurrent owner tests.

| Work | Rows | Batch rows | Counting seconds | Peak process RSS |
| --- | ---: | ---: | ---: | ---: |
| NumPy raw | 5,000,000 | 100,000 | 18.489 | cumulative, see JSON |
| Native raw | 5,000,000 | 100,000 | 4.207 | cumulative, see JSON |
| Native raw | 5,000,000 | 32,768 | 5.187 | cumulative, see JSON |
| Raw plus original-unit deduplication | 500,000 | 100,000 | 0.981 | 392.7 MiB |
| Raw plus original-unit deduplication | 5,000,000 | 100,000 | 8.552 | 478.3 MiB |

All raw counts match across both backends, both batch sizes and the actual
preparation counting/filtering pipeline. Both pipeline runs complete without
unavailable units under the 512 MiB working-memory setting. RSS includes Python,
imports, mappings and allocator retention and is distinct from the admitted
working-memory estimate. No full-source build, cold-cache speed, GUI latency or
linear full-recording duration is inferred from these slice timings.

Reproducible scripts: `tools/benchmark_correlograms.py` and
`tools/benchmark_correlogram_pipeline.py`. Invoke with `--package` pointing to the
verified bounded evidence, `--source` to the readonly original export, and a fresh
`--output` JSON path. Both default to source row 100,000,000 and cap each measured
slice at five million rows. The raw script defaults to 500,000 rows; pass
`--rows 500000 5000000 --batches 100000 32768` for this comparison. The pipeline
script defaults to 500,000 rows; repeat with `--rows 5000000` after it completes.

Reports with source-slice hashes, source stats, code hashes, configuration and
memory/timing definitions:

- [Raw counting](../wave2-final-counting.json)
- [500k pipeline](../wave2-final-pipeline-500000.json)
- [5M pipeline](../wave2-final-pipeline-5000000.json)

## Acceptance boundary

The requested PR implementation includes combined similarity, responsive
stability navigation, optional prepared and background exact correlograms, and
one-previous-round exact parent restoration, with explicit storage/work budgets.
Missing full evidence never means zero; scientific assignments and exports do
not acquire diagnostic spike deduplication.

The PDF's exact 1,026-hour examples and the newer 5.24-billion-spike recording
are unavailable locally. Converted clock/exposure provenance remains unverified;
the available export supplies engineering evidence, not biological replication.
Legacy outputs have no automatic ancestry backfill. Deeper ancestry and arbitrary
bounded lasso splits remain outside scope. The PR remains draft for focused user
testing; this work does not merge or release it.
