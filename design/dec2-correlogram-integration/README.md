# December 2 correlogram integration

Carl wants consistent, readable correlograms and immediate D/Shift+D interaction.
Prepared histograms previously lost their fast path under exclusion, and sampled
and full counting used different bin geometry. This implementation addresses both
on the CPU; it adds no GPU dependency or renderer migration.

Application revision: `5d7b942197fd24898b8cbdd1f423bf611410a903`.
The benchmark/redraw harness is in `ff577825`; subsequent report/harness-only
commits do not change the application. This follows the
[audited architectural plan](../carl-dec2-architecture-plan.md).

## Behavior and limits

- New preparation counts raw, deduplicated ACG and compact near-zero products in
  the existing traversal, using native CPU or NumPy. The private native state
  validates all output buffers and checks touched counters before incrementing.
- Covered raw cells project default inclusive ±0.3 ms exclusion by subtracting
  immutable prepared corrections. Compatible original-unit dedup ACGs use their
  certified spacing proof. A correction at one radius is not reused for a
  different radius. Missing evidence is never interpreted as zero.
- New preparation defaults to centered 0.2 ms bins. Sampled counting and its
  finite-window baseline now use the same integer-lag geometry. Existing 0.25 ms
  attachments stay usable; ambiguous saved settings retain sampling and offer
  **Use prepared grid** rather than silently launching a full-source scan.
- Display-only lattice weights compensate for unequal integer sample spacing.
  Stored/exported counts stay int64. Sampled histograms stay visible at 100%
  brightness until verified full histograms replace them at 95%; the latter is
  configurable. Scope labels and shaded exclusion zones are removed from cells;
  unit/proposition annotations and status explanations remain.
- Merged raw ACGs accumulate one constituent at a time, stopping immediately on
  missing coverage. Immutable catalog snapshots are decoded once per artifact
  epoch; warm checks pin inode, size, mtime and ctime. New grid preference hints
  avoid parsing the catalog during view initialization; workers authenticate the
  complete catalog and check the hint before delivering counts.
- Missing cells share input sweeps. Disjoint indexed root cohorts can publish
  independently after all their roots authenticate to EOF. Connected matrices
  still finish together; per-cell recording scans are not introduced. Source
  fallback stays one union sweep. Optional timestamp-store opening failures may
  use independently authenticated original data; failures after timestamp
  consumption never restart or bless partially counted results.
- Demand feeds derive from the aggregate budget. Regression coverage admits
  32 units / 528 cells with the default 512 MiB envelope. This is admission
  evidence, not a full-recording latency guarantee. Bounded latest-result maps,
  generation barriers, lane precedence and a 40 ms notification timer prevent
  stale results and unbounded GUI event accumulation.

Old attachments without corrections retain their raw/dedup capabilities. They
cannot generally answer excluded raw queries without new counting. Unsupported
prepared policies report their limitation while retaining sampled evidence;
explicit custom grids may request exact demand work. Attachments are immutable:
upgrading their products requires a fresh prepared package.

## Measurements on actual Carl data

[Preparation evidence](preparation.json) retains source/native-binary pins, input
hashes/signatures, plans, counters and semantic hashes. Inputs are contiguous
copied Carl AIND rows 100,000,000–120,000,000: 20 million spikes, 705 units and
48,209 canonical pairs. Timestamps, amplitudes and assignments are retained;
exposure metadata is synthetic engineering metadata. Original sortings were not
written. These are one serial fresh-process run per variant, uncontrolled OS
cache, a 4 GiB allocation setting and 4 GiB scratch setting. The boundary is
`PreparationContext`, excluding final publication and authentication of the
original full recording.

| Grid | Workers | Decisions | Counting | Combined |
| --- | ---: | ---: | ---: | ---: |
| 0.25 ms / 401 bins | 4 | 9.65 s | 6.77 s | 16.44 s |
| 0.2 ms / 501 bins | 1 | 20.50 s | 17.97 s | 38.50 s |
| 0.2 ms / 501 bins | 2 | 12.57 s | 10.40 s | 23.00 s |
| 0.2 ms / 501 bins | 4 | 9.47 s | 7.35 s | 16.85 s |

The retained integrated CPU 0.25 ms four-worker result was 6.59 s counting /
16.24 s combined. The correction-enabled 0.25 ms run has identical raw, dedup and
RP semantic hashes; the small time difference is not a controlled overhead
estimate. On the new 0.2 ms grid, raw, dedup, correction and RP products match
exactly at 1/2/4 workers. Counting uses 200 fused kernel calls at four workers.

[Query and native redraw evidence](queries.json) uses a covered 16-unit clique:
136 unique cells / a displayed 16×16 matrix. Five rounds cover all four exclusion
switch combinations with both raw and dedup ACG modes. After the first round,
query median/p95/maximum is **7.66 / 8.72 / 8.75 ms**. First prepared query is
18.15 ms after a separately measured 1.59 s cold catalog authentication. Supported
toggles perform **zero spike-input reads and zero catalog rereads**. The catalog
retains 47,304,761 bytes and selected scientific evidence 614,656 bytes; no
policy-specific derived cache is needed for these queries.

Under native OpenGL on the owned Xvfb display with Mesa software rendering,
a complete matrix plot, Qt event processing and framebuffer readback takes
366.63 ms initially and **233.97–247.89 ms** for five warm redraws. These drawing
measurements are separate from query timing; they are not an end-to-end keyboard
latency distribution on Carl's workstation. A fresh exact-source standalone CLI
attachment was also built for the query experiment.

[Separate resource profiling](resources.json) samples Linux aggregate parent/worker
PSS and temporary-file sizes at a nominal 100 ms interval. Across 169 samples,
observed peak PSS was **1,171,523,584 bytes (1.09 GiB)** and logical scratch
**794,481,823 bytes (0.740 GiB)**; allocated scratch peaked at 794,505,216 bytes.
These are sampled lower bounds, not instantaneous or portable memory guarantees.
The model admitted 3,240,447,260 bytes against the 4 GiB allocation setting and
796,754,384 bytes of temporary space. Four ranges were in flight; transport
queues are capped at one frame per direction. Profiling adds overhead, so its
17.81 s elapsed result is excluded from the timing comparison. Scientific hashes
match the uninstrumented four-worker run exactly.

[Sampled-provider and preference-hint probes](sampled.json) use the actual retained
engineering package: 9,924 bounded rows, 316 selected rows and 28 observation
windows. Sampled counting plus normalized chance calculation takes 12.41 ms median,
12.77 ms p95 and 13.58 ms maximum over 20 calls. This small retained subset is not
representative of B01's full sampled evidence. The new startup preference hint
reads no catalog and takes at most 0.164 ms over five calls. The standalone
[probe](sampled_probe.py) preserves the exact local inputs and command.

## Validation and independent audit

The GPT-6.1 Sol high audit independently checked lattice/correction counting
across 20 rate/grid combinations. It found two memory/performance issues, fixed
by streamed merge composition and pinned catalog reuse, then found an optional
snapshot fallback regression. The final narrow review of `5d7b9421` reports that
the fallback correction addresses its remaining blocker. This does not replace
repository gates or Carl's full-workflow acceptance.

The native-GUI shortcut flake is resolved in a
[test-only follow-up](shortcut-followup.json), revision `5b25b683`. Event tracing
showed that the synthetic click left keyboard focus on the owning GUI even
though the canvas was active. The native shortcut guard correctly declined that
unfocused key. The test now waits for actual canvas keyboard focus, matching the
existing full-controller test. It also checks each typed key separately so two
accidental toggles cannot cancel out and hide a shortcut-scope bug.

The corrected combined group passes **18/18 on native OpenGL and 18/18 on the
headless widget backend**; the two shortcut cases also pass in reversed native
order. Real server-side XTest mouse clicks establish native canvas focus without
an activation override in both default D and custom X cases. This confirms the
synthetic-input precondition was the problem in this local investigation. The
owned Xvfb display still needs the root-window focus helper because it has no
window manager. Application production files are byte-identical to the full-gate
revision; the follow-up runs focused tests, lint and formatting, and does not
claim another full-suite run.

[Validation receipts](validation.json) record the final gates and their exact
scope. `make test-full` on `0cdf5f77` exits normally with **2,193 passed / 30
skipped**: 762 core and 1,431 application tests. It includes lint and formatting.
Documentation checks and source/native-wheel builds pass. A compiler-free wheel
built from the final source distribution contains no native library and passes
**62 tests / 51 native-only skips**, importing application modules from the wheel
and test support separately. The preserved Python 3.12 environment uses NumPy
2.4.3 and PyQt5-sip 12.20.1; this is not a fresh-install or cross-platform claim.
 Focused tests cover cutoff/cutoff+1, common/fractional grids, empty lattice
bins, folded center, reversed and merged cells, all exclusion switches, native /
NumPy equality, correction overflow, immutable counts, old schemas and grids,
metadata tampering, aggregate admission, disjoint cohort reads, late delivery,
UI migration, brightness and source fallback.

## Coherent upgrade and acceptance recipe

Keep existing curation packages intact. From the updated checkout and its
supported development environment, prepare a **new output directory** using
Carl's usual source, duration/valid-interval options and timestamp-store choices:

```bash
uv run phy prepare-large /data/full/params.py /data/new-bounded \
  --rp-summaries --correlogram-summaries \
  --summary-store /data/new-timestamps --store-timestamps
uv run phy template-gui /data/new-bounded/params.py
```

Worker and resource options remain automatic unless explicitly overridden. An
existing package with no correlogram attachment can instead run
`uv run phy build-correlogram-summaries /data/bounded`. The builder refuses to
overwrite an existing attachment. Saved curation should continue through the
existing reviewed replay/history workflow, not by deleting its package.

Check a normal 16-unit selection, D/Shift+D, raw/dedup ACGs, merge/split/undo,
save/reopen and parent restoration. Covered toggles should remain immediate;
missing/split/merged-dedup evidence may still require demand counting. Record
full preparation wall time, process memory, scratch use and the pending/unavailable
status in any slow case. Exact B01_1171 data and the full historical catalogs are
not local, so their runtime and 16 GiB fit remain lab acceptance requirements.
The PR stays draft; no merge or release belongs to this work.

## Reproducing the retained probes

Run timing variants sequentially and separately from tests or profiling:

```bash
uv run --no-sync python tools/benchmark_preparation.py run \
  --fixture /tmp/phy-carl-dec1-benchmark-20m --workers 4 \
  --output /tmp/new-preparation-report.json
uv run --no-sync python tools/benchmark_preparation.py run \
  --fixture /tmp/phy-carl-dec1-benchmark-20m --workers 4 --sample-usage \
  --output /tmp/new-resource-report.json
DISPLAY=:1 QT_QPA_PLATFORM=xcb QT_OPENGL=software LIBGL_ALWAYS_SOFTWARE=1 \
  QTWEBENGINE_DISABLE_SANDBOX=1 uv run --no-sync python \
  tools/benchmark_correlogram_queries.py /tmp/phy-dec2-query-final-20m \
  /tmp/new-query-report.json --native-render
uv run --no-sync python design/dec2-correlogram-integration/sampled_probe.py
```

The native-render command expects the owned Xvfb display described above. Query
benchmark output paths must be fresh. The sampled probe reproduces this report's
local engineering fixture and overwrites only its sampled evidence JSON.

## Subsequent interaction optimization

The later [interaction and buffer-lifetime work](../correlogram-interaction/README.md)
measures complete native key-to-frame latency, improves drawing, clears stale
sampled overlays and fixes repeated VBO allocation growth. It supersedes the
redraw baseline above; the earlier counting/query evidence remains historical.
