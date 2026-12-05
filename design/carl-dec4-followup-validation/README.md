# Carl's 4 December follow-up: implementation and validation

Runtime implementation ends at `3a467f87`. This addresses Carl's four-page
follow-up on `44fc19dd` and his attached rate-line patch. File hashes, exact
source pins, environment and check results are recorded alongside this report.

## Resulting behavior

- Narrower prepared windows crop inward at complete **stored** bin boundaries,
  without new pair counting. Odd coarser bins retain the same effective edge.
  At 30 kHz, a 50 ms request on the 0.2 ms store ends at lag 746 instead of 750,
  including with 0.6, 1 and 1.4 ms display bins. The view reports the effective
  window and retains the requested width across reopening. Sampled fallback,
  authenticated lookup and display weighting use one consistent effective grid.
- Rate references draw over the bars as a single antialiased line, with a saved
  screen-width setting (default 2 pixels). Histogram peaks alone set the scale;
  off-scale rates appear at the top in light grey. Empty histograms use a finite
  fixed scale. This follows Carl's patch with setting and lifecycle refinements.
- Full off-diagonal CCGs are white; sampled CCGs blend white toward pale blue.
  Diagonal ACGs retain their unit colors. Tint updates do not rebuild geometry.
- A pending replacement retains the complete old frame, labels, grid and scope.
  Resize respects those displayed labels; stale-cell transfer clicks are blocked.
  Data/annotation failures preserve that safe state. A complete replacement is
  uploaded on the GUI thread without yielding between its associated updates.
- Built-in template similarity uses a cancellable background worker and compact
  template sets keyed by authoritative live membership. Ordinary selections
  publish to views without waiting for ranking. Candidate rows reuse current
  built-in table metrics; plugins retain their original GUI-thread contracts.
  Explicit merge staging and compound ranked navigation settle required results
  before capturing parents/history. Closing joins the cancelled worker.

Generic persistent caches remain disabled for bounded evidence. Retired
memberships are pruned; retained template-index data is capped at 32 MiB, with
separate dictionary/workspace overhead. There is one active and one replaceable
pending request. Rankings preserve the existing top-100 discovery union,
singleton ordering, score/tie rules and original bounded evidence semantics.

No store rebuild or counting-engine change is needed. Incompatible bin changes
retain the existing explicit exact-computation path; partial stored bins are
never presented as exact evidence for a new grid.

## Accepted checks

- `make test-full`: **2,460 passed, 32 skipped** (775 core, 1,685 application).
  Its included lint and formatting gates passed.
- Native Linux XCB/software-OpenGL checks: **47 passed, no skips**. Rendered pixels
  verify width at zoom 1/8, a wider configured line, off-scale grey, and an
  unchanged pending frame. Lifecycle, exclusion and similarity checks also run.
- Published documentation and source/native-wheel builds passed. The wheel's
  display, projection and similarity modules match the final source exactly.
- GPT-6.1 Sol high reviews covered crop arithmetic, complete-frame boundaries,
  worker ownership, plugin behavior, GUI publication and curation/history safety.

The first broad gate caught late empty selections reaching a closed GUI and a
restored-parent remerge classification regression. Both received fixes and
regression coverage, then passed the complete final gate with original integrity
assertions. A further crop review tightened the edge allowance from one target
bin to one stored bin; the final gate includes that correction.

Evidence validity: `source-pins.json` covers runtime/test/native and benchmark
tool contents. These exact hashes remained unchanged across accepted checks and
final measurements. Later report-only commits retain that evidence only while
the pinned contents and environment remain equal. Probe sources are retained
verbatim in `probes/`, with hashes in `validation.json`.

CI follow-up: macOS 3.11/3.12 reached the graphical split test with an eligible
preview/action but did not deliver the `K` shortcut. A test-only follow-up now
waits for deferred docking, verifies window/canvas focus for both Qt canvas
backends, and asserts the action's `triggered` signal. All original semantic,
history and replay assertions remain unchanged. The complete nine-test file
passes both headless and native XCB locally; lint and formatting pass.
`ci-portability.json` pins this sole test-file exception to the historical full
gate and proves AST equivalence after removing those readiness preconditions.
Every other runtime/test/native/tool pin remains identical, so the numerical,
build and benchmark evidence above is retained under that explicit contract.

## Performance and limits

Measurements ran sequentially after tests on an i9-14900K. OS cache state and
external host load were uncontrolled. "Cold" ranking means an empty membership
cache, not cold physical storage. These are engineering-copy/scaling results,
not acceptance of Carl's full B01 recording.

| Probe | Observation |
| --- | --- |
| Actual Carl 20M spikes / 705 units, 13 seeds | Baseline 3.727 s; cold 202 ms; warm 1.83 ms |
| Synthetic 23.7M spikes / 1,055 units, 13 seeds | Baseline 2.042 s; cold 74.7 ms; warm approximately 5 ms |
| Membership scans, synthetic 13 seeds | 21,801 baseline; 1,055 cold; zero warm |
| Actual small bounded GUI, 632 units / 9,959 spikes | 13-unit view dispatch 16–20 ms; row publication 2–5 ms |
| Synthetic native GUI, 1,055 units / 1,055 spikes | 752 candidate rows; publication 21–24 ms; longest heartbeat gap 51 ms |
| Prepared 16 units / 136 products | Warm worker-query median 11.7 ms |
| Prepared 32 units / 528 products | Warm worker-query median 41.7 ms |
| Native D/Shift+D key to correct frame | Median 137 ms at 16 units; 391 ms at 32 units |
| 36 cropped-grid/policy queries on actual prepared products | All exact projection comparisons passed; zero spike-input reads |

Baseline/cold/warm ranking hashes match exactly on both large rank probes.
Their cached **index arrays**, excluding Python/workspace overhead, occupy
12,024 bytes (synthetic) and 5,640 bytes (20M copy). The large-spike rank probes
do not measure GUI publication; the GUI probes intentionally isolate that work
and do not time scientific plot rendering. Compound navigation remains
synchronous where final selection is required for atomic history.

The fixed-width overlay has a modest redraw cost on software GL. An additional
same-host comparison injected only the old `44fc19dd` view into the final query
probe: subsequent complete redraw medians were 67.5 → 77.2 ms (16x16) and
252.0 → 270.5 ms (32x32). Worker query times were effectively unchanged. Rendering
includes plotting, Qt events and framebuffer readback; it is separate from the
key-to-frame endpoint and is not physical monitor or hardware-GPU latency.
The injected source revision/hash and scope are recorded in the baseline files.

The native interaction stress covers real merge/split/undo and rapid requests,
checking current exact counts and worker shutdown. Original fixture array hashes
remained unchanged. Preparation here created a disposable benchmark attachment;
Carl's existing attachment needs no re-preparation. Full B01 responsiveness and
biological/curation acceptance still need Carl's machine.

## Reproduction

Use the retained `uv run --no-sync` environment recipe and run from the repo root.
`tools/benchmark_similarity.py` accepts `--package` for a read-only source copy;
without it, it constructs the deterministic 23.7M scaling case.
`tools/benchmark_correlogram_queries.py` and
`tools/benchmark_correlogram_interaction.py` accept an existing copied prepared
package and a fresh output path; use Xvfb/XCB with `LIBGL_ALWAYS_SOFTWARE=1` for
the reported rendering conditions.

For the one-off probes, copy `source-pins.json` to
`/tmp/phy-followup-source-pins.json`. `probe_gui.py` takes a bounded package and
fresh JSON path; `probe_gui_synthetic.py` accepts `synthetic` instead of a package.
`probe_crop.py` takes a prepared package and fresh JSON path. The display baseline
probe accepts the same arguments as `benchmark_correlogram_queries.py` and reads
the old view through `git show`, without changing the checkout. The GUI probes
copy their inputs before opening a controller and verify input hashes afterward.
