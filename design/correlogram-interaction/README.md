# Correlogram interaction latency and buffer lifetime

Application source: `f902b252d0d4d0addd42431fe41c72bb5aa07606`.
Baseline: `0e1fc578` before these rendering changes. This work addresses the
remaining measured local bottleneck: scientific queries were fast, but drawing
and repeated vertex-buffer allocations delayed interaction and grew memory.

## What changed

- Centered cells now assemble one normalized triangle upload. Static x coordinates
  and subplot indices reuse one layout entry, rather than expanding physical
  bounds and colors through the generic batch accumulator for every vertex.
- Row colors are computed once per row. Full-data collection constructs the
  rational grid once per matrix, rather than once per cell.
- Duplicate full receipts skip a redundant draw only when the generation,
  selected IDs, authenticated evidence keys and artifact epochs match immutable
  full data already uploaded by the view. Status text still updates. Missing,
  mutable, unverified or changed-generation data cannot take this shortcut.
- A sampled chance line or legacy histogram is explicitly cleared when its batch
  becomes empty. Previously a full-data frame could retain the last sampled
  chance line because an empty batch skipped updating the old visual.
- Internally allocated OpenGL attribute buffers now own their CPU data and reuse
  one high-water capacity. Shrinking changes the logical prefix, not its storage.
  Growth queues only previously activated owned buffers for deletion when the
  attribute next activates in the render context. Unactivated replacements need
  no GL deletion. Explicit caller-supplied buffers remain borrowed.

No counting, binning, exclusion, membership or export semantics change. Buffer
capacity is retained at the largest size seen by that attribute; this is not a
hard process-memory cap. No GPU compute backend or renderer migration is added.

## Actual input and measurement boundary

The probe uses a disposable copy of `/tmp/phy-dec2-query-final-20m`, the prepared
Carl AIND engineering slice from the earlier CPU work: 20 million copied original
spikes, 705 units, 48,209 canonical primitive pairs and 501 bins at 0.2 ms.
Recording exposure metadata is synthetic engineering metadata; this is not B01.
The retained sampled provider uses 9,924 bounded rows and 28 observation windows.
Original sorting files and existing curation packages are not modified.

`tools/benchmark_correlogram_interaction.py` uses a real `BoundedSession`, service,
background workers, sampled provider, GUI and focused native canvas. Three rounds
of D, Shift+D, D, Shift+D give 12 transitions for each covered selection. The
endpoint is `frameSwapped` with the latest generation's full transformed data.
Counts and drawn normalized values are checked against independently requested
exact engine results after timing. This is native Mesa/Xvfb frame completion,
not physical monitor presentation or Carl's workstation latency.

Runs are sequential fresh processes, with warm prepared evidence and uncontrolled
OS cache/host load. Rendering is at 1280×806 canvas pixels. Raw ACG mode exercises
both auto and cross corrections. First selection, cold catalog loading, checks
and profiling are outside the timed transitions. The probe profiles a separate
warm draw after each selection's timed transitions. It forbids full-source and
timestamp sweeps; ordinary bounded sampled-window reads remain part of the GUI.

## Observed latency

| Selection | Before median / p95 | Final median / p95 | First-correct-frame redraws |
| --- | ---: | ---: | ---: |
| 16 units / 136 unique cells | 534 / 560 ms | 173 / 192 ms | 2 before and after |
| 32 units / 528 unique cells | 2,054 / 2,182 ms | 521 / 547 ms | 2 before and after |

The final verified run reduces median latency by about 68% and 75%, respectively.
A preceding run of the same final application measured 158 / 169 ms at 16 units
and 529 / 543 ms at 32 units. This variation and the small 12-transition samples
preclude a universal latency or percentile guarantee. The two redraws are the
sampled frame followed by the verified full frame; the benchmark does not claim
to have removed those required transitions.

[Before](before.json), [final verified run](after.json), and
[second final-source run](after-first.json) preserve per-transition measurements,
selection IDs, scientific fingerprints and source pins. [Readable profiles](profile-before-16.txt)
show the old per-vertex allocation/normalization cost; [the updated profile](profile-after-16.txt)
records the final code. The baseline profile also reconstructs the grid once per
cell and repeats RGB/HSV work for each cross cell; both now scale by matrix/row.

## Memory and cancellation stress

The first stress run after bulk geometry but before buffer reuse exposed a real
legacy backend leak: replacing an internally allocated VBO abandoned its live GL
allocation. PSS rose from 4,340.6 MiB to 7,100.3 MiB over 12 repeated cycles.
[That intermediate run](before-buffer-reuse.json) retains the full sequence; its
elapsed timings are not the final result.

With reuse, the verified run's post-cycle PSS settles at about **824 MiB**, flat
from cycle four through cycle twelve. The preceding final-source run settles at
855 MiB. These are Linux process PSS samples after collection, not continuous
aggregate GPU or peak-memory guarantees. The verified process's `/usr/bin/time`
peak RSS is recorded in the validation receipt.

Each stress run performs 48 native shortcut toggles, 12 merges, 12 amplitude
splits and 24 snapshot restores. The demand I/O lease is deliberately held while
missing split requests are submitted, then those requests are cancelled and
replaced with the covered selection before release. This exercises cancellation,
latest-job queues and late delivery without an uncancelled full split scan.
Final memberships, exact counts, generation and restored pixels match; no
full-source or timestamp sweep is attempted. Queues are empty at the sampled
post-drain checks. Existing one-job-per-worker and two-lane delivery caps remain.
This does not measure uncancelled missing-cell throughput on a full recording.

## Visual and scientific equivalence

The GPU frame probe comparing old and new **full-only** drawing finds zero
changed RGBA bytes at 16 and 32 units: [pixel receipts](pixels.json). Literal
rectangle-oracle tests cover clipped fractional bins, layout reuse/invalidation,
normalized positions and immutable count inputs. After the stress sequence,
the restored frame's hash equals its original 16-unit full frame exactly.

The earlier end-to-end screenshot hashes intentionally differ: those old frames
could contain stale sampled chance lines. A focused regression now verifies
that both the sampled line and any obsolete legacy histogram disappear on full
replacement. The full-only comparison isolates unchanged bar/label rendering
from that corrected overlay behavior.

## Validation and reproduction

[Validation receipts](validation.json) record a normally exiting exact-source
`make test-full` run on `f902b252`: **2,203 passed / 31 skipped** (767 core and
1,436 application tests), including lint and formatting. Documentation checks
and source/native-wheel builds pass. The additional native suite passes **79
tests / one legacy benchmark skip**, including a real GL handle reuse/retirement
test. Native validation uses the owned window-manager-free Xvfb display and its
existing focus helper; no cross-platform or fresh-install claim is made. Native checks cover
owned-buffer reuse, shrinking, context-time retirement on growth, borrowed-buffer
isolation, all plotting visuals, shortcut focus/scope, view state and delivery.
The shortcut fixture also waits for its pending docking callback before taking
native keyboard focus, avoiding a startup surface-recreation race.

Run the probe separately from tests or other benchmarks, using a fresh report
path and the owned native display:

```bash
DISPLAY=:1 QT_QPA_PLATFORM=xcb QT_OPENGL=software LIBGL_ALWAYS_SOFTWARE=1 \
  QTWEBENGINE_DISABLE_SANDBOX=1 uv run --no-sync python \
  tools/benchmark_correlogram_interaction.py /tmp/phy-dec2-query-final-20m \
  /tmp/new-interaction-report.json --stress
```

The package path must refer to a prepared disposable engineering fixture. The
probe makes its own copy before opening curation. It uses no new dependency or
background service. Full B01, real hardware presentation latency and cross-platform
acceptance remain outside this local result. The PR remains draft.
