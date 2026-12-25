# Curating long recordings

Phy's long-recording workflow prepares a bounded evidence dataset for interactive
review, then replays supported curation actions against the complete local
sorting. Preparation reads source arrays in batches; it does not load the full
sorting into the GUI. The source dataset is retained unchanged, and replay
writes a separate output dataset.

This workflow supports a single monotonic event axis. Existing sources without
an explicit time-base declaration use `acquisition_samples`, the legacy
fixed-rate sample-coordinate contract. Sources with `time_base` may instead
declare `elapsed_ticks`: nonnegative integer elapsed-time coordinates with a
declared `ticks_per_second`. In either case, `num_samples` is the exclusive
upper bound of the canonical coordinate axis, and `valid_intervals` are
half-open `[start, end)` intervals on that same axis. For elapsed ticks,
`num_samples` is a tick bound, not a physical frame count. Explicit elapsed
sources must provide authoritative valid intervals; Phy cannot infer
acquisition gaps or filler from periods with no spikes. Multi-segment recordings
are not supported.

The `time_base` declaration is a dictionary such as
`{'kind': 'elapsed_ticks', 'ticks_per_second': 30000.0}` in `params.py` (or
`recording.time_base` in the waveform manifest). For this workflow,
`ticks_per_second`, `sample_rate`, and the physical waveform sample rate must
be equal. Unequal event and waveform rates need separate waveform-axis support.
A source containing `timestamps.json` must declare its coordinate contract
explicitly; Phy does not parse that file to guess a conversion. Elapsed ticks
cannot index raw voltage, so an elapsed source with a real `dat_path` is not
supported. Stored waveforms can be used without raw data.

For explicit elapsed exports, the waveform manifest must declare
`recording.sample_index_coordinates` and
`recording.window_bounds_coordinates` as `elapsed_ticks` when those sidecars are
present. The waveform-aligned `sample_index[w]` must equal
`spike_times[subset_spikes[w]]`; it is neither a source row ID nor a raw frame
offset. The manifest's `sample_index_coordinates` and
`window_bounds_coordinates` must each equal the declared `time_base.kind`.
Producer window bounds describe canonical elapsed coordinates and must not
cross unsupported gaps. The 512 MiB output cap applies to package bytes, not
process RSS; waveform source, retained, and omitted counts are reported in the
CLI and manifest.

The screenshots below show the bounded GUI views using a deterministic
synthetic eight-hour sorting. These captures document the interface before
the latest Unit Stability display refinements; their unit cap and legend are
historical. The overview plots full-duration rates and
available source means; gray marks the synthetic acquisition gap and cyan marks
the retained evidence windows. The evidence view places windowed amplitudes at
top left, sampled ISI at top right, sampled correlograms at middle right, and
features below. They illustrate the interface and its sampling context; they
are not biological data or scientific examples.

![Full-duration Unit Stability with a synthetic acquisition gap](images/long-recording-overview.png)

![Windowed source amplitudes, features, sampled ISI and correlogram](images/long-recording-evidence.png)

Recreate these images from source with Qt's X11 platform and software OpenGL
(the script writes a temporary synthetic source and bounded package):

```bash
QT_QPA_PLATFORM=xcb LIBGL_ALWAYS_SOFTWARE=1 \
  xvfb-run -a -s '-screen 0 2400x1600x24 +extension GLX' \
  uv run python tools/capture_long_recording_views.py
```

### Refractory-period contamination

Unit Stability's fourth panel estimates contamination for the current selected
units. It uses original integer ticks and raw source amplitudes, including spikes
outside the sampled evidence windows. After a merge, source-amplitude split,
parent restoration, Undo/Redo or reopening, it follows the current membership.
Removing a merge candidate affects the selection used by the subsequent merge.
Diagnostic duplicate removal changes neither sorting assignments nor exports.

The RP calculation matches the [phytastic reference](https://github.com/goatsofnaxos/phytastic/tree/992b2588729a5f1e4f16bd745f8cf5db6b1866a3/reference/rp-contamination):
remove spikes within 0.3 ms by descending absolute source amplitude (earlier
spikes win ties), then count every later pair with 0.3 ms < interval ≤ 1 ms.
Pairs belong to the earlier spike's bin. Deduplication uses complete chained
components across input boundaries. Signed amplitudes remain the input to
source-amplitude membership splits. Nonfinite or missing scores are unavailable.

The scientific grid is always 30-minute bins, with centered six-hour windows
every hour and a dashed 10% guide. Display-bin controls do not change it. Periods
use Python sample rounding; the final padded bin can add a center beyond the
recording end. Exposure comes from declared recording duration and valid
intervals; gaps reduce recorded time without resetting spike-pair counting.
Ordinary datasets need authoritative `num_samples` and compatible clock/exposure
metadata; the last spike does not establish recording duration.

Windows with fewer than 1,000 spikes after deduplication have no estimate. Low
violation counts are uncertain, adjacent windows overlap, and changing unit
activity within a window affects interpretation. A value of 100% is estimator
saturation, not certainty that every spike is a contaminant. The panel makes no
automatic clean/contaminated classification.

Only displayed selected units request work while the panel is enabled and
visible. Pending, unavailable or failed RP work leaves the other evidence panels
usable. Unless optional prepared RP artifacts are available (below), original
source files must remain available and unchanged. Full content
authentication and scanning run in a background worker and may take seconds or
longer for large recordings. A bounded 256 MiB in-memory original-unit tick cache
accelerates repeated merges and splits; larger or evicted memberships use the
verified full-source fallback. Completed curves have a separate bounded cache.
Caches are disposable and are rebuilt after reopening the view. Computation
reports unavailable if an exact unresolved duplicate component exceeds its
memory budget; no approximate curve is substituted.

#### Jitter-adjusted contamination

In the Unit Stability menu choose **Plot RP contamination** (the default),
**Plot jitter-adjusted contamination** or **Plot RP and jitter-adjusted
contamination**. In the combined plot the solid line shows RP and the dashed
line shows jitter. The panel displays percentages. A triangle at 100% marks
a jitter index above one.

The sortable cluster column `jitter_contamination_6h_median` shows the median
as a ratio. It updates in the background after edits. Prepare RP summaries for
all original units to have the column available without reading spike rows.
An empty cell can mean a calculation is pending, the inputs are unavailable
or no window has enough expected pairs. `apply-curation` computes the column
from the final assignments and writes `_phy_jitter_contamination.json` for the next
round. You can omit the producer TSV. Keep curated metadata files unchanged
to preserve the round's lineage.

For units that fire in bursts, the jitter estimate uses the unit's own local
firing pattern to estimate chance coincidences. It counts every unordered pair
of raw spikes separated by 0.3–1 ms, including both endpoints. The denominator
is the expected count if each spike moved independently by a discrete uniform
offset within ±20 ms. The calculation uses the exact triangular distribution
of the difference between two offsets. No random draws are needed.

Durations are truncated to whole samples. At 30 kHz the cutoffs are 9, 30 and
600 samples, and pairs up to 1,230 samples apart can affect the expectation.
Each pair contributes to the earlier spike's half-hour bin. The curve divides
the sums of observed and expected counts over each six-hour window centered
on the hour, clipping at recording boundaries. Windows with fewer than 4.6
expected pairs have no estimate. The median ignores these missing windows.

An index near one means the unit has about as many short-lag pairs as expected
under jitter. Values above one can indicate double detections or artifacts.
The index can exceed one and should not be read as a fraction of foreign spikes.

### Preparing RP acceleration

Both RP capabilities are opt-in. To prepare original-unit RP summaries and a
separate row store containing exact timestamps:

```bash
phy prepare-large /data/full/params.py /data/bounded \
    --rp-summaries --summary-store /data/summary-store --store-timestamps
```

To add either capability to an existing bounded package:

```bash
phy build-rp-summaries /data/bounded
phy build-summary-store /data/bounded /data/new-summary-store --timestamps
```

`--rp-summaries` does not require a row store. It writes small original-unit
results under `.phy/refractory-summaries`, with a pinned catalog reference in
`.phy/refractory-summaries.json`. Counts use the RP calculation's fixed 30-minute
grid, independently of the configurable native summary bins. Complete duplicate
components and later partners span source batches and bin boundaries. Counters
from different original units cannot be added to calculate a merge.

The builder retains four 64-bit counters per unit per bin. Two hold RP
spike and violation counts and two hold jitter observations and integer-scaled
expectations. For 962 units and 2,052 bins the counters take about 60 MiB.
It shares acquisition exposure across units, updates only touched bins, and
serializes each unit as it completes. A shared resource planner caps effective
batch sizes against explicit memory and disk budgets. After source discovery and
authentication, preparation checks these budgets before constructing the bounded
package. The standalone builder checks before authenticating/scanning source
arrays. The algorithm allocation
budget is not a hard process-RSS limit: Python and NumPy overhead and mapped
source pages require additional memory. If an exact duplicate component cannot
fit its planned allocation, that unit may be marked unavailable while other
units are still prepared.

The disk budget defaults to 128 MiB. The CLI chooses the memory budget
automatically. Both Python API defaults are 128 MiB. For `prepare-large`, use
`--rp-summary-max-bytes` (disk) and `--rp-summary-memory-bytes` (memory). For
standalone `build-rp-summaries`, use `--max-bytes` and `--memory-bytes`:

```bash
phy build-rp-summaries /data/bounded --max-bytes 134217728 --memory-bytes 134217728
```

`--timestamps` adds exact integer offsets relative to the actual native bin
starts. The smallest unsigned integer width that fits every bin span is used;
signed source amplitudes retain their original dtype, including float64 precision.
For 30 kHz and 30-minute bins, offsets need four bytes per spike: 6.75 billion
spikes add 27 GB (decimal), before catalog overhead. Other fields and wider bins
change the total; store estimates and byte-budget checks include the offsets.
Existing stores without timestamps remain readable by rate/amplitude summaries
and retain the RP source fallback.

RP uses original-unit summaries first, then timestamp rows for originals, merges
and supported amplitude-threshold histories, including nested edits, parent
restoration and undo/redo. Membership filters run before diagnostic deduplication.
Timestamp queries stream only the selected original ancestors, with bounded
chronological merging rather than a recording-sized concatenation and sort.
Template-based predicates require the original source. With source unavailable,
such requests report unavailable; timestamp rows do not imply template support.

**Offline results describe the authenticated prepared snapshot**, including its
source identity, assignment revision, scientific algorithm, sample rate,
duration, valid intervals and grids. They do not certify the current contents of
the original files. Supported requests do not open, stat or hash those files.
Prepared unit payloads are verified before derived results are published;
corruption or missing capabilities retains the authenticated original-source
fallback. Changed references or row-file signatures invalidate timestamp caches.
To reconnect a copied timestamp store, use `phy attach-summary-store` with its
new path. RP counters travel with the bounded package.

Timestamp query scratch uses the reader's existing 64 MiB allowance, plus
one accumulator's bounded component state. Prepared query result grids have
a separate 8 MiB limit; oversized requests report unavailable. Existing store
budgets and cancellation checks continue to apply.

Artifacts publish atomically and never overwrite an existing artifact directory.
Optional preparation failure preserves the completed bounded package; retry via
the corresponding build command. A later I/O failure also leaves a ready package
intact. Preparation and RP queries do not change saved
assignments, curation history or exports. The store-building commands still
prepare the amplitude index by default; `--rows-only` skips that separate index.

For reproducible measurements on a disposable package copy, run
`tools/benchmark_refractory.py` in separate processes for `source`,
`build-counters`, `counters`, `build-timestamps` and `timestamps`. Supply
`--output report.json`, and `--store` for the timestamp builder. The report
includes authentication bytes, timestamp query bytes, peak process memory,
first-query and repeated-query timings, result fingerprints and cancellation
latency. Use `--membership merge` or `--membership amplitude-child` in a fresh
process to include first-use source authentication for those cases; the default
`--membership all` retains the reader across cases. OS cache state is
uncontrolled; a fresh process is not a cold disk.


### Preparing full-recording correlograms

Full-recording correlogram preparation is opt-in:

```bash
phy prepare-large /data/full/params.py /data/bounded --correlogram-summaries
```

For an existing bounded package, use:

```bash
phy build-correlogram-summaries /data/bounded
```

Preparation stores raw autocorrelograms (ACGs), amplitude-deduplicated original-unit
ACGs, and raw cross-correlograms (CCGs) for a bounded candidate graph. It does not
prepare every possible pair. The default is 50 neighbors per unit, at most
100,000 pairs and a 2 GiB artifact budget. The CLI chooses working-memory and
temporary-disk budgets automatically unless you specify them.
`prepare-large` exposes `--correlogram-neighbors`, `--correlogram-max-pairs`,
`--correlogram-max-bytes` and `--correlogram-memory-bytes`; the standalone builder
uses `--neighbors`, `--max-pairs`, `--max-bytes` and `--memory-bytes`.
Without extra options, both summary-builder commands aim for **four workers** on
large recordings. The CLI uses CPU affinity and Linux cgroup v2 limits, reserves
2 GiB of allocation room per automatic worker, and uses one worker below two million
source spikes. Smaller CPU or memory allowances reduce the automatic worker count.
Explicit `--workers 1` through `--workers 32` overrides that choice.
`prepare-large` uses the same automatic policy and forwards the selected count to
enabled RP and correlogram phases. It reads the usual `spike_times.npy` header to
recognize small recordings; if that optional probe is unavailable it uses the host
resource limits. It reports the chosen workers and budgets before preparation.
The phases run sequentially; when both are requested they share preparation and
complete-chain duplicate decisions. Counts remain exact across worker counts.
Batches exceeding the comparison-work limit are automatically subdivided without
losing pairs; genuine memory, storage, overflow or indivisible-work limits still
fail explicitly. Retry optional preparation with the standalone builder; a
completed bounded package remains usable.

Preflight admits the total planned memory across the coordinator, workers,
queues and scratch, and checks temporary disk and output bytes separately. It
keeps an explicit worker count: larger counts may require a larger
`--memory-bytes` (or the corresponding `prepare-large` memory option). Read the
preflight requirement before increasing workers; 512 MiB does not fit every
multiworker graph. Automatic CLI memory is capped at one eighth of currently
available RAM, up to 8 GiB; unknown available memory or unreadable/legacy
container memory limits use a conservative 512 MiB cap. These allocation budgets are not process-RSS limits. Python builder APIs
retain their existing explicit defaults; this automatic policy applies to the CLI.

For CCG preparation with `N` source spikes, the temporary keep bitmap occupies
`ceil(N / 8)` bytes, plus bounded cache/metadata. Each worker retains one persistent
histogram of `H = (candidate pairs + units) × lag bins × 8` bytes, rather than one
histogram per task. Admission includes these histograms, result files, reduction
and scratch. `--temp-bytes` on either standalone builder, or
`--preparation-temp-bytes` on `prepare-large`, controls total temporary disk
separately from the artifact cap. By default the CLI permits up to one quarter of
free space on the output filesystem, capped at 8 GiB. This is a cap, not a
preallocation. Exact graph/source preflight and free-space checks still run before
counting and may refuse a job that cannot fit. Use representative local runs
to compare worker counts; no speedup or worker count is guaranteed.

The **Toggle full recording** action in Sampled Correlogram View enables exact
full-recording requests for the selected memberships. It starts enabled when a
prepared correlogram attachment exists; otherwise sampled mode remains the
default until explicitly enabled. Disabling it returns to sampled evidence.
The view waits for the asynchronous prepared lookup before drawing, so a covered
selection appears directly as full data. Missing pairs or edited memberships can
show sampled evidence while their full counts compute in the background. Full
off-diagonal cells are white; sampled CCGs have a pale-blue tint. Diagonal ACGs
retain their unit colors.
**Set sampled tint** adjusts the blend from 0 to 100 percent. Unit and
proposition labels remain; scope labels and the shaded exclusion zone are omitted
inside cells. The view status reports pending, unavailable and incompatible
requests, including whether missing prepared counts are being recomputed from
full timestamps or the original source. A missing prepared pair is never
interpreted as zero. While a replacement is pending, the previous complete plot
and its labels stay visible together. The status identifies it as the previous
frame, and cell-transfer clicks are disabled until the current frame appears.

New preparation and the sampled provider use centered 0.2 ms bins over ±50 ms by
default, with outward half-bin ties and inclusive integer-clock endpoints. The
view initially follows the attached grid, including older 0.25 ms attachments.
Older saved 0.25 ms defaults migrate once to the prepared grid; subsequent
deliberate custom choices survive reopening. **Use prepared grid** restores the
attached grid. Coarser bins and narrower windows reuse prepared counts when each
target integer-lag interval consists of complete stored intervals. With centered
bins, an integral width ratio alone does not establish this: at 30 kHz, changing
0.2 ms bins to 0.4 ms splits stored bins and requires one exact background
calculation, then reuses its cached result. For a narrower window, the view crops
inward to complete bins, within one stored bin of the requested edge. For example,
a requested +/-25 ms window on the 30 kHz, 0.2 ms grid ends at sample lag 746
instead of 750. The status reports the effective window and the requested width;
sampled and full cells use the same effective grid. Compatible cropping reads
existing counts without counting new pairs. Changing 0.2 ms to 1 ms over the
original +/-50 ms window is compatible. Wider windows and incompatible bins
retain the explicit exact-computation path. The standalone builder
accepts `--bin-size` and `--window-size` in seconds.

Drawing compensates for unequal sample-lattice occupancy using floating-point
copies. Stored and exported counts remain exact integers. Sampled and full cells
share geometry but have different observation scopes: sampled windows omit pairs
across gaps. Full cells use a separate flat rate reference based on complete
membership spike counts: `N_A * N_B * bin_width / valid_duration`. Merges and
splits use their current full populations; deduplicated ACGs use retained-spike
counts. Pair exclusion does not change the population counts. This conventional
off-center reference is not an exact finite-sample prediction for the folded
ACG center or a lag-dependent model of recording gaps. Counts remain unchanged.
The reference is drawn over the bars at a fixed screen width. **Set rate line
width** sets its width in pixels (default 2). Histogram peaks alone determine the
y range; a reference above that range appears at the top in light grey.

For the built-in template metric, the combined similar list is computed from
immutable bounded membership snapshots in a background worker. Small template
sets are reused while memberships are unchanged; edits and history navigation
invalidate affected entries. Newly selected plots do not wait for that list.
Custom similarity providers retain their existing GUI-thread contract.
Compound actions that must choose the next ranked unit before committing their
history wait for the worker result; ordinary cluster-list selections do not.

New preparations retain deduplicated population counts. Older CCG stores can
use authenticated refractory-period metadata; if that metadata is absent, the
full histogram appears immediately while a complete calculation obtains the
missing population once. When the necessary inputs are unavailable, the status
explains why a full histogram has no rate reference. Sampled spike counts and
histogram totals never substitute for complete population counts.

New attachments include a compact exact near-zero correction, counted in the same
traversal. With the prepared grid and default ±0.3 ms cutoff, `D` and `Shift+D`
project covered raw cells without timestamp/source scans; compatible deduplicated
ACGs have a certified zero correction. Other radii or legacy attachments lacking
corrections report their limitation while retaining sampled evidence. Explicit
custom grids can require demand computation. Rebuild into a fresh bounded package
to add these capabilities; existing attachments are immutable.

The first exact calculation for a missing or edited membership also retains raw
counts and the compact default-radius correction in a bounded shared RAM cache
and an authenticated temporary session store. Default auto/cross exclusion
switches reuse those products after RAM eviction, without rereading recording
rows. Membership changes, changed source evidence or a full session-store quota
can require another calculation. Proven disjoint memberships count
together; overlapping memberships retain exact separate accounting.

After merge/split, background prefetch requests each edited unit's ACG and CCGs
with up to 50 currently similar units. These are sparse stars, not all pairs
among the neighbors. Rapid edits retain pending active units and discard obsolete
memberships. Visible tasks, including stability and refractory-period work, get
priority at the shared recording-I/O permit. Interrupted prefetch requests retry
after visible work finishes; only complete authenticated products are retained.
Planning runs on the GUI thread, so each queued unit's neighbours are ranked on a
background thread and reused while its membership is unchanged. A changed unit is
planned once its ranking arrives; plugin similarity functions are ranked on the GUI
thread, also once per membership. Each job covers at most 256 pairs, so it can
finish, and keep its results, between interruptions.
Session storage retains admitted products until the view closes, within 512 MiB
of serialized data and 100,000 records (filesystem allocation can be larger).
A full quota or temporary filesystem pauses proactive prefetch and reports that state;
existing products remain usable.

#### Precomputing curated units

Choose **Edit → Precompute full correlograms** to prepare the current round's
active merges, splits and restores, including unsaved edits. Each unit gets a
full ACG and CCGs with its 50 most similar live units and the other live members
of its pending SLAY suggestions. Shared pairs are counted once. The command
uses the current grid and exclusion settings if the view is open. Restored
units are included even when they regain their original IDs. The dialog blocks editing
and shows the number of units complete and estimated time remaining. **Cancel**
keeps completed results. You can still select new units and compute their
correlograms online.

The command first checks which pairs are already available. On recordings
with at least 100,000 spikes and the required source files, it verifies the
source files and then counts all missing pairs in one chronological pass.
Each worker process handles a different range and reads a short overlap to
count pairs that cross its left boundary. The command uses the standalone
builder’s automatic worker, memory and temporary disk budgets. It reduces
the worker count if the histograms would exceed those budgets.

During counting, progress tracks the recording rows processed. A pair is
complete only after all ranges have contributed. Cancelling during counting
discards temporary counts. Cancelling while saving keeps each complete pair
already written to the cache. Running the command again skips those pairs.
Small recordings and packages with only indexed timestamps use the existing
batched computation when the required data are available.

Both online and precomputed full results can be reused after reopening the
same package. The disposable `.phy/correlogram-cache` stores checked counts
separately from curation, saved assignments and prepared attachments. A change
to either membership, the recording binding, grid or counting method prevents
incompatible reuse. Returning to an earlier membership can reuse its results.

The disk cache starts at 1 GiB and holds up to 200,000 records. Precomputation
can increase its quota up to 64 GiB, subject to available disk space. Filesystem
allocation can be larger than the serialized data. Older entries may be evicted
under space pressure. Removing the cache while phy is closed only means the
missing results will need to be computed again.

With an indexed timestamp store, each cell can appear after its own required
source-unit streams have authenticated and all their rows have been counted.
Other cells keep computing. Units ending at similar times can still finish
together. Original-source fallback requires its complete authenticated sweep.
A later integrity failure revokes any earlier results from that request.

Full ACGs always display raw counts. The auto/cross exclusion controls below
remove near-zero pair contributions; they do not remove spikes. Deduplicated
records remain available to analysis and export, without a separate view toggle.

Authenticated prepared cells can be read without the original source. Missing
cells and supported edits can use an attached exact-timestamp summary store;
otherwise they require the unchanged original source. Unsupported
membership predicates, missing source evidence or exceeded resource budgets
report unavailable rather than an approximate full result. Older packages do
not acquire prepared correlograms automatically; use the builder explicitly.


### Comparing clusters on a real recording

These actual Qt captures use the same converted AIND test export, selected
clusters **40, 44, and 48**, 113 summary bins, and 2100 × 1200 window size.
The elapsed clock spans 112.9 hours including declared gaps. Rate and source
amplitude are available; depth trends are unavailable. The exposure mask is
the test conversion's declaration, not independent acquisition verification.

| Before: only unit 40 displayed | After: all three selected units |
| --- | --- |
| ![Before: three selected clusters but one stability curve](images/unit-stability-comparison/before-overview.png) | ![After: selected cluster rate and amplitude overlays](images/unit-stability-comparison/after-overview.png) |

Turning off **Show amplitude** and **Show depth** expands the rate comparison:

![Rate-only comparison of units 40, 44 and 48](images/unit-stability-comparison/after-rate-only.png)

These captures predate the current Unit Stability display refinements; the
overlaid rates remain representative, while any legend or unit-display limit
visible in them is historical. The same colors and cluster IDs follow the staged
Merge candidates:

![Merge View candidates match the firing-rate curves](images/unit-stability-comparison/after-merge.png)

To capture an existing package, use a fresh output directory outside it. The
script opens a temporary copy and verifies the input file hashes are unchanged:

```bash
QT_QPA_PLATFORM=xcb LIBGL_ALWAYS_SOFTWARE=1 \
  xvfb-run -a -s '-screen 0 2400x1600x24 +extension GLX' \
  uv run python tools/capture_long_recording_views.py --comparison \
  --bounded-dir /data/recording-bounded --cluster-ids 40 44 48 \
  --dataset-label 'Recording test export' --output-dir /tmp/stability-captures
```

A separate [synthetic 500-hour example](images/unit-stability-comparison/synthetic-500h-overview.png)
exercises rate, amplitude, and depth together over 1000 bins. It is generated
test data, not Carl's 500-hour recording. Reproduce it with `--comparison
--synthetic-hours 500 --output-dir /tmp/stability-500h` instead of `--bounded-dir`
and `--cluster-ids`.

### Latest display refinements

The following captures show the current controls on Carl's earlier converted
112.9-hour test export, with units **24, 26, 27, and 32**. The camera image was
saved through Unit Stability's own screenshot action. Legends are removed and
native rate lines use the new 0.6-point default. Declared exposure remains the
conversion's test mask, not independent acquisition verification.

![Camera capture with no legend and thin rate lines](images/unit-metadata-refinements/carl-camera.png)

A separate generated 513-hour fixture displays twelve selected units with
6156 native five-minute bins. Selecting ten-minute display bins groups these
into 3078 bins by adding counts/exposure and measurement sums/counts; prepared
files remain unchanged. This is generated test data, not Carl's 500-hour export.

| Native five-minute bins | Ten-minute display bins |
| --- | --- |
| ![Twelve synthetic units at native resolution](images/unit-metadata-refinements/synthetic-513h-native.png) | ![The same units with exact display coarsening](images/unit-metadata-refinements/synthetic-513h-coarsened.png) |

Reproduce the generated stress captures with `--comparison --synthetic-hours
513 --synthetic-units 12 --summary-bin-seconds 300 --output-dir
/tmp/stability-513h`. The capture script also exercises the view's camera action
and writes `camera-rate-only.png`. Display coarsening starts at the native
prepared resolution; it never changes preparation's default bin size.

## Prepare bounded evidence

Unit Stability fits its axes to the available dock, keeping room for titles,
tick labels, and status text. The time axis is shared across visible panels:
wheel zoom anchors at the cursor, left-drag pans, right-drag zooms, and a double
click restores the home limits. Vertical navigation affects the hovered panel.
New background RP results preserve the current zoom. Navigation uses the
already loaded curves and does not request new source summaries.

Run `prepare-large` with the source `params.py` and a new output directory:

```bash
phy prepare-large /data/recording/params.py /data/recording-bounded \
  --duration 3600000 \
  --valid-intervals /data/recording/valid-intervals.npy \
  --max-spikes 2000000 \
  --max-bytes 536870912 \
  --window-seconds 30 \
  --stratum-seconds 3600 \
  --seed 0 \
  --bin-seconds 3600 \
  --batch-size 100000
```

Preparation, summary-store/index construction, and replay print throttled
per-stage progress to stderr, including processed counts, elapsed time, rate,
and ETA when a total is known. Ctrl-C cancels the operation; a partially written
sorting or index is not published. An already completed row snapshot can remain
available if subsequent index construction is cancelled.

These four CLI commands accept `--workers 1` through `--workers 32`.
`prepare-large` chooses automatically as described above; the standalone
summary-store, amplitude-index and replay commands retain a default of one worker.
For example, add `--workers 4` to those commands to try parallel file hashing, summary
accumulation, row packing, and independent per-unit index construction. Work
queues are bounded, and configured scratch budgets are shared across workers.
More workers can help large workloads on fast storage but can slow smaller
jobs or increase I/O contention; choose using a representative local run.

`--duration` is in seconds and must agree with declared acquisition metadata.
The `.npy` valid-interval file contains an integer array of shape `[W, 2]` with
ordered, nonoverlapping coordinate pairs. Without it, legacy acquisition-sample
sources treat the full declared extent as valid exposure. Explicit elapsed
sources require authoritative `valid_intervals` in metadata or supplied
explicitly through the CLI/API; there is no full-extent
default for them.

`--max-bytes` limits the bounded output package size, including its summaries and
window plan. It is not a process-memory or peak-RSS limit. The source unit IDs
must fit nonnegative `int32`; sample coordinates and full-source spike row IDs
use `int64`.

Preparation uses `--window-policy auto` by default. When validated producer
windows are available, it selects among those whole windows and preserves their
acquisition boundaries. Producer-window mode requires valid producer windows;
it does not generate rescue windows to compensate for missing or malformed
producer evidence. Without producer windows, the original shared-window planner
uses the configured window length, strata, and seed. Inspect the saved window
plan in the output package when documenting or repeating an analysis.
Windows that exceed the budget are omitted, so a high-density interval can
reduce retained evidence. Preparation does not shorten an over-budget window or
silently thin spikes inside it. The generated planner supplements its survey of
shared windows with deterministic rescue evidence for units missed by the
survey. This improves the chance of seeing rare units, but makes the evidence
selection unequal: rescue windows must not be treated as a probability sample.
The explicit `producer` policy uses only producer windows. The `auto` policy
can supplement producer windows with generated rescue evidence for units still
missing from the selected evidence, and with one-sample rescue windows for
earlier parents recorded in the parent history whose representative spike lies
outside every producer window. With the explicit `producer` policy, such a
parent stops preparation with an error naming its current unit.

Overlapping producer windows are allowed; selection uses their union while
retaining their acquisition boundaries. Preparation records exact
full-recording spike counts and rates using valid exposure. If source scalar
amplitudes or depths are available, it
also records per-bin finite-value means and availability counts. It does not
invent missing measurements or convert source values to physical units. Stored
waveforms are included only where available in the source; raw traces are not
required when stored waveform data are sufficient for the views being used.
The default spike and byte budgets remain 2,000,000 spikes and 512 MiB. Output
byte budgets describe package bytes, not resident memory. Waveform availability
can exceed the bounded output budget: preparation reports waveform counts
retained, omitted, and available in the source on the CLI, and stores the counts
in the manifest so truncation is visible.
Producer metadata tables retain their source filenames, delimiters, and column
order, including multi-column CSV files. For a new merge or split membership,
producer values and source-unit IDs are blank; imported custom fields are also
cleared. Quality labels belong to the current unit
membership: a new membership starts unreviewed until explicitly labeled.
Untouched memberships keep their labels, and label history remains in the
curation journal. Existing legacy journals keep their inherited-metadata
behavior until explicitly migrated with the bounded session's
`migrate_metadata()` API. This migration preserves label intent while adopting
membership-scoped metadata. Use the full-count, rate, amplitude-mean, and
depth-mean summaries for the measurements they explicitly cover; producer
metrics are not recomputed during merge or split.

For an already saved legacy bounded session, close the GUI and explicitly
migrate before applying its curation. Supply the original producer params if
the source has moved; this also recovers its original metadata filenames:

```python
from phy.apps.large_recording.curation import BoundedSession

session = BoundedSession('/data/recording-bounded')
try:
    session.migrate_metadata('/data/original-recording/params.py')
    session.save()
finally:
    session.close()
```

Migration publishes a new save generation and retains the older generations,
assignments, review decisions, and explicit label events. A legacy session
remains readable under its old rules until migrated. Already exported values
alone cannot reveal whether a label was inherited or explicitly assigned; keep
the original source and saved bounded journal to recover that distinction.
The same applies to metadata filenames already changed by an older export.
Conflicting JSON/table metadata is reported with the filename, field, and unit;
reconcile the input representations rather than relying on silent precedence.

Replay keeps source parameter code intact and maintains one final marked block
for its `num_samples`, `valid_intervals`, and `dat_path` overrides. Original
assignments can remain in the file because they may be used by other user
expressions; the managed block, rather than every declaration in the file, is
the stable replay override.

## Review and curate

Open the bounded output with the normal GUI command:

```bash
phy template-gui /data/recording-bounded/params.py
```

The bounded manifest explicitly selects this mode. Bounded mode has its own
configuration namespace and default view layout; it does not replace the normal
Phy layout or restore ordinary saved dock geometry. The GUI keeps full-recording
counts and rates distinct from counts in selected evidence rows. Unit Stability
shows time-binned counts/rates, available source scalar-amplitude means,
evidence windows, and acquisition gaps. Missing measurements and units without
evidence remain visible as unavailable.

Large manifests use a separate structural decoding budget: by default, at most
512 MiB and one eighth of currently available memory, including cgroup limits.
The wire-size limit remains 16 MiB. If necessary, `PHY_MANIFEST_MEMORY_BYTES`
sets an explicit byte budget, constrained to one quarter of known available
memory. Parent-history expansion retains its separate 64 MiB limit; increasing
the manifest budget does not relax that protection.

Unit Stability overlays up to 32 selected clusters by default for responsiveness,
using the same
colors as the cluster and Merge views and no legend. The view menu's display
limit can be changed; zero displays all selected units, with no hard positive
upper limit. A nonzero limit affects only the displayed curves, not cluster
selection or merge membership. Use the **Show firing rate**, **Show amplitude**,
and **Show depth** toggles to choose plotted measurements. These choices are
saved across sessions; all three are on by default, and turning all three off
leaves the view empty. The default rate-line width is 0.6 points; its positive
width setting is saved with the view. The display-bin setting is local to the
dataset: zero uses the prepared native bins (or the view's native bins on an
ordinary recording), while a coarser bin groups adjacent bins by adding counts
and exposure, and additive trend summaries, exactly. It accepts only integer
multiples of the native bin width, so it cannot display finer bins. The default
is native resolution, preserving the prepared bin size (for example, 300 or
3600 seconds). The screenshot action captures the Matplotlib Qt canvas. The
full-source counts and rates use acquisition exposure, including declared gaps;
source amplitude and depth summaries appear only when available.

The firing-rate trace automatically leaves gaps in bins with less than 0.1% of
their displayed duration recorded. Small gray ticks mark these bins, and a note
reports how many were omitted. This display convention prevents tiny fragments
of acquisition near gaps from dominating the rate scale; it is not a confidence
estimate or a limit on firing rate. High rates in bins meeting the coverage rule
remain visible. Coverage is evaluated after display coarsening, using the actual
bin widths, including a shorter final bin. Exact counts, exposure, cached rates,
and saved curation are unchanged. No summary-store rebuild is needed. Exposure
still depends on the producer's recording intervals; this display rule cannot
correct inaccurate acquisition metadata.

The following generated example has a 19–22 Hz trace and one spike in a bin
with only 0.4 ms recorded. Previously the resulting 2500 Hz estimate flattened
the trace; the updated plot marks the low-coverage bin and keeps the normal
rates readable. These are synthetic GUI captures, not Carl's native dataset.

| Before | After |
| --- | --- |
| ![Before: tiny exposure dominates the rate scale](images/rate-coverage/before.png) | ![After: low-coverage bin marked and normal rates visible](images/rate-coverage/after.png) |

Feature View uses window-relative seconds and labels the current window with its
recording-time range. Unit Stability keeps the full-recording time context
visible while individual windows are inspected.

The Sampled ISI view excludes intervals crossing retained-window boundaries.
The waveform and sampled correlogram views load their
evidence in the background. You can move on to another selection while a
calculation is running. Superseded results are discarded.

In sampled mode, Sampled Correlogram View shows lattice-normalized pair counts from retained windows and a
thin horizontal chance line computed from those same windows. Conditional on
each unit's window count, the line averages the expected off-center bin counts
for independent uniform sample times, including finite-window exposure. It does
not use full-recording counts or duration. The view status identifies their sampled scope. The line is not an exact lag-dependent null curve or a
confidence limit, and its expectation does not describe the folded central bin.
The central bin counts unordered within-unit pairs and combines both temporal orientations for cross-unit pairs whose absolute delay
is less than half a bin, so tied sample times do not depend on source row order.
For exact pair counts, each unit may have at most 46,340 spikes in an evidence
window; the view reports an error for a larger per-unit window. Prepare shorter
windows if this limit is reached.

Choose **Set max units shown** in the correlogram view menu to display 1–64
units (default 20). Raising the limit reveals more of the current selection
immediately. The setting persists across sessions and leaves the selection
and merge membership unchanged. A 64-unit grid draws 4,096 panels, so use a
smaller limit if redraws are slow.

On both axes of the correlogram grid, IDs in a pending SLAY merge suggestion
use the group's color, even for units you marked as MUA or noise. The legend
identifies each group. An asterisk marks IDs in multiple groups, with active
groups taking priority and all memberships listed in the tooltip.

Outside pending groups, unlabelled and good units appear white, MUA units
appear grey (`#808080`) and noise units appear dark grey (`#595959`). When you
discard the last pending suggestion for a unit, its ID returns to that label color.
These annotations update without recomputing the correlograms. Waveform and
correlogram trace colors retain their existing meaning.

#### Excluding near-zero pairs

In **Sampled Correlogram View**, use **Set exclusion zone** to set the half-width
around zero lag in milliseconds (default **0.3 ms**, meaning ±0.3 ms). Enable
**Toggle auto exclusion** with `D` for autocorrelograms and **Toggle cross
exclusion** with `Shift+D` for cross-correlograms. Both start off. The shortcuts
apply while the first Sampled Correlogram View has focus; the menu controls work
in every instance. The width and switches are saved with the dataset's GUI state.
The view status reports which exclusions are active.

Exclusion applies to individual spike-pair delays **before binning**. For example,
with 0.5 ms bins and a ±0.3 ms zone, a 0.3 ms pair is excluded while a 0.4 ms pair
in the same bin remains counted. Boundaries are inclusive on the recording's
sample clock; at 30 kHz, ±0.3 ms excludes delays up to nine samples. Setting the
width to zero excludes exact-time pairs when enabled. Auto and cross switches
operate independently. In sampled mode, no pair is formed across separate
observation windows; full mode uses the complete recording.

The same retained spikes are used before and after toggling. These controls
change only displayed pair contributions and, in sampled mode, the corresponding
window-local chance calculation. They do not delete duplicate events, change spike times or
assignments, or create curation-history entries. Pairs outside the zone remain
unchanged, including longer-lag pairs involving a near-coincident spike. An
artificially suppressed near-zero count is not evidence of a clean refractory
period; turn exclusion off to inspect the original counts.

The Evidence Amplitude view opens in a sampled **overview**: its horizontal
axis uses the original recording clock and displays retained evidence windows
together. Use the view menu's **Toggle amplitude scope** action to switch between
this overview and the current evidence window. **View > Inspect evidence
window** selects a retained window and switches Evidence Amplitude to that
window context; the overview remains available by toggling the scope back.
The window scope uses seconds from that window's start and shows its recording-
time range. Changing the inspected window resets its time origin.
Displayed points may be further limited by the view's point budget. This only
limits what is drawn: split predicates are evaluated over every source spike
when applied.

Bounded curation supports whole-unit merges, cluster labels, and source-amplitude
splits. Outside Merge mode, select exactly one unit in Evidence Amplitude and
use `Alt` plus right-drag to place or adjust the horizontal threshold preview.
Finite source amplitudes strictly below the threshold are selected; equality
and nonfinite values stay in the remainder. The preview is visual evidence from
the displayed sample. Pressing `K` requires evidence on both sides of the
threshold and commits the predicate. Preview state clears when selection or
view context changes. The command action **Split by source amplitude** remains
available for directly entering a threshold.
In bounded mode, `K` splits the retained evidence rows and records the semantic
source-amplitude predicate; `phy apply-curation` later evaluates that predicate
against every source spike. Thus the bounded GUI assignment is provisional for
unseen spikes until full-source replay. Source `amplitudes.npy` values are used
during replay. After a split, Phy automatically computes exact full-recording
counts, rates and available amplitude/depth trends in the background. With an
attached amplitude index (below), it queries sorted ranges for the required
original units without reading every spike. A row-only store scans those units;
otherwise it reads the original source in bounded chunks. All paths apply
the recorded membership predicates and use the preparation's existing time
bins and acquisition exposure. The split children show a computation status until complete results
are ready; unrelated selected units retain their plots. This does not require
applying curation or exporting a full dataset.

Computed summaries combine on subsequent merges, and completed results are
reused after undo/redo and reopening. A separate bounded cache in
`.phy/live-summary-cache` is disposable; deleting or losing it does not affect
curation saves. Computation leaves the source, preparation manifest and saved
curation generations unchanged. The original-source fallback validates the
required files on first use; later splits reuse validated readers while their
file fingerprints remain unchanged. Closing the GUI cancels work without waiting for a complete scan.
Saving curation does not wait for summary computation.
The debug console records one `Full summary job` line per computation, including
elapsed seconds and its path: `amplitude-index`, `row-store`, `source`, or
`prepared/cache`. This distinguishes indexed work from fallback scans or reused
results when reporting performance problems.

Without a compatible summary store, new computations require the original
source directory to be accessible and match the prepared source revision. If it moved, use **File > Locate summary
source**; the location is remembered in dataset-local GUI state without changing
the manifest. Use **File > Retry full summaries** after resolving an error. Valid
cached results can be displayed even when the original source is offline.
Summary arrays that exceed the cache budget report unavailable rather than
showing a sampled estimate; exact known table counts remain available.

Merge and label actions
are journaled with the bounded assignments and metadata in an atomic checkpoint
generation.
Reopening loads the last complete generation. A reopened session starts a new
undo baseline. Each save checks that the checkpoint has not changed since this
session opened. If another session has saved first, the stale save fails; reopen
the bounded dataset before continuing to avoid overwriting that generation.

Each successful GUI checkpoint save also appends a record to
`phy_curation_history.jsonl` beside the bounded package's `params.py`, using the
same software versions, checkout revisions, session IDs and UTC timestamps as
ordinary curation (see [curation provenance](quickstart.md#curation-provenance)).
A failed checkpoint save does not append a successful-save record. This history
is separate from the immutable checkpoint and leaves the original source alone.
Direct scripting calls to `BoundedSession.save()` do not create GUI session records.

### Compact checkpoints

Set `PHY_COMPACT_CHECKPOINTS=1` before starting phy to save disk space on long
recordings. Each new save keeps the complete semantic journal, metadata and
other checkpoint documents. Instead of another copy of the bounded spike
assignments, it stores their SHA-256 digest. When opening or applying a
checkpoint, phy reconstructs the assignments from the immutable package and
journal and checks the result against the digest. A mismatch stops the load.
Keep the complete bounded package when backing up or moving the data.

Existing generations are never pruned or rewritten. Each compact checkpoint
can be read independently of earlier generations. The option affects new
saves only. To return to the original format, unset the variable, reopen the
package with a version of phy that supports compact checkpoints and save
again. Older versions cannot open a compact checkpoint.

### Recovery drafts and checkpoint reminders

The bounded GUI protects unsaved curation in background recovery drafts. Drafts
contain semantic edits and review decisions, rather than a fresh copy of every
spike assignment. They live in local application data, separately from the
dataset's validated checkpoint. `apply-curation` uses the checkpoint saved with
**Save** or `Ctrl+S`; it does not consume recovery drafts.

The bottom-right status area shows whether the latest working revision has
confirmed draft protection, whether protection is pending, or whether an error
needs attention. A protected draft is a local recovery aid, not a replacement
for backing up the dataset and its saved checkpoints. If Phy finds a compatible
unfinished draft on reopening, it offers recovery without replacing the saved
checkpoint. Recovered work remains unsaved until you save a checkpoint.

After 15 minutes of unsaved work, **Save checkpoint** gains a steady amber
background once input pauses. The reminder stays outside the plots, never
takes focus, and never opens a dialog or starts a checkpoint save automatically.
Its adjacent options menu offers 5-, 15- and 30-minute intervals, **Remind me
later**, reminder disabling, and retrying draft protection. Turning reminders
off leaves background protection active. Saving remains an explicit action
when you reach a useful checkpoint.

The Evidence Amplitude View includes the full finite range of the selected
units' displayed amplitudes, with padding, in both overview and window modes.
Background outliers do not set that range. Evidence and display budgets still
apply: spikes absent from the sample are not loaded just to determine the axis.

New curation events update current semantic state and affected evidence rows.
Metadata labels do not replay earlier assignments or invalidate unchanged
membership summaries. Undo/redo retains inverse patches within a 64 MiB cache;
large or evicted changes use the full validated journal as a fallback. Each
save/load still verifies assignments and metadata against the complete journal.
A long journal can therefore still affect checkpoint validation time, while
ordinary editing avoids the earlier spike-count times journal-length cost.

`Ctrl+Space` selects the next configured N eligible Similarity candidates;
`Ctrl+Shift+Space` selects up to N rows before the first selected eligible row.
Filtering and sorting define the order. With no eligible selection, backward
navigation starts at the end; batches do not wrap across an endpoint. In Merge
mode, dragging the blue row changes its position while preserving its reference
identity, color and Similarity calculation.

Lasso, feature, and waveform splits remain unavailable in bounded mode because
the selected rows do not define how unseen source spikes should be assigned.
Ordinary datasets retain their standard split tools, including the graphical
amplitude-threshold preview.

### Accelerate summaries on very long recordings

On billion-spike datasets, scanning the entire source after each split can take
minutes, and even scanning one very large unit can interrupt curation.
An amplitude index moves this work into one-time preparation. When opening a
bounded dataset without a compatible indexed store, Phy offers to prepare one.
If a row store already exists, it offers to add only the amplitude index; this
upgrade works even with the original source offline. The nonmodal prompt shows estimated additional disk
space, a destination picker, available space and an independent store budget
(default 64 GiB). It never starts a large build without your choice.

Choose **Build in background** to keep curating while it runs, or **Continue
without** to retain the existing full-source fallback. **Don't ask again for this
dataset** suppresses future prompts for that package. Build and attach actions
remain available from **File > Build summary store** and **File > Attach summary
store**. **File > Attach amplitude index** reconnects an index stored separately.
Compatible stores are reused automatically, including offline snapshots.

The status bar shows the current stage and progress, then an estimated time
remaining **for that stage** once throughput settles. Validation measures bytes;
construction and amplitude sorting measure rows; index authentication measures
bytes. Finalizing and attachment are indeterminate stages,
so a completed scan is not presented as a completed task. **Hide** hides only the
display; **File > Show background task** restores it. **Cancel** cleans unfinished
staging data. A short final publication step cannot be cancelled and displays
**Finishing…**. Accepted GUI closure cancels/detaches work without waiting for a
scan; cancelling the save/close prompt keeps the task alive.

New full-source summary scans wait while construction owns recording I/O.
Existing cached curves remain available, and merges/splits/undo and curation
saves remain independent. Successful construction attaches the store and retries
summaries for the current curation without reopening. If attachment fails, the
completed store is retained; **Details** identifies its path for a later attach.
A newer store choice made during a build is preserved. Cancellation between
stages retains completed artifacts and stops subsequent long preparation; a
completed row store remains usable if amplitude-index construction is cancelled.

Actual screenshots from the earlier converted engineering dataset:
[prompt](images/amplitude-index-task/prompt.png),
[row preparation](images/amplitude-index-task/building.png),
[amplitude-index progress and ETA](images/amplitude-index-task/indexing.png), and
[ready with restored child rates](images/amplitude-index-task/ready.png).

The equivalent command-line workflow remains available:

```bash
phy build-summary-store BOUNDED /data/summary-store
phy template-gui BOUNDED/params.py
```

The destination must be a new directory outside the bounded package and original
source. The command validates the original source and stores exact scalar values
and native time-bin IDs grouped by original unit. It does not change the
preparation manifest, journal, assignments or saved checkpoint. Construction uses
bounded batches and write buffers; it requires enough free space for the new
store. The default independent store budget is 64 GiB; increase `--max-bytes`
when needed. `--source-dir` locates a relocated original source. Keep the store
on fast local storage where possible.

Both this command and `prepare-large --summary-store /data/summary-store`
build the row snapshot and its amplitude index. For `prepare-large`,
`--summary-store-max-bytes` sets the combined budget. If an optional stage fails,
keep the completed bounded package and row store. Retry only the failed stage
with `build-summary-store` or `build-amplitude-index`.

With timestamps and cumulative parent history, the store also records the
original order of spikes. Each block uses compressed differences or, if
smaller, the original 64-bit row numbers. The final budget includes this file.
Preparation checks the row payload, metadata allowance and index estimate
before building the package. If the requested budget only fits with compression,
phy warns and proceeds. The actual row order must fit when written. Allow
additional free disk space for a temporary eight bytes per spike during the
row build, as well as scratch space during index construction. Increasing the
final store budget does not create free disk space.

A 1,000-bin dataset with float32 amplitudes needs approximately six bytes per
source spike for its row snapshot: two for the bin and four for the amplitude (about 29.2 GB for
4.87 billion spikes). Depth, when available, adds its original scalar width.
Bin IDs use the smallest suitable unsigned dtype; offsets and counts retain
64-bit range. No lossy amplitude conversion is performed. The amplitude index additionally
stores finite amplitudes/depths in sorted order plus block aggregates and
authentication data; the GUI estimate includes both assets.

An existing row store can be upgraded without revalidating the original source:

```bash
phy build-amplitude-index BOUNDED /data/summary-store/amplitude-index
```

`build-summary-store --rows-only` retains the row-only preparation option.
The 64 GiB budget covers the **combined** row store and amplitude index. The GUI
also checks the additional temporary disk space needed for sorting. Preparation
can take several minutes and uses bounded memory and external sorting for large
segments. Keep the resulting store on fast local storage.

For each original unit and native time bin, the index sorts finite amplitudes
using their original dtype and builds a tree of counts and scalar sums. A new
threshold queries aggregate ranges plus small endpoint blocks. Nested splits
and splits of merged units combine those intervals. Query cost depends on the
number of original units, bins and intervals, rather than every source spike.
Counts and finite-value counts remain exact. Floating sums must meet the
existing tolerance (relative 1e-9, absolute 1e-6); numerically unstable cases use
the verified row path. NaN/infinity and threshold boundary semantics match
full-source replay. Merges continue to combine completed summaries without a scan.

The store represents the **source snapshot used during preparation**, just like
prepared summaries. Range queries verify the pages they consume against pinned
SHA-256 tree roots, avoiding a whole-unit integrity scan on every split. Row-only
queries checksum each consumed unit before publication. Neither certifies that
current original files are unchanged. Full-source replay/export continues to
validate the original source. Missing, incompatible or corrupt amplitude indexes
fall back to verified rows; missing/damaged rows fall back to validated source
reads. Template-based engine predicates also use source reads because template
values are not indexed. Neither accelerator changes curation assignments or replay.

The range reader keeps at most 64 MiB of authenticated data pages with the default
engine budget, an 8 MiB endpoint-block cache per query, and separately capped hash
node caches (16,384 entries per file). Query outputs and arithmetic scratch are
bounded; complex or oversized histories can fall back to the chunked row path.

The small discovery reference is `.phy/live-summary-store.json`. To move a store,
recover a lost reference, or share it with another package having the identical
source snapshot, summary grid and scalar definitions:

```bash
phy attach-summary-store BOUNDED /new/location/summary-store
```

The conventional `amplitude-index` subdirectory is rediscovered by the CLI and
GUI attach action after moving the entire store. For an index kept elsewhere,
attach its matching row store first, then use:

```bash
phy attach-amplitude-index BOUNDED /new/location/amplitude-index
```

Payload checks remain selective after attachment. Stores are separate from the
256 MiB disposable result cache and are never automatically evicted. To remove
one, close Phy, remove its reference, and delete the store only after checking
that no other package uses it. Saving curation never depends on either cache.

The reproducible `tools/benchmark_summary_store.py` compares indexed results
against a full scan and independent cumulative assignment replay. Run it on a
fresh copy of the bounded package. Report build time, peak memory, disk usage,
cache conditions and split timings separately. Measurements on smaller datasets
do not establish acceptance on a 1,000-hour dataset.

### Comparing ordinary and bounded curation

Perform the same documented merges, amplitude threshold splits and explicit
manual-label decisions on separate copies of one source. Compare the ordinary
saved sorting against the complete `apply-curation` output, rather than against
the retained evidence package:

```bash
uv run python tools/compare_curation_modes.py compare \
  /data/ordinary-final /data/bounded-full-output \
  --fields group notes --output /data/comparison.json
```

The report checks every spike's time and cluster partition through a two-way
ID mapping, then checks the requested manual labels. Numeric cluster IDs may
differ between runs. Use a fresh report path outside both input folders.
This basic mode compares only the requested manual fields; it excludes producer
metrics whose inheritance policy may differ.

For acceptance, enable the stronger whole-output contract with the original
immutable source, the bounded package used for the final replay, and independent
expected final curator decisions:

```bash
uv run python tools/compare_curation_modes.py compare \
  /data/ordinary-final /data/bounded-full-output \
  --source /data/original-source --bounded-dir /data/final-bounded \
  --expectations /data/expected-labels.json --output /data/full-comparison.json
```

The expectations file maps replay unit IDs to reviewed fields, for example
`{"708": {"group": "good", "notes": "reviewed"}, "49": {"group": null}}`.
Write it from the planned decisions and the allocated ID ledger, rather than
copying values from an output being tested. Include every surviving explicit
label decision, including cleared labels. Across multiple rounds, keep
`--source` pointing to the original source and supply the final round's package.
Put the report outside every input folder.

This mode checks every imported metadata field, byte-identical immutable
arrays/sidecars, preserved replay table layouts, parameters, and the exact saved
generation's journal, metadata, review state and retained assignments. Unknown
or missing files fail. An independent chunked oracle applies the cumulative
merge and threshold-split history to every original source spike, including
spikes omitted from the bounded evidence, and checks exact replay assignments.
It evaluates original scalar attributes, comparator equality and the declared
nonfinite policy across repeated curation rounds.
New memberships must have cleared producer values unless
explicitly reviewed; native ancestor inheritance is checked and reported as a
permitted difference. Native source aliases and untouched blank source columns
are admitted only when their original bytes match. A generated native whitening
inverse is checked against its source matrix. GUI caches/logs may differ;
generated cluster summaries must still have the correct catalog and manual
labels. Existing suggestion decisions must survive unchanged; new SLAY decisions
use the separate proposition acceptance procedure.

Without `--bounded-dir`, first-round source checks do not verify preparation or
saved-generation binding. Later-round verification requires that package.
The report states which bindings were verified; use the complete command above
for acceptance. The repository's `design/curation-output-equivalence.md` records
the contract, permanent controller tests and real-data evidence.

For graphical split comparisons, choose finite source amplitudes: ordinary
TemplateModel displays nonfinite amplitudes as zero, while bounded replay
keeps them in the remainder. Select **template** amplitudes in ordinary
Amplitude View to compare its stored `amplitudes.npy` values; feature amplitudes
represent a different quantity. The tool also provides independent ordinary-engine
and streamed references; neither replaces a full ordinary GUI acceptance run.
The repository's `design/curation-user-acceptance.md` provides the action ledger,
additional user checks and evidence limits.

## Unit Stability on ordinary recordings

Unit Stability can also be opened as an optional view for an ordinary dataset.
It evaluates selected units and bins their loaded spikes over the recording
duration. Its firing rate assumes continuous acquisition because ordinary
datasets do not supply valid acquisition intervals to the view; the plot labels
that assumption. The Unit Stability view menu's **Show firing rate**,
**Show amplitude**, and **Show depth** toggles and rate-line width are saved
across sessions, with all three toggles on by default. The display-bin setting
is dataset-local. The ordinary default view layout remains unchanged.
Use the bounded manifest workflow above when known acquisition gaps must be
represented explicitly.

## Apply to the complete sorting

After saving the bounded session, replay its journal against the exact source
assignment revision used during preparation:

```bash
phy apply-curation /data/recording/params.py /data/recording-bounded \
  /data/recording-curated --batch-size 100000
```

Replay checks the source identity and parent assignment revision, streams the
complete assignment array in batches, and writes a new full sorting. It rejects
a journal prepared from a different source revision. Keep the original source
and bounded package; they establish the lineage of the curated output. To review
the curated full sorting with bounded evidence again, run `prepare-large` on
the curated output to produce a fresh package and revision-specific summaries.
Live summary recomputation already provides split-child rates and trends during
the original session; re-preparation starts a new curation round. Replay
applies the recorded threshold split to every source spike using its source
amplitude value.

### Retaining parents for the next round

To restore merge parents after replaying and preparing a new bounded package,
retain exact parent partitions during apply:

```bash
phy apply-curation /data/recording/params.py /data/recording-bounded \
  /data/recording-curated --keep-parent-history
phy prepare-large /data/recording-curated/params.py /data/next-round
```

`prepare-large` automatically inherits verified cumulative history when it
is present. Use `--no-inherit-parent-history` to opt out. The selected-row copy
has a separate 64 MiB limit, controlled by
`--selected-parent-history-max-bytes`. Apply defaults to a configurable 16 GiB
output-history storage cap, 65,535 partition atoms and 64 MiB working memory; adjust
`--parent-history-max-bytes`, `--parent-history-max-atoms` and
`--parent-history-memory-bytes` when needed. Admission failures stop the operation
rather than silently omitting requested history. The 16 GiB cap is not RAM and
does not include the full sorting's other output files. History uses bounded,
independently compressed membership blocks; it does not require a uint64 ancestry
value per spike. Arbitrary histories are not guaranteed to fit the default cap.
Existing history and acceleration-store versions remain readable without
rewriting their original files.

Parent restoration expands all recorded merge levels and follows certified earlier
routes automatically. Exact historical memberships recover their original IDs and
available recorded labels, metrics, and applicable review state. Changed components
receive fresh IDs and start unlabelled. Preparation retains or rescues evidence for
nonempty historical parents; missing required evidence rejects restoration before
assignments change. Undo/Redo and saved checkpoints preserve the result.

Each `--keep-parent-history` output accumulates available partitions and identity
snapshots across rounds in a self-contained catalog. Earlier folders can be removed
after verification; later preparation and restoration do not look them up. Older
catalogs lacking historical metadata remain readable, but cannot supply attributes
that were never recorded. See [Restoring parents](clustering.md#restore-a-merged-units-parents).
Neither equal sample counts nor selected evidence certify an earlier partition.
Uncertified predicate cuts may require export with retained history and fresh
preparation before complete membership equivalences can be established.

Legacy ancestry that was never retained cannot be invented. Before deleting
available older folders, explicitly migrate a verified chain into a **new** full
sorting:

```bash
phy migrate-parent-history /data/cumulative \
  --ancestor /data/original/params.py \
  --ancestor /data/round-one/params.py \
  --ancestor /data/latest/params.py
phy prepare-large /data/cumulative/params.py /data/next-round
```

Repeat `--ancestor PARAMS` in oldest-to-newest order, including the current
sorting. At least two full sortings are required. Migration authenticates their
shared row-coordinate identity, revision links and saved journals, and verifies
that replay reproduces each successor's exact assignments. Missing baseline or
journal evidence prevents recovery. Ancestors are read only; the new output
contains the available cumulative history without references to their folders.
Migration defaults to `--batch-size 65536`, `--memory-bytes 67108864` and
`--parent-history-max-bytes 17179869184`; reserve additional disk for the complete
new sorting as well as history.


Replay tries native copy-on-write file clones on supported Linux and macOS
filesystems, then falls back to ordinary copies when cloning is unsupported.
Fallback checks free space, and output is verified before publication. These
are independent files, never hardlinks to the source. Cloning can save copying
time and space; source hashing and output verification still run.

When the source includes SLAY suggestions in `curation.json`, preparation and
replay preserve that file exactly, together with saved accept/reject decisions
in `curation_review.json`. Subsequent bounded rounds retain those decisions,
including rounds with no new edits or with the proposition view disabled.
There is no need to copy either file by hand.

Suggestions keep their original cluster IDs and source order. A saved acceptance
remains part of the review history even if its resulting cluster is later
merged or split. Pending suggestions whose original clusters disappear become
stale; known merge or split causes are shown without assigning the suggestion
to replacement clusters automatically. Legacy outputs without that history can
only report that an original cluster is missing.

Bounded packages bind suggestions and review history to file hashes. A committed
checkpoint supplies the saved decisions even if a loose review copy is missing
or outdated. Changing the bound suggestion file requires preparing a new
package; incompatible or damaged documents stop saving or replay.
Older bounded packages with unbound suggestion or review documents require
migration before they can be replayed with this integrity check. Retain their
source and saved checkpoints so existing curation can be recovered; preparing
the original source again alone does not transfer those saved edits.

## Interpreting evidence

Full counts, exposure-based rates and verified full correlogram cells describe
the complete sorting. Correlogram scope is shown in the view status and sampled tint.
Window plots,
waveforms, feature scatterplots, and other bounded measurements describe only
the retained evidence. Survey and rescue selection can overrepresent some
periods or units, and waveform availability can vary across units and time.
These views do not establish full-recording quality, contamination, refractory
violations, or continuous biological identity. Use them to guide review, not as
scientific claims about unseen spikes. Long-duration coordinates preserve the
declared source time axis; silence alone is never evidence that the acquisition was
inactive.

For reproducible synthetic capacity measurements, run
`uv run python tools/benchmark_long_recording.py`. The benchmark reports
preparation and replay time and peak memory in separate processes and checks
replay against a streamed oracle. It is capped at two million synthetic spikes;
its results are not a substitute for measurements on real chronic datasets.
