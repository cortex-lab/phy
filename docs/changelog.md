# Changelog

This file records user-visible changes to phy. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html) where practical.

## [Unreleased] — 2.2.0.dev0

Changes below are available from the latest source checkout but have not yet
been included in a stable release. The current entries cover all user-visible
changes committed since 23 July 2026; test-only commits are represented by the
behavior they verify rather than listed separately.

### Long recordings

- Compare jitter-adjusted contamination with RP in Unit Stability. A sortable
  cluster column tracks the median jitter index over six-hour windows, including
  after merges and splits. Curated exports carry the updated column forward.
- Choose **Edit → Precompute full correlograms** to calculate full-recording
  correlograms for curated units and their partners. On large recordings,
  worker processes count missing pairs together in one pass. Both online and batch
  results are cached across sessions for unchanged memberships.
- Change how many units the correlogram grid displays with **Set max units
  shown** (1–64, default 20). Large grids now use less memory during redraw.
- Fix a missing firing rate in the cluster table when a full-recording summary
  finishes during a merge of a newly split unit.
- Set `PHY_COMPACT_CHECKPOINTS=1` to avoid writing a full assignment array on
  every save. [Compact checkpoints](long-recordings.md#compact-checkpoints)
  keep every generation and verify reconstructed assignments on reopen.
  Leave the option unset for compatibility with older readers.
- Reuse parent history when verifying a restored recording and computing live
  summaries. Verification still checks every assignment independently of the
  replay writer.
- Check the summary-store budget before preparing a bounded package. Timestamp
  stores with cumulative history can now fit a budget below the worst-case
  estimate when the global row order compresses well. The combined budget
  includes the saved row order and excludes temporary build files.
- Keep pending SLAY group colors on both axes of the bounded correlogram grid.
  Other IDs appear grey for MUA, darker grey for noise and white for good or
  unlabelled units.
- Load and filter waveforms and compute window correlograms in the background
  in the bounded GUI. The Parent column shows the original ID when a restored
  unit receives a new one.
- Keep the GUI responsive during long curation sessions with many merges: the
  prefetch planner, which runs on the GUI thread after every selection, edit and
  finished job, now ranks each queued unit by template similarity once per
  membership, on a background thread, instead of on every pass on the GUI thread.
  Prefetch jobs are also smaller, so they
  finish between interruptions, and timestamps of units spanning up to about 180
  original units merge without per-spike Python work (previously 64).
- Add an opt-in performance trace (`PHY_PERF_TRACE=1`) that records GUI freezes with
  sampled stacks, CPU use, prefetch planning time and background job timings to
  `phy-perf-trace.jsonl`.
- Simplify parent restoration to one action that expands recorded merge levels and
  certified earlier routes, recovering exact historical IDs and available metadata.
  Changed components remain fresh and unlabelled; legacy journals keep their semantics.
- Preserve saved dock widths when reopening maximized and full-screen windows.
- Keep sampled ACGs in their unit colour and show full ACGs as raw counts;
  remove the full-ACG duplicate toggle while retaining deduplicated exports.
- Keep the previous complete correlogram frame visible during replacement, with
  coherent labels and disabled stale-cell transfers. Crop narrower prepared
  windows to complete bins without recounting pairs.
- Draw configurable, zoom-independent rate references over histograms without
  flattening their scale. Show full CCGs in white and sampled CCGs in pale blue.
- Build combined template-similarity lists in the background with bounded,
  membership-aware reuse, avoiding repeated spike scans for multi-unit selections.
- Open and prepare large valid manifests using a dedicated, resource-aware
  decoding budget, preserving the stricter parent-history expansion limits.
  Reject predictable metadata-budget failures before copying evidence.
- Reduce cold loading costs for large correlogram catalogs while preserving
  structural memory admission, checksums and immutable shared metadata.
- Restore full-recording rate references from complete current-membership counts,
  including deduplicated populations. Reuse prepared histograms for exact
  compatible grids; retain exact background computation for split bin boundaries.
- Label ordinary source memberships together in bounded demand batches, reducing
  repeated per-unit hashing and masks while preserving custom reader semantics.
- Retain authenticated demand products in bounded temporary session storage,
  preserving source validation and rolling back failed or cancelled admissions.
- Start full ACGs raw, migrate old grid defaults once, and distinguish sampled
  plots with adjustable pale-blue tint while keeping full plots at normal brightness.
- Show prepared full correlograms directly and prefetch edited-unit ACGs plus
  50-neighbor CCG stars. Interrupt background work for visible requests, preserve
  pending active edits, and allow prefetch while the full-data dock is hidden.
- Give visible recording tasks priority over CCG prefetch at the shared I/O
  permit, so hidden views cannot delay stability or refractory-period queries.

- Keep demand counting fast with an older installed native extension after a
  source update, using a bounded short-radius native pass when the newer fused
  binding is unavailable. The NumPy fallback remains exact.

- Merge authenticated timestamp chunks with bounded array sorting for ordinary
  selections, preserving equal-timestamp source order and keeping the heap path
  for small chunks or many source roots.

- Retain authenticated raw and near-zero demand correlograms for edited clusters,
  so default exclusion switches reuse the first calculation. Share those products
  with the fast worker, bound the combined cache and count proven disjoint
  memberships together in one native sweep, with an exact NumPy fallback.
- Deliver authenticated full correlogram cells as their required timestamp roots
  complete, including within a connected matrix. Keep other cells counting and
  revoke earlier deliveries if a later integrity check fails.
- Share repeated history metadata strings to retain large curation catalogs within
  the existing working-memory admission budget across Python versions.
- Fix prepared correlogram change detection and temporary counter cleanup on
  Windows without relaxing source or snapshot integrity checks.

- Reduce correlogram interaction latency with bulk centered geometry uploads,
  reusable subplot coordinates and row colors. Clear sampled chance lines when
  full cells replace them, and skip duplicate authenticated full redraws.
- Reuse owned OpenGL attribute buffers across redraws and shorter selections;
  retire replaced owned buffers in the render context. Preserve borrowed buffers
  and stop vertex-buffer memory growth during repeated selections and curation updates.

- Prepare compact near-zero correlogram corrections so covered D/Shift+D toggles
  avoid spike scans. Align sampled/full centered grids at a new 0.2 ms default,
  preserve legacy attachment grids, normalize drawing for integer sample spacing,
  and distinguish sampled/full cells by configurable brightness. Bound merged-cell
  composition, demand feeds, catalog reuse and coalesced background delivery.

- Preparation commands automatically choose up to four workers for large recordings,
  with memory and temporary-disk caps based on available resources. Small jobs stay
  serial, constrained hosts use fewer workers, and explicit resource options remain
  authoritative. The selected settings are reported before preparation.
- Speed up CPU correlogram preparation by counting raw and deduplicated ACGs
  together, reusing a validated native pair lookup, and writing/reducing bounded
  histogram blocks. Preserve exact counts, resource limits and the NumPy fallback.
- Add explicit `--workers` overrides to RP and correlogram summary builders and forward them
  from `prepare-large`, with total memory, temporary-disk and artifact admission.
  Automatically subdivide overcomparison batches while preserving exact counts;
  larger explicit worker counts may require larger memory budgets.
- Optional prepared full-recording correlograms provide exact original-unit ACGs
  and candidate-pair CCGs. The view switches between full and sampled
  evidence and computes missing cells on demand. Full ACGs use raw counts.
- `apply-curation --keep-parent-history` retains exact merge-parent partitions
  cumulatively across rounds in self-contained outputs with bounded compressed
  membership storage. Preparation inherits verified history within explicit budgets;
  restoration expands recorded ancestry and certified earlier routes automatically,
  preserving exact historical identities and available metadata. Explicit
  `migrate-parent-history OUTPUT --ancestor PARAMS ...` verifies available legacy
  chains into a new output without changing ancestors or inventing missing history.
  Offline timestamp snapshots retain exact source-row order with consistent large
  checkpoint limits and bounded metadata at nine-billion-row recording geometry.

- Combine Similarity candidates across primary or staged units, rank by each
  candidate's best matching member, and show that member in **Closest to**.
  Ctrl+Space follows the combined visible list while preserving reference colors
  and scalar plugin interfaces.
- Fit Unit Stability panels to their dock and add shared-time cursor zoom, drag
  pan/zoom, and double-click reset. Background RP updates preserve navigation;
  one wheel event no longer applies once per panel.

- RP summary builds retain only counters and shared exposure, with batches sized
  to the configured memory budget. `prepare-large` checks RP budgets before
  constructing the package and exposes `--rp-summary-memory-bytes`; both build
  paths retain the 64 MiB defaults and report actionable budget errors.

- Fix sampled correlogram `D` and `Shift+D` exclusion shortcuts when native
  OpenGL canvas focus leaves widget focus in another dock.

- Optional original-unit RP summaries and exact timestamp summary stores accelerate
  refractory-period diagnostics, including offline merges and amplitude splits
  against the verified prepared snapshot. Existing stores and authenticated source
  fallback remain supported; scientific calculations and curation assignments
  are unchanged.

- Unit Stability adds live refractory-period contamination for visible selected
  units, recomputed from original ticks and raw amplitudes after supported edits.
  Its diagnostic deduplication never changes sorting assignments or exports;
  missing evidence and background work have independent panel status.
- Cancelling a close/save prompt preserves the live merge workspace, selection
  callbacks, status reporting and draft protection. GUI state collection and
  resource cleanup now wait until closure is accepted.
- Bounded curation protects unsaved semantic edits in background recovery drafts,
  separate from validated manual checkpoints. A fixed status-bar indicator shows
  confirmed protection and checkpoint age; a passive Save checkpoint reminder
  highlights after 15 minutes of unsaved work, with interval, snooze and disable
  controls. Disabling reminders leaves draft protection active.
- Sampled correlogram axis labels identify active pending SLAY suggestions with
  matching colors and a compact legend. Overlapping suggestions retain their
  membership tooltips; trace colors keep their existing meaning.
- Sampled Correlogram View can exclude near-zero spike pairs before binning,
  independently for auto- (`D`) and cross-correlograms (`Shift+D`). The exclusion
  half-width defaults to 0.3 ms with both switches off. This changes displayed
  pair counts and their chance reference; spike times, assignments and curation
  history remain unchanged.
- Bounded curation applies new journal events to current state instead of replaying
  every earlier merge after each edit. Metadata-only actions preserve assignments
  and membership caches. Cached undo/redo uses affected rows within a 64 MiB
  inverse-patch cache; evicted changes fall back to validated replay. Saves and loads
  retain full independent journal validation. Metadata edits refresh affected table
  rows and preserve unchanged stability plots; custom metrics remain refreshed.
- Mixed split/restore exports compile merge runs once for writing, while retaining
  the sequential interpreter for independent output verification.
- Sampled correlograms show a thin chance line calculated from the same retained
  observation windows. It is the mean off-center expected pair count, without
  extrapolating full-recording firing rates or central-bin conventions.
- Moving the final eligible primary unit to good clears obsolete Similarity
  candidates. Batch navigation no longer queues a mutation against an old primary
  context. Parent colors now save with the default configuration directory.
- `Ctrl+Shift+Space` selects up to the preceding N eligible Similarity candidates
  in current table order. Any Merge row, including the blue reference, can be
  dragged to another row without changing the reference identity or color.

- Preparation, replay, and summary-store/index CLI commands now report stage
  progress, rate and ETA, support Ctrl-C cancellation, and offer bounded
  parallel work with `--workers` (default 1). Summary accumulation uses capped
  lookup tables and tiled histograms. Replay tries native copy-on-write clones
  with a space-checked copy fallback, retaining source/output verification.

- Right-clicking a sampled correlogram now transfers its row cluster between
  primary and Similarity roles in bounded mode, with the same reference and
  close/reopen behavior as ordinary correlograms.

- Completed background preparation shows a clear terminal state with a Close
  button. Task details remain available from **File > Show background task**.
- The curation comparison tool can run from a data directory or another checkout.
  It records its own checkout revision, or `unknown` when Git metadata is unavailable.

- Unit Stability automatically marks and omits rate bins with negligible recorded
  time from the plotted trace, keeping tiny acquisition fragments from flattening
  the rest of the rate plot. Exact summaries and saved curation remain unchanged.

- Rapid candidate navigation preserves pending selection operations. Curation
  actions settle the displayed selection before choosing targets and recording
  undo history, including bounded merges, labels and quality assignments.

- Background task cleanup tolerates Qt destruction order when closing Phy.
  Detached workers finish without retaining Qt objects or sending callbacks to
  deleted owners. Store-preparation dialogs clean up their preflight tasks too.

- Prepared amplitude indexes accelerate full-recording rate and trend updates
  after threshold splits without scanning every spike in the original units.
  Existing stores can be upgraded from the GUI in the background or with
  `build-amplitude-index`. Indexes preserve native threshold comparisons,
  authenticate only the pages used, and fall back to verified rows when needed.

- The bounded GUI offers to build missing summary stores in the background,
  with a destination picker, independent disk budget, per-stage progress and ETA,
  cancellation and task details. Curation remains available during construction;
  completed stores take effect without reopening. Build and attach actions are
  also available from File, with dataset-local prompt preferences.

- Bounded split summaries can read only the original units needed from an
  attached summary snapshot, rather than scanning the full recording. Shared
  calculations and histogram accumulation also speed up the source fallback.
  Background summary status now reports validation and scan progress.

- Added optional, independently budgeted per-unit summary snapshot stores, with
  build and attach commands for existing bounded packages. Stores preserve the
  original scalar values and native time bins without changing saved curation.

- SLAY merge suggestions and saved accept/reject decisions now survive bounded
  curation, full-sorting replay, and subsequent preparation. Suggestions retain
  their original IDs; pending suggestions affected by merges or splits become
  stale rather than being silently reassigned.
- Fixed saving bounded amplitude splits after merge undo/redo when NumPy cluster
  IDs appear in journal metadata.
- Bounded amplitude splits now recompute exact full-recording rates, counts and
  available amplitude/depth trends in the background. Results combine on merges
  and survive save/reopen through a disposable cache. Source validation, retry
  and relocation controls preserve curation when the source is unavailable.
- Added `prepare-large` and `apply-curation` for bounded shared-window evidence,
  full-duration exposure-aware summaries, semantic merges/labels/source-amplitude
  splits, and replay into a new complete sorting.
- Added Unit Stability, precise window-relative amplitude/feature inspection,
  sampled interval/correlogram views, and explicit full-versus-evidence counts.
  Standard datasets retain their existing curation workflow and default layout.
- Bounded Evidence Amplitude now defaults to an all-retained-windows overview on
  the recording clock, with a saved overview/window scope toggle. Inspecting a
  window switches the view to that window. `Alt`-right-drag previews a source
  amplitude threshold. `K` splits retained evidence and records the predicate;
  `apply-curation` evaluates every source spike. Finite values strictly below
  the threshold are selected; equality and nonfinite values stay in the remainder.
- Added source-grounded whole-output curation acceptance checks, with explicit
  metadata-policy differences, saved-generation binding, and independent
  all-source validation of cumulative merge and split predicates. Permanent controller
  tests run the same actions through full and bounded modes across four rounds
  and three sampling configurations, including points omitted from display.
- Unit Stability overlays up to 32 selected units by default, with consistent
  colors and no legend. Its saved display limit accepts zero to show all selected
  units, without a hard positive upper limit. Saved view settings include the
  positive rate-line width (0.6 points by default) and the **Show firing rate**,
  **Show amplitude**, and **Show depth** toggles, which default on. Its
  dataset-local display-bin setting defaults to native resolution and permits
  exact coarsening by integer multiples of the native bin width. The screenshot
  action captures the Matplotlib Qt canvas. Full-source rates use acquisition
  exposure, and split-child metrics show computation status until exact live
  summaries are ready. On ordinary recordings, firing rates identify their
  continuous-acquisition assumption.
- Bounded replay preserves producer metadata table filenames, delimiters, and
  column layouts. New merge and split memberships clear producer values and
  source IDs; quality labels are membership-scoped and start unreviewed until
  assigned. Legacy journals retain inherited-metadata behavior until explicitly
  migrated with the bounded session `migrate_metadata()` API. Replay parameter
  overrides are kept in one managed final block while original source code
  remains intact.
- Bounded saves use validated atomic generations and reject conflicting saves
  from stale sessions. Unsupported selected-row splits are blocked.
- Sparse cluster IDs no longer require dense allocations during clustering.
- Bounded amplitude plots label seconds from window start and display the
  window's recording-time range above the plot.
- Long-recording preparation accepts explicitly declared elapsed-tick
  coordinates and can select whole validated producer evidence windows, while
  keeping the existing spike and output-byte budgets.

### Documentation

- Added software citation metadata for GitHub's “Cite this repository” option.
- Documented uv-first installation of exact previous phy releases in separate
  environments, including how to intentionally replace a tool installation.
- Added a long-recording workflow guide covering bounded evidence preparation,
  supported curation, full-sorting replay, and limits on interpreting sampled
  measurements.

### Added

- **Restore parents in Merge Mode** restores all recorded merge levels as real
  clusters in one undoable action, without reversing unrelated edits. Exact
  historical memberships recover their IDs and available metadata; changed
  components receive fresh IDs with historical parent labels. Save/reopen,
  undo/redo and full-source replay preserve restoration. Use Restore followed
  by Undo to inspect parents in the real views.

- Ctrl-click multiple SLAY merge suggestions to compare their deduplicated units
  in one Merge workspace. Selection is read-only; an explicit merge records all
  selected reviews atomically, with undo/redo restoring the combined workspace.
- Reclustering example actions for the Template GUI, using ISO-SPLIT or a
  Gaussian mixture on existing PC features.
- Install the legacy Kwik GUI dependencies with the optional `phy[kwik]`
  extra. The supported legacy environment uses Python 3.10 or 3.11 and NumPy
  1.23 without constraining regular Template GUI installations.
- Expose `--allow-python-execution` for trusted legacy `params.py` files in
  template, trace, waveform-extraction, and ALF-conversion commands when using
  phylib's new configuration API. Unsupported configurations are never retried
  automatically. Document version requirements and pickle cache migration;
  rejected pickle caches report their path and remain on disk. Trace-prefetch
  cleanup also tolerates docks already destroyed during GUI teardown.

- Cluster View shows how many clusters match the filter alongside the total.
- Select the preceding Similarity View batch with `Control+Shift+Space`, using
  the same saved batch size as `Control+Space`.
- Drag the blue reference row anywhere in Merge View while preserving its
  reference identity and color. Scientific views follow the reordered rows.

- Added session-only, opt-in background lookahead for TraceView and TraceImageView
  with supporting phylib readers. Explicit scrolling hints share the reader cache
  without enabling speculation during waveform reads. Added an accepted `closed`
  GUI event so cancelling a save prompt preserves navigation resources.

- Documented SpikeInterface JSON/Zarr recordings with current phylib source and
  added GUI integration coverage. Standalone TraceGUI accepts string paths and
  preserves every binary part listed in `params.py`, with clear errors for empty
  or unsupported inputs.

- Explain Linux OpenGL context lookup failures once instead of leaving only
  debug messages. Existing backend selection remains unchanged. Document a
  verified Chromebook workaround, add a matched `xcb-glx` diagnostic experiment,
  and check selection redraws without screenshot-triggered updates.

- Record phy/phylib versions, checkout revisions and UTC timestamps in `phy.log`
  at startup and in dataset-local `phy_curation_history.jsonl` after successful
  curation saves, including bounded GUI checkpoint saves. `phy --version` now
  identifies the phy checkout itself.

- Added a standalone graphics diagnostic with embedded coding-agent instructions,
  selectable probes, synthetic selection tests and screenshots, crash/hang logs,
  and incremental workspaces for a shareable ZIP report. It runs against existing
  phy installations without requiring a new release. Frame history, exposure,
  context, and input traces distinguish rendering anomalies from invalid test
  conditions; controlled-fault tests validate these classifications.

- Jump to the next short-ISI spike pair in the Trace View with
  `Shift+Alt+PageDown`, using the first open Correlogram View's refractory period
  and all spikes from the first selected cluster.

- Right-clicking a correlogram transfers its row cluster between the primary and
  Similarity roles. This also works during Merge mode and proposition review;
  transferring the reference promotes the next staged cluster and retains the old
  reference in Similarity. Modified right-click is not a transfer alias.
- Split the lower-amplitude portion of one selected cluster directly from the
  Amplitude View: use `Alt`-right-drag to preview a threshold, then press `K`
  to commit an exact all-spike split. Individual waveform traces receive the
  same transient preview; **Control+right-click** or **View > Clear amplitude
  split threshold** clears it.
- Display elapsed recording time in seconds, minutes, or hours in Amplitude
  and Firing Rate views. Choose the shared preference from **View > Recording
  time unit** and see open views update immediately. Axis labels use thousands
  separators and at most two decimal places.
- Stage and order manual merge candidates in the new **Merge View**. Press `V`
  to enter or cancel Merge mode, transfer candidates with
  right-click or drag-and-drop, and press `G` to merge every staged
  cluster plus the current Similarity View selection. Merge View opens below
  Cluster View and keeps one stable in-session dock identity, position, and
  size; proposition navigation updates that dock without moving neighboring
  views. The dimmed Cluster View remains scrollable. Scientific views follow Merge View order and then
  selected Similarity rows in visible table order. Cancellation restores the entry state, and
  undo restores the full pre-merge workspace. After a successful merge, Merge
  mode closes, the Cluster View filter clears without changing its sort, and the
  result becomes the sole visible Cluster View selection for quality assignment
  or explicit entry into another merge.
- Select and center an exact cluster ID by entering a bare integer in an enabled
  table filter and pressing Enter. Rearrange Cluster, Similarity, and Merge table
  columns by dragging their headers; each layout is persisted independently by
  column name, including across plugin-column changes.
- Review AIND/SpikeInterface format-version 2 merge propositions from
  dataset-local `curation.json` in a persistent **Merge Propositions** view.
  Its compact rows have no action buttons and carry stable source-order display
  labels (`P1`, `P2`, ...). The selection background marks the active review;
  foreground colors show completed/problem states while blue stays reserved for
  the merge reference cluster. Click a pending row to stage it in Merge View,
  while tooltips retain the full IDs, status, key, and reason.
  `Alt+Down`/`Alt+Up` navigate pending rows, `Alt+Backspace` rejects and advances,
  and `Alt+Shift+Backspace` resets a
  highlighted completed review. `G` accepts the ordinary merge, marks edited
  acceptance `accepted_modified`, and returns to Cluster View; `Alt+Down` or
  `Alt+Up` explicitly opens another pending proposition. Undo/redo restore exact
  proposition workspaces; stale
  overlapping proposals are never remapped, and decisions are atomically saved
  in `curation_review.json` without overwriting `curation.json`.

- Select the first eligible clusters in the Similarity View with
  `Control+Space`; repeat the shortcut to select successive batches. The
  default is 15 clusters; **Select > Select N Similar** changes the number
  and remembers it across sessions.
- Skip clusters labeled `noise` or `mua` during wizard navigation and batch
  similarity selection. **Select > Skip Noise and MUA** controls the behavior
  and remembers the preference across sessions.
- Configure the total number of gray background points in the Amplitude View
  with `n_spikes_amplitudes_background` (10,000 by default).
- Waveform, Amplitude, and Correlogram views support optional fixed total spike
  budgets across multi-cluster selections. They use fixed per-cluster budgets
  by default so sampling accuracy does not decrease as selections grow.
- Configure per-cluster and optional shared spike budgets from **View
  settings** in the Waveform, Amplitude, and Correlogram view menus.
  Correlogram, Firing Rate, and ISI settings dialogs also expose their bin,
  window, range, and related display parameters.
- Hidden or inactive-tab Waveform, Amplitude, and Correlogram views defer
  selection plotting until they become visible, retaining only the latest
  selection.

### Fixed

- Skip spikes with nonfinite waveform samples in the Waveform View and its
  mean. Clear the previous traces when no usable waveforms remain (#1450).

- Use the system font when a bundled font cannot load, and readable text for
  dock buttons whose icon glyph is unavailable.

- Require PyQt5-sip 12.20.1 or later to avoid native shutdown crashes when
  Qt cleanup callbacks create or destroy wrapped objects.

- Table mouse handlers verify the Qt event class before accessing mouse-only
  methods, preventing exceptions from generic or mismatched event wrappers
  during context-menu interaction.
- Accepted SLAY suggestions return to their accepted display state when their
  complete recorded membership is remerged after parent restoration. Partial
  reassembly remains historical; additional membership is accepted-modified.

- Keep summary-store finalization warnings visible even when the destination
  path is long; the full path remains in Details and the tooltip.

- Action prompts and snippets accept negative numbers, scientific notation, and
  comma-separated negative values without confusing their signs with ID ranges.
- On macOS, horizontal table scrollbars reserve space so the last cluster row
  remains fully visible when scrolling to the bottom.
- Use the system font when a bundled font cannot load, and readable text for
  dock buttons whose icon glyph is unavailable.

- Settle pending table selections before curation actions and discard obsolete
  candidate updates after reference changes. Moving the final selected cluster
  to a quality group clears Similarity View before subsequent batch selection.
- Keep correlogram chance baselines visible when they exceed histogram counts.

- Clean up synthetic scene windows before the graphics diagnostic exits, including
  failed probes, instead of leaving native Qt window destruction to interpreter shutdown.

- Fit the Amplitude View to every finite displayed amplitude of the selected
  clusters, with padding, instead of clipping the outer percentiles. Background
  outliers no longer compress selected traces; existing spike budgets still apply.

- Order Trace Image View channels by their physical positions, matching Trace View
  even when the recording stores channels in a different order.
- Treat a spike gap exactly at the Correlogram View's refractory threshold as
  non-qualifying when navigating short ISIs, even if millisecond-to-sample
  conversion rounds the threshold slightly upward.
- Allow narrow dock layouts in Merge mode, hide the non-functional Merge View
  sort indicator, and keep long cluster IDs visible in Correlogram View as the
  view is resized.
- Keep merge proposition review and batch Similarity selection consistent after
  failed actions, undo/redo, NumPy-backed cluster IDs, and rapid
  `Control+Space` input.
- Load and display stored spike-waveform subsets when waveform templates are absent, and derive
  cluster-specific channel rankings from those waveforms so Waveform and Probe views do not fall
  back to channel zero.
- Keep the Merge Propositions table layout and scroll state stable while moving
  between pending propositions instead of rebuilding the full queue.
- Release GUI, Supervisor, table, dock, and curation event callbacks when a
  dataset window closes, preventing retained Qt widgets and intermittent
  process crashes during shutdown.
- Closing the Merge View now restores staged clusters to their original
  Cluster and Similarity View rows, selections, and table positions. Reopening
  reveals the same dock at its prior docked extent or floating geometry.
- Show the active sort column and direction in Cluster and Similarity View
  headers.
- Dragging Merge View rows now shows the cluster ID preview, insertion boundary,
  edge autoscroll, and a row-wide hover cue without changing the order until
  the drop completes.
- Show an unsaved-changes marker in the window title, enable the Save action
  only when curation changes are pending, and confirm successful saves in the
  status bar.
- Rename the Help shortcut reference action to **Show shortcuts and commands**
  and show Enter/Escape guidance when the `:` command prompt is active. The
  shortcut now opens an in-GUI searchable reference, including plugin actions.
- Pressing `:` repeatedly no longer leaves the command prompt visible after
  Escape closes it.
- Keep the disabled Cluster View overlay fixed while scrolling in Merge mode,
  increase its dimming, and make native table rows initiate drag-and-drop.
- Display Firing Rate View values in spikes per second instead of normalized
  probability density, with the configured bin count matching the rendered bins.
- Start the GUI with released phylib versions that do not yet expose the
  disjoint-spike selection optimization hint.
- Keep dataset-local view settings isolated from global GUI state. In
  particular, a Firing Rate time range saved or leaked from another recording
  no longer clips spikes in a fresh dataset.
- Cluster and Similarity View filters only take keyboard focus after an
  explicit click, including when a table is first shown or refreshed. Their
  native double-click text selection remains editable. Enter, Escape, and
  outside clicks release filter focus so global shortcuts resume.
- Display metadata columns containing multiple values in the Cluster and
  Similarity Views instead of leaving their cells blank.
- Rescale the Waveform View y axis when the waveforms type changes. Templates
  and mean waveforms are no longer drawn as flat lines after switching away
  from raw waveforms, and raw waveforms no longer overflow their box after
  switching back.
- Sort text columns holding numbers, such as the channel column `ch`, by
  numeric value in the Cluster and Similarity Views. Channel 2 no longer
  appears after channel 10.

### Changed

- Remove `pip` and `setuptools` from runtime dependencies; the embedded console
  continues to receive `ipykernel` through `qtconsole`.

- Load cluster-label columns in one silent bulk operation, avoiding duplicate
  metadata assignment and thousands of unnecessary undo-event scans at startup.

- Put content-specific actions first in every view menu, followed by a
  consistent Auto-update, Screenshot, and Close utility footer.

- Move Trace View scale shortcuts from `Alt+Up`/`Alt+Down` to
  `Control+Alt+Up`/`Control+Alt+Down`, leaving `Alt+Up`/`Alt+Down` available for
  Merge Propositions navigation.

- Group cluster traversal commands under **Select > Navigation**.

- Group available views under **View > Add view** and keep global view options
  separate from view creation.

- The first, blue Cluster View selection is now the explicit Similarity
  reference. In Normal mode, scientific views follow the selected Cluster and
  Similarity rows in visible table order; sorting or filtering either table
  updates that presentation without recoloring existing selections. Color
  assignment now follows explicit selection intent: ordinary clicks and
  `Space`/`Shift+Space` replace the Similarity candidate and reuse the first
  candidate color, so a lone candidate remains red; Control/Shift
  multi-selection preserves existing colors and reserves a toggled-off row's
  color for reselection; Backspace releases Normal-mode candidate reservations.
  Choosing a new reference starts a new color session. In Merge mode, explicit
  Merge View order takes precedence and all existing colors remain fixed for
  the entire session. Normal-mode cross-role mouse transfers and
  cross-correlogram promotion have been removed in favor of the Merge workspace.
- Undo and redo restore the complete selection context around merge, split,
  and metadata actions; redo also preserves selection-only exploration made
  after the original action.
- Merge and assignment operations update the small cluster-ID collection
  incrementally instead of rescanning every spike.
- Merges gather their spikes from the maintained per-cluster arrays while
  preserving the previous globally sorted spike order. Code that directly
  mutates the exposed `spike_clusters` array must explicitly rebuild the
  clustering indexes before invoking an operation.
- Native tables establish their fixed row height from the first populated
  payload instead of measuring every row after each update.
- Native tables retain column widths established by their first populated
  payload instead of rescanning all cells after later updates. Exceptionally
  long replacement values may therefore be clipped.
- Merge-related Cluster and Similarity View mutations batch expensive column
  and row fitting until the complete table update is applied.
- Views with a cluster-display limit now show the first eligible clusters in
  the current selection instead of retaining stale view contents. The
  Correlogram View displays at most 20 selected clusters by default.
- Row actions preserve the intended Cluster View and Similarity View
  selections.
- `Control`-left-click consistently adds or removes a row from the selection
  in its current Cluster or Similarity View.
- On macOS, the `Control+Space` batch-selection shortcut uses the physical
  Control key rather than Command.
- Cluster and Similarity View selections use a shorter debounce interval,
  reducing the delay before dependent views update.
- Spike selection uses the disjoint-cluster fast path, reducing selection
  overhead on large datasets.
- Template and feature amplitude points use stable, evenly spaced samples.
  Background clusters share one fixed display budget, so the number of gray
  points no longer grows with the number of eligible clusters.
- Waveform plotting reuses shared coordinate bounds and time axes, and draws
  each channel axis once, reducing geometry and temporary allocations for
  multi-cluster selections.

### Fixed

- Keep keyboard focus in the cluster filter while its results update.
- Preserve Similarity View column widths when the table refreshes.
- Use the live clustering after merges and splits when uncapped spike times
  are requested.
- Handle native table secondary clicks and trackpad secondary clicks
  consistently.
- Clear stale Similarity View selections when wizard navigation changes the
  primary cluster.
- Hide the feature amplitude option when a dataset has no feature arrays.

### Documentation

- Added beginner guides for installation, dataset preparation, first launch,
  curation, saving, and troubleshooting.
- Documented the default similarity metric, keyboard-shortcut customization,
  view computation limits, waveform pre-extraction and its subset limitation,
  performance tuning, CLI options, configuration, outputs, and advanced
  workflows.
- Added source-install instructions for fresh environments using the latest
  `phy` and `phylib` commits on Linux, macOS, and Windows.
- Added a task-oriented documentation navigation, synchronized API, shortcut,
  and plugin references, and strict documentation checks in continuous
  integration.
- Corrected the `pc_features.npy` description. The file stores
  `(n_spikes, n_pcs, n_channels_loc)`, phy swaps the last two axes on load,
  array indices are zero-based, and `pc_feature_ind` is indexed by the
  spike's template.

## [2.1.0] — 2026-07-17

This maintenance release restored reliable installation and operation on
current systems while leaving dataset and file formats unchanged.

### Added

- Added a project Code of Conduct.

### Changed

- Modernized packaging, dependencies, and continuous integration for Python
  3.10 and newer.
- Replaced the legacy web-based Cluster View with a native Qt implementation.
- Improved GUI startup, rendering, and resource cleanup on Linux, macOS, and
  Windows.

### Fixed

- Preserved Cluster View sort order when cluster metadata changes
  ([#1375](https://github.com/cortex-lab/phy/issues/1375)).
- Displayed NumPy scalar values correctly in native Qt Cluster View columns
  ([#1377](https://github.com/cortex-lab/phy/issues/1377)).

See the [2.1.0 release notes](release.md) for installation and
compatibility details.

## [2.0a1] — 2019-06-17

This alpha began the phy 2 series. It introduced the current plugin-oriented
curation interface, new cluster visualization views, improved splitting and
filtering workflows, multiple raw-data-file and shank support, and the
`cluster_info.tsv` export. It also moved shared non-graphical utilities to
phylib and updated the GUI to PyQt5.

## [1.0.0] — 2016-03-24

Historical stable release of the original phy interface. Development leading
to this tag expanded manual clustering, visualization, plugin support, and
template-model workflows.

## [0.2.2] — 2015-09-10

Historical maintenance release with fixes and incremental improvements to
clustering, data loading, and GUI behavior.

## [0.2.1] — 2015-07-11

Historical patch release focused on automatic-clustering, trace, and
cross-platform fixes.

## [0.2.0] — 2015-07-10

Historical feature release that expanded the Kwik-based workflow, plotting,
spike detection, automatic clustering, and public API documentation.

## [0.1.0] — 2015-05-26

First tagged phy release.

Complete commit-level history is available in the
[GitHub tags and releases](https://github.com/cortex-lab/phy/tags). The
repository did not maintain complete structured release notes for every older
tag, so the summaries above are intentionally concise.

[Unreleased]: https://github.com/cortex-lab/phy/compare/v2.1.0...HEAD
[2.1.0]: https://github.com/cortex-lab/phy/releases/tag/v2.1.0
[2.0a1]: https://github.com/cortex-lab/phy/compare/v1.0.0...v2.0a1
[1.0.0]: https://github.com/cortex-lab/phy/compare/v0.2.2...v1.0.0
[0.2.2]: https://github.com/cortex-lab/phy/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/cortex-lab/phy/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/cortex-lab/phy/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/cortex-lab/phy/releases/tag/v0.1.0
