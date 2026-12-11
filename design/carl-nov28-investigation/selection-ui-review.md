# Carl PR1428: combined Similarity candidates and UnitStabilityView investigation

Read-only investigation, 2026-12-01. No repository edits, branch switching, or GitHub writes. Report ownership: selection/UI investigator; integration/publication remains with the parent agent. Scope: similar-list request PDF pp. 1–2 and round-2 PDF pp. 2–3. Round-2 lineage request (p. 1) belongs to the separate lineage investigation. Acceptance/stopping point: identify semantics, implementation choices, integration interactions, and meaningful checks; no implementation or full test suite is warranted for this investigation.

## Sources and branch boundaries

- Carl's `phy_PR1428_similar-list_request.pdf`: combine each selected primary unit's template neighbors, exclude primaries, rank by maximum similarity, show “closest to,” let Ctrl+Space use the list; preserve singleton behavior. Same candidate definition must subsequently drive full-recording correlogram preparation (50 candidates).
- Carl's `phy_PR1428_round-2_requests (1).pdf`: responsive UnitStabilityView layout, wheel zoom, left-drag pan, right-drag zoom, double-click reset, shared time and optional per-panel y changes.
- Stable PR1428 source inspected with `git show feature/long-recording-curation:PATH`; verified branch SHA `e670a9a701fd881255e66f12d1572a3d4251a12b`. The parent also supplied read-only checkout `/tmp/phy-carl-nov28-investigation` at that SHA.
- Integration tree initially dirty on `review/pr1442-integration`; it changed concurrently outside this investigation (HEAD observed by the worker at `d5483982e591c25922b36e611bc4de8f61bd909c`, subsequently `9236547e`). The cause/author was not established; neither this investigator nor the integration owner made those changes. Current-tree line references below are from the existing selection/table code, unchanged by the later trace-dock commit. PR1428 line references explicitly say **feature**.
- Read repository `AGENTS.md` and issue-audit introduction/family guidance; no live issue status is asserted. Used pdf-reader skill and local `pdftotext -layout`; PDFs contain usable text. All figures/layout descriptions here are supported by the explicit PDF text and code, not a GUI screenshot validation.

## Findings and recommended boundaries

1. Combined candidate discovery belongs at the selection/list projection boundary, using the authoritative primary/staged selection (`state.merge_ids`). Keep the single explicit reference ID for colors, waveform choices, and workflow identity. Do not redefine it as several reference IDs.
2. Do not use `supervisor.selected` / `state.effective_ids` as discovery seeds. Similarity selections are exploratory comparisons. Feeding those back into discovery makes Ctrl+Space recursively expand the neighborhood and changes the list while selecting from it.
3. Keep the public singular `request_similar_clusters(cluster_id)` and similarity callable contract. Aggregate several singular responses or add a dedicated combined provider while retaining the singular API. Do not silently pass a list where plugins expect an integer.
4. UnitStabilityView already shares x axes. Its wheel issue is stronger than “missing controls”: every panel has a callback which updates shared x, so one event is applied repeatedly. Add a single view-owned interaction handler and bypass these legacy per-axis callbacks for this view.
5. Keep the four existing axis objects, RP artists, and callback identities during toggles and resize. Responsive layout must reposition them or update their grid slots, not recreate the figure on each change.

## Similarity data path and semantics

### Current behavior with exact evidence

**Current** `phy/cluster/supervisor.py:436–457`, `SimilarityView.reset(cluster_ids, reference_id=None)`:

- Empty primary selection clears the list (`438–440`).
- Fallback is `cluster_ids[-1]`, but normal supervisor calls supply `reference_id` explicitly (`441–444`).
- One singular event is emitted (`444`), then only the first callback's result is used (`447`). Exclusion removes every supplied primary ID. The table preserves interactive widths after its first real payload (`448–454`).
- **Feature** same method is at `:416–436`, and has the same one-reference behavior.

**Current** `phy/cluster/_selection.py:254–269`, `CurationSelectionController.set_normal_selection`: default explicit reference is the first primary (`258`). `CurationSelectionState.__post_init__` requires the reference to belong to primaries and occupy the first normal presentation slot (`:91–98`, `:126–137`). Existing `test_supervisor_multi_cluster_reference_is_explicit_and_blue` (`phy/cluster/tests/test_supervisor.py:1593–1617`) explicitly expects selection `[10,30]` to request only `10` and preserve blue reference ownership.

Therefore the PDF's “last-selected unit” accurately describes the fallback/older behavior, but the reviewed heads normally use the **first explicit primary**. The requested fix is still valid: only one member's neighborhood appears.

**Current** `Supervisor._clusters_selected`, `phy/cluster/supervisor.py:1241–1246`, projects normal primary selection into reset. `Supervisor._apply_selection_change`, `:1478–1488`, projects `state.merge_ids` into reset for controller transitions. `CurationSelectionState.merge_ids`, `phy/cluster/_selection.py:176–178`, means normal primaries in normal mode, staged `merge.ordered_ids` in Merge Mode.

`CurationSelectionController.enter_merge_mode`, `phy/cluster/_selection.py:352–369`, stages the current **presentation selection**, which includes formerly selected Similarity rows. Those rows become discovery seeds only once staged. Normal Similarity selections remain a tail outside primaries (`:98`, `:110–115`). `Supervisor._similar_selected`, `phy/cluster/supervisor.py:1266–1283`, reduces selection mutations and updates colors/merge projection, without resetting candidate discovery.

This supports a clear rule:

- Normal mode seeds = Cluster View primaries.
- Merge Mode seeds = staged Merge View members.
- Selected Similarity rows are excluded from seeding until explicitly moved/staged.
- Stage additions/removals/parent restore must refresh candidates. Pure staging reorder should preserve candidate values/membership; stable tie rules should prevent incidental ranking changes. Current `reorder_merge` intentionally uses `refresh_similarity=False` (`supervisor.py:2566–2571`; **feature** `:2841–2845`).

### Ranking provider and truncation

`Supervisor._get_similar_clusters`, **current** `phy/cluster/supervisor.py:992–1002`, obtains scalar provider output, filters to live IDs, and formats the similarity to a **three-decimal string** before creating table rows. The feature version retains this behavior (find `_get_similar_clusters` in feature supervisor).

`TemplateController.template_similarity`, **current** `phy/apps/template/gui.py:230–243`, **feature** `:239–252`:

- Uses template membership counts only to find participating templates.
- Takes maximum template similarity across a cluster's templates, then across candidate templates.
- Computes every current cluster's score, sorts decreasing, and returns **the first 100**, including self/other selected primaries before later exclusion.
- This is not a spike-weighted mean template. Carl explicitly chose best similarity over average/merged-template ranking.

Generic fallback `BaseController.peak_channel_similarity`, **current** `phy/apps/base.py:1644–1664`, returns equal score 1 for compatible-channel clusters and can return more than 100. `similarity_functions` is documented as scalar `cluster_id => [(other_id, value)]` (`base.py:1329–1336`); supervisor receives the selected callable (`base.py:1348–1354`). Bounded adapter also uses this selected provider (**feature** `phy/apps/large_recording/adapter.py:173`).

Concrete implementation choices:

**A. Aggregate singular event responses in SimilarityView (smallest compatibility surface).** Emit `request_similar_clusters` once per primary, choose each candidate's best row, attach numeric `closest_to`, exclude seeds and duplicates, sort descending by full score then deterministic tie key, replace rows once. Retains custom event responders and scalar similarity plugins. But current supervisor already rounds scores to strings: comparing these is insufficient for exact best-match attribution and true ranking. Introduce a private raw-score field alongside existing display `similarity` or keep raw scores numeric until table formatting. Do not merge based on rounded display strings.

**B. Recommended if candidate definition will be shared with preparation: pure raw-pair aggregation helper plus a combined supervisor provider.** A pure helper accepts ordered seed IDs and a scalar provider, returns candidate ID, maximum raw similarity, closest seed. Shared by GUI/default provider and preparation so future 50-candidate correlogram expansion uses exactly the same algorithm/ties/exclusions. Keep singular event compatibility: provide a new plural event/provider with an explicit fallback to repeated singular events, or let reset aggregate singular responses using the same pure max reducer. Avoid replacing the old singular event with an incompatible signature. Preparation has no GUI or global event bus, so the pure core is necessary even if GUI orchestration stays in SimilarityView.

**C. Template-specialized exact multi-seed provider (optional follow-up within agreed scope).** Calculate scores for the union of selected template indices using max, retaining per-seed attribution. This avoids repeating full template comparisons for many seeds and can generate exact top K candidates after primary exclusion, but it couples the change to controller interfaces and must retain plugin fallback. Do not bypass plugins silently when template similarity is not active.

For A/B using existing truncated scalar outputs, explicitly define list extent. Unioning each source's current top 100 yields at most `100 * n_primary` candidate records before exclusions; global-cap 100 is a new behavioral choice, not present in Carl's request. Prefer union as requested, then use the ranked first 50 only for the subsequent preparation expansion. A source's unreturned score is unknown, not zero. For deep union candidates, their true best matching seed may not be the best *returned* score if their higher score was below that seed's top-100 cutoff. Consequently “closest to” over full underlying template similarities is not exact for every deep union member without scoring the union against every seed or using complete score access. A global exact top-K guarantee also fails if selected units consume enough of each source's 100 slots. If exact top-50 after exclusion is required for arbitrary large propositions, retrieve at least K + number of excluded primaries from each seed (or compute exact candidates before truncation). Keep singleton output unchanged, including existing truncation, unless the user explicitly accepts changing it.

Tie policy should be deterministic under Merge View reorder: rank equal scores by cluster ID (or explicitly preserve provider order if strict singleton compatibility demands it); closest-seed ties by stable seed identity, preferably reference first then ID. Document/test the policy once and reuse it offline. Reject/ignore NaN/nonfinite plugin scores deliberately; avoid accidental unstable max/sort behavior. Deduplicate live candidates; do not allocate arrays proportional to total spikes. Repeated scalar provider evaluation is O(number of seeds × provider cost) and currently template similarity iterates all live clusters, so use a bounded cache tied to membership/provider revision only if measured latency demands it.

### Ctrl+Space, table sort, and columns

**Current** `Supervisor._select_similar_batch`, `phy/cluster/supervisor.py:2582–2606` (**feature** `:2856–2880`) already selects from `similarity_view.get_navigable_ids()` after settling selection, preserving native visible order, filter and skip-noise/MUA policy. No separate Ctrl+Space discovery algorithm is needed. Default shortcut is Control+Space (Meta on macOS due Qt mapping), with Control+Shift+Space for previous batch (`ActionCreator.default_shortcuts`, current `:527–530`; feature `:513–516`). Previous and forward paging should retain current behavior, explicit N resetting forward selection from the beginning. Exhaustion produces an empty Similarity selection without changing primaries.

The initial similarity sort is `('similarity','desc')`, current `Supervisor._create_views`, `supervisor.py:1075–1085`, but custom user sorts persist. “Rank by best similarity” should define the default list order, not silently override user-chosen sort/filter on every refresh. Ctrl+Space should continue following the visible order.

`SimilarityView._required_columns`, current `supervisor.py:424`, currently contains `n_spikes, similarity`. Add view-specific `closest_to`, displayed as “closest to,” in required or similarity-only columns. Do not add it to `supervisor.columns`: that is shared with Cluster/Merge views and metadata plugins. `ClusterView._reset_table`, `:358–376`, emits the existing `similarity_view_init` hook, adds required columns and hidden group metadata, then builds the table. Preserve hook and metadata columns. `get_cluster_info` can contain arbitrary plugin names, so define a reserved similarity-only field policy and ensure a metadata `closest_to` does not overwrite computed provenance or cause duplicate keyword arguments.

Current native model header is the raw column key (`phy/gui/widgets.py:375–379`); feature's `:377–383` already supports `table._column_labels`, used by MergeView's parent-origin label. Use feature's existing mechanism for `{'closest_to': 'closest to'}` rather than implementing a second label system. Keep closest IDs numeric so filtering/sorting works. Current native proxy already has numeric-aware sorting (`widgets.py:_table_sort_key`, `:340ff`, and `_TableProxyModel.lessThan`, `:466ff`), but rounding scores before sorting still loses full precision.

Column-order persistence tolerates added/removed plugin columns by name (`widgets.py:1309–1318`, `Table.set_column_order`), appending unmentioned columns. Existing column-width fitting happens only on first nonempty Similarity payload; adding closest-to must not restore per-selection automatic resize/jump behavior. Preserve preexisting singleton view widths/order and test old saved state without the new column.

## UnitStabilityView: layout and mouse controls

All stability line references in this section are **feature** `phy/apps/large_recording/stability.py` at e670a9a.

### Layout

- `UnitStabilityView.__init__`, `:34–60`, creates four permanent `sharex=True` axes and a footer at fixed figure `(0.12,0.025)`.
- `_layout_axes`, `:353–374`, positions visible panels in fixed normalized box x `[0.12,0.96]`, y `[0.15,0.91]`. With multiple panels, each loses 16% of its slot height. It clears non-RP axes but retains RP axis/artists. Bottom visible axis alone receives x tick labels/title.
- `plot`, `:376–391`, has a separate fixed-position all-metrics-disabled state. This must use the new geometry too.
- `plot`, `:496`, resets data x limits each plot; `:518–519` then imposes the RP extent if shown. `_refractory_xlim`, `:523–536`, can extend to RP bin boundaries beyond acquired duration. Keep one coherent home x range spanning relevant visible evidence/RP extent; do not reset user zoom during asynchronous RP result updates.

Two reasonable implementations:

1. **Smallest local change: renderer-measured pixel/point padding.** Keep four existing axes. On resize/draw/toggle calculate label/title/tick/footer extents (`get_tightbbox(renderer)`), reserve only needed padding in pixels/points, and subdivide remaining height with a small physical inter-panel gap. Recompute on DPI/font and visibility changes; avoid a draw-event reentrancy loop by ignoring insignificant geometry deltas and scheduling at most one redraw. Include a narrow-dock minimum geometry fallback. Update the footer position/alignment too. This directly fulfills the request and preserves the RP objects.
2. **Constrained layout with dynamic GridSpec placement.** Build a visible-count grid and reassign existing axes' `SubplotSpec`, set hidden axes out of layout, remove all manual `set_position` calls, and let constrained layout reserve tick/title extents with small h_pad/hspace. Keep footer in supported layout space or explicitly reserve its physical height. Merely enabling constrained layout while retaining current fixed manual axes positions will not solve it; merely hiding four fixed subplots leaves holes. Never rebuild all axes, because RP artists, shared-axis links, and existing tests rely on object identity.

Avoid turning global Matplotlib rcParams/layout on for every view just for this request. Need responsive geometry, not loss of axis labels or provenance/RP annotations.

### Current wheel failure and absence of other controls

Both branches share `phy/plot/plot.py` unchanged:

- `PlotCanvasMpl.config_ax`, `:334–338`, registers one scroll callback per configured axis. Each calls `_zoom_fun(ax,event)` without `event.inaxes is ax` gating.
- `_zoom_fun`, `:241–255`, uses hovered coordinates `event.xdata/ydata` with the target axis's x/y limits. Every configured axis therefore transforms, including hidden panels; shared x transforms compound.
- `PlotCanvasMpl.__init__`, `:282–287`, configures an initial default subplot before UnitStabilityView replaces it with four. Its scroll callback is not disconnected when `subplots` clears/replaces axes (`:309–314`). That stale initial-axis callback causes another unwanted draw/update; its old axis is no longer a shared sibling of the new four, so it does not add a fifth shared-x transform.
- `attach_events` and `enable_panzoom` are no-ops (`:344–345`, `:363–364`). There are no drag/reset handlers here.
- Native controls source: `PanZoom.on_mouse_move`, `phy/plot/panzoom.py:449–463`, left pan, right zoom, ignore modifiers; wheel (`:491–499`) zooms toward cursor; double-click (`:520–522`) resets all pan/zoom. `docs/gui.md:94–103` documents these common interactions and modifier wheel behavior.

**Executed focused reproduction**, `uv run --no-sync python` with Agg Matplotlib and the actual `_zoom_fun` AST extracted from `phy/plot/plot.py` (no repository imports or GUI mutation): created four shared-x axes spanning `[0,1000]`; applied one hovered wheel-up event `(x=500,y=5)` via the four registered-axis callback bodies. Expected one zoom width `1000/1.3 = 769.230769`; actual shared x became `[324.936102,675.063898]`, width `350.127797 = 1000/1.3^4`. All four y ranges changed around y=5, including unrelated panels starting at y=10,20,30. This deterministically validates the code-level failure. It is not a full Qt interaction test.

### Recommended interaction implementation

Introduce a small view-owned Matplotlib interaction controller (or dedicated UnitStability canvas subclass) with **one** scroll/press/motion/release handler per canvas. Keep legacy per-axis zoom disabled for this view through a small explicit base-canvas hook or registration option. Store every connection ID, disconnect on canvas recreation/close, and never append callbacks on each plot. A reusable opt-in base controller is reasonable; rewriting every Matplotlib view is beyond this request.

- Wheel inside a visible data axis: transform one shared x range around cursor once, and only the hovered panel's y range. Ignore events outside axes, unavailable data coordinates, hidden axes, and modifiers the common controls reserve.
- Left drag: store pressed axis, pixel anchor, initial x/y limits. Convert pixel delta through the press-time transform into shared time shift and pressed-panel y shift. Continue drag even when pointer leaves the axis; clear capture on release/close. Use press-time values to avoid accumulating transform errors.
- Right drag: cursor-anchor exponential zoom from press-time limits using physical pixel deltas, matching native left/right and up/down zoom direction. Clamp scale to finite positive ranges. Use one x update (shared siblings update automatically), y only on pressed axis. Decide whether drag affects both coordinates as native PanZoom does.
- Double-click: cancel pending drag and restore stored home shared x and each visible panel's home y limits. Home data limits should be captured after actual plotting/autoscale, not from already zoomed limits. Reset all panels as native common controls do.
- Data/metric changes: define home refresh and whether to preserve current time range; at minimum async RP completion must preserve it. RP y has meaningful default `[0,100]` (`stability.py:548–552`). Full plot clears other axes and currently resets x, so zoom persistence across toggles/selection needs explicit handling rather than accidental behavior. Persisting navigation across sessions is not requested.
- Interaction redraw: invalidate `_rp_background` before limit/geometry changes; request `draw_idle`, allowing `draw_event` to recapture. Do not blit into a stale background after pan/zoom. RP `_capture_refractory_background`, `:629–633`, and `_draw_refractory_artists`, `:635–642`, use cached bbox pixels; `_update_refractory` can blit without full redraw (`:623–627`). Never trigger RP recomputation or summary reload merely to pan/zoom.
- Callback teardown should complement existing `close`/`_release_cache`, `:719–734`, and attach close lifecycle near `:823ff`. Clear live drag references so closing during mouse capture cannot retain controllers/arrays.

## Integration evidence and specific hazards

A read-only three-way `git merge-file -p` simulation (temporary files only), merge-base `306667e424ae9ad34cb8c146b4cd319b4abe3809`, compared current integrated HEAD with e670a9a:

- `phy/cluster/supervisor.py`, `_selection.py`, `phy/gui/widgets.py`, and `phy/cluster/tests/test_supervisor.py`: **zero textual conflict blocks**. Shared files still need semantic validation: native selection batching/revisions and colors from #1442 must survive while PR1428 supplies parent-origin metadata, restored-parent transactions, bounded factories, and additional hooks.
- `phy/plot/plot.py`: no branch diff; mouse fix can be scoped cleanly but changing its generic behavior affects other Matplotlib views, so opt-in is preferable.
- `phy/apps/template/gui.py`: **two textual conflicts**, in `template_gui` and `template_describe`. Current tree gates Python config execution via `_config_execution_kwargs(load_model, allow_python_execution)` while PR1428 bypasses ordinary model loading for bounded manifests and adds bounded describe. Resolve by retaining the config-execution gate for ordinary loads and bounded routing/describe for bounded packages; do not choose either side wholesale. These conflicts are adjacent integration concerns, not a reason to expand this UI implementation into config redesign.
- Feature `widgets.py:_TableModel.headerData` already offers `_column_labels`; use it after integration for closest-to label. Avoid implementing labels twice on the current branch then conflicting with parent-origin support.
- Current test `test_supervisor_multi_cluster_reference_is_explicit_and_blue` (`:1593ff`) expects exactly one callback. A combined-list change must intentionally adjust this event-count expectation while retaining reference/color assertions. This is a changed obsolete assumption, not a reason to retain one-seed discovery.
- Feature `test_lazy_metrics_selected_cache_and_all_toggle_layouts` (`phy/apps/large_recording/tests/test_stability.py:146–192`) asserts permanent axes and constant callback counts, but also fixed old geometry at `:185–187`. Replace that geometry assertion with responsive bbox/label-fit assertions; preserve resource/performance properties.
- Feature `test_refractory_blit_reuses_artists_and_recaptures_after_resize` (`test_stability.py:108–130`) already checks RP artist reuse and fresh background after resize. Extend it for pan/zoom/layout, rather than weakening it.

## Focused acceptance checks for implementation

### Similarity reducer and integration

- Singleton result matches existing IDs/order/scores and callback contract; no stale rows after empty primary selection.
- Multi-primary fixture with disjoint neighbors, shared candidates, primary IDs appearing in all lists, deleted IDs, exact/rounded-score ties; verify unique candidates, full-precision maximum, correct closest seed, no primaries, deterministic order. Include candidate scores 0.90040 vs 0.90049 which both display 0.900.
- Verify closest seed attribution for candidates near a per-source cutoff, large proposition primary exclusion, and selected provider variants. Explicitly document bounded-union versus exact-template behavior and pin its result for future offline top-50 use.
- Normal selection and SLAY proposition activation; add/remove/stage/restore parents; same-reference primary set changes; stage reorder; cancel restores prior table context. Similarity-selected tail never becomes an implicit seed. Colors/reference remain stable when candidate membership/order changes.
- Ctrl+Space / Ctrl+Shift+Space over union, visible custom sort, filters, noise/MUA skip on/off, explicit N, beginning/end, rapid pending table mutations, empty list, save immediately after shortcut. Reuse existing supervisor batch/debounce tests and feature `phy/apps/large_recording/tests/test_batch_selection.py`; verify curation assignments remain unaffected by discovery.
- Plugin scalar callable/event signature remains integer; multiple event responders retain existing precedence; metadata columns and plugin init hook remain; new numeric closest-to label appears only in Similarity; saved old column order tolerates addition; user resize remains stable over reset.

### Stability geometry and event tests

- All 16 metric combinations at wide, narrow and tall dock sizes, two DPI settings; enabled axes consume available vertical space, titles/ticks/footer fit within canvas, small physical gaps, x labels only on bottom, no empty grid slots, all-disabled state readable. Assert renderer bboxes/monotonic available plot area rather than exact normalized margins. One manual screenshot comparison at realistic 1000-hour data is useful after deterministic tests.
- Synthetic Matplotlib MouseEvent scroll over each visible panel changes x once with correct cursor anchor, only hovered y; ignored outside/hidden/modified events leave all ranges untouched. Four panels must not have stronger zoom than one.
- Press/move/release for left pan and right zoom; shared time preserved; pointer leaving axis/releasing outside; double-click resets all axes; close during drag; changing metrics mid-drag safely cancels.
- Async RP delivery after navigation leaves limits unchanged; pan/resize invalidates and recaptures blit background; lines/notes persist; no extra summary loads, RP requests, or source/spike reads during navigation. Callback counts remain constant over repeated toggles, layout changes and close.
- Existing focused tests: `phy/cluster/tests/test_selection.py`, `phy/cluster/tests/test_supervisor.py`, `phy/gui/tests/test_widgets.py`, feature `phy/apps/large_recording/tests/test_stability.py`, `test_batch_selection.py`, plus relevant adapter lifecycle tests. Unit/UI tests should be added for actual behavior, not mirror private implementation.

Repository handoff gates when code is changed: GUI/selection change merits `make test-full` (its included checks satisfy lint/format requirements); `make doc-check` for documented shortcut/API/common-control changes and generated docs; changelog for user-visible changes. No packaging/dependency change is needed for either request. No full gates were executed during this read-only investigation; only the deterministic Matplotlib reproduction and textual merge simulation described above.
