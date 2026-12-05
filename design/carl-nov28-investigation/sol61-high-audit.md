The plan is **not yet ready for end-to-end implementation approval**. It is ready for bounded contract/prototype work and the stability-view changes. Its main corrections are sound, but several promises of exactness still lack implementable data and scheduling contracts.

I verified checkout `e670a9a701fd881255e66f12d1572a3d4251a12b`, read the plan, reports and PDFs, and inspected the relevant source. No agents, writes, data scans or broad tests were performed. The supplied 62-pass log is baseline evidence; a small numerical rerun could not start because Matplotlib required a writable cache.

1. **P1 — GUI/offline similarity equality requires new membership evidence, not merely a shared ranking function.**

   The built-in scorer finds participating templates from `get_template_counts()`, which reads the supervisor’s current spike rows. In bounded mode those are retained evidence rows: preparation copies only selected source ranges. A template present outside those ranges can therefore change full-source candidate scores without appearing in GUI scores. See [base.py:758](/tmp/phy-carl-nov28-investigation/phy/apps/base.py:758), [prepare.py:538](/tmp/phy-carl-nov28-investigation/phy/apps/large_recording/prepare.py:538), and [gui.py:239](/tmp/phy-carl-nov28-investigation/phy/apps/template/gui.py:239).

   The plan simultaneously promises unchanged singleton behavior, full-membership preparation, and identical GUI/offline top-50 results. These can conflict.

   **Required revision:** choose the authoritative membership evidence and explain its preparation, authentication, offline availability and updates after amplitude splits. Original-unit template-presence sets can support originals and unions; they cannot establish which templates survive an arbitrary amplitude predicate. The v2 timestamp rows contain scalar fields and tick offsets, not template IDs or global row IDs ([summary_store.py:76](/tmp/phy-carl-nov28-investigation/phy/apps/large_recording/summary_store.py:76)).

   Also freeze list extent, tie rules, nonfinite plugin-score handling and responder precedence. Preserve scalar plugins, but explicitly limit partial-plugin results to supplied scores. The current top-100 truncation and three-decimal formatting are confirmed ([gui.py:251](/tmp/phy-carl-nov28-investigation/phy/apps/template/gui.py:251), [supervisor.py:1024](/tmp/phy-carl-nov28-investigation/phy/cluster/supervisor.py:1024)). Singleton compatibility exceptions need a concrete statement, not an instruction to decide later.

2. **P1 — The histogram representation remains a design gate.**

   The central-bin counterexample agrees with the code: cross-unit temporal orientations are folded together into both displayed central cells, while the diagonal retains one unordered count ([statistics.py:227](/tmp/phy-carl-nov28-investigation/phy/apps/large_recording/statistics.py:227)). Summing the four displayed cells therefore doubles the cross contribution at the center.

   Likewise, the legacy implementation floors bin width to integer samples ([statistics.py:100](/tmp/phy-carl-nov28-investigation/phy/apps/large_recording/statistics.py:100)). The reported seven-tick width and 401-bin result are consistent with that implementation, rather than exact 0.25 ms bins.

   **Required revision:** before designing persisted histograms, specify:

   - Exact rational edges, central-bin width, endpoint inclusion and signed-lag direction.
   - Display reversal at exact edge values and coincident timestamps.
   - Canonical pair fields and explicit merge equations, including the center.
   - Whether pairs may cross separate valid acquisition intervals.
   - Exact supported rebinning operations.

   Alternating integer boundaries can implement rational lag bins, but that observation does not select floor versus centered bins or settle reversal semantics. The 401-bin storage estimates should remain illustrative until the grid is fixed.

   Dedup radius also needs an explicit compatibility choice: RP uses `round(0.3 * fs * 1e-3)`, whereas visual exclusion uses decimal floor ([refractory.py:76](/tmp/phy-carl-nov28-investigation/phy/apps/large_recording/refractory.py:76), [statistics.py:67](/tmp/phy-carl-nov28-investigation/phy/apps/large_recording/statistics.py:67)). They coincide at 30 kHz, but not universally.

3. **P1 — Cross-round restoration still lacks a recoverable, authenticated partition.**

   The plan correctly rejects journal-only recovery after splits. The lineage worker’s suggestion that an expression DAG avoids historical assignment storage is conditional: that DAG still needs the old immutable root labels, or equivalent row membership, against which its predicates operate.

   This problem also exists for a simple previous-round merge. Once rows formerly labelled 682 and 683 are all labelled 1126, a mapping from 1126 to those two IDs does not identify each row’s parent. The plan’s “source-unit mapping may suffice” needs qualification.

   Current replay preserves coordinate identity and writes revision/journal provenance, but the lineage document does not preserve the old row partition ([replay.py:274](/tmp/phy-carl-nov28-investigation/phy/apps/large_recording/replay.py:274)). Current membership expressions root themselves in the new preparation’s source labels ([live_summaries.py:70](/tmp/phy-carl-nov28-investigation/phy/apps/large_recording/live_summaries.py:70)); `AssignmentProgram` likewise evaluates restoration against its input assignments ([replay_program.py:75](/tmp/phy-carl-nov28-investigation/phy/apps/large_recording/replay_program.py:75)).

   **Required revision:** choose one representation with storage and relocation rules: authenticated historical labels plus predicates, an authenticated row partition, or another demonstrably equivalent representation. Define predecessor/output binding, row alignment, journal-prefix verification, capability/version changes and evaluation across replay, summaries, RP and correlograms. Existing timestamp rows cannot evaluate a historical row partition unaided.

   For parents with no retained evidence, choose the rejection policy explicitly for the first implementation. It already exists ([bounded supervisor.py:638](/tmp/phy-carl-nov28-investigation/phy/apps/large_recording/supervisor.py:638)); ordinary clustering requires nonempty restored groups ([clustering.py:432](/tmp/phy-carl-nov28-investigation/phy/cluster/clustering.py:432)). Supporting evidence-free live units would materially enlarge scope. The lineage report’s “empty parents remain explicit” describes semantic groups, not current GUI support.

4. **P1 — Progressive publication needs a dependency and scheduling contract.**

   The proposed integrity rule is correct, but reusing the existing service does not provide progressive cells automatically.

   `SummaryStore.batches()` yields rows **before** its final hash comparison ([summary_store.py:394](/tmp/phy-carl-nov28-investigation/phy/apps/large_recording/summary_store.py:394)). Existing RP processing exhausts streams and performs final attachment/signature checks before returning results ([refractory_store.py:381](/tmp/phy-carl-nov28-investigation/phy/apps/large_recording/refractory_store.py:381)). The RP service emits one completed payload, and places resolution—including cached paths—inside the heavy-I/O lease ([refractory_service.py:72](/tmp/phy-carl-nov28-investigation/phy/apps/large_recording/refractory_service.py:72)).

   **Required revision:** define each cell’s root dependencies, trust-completion barrier, result identity, generation/configuration token and cancellation behavior. Specify how trusted hits bypass missing work, how shared roots are read once for a selection, and when completed cells can publish independently.

   Do not parallelize readers over one `SummaryStore` handle: its iterator uses mutable `seek/read` state. Choose serialized ownership, independent handles or positional reads. Preserve the final attachment/signature recheck even on cache hits. “Hash consumed units to completion” must prohibit publishing a result after early iterator termination.

5. **P2 — Resource and throughput gates are appropriate, but must produce concrete limits before full preparation is enabled.**

   The plan correctly includes candidate–candidate edges and rejects the PDF’s 3–8 minute estimate as established performance. Its memory arithmetic is reasonable. However, 79,299 edges is a reported example, not a graph bound. At 945 units, complete coverage is 446,040 unordered pairs: approximately **1.43 GB** for one 401-bin int64 histogram set, before ACGs and scratch.

   Existing RP timestamp resolution loops over expressions and rereads their ancestor roots ([refractory_store.py:370](/tmp/phy-carl-nov28-investigation/phy/apps/large_recording/refractory_store.py:370)). It supplies useful bounded stream mechanics, but does not already satisfy the proposed selection-wide read sharing.

   **Required revision:** make the benchmark gate produce supported graph/output limits, worker admission rules, histogram ownership/reduction strategy, dedup-component limits and disk/scratch bounds. Define deterministic pair ownership—including equal timestamps—and exact refusal/fallback behavior when budgets are exceeded. Complete dedup components or a separate verified filtered pass are necessary; a fixed lag halo cannot resolve arbitrarily long suppression chains.

6. **P2 — Full-display controls and baseline semantics remain underspecified.**

   Existing `d`/`shift+d` actions exclude pairs without changing membership. The new default removes spikes by amplitude. Keeping these separate is correct, but the resulting mode combinations need a small explicit contract ([views.py:229](/tmp/phy-carl-nov28-investigation/phy/apps/large_recording/views.py:229)).

   The existing chance line is conditioned on retained-window counts and legacy off-center bins ([statistics.py:155](/tmp/phy-carl-nov28-investigation/phy/apps/large_recording/statistics.py:155)). It cannot simply accompany a full-recording, deduplicated histogram.

   **Required revision:** specify defaults, shortcut ownership, persistence, provisional-merge behavior and baseline availability for each scope/policy. Disabling the full baseline initially is a useful simplification. Explicitly retain the requested grey duplicate zone and axis-free, per-panel-scaled presentation.

**Independently confirmed findings and useful simplifications**

- **Selection:** normal paths use an explicit first-primary reference; the PDF’s last-selected description matches the fallback. `merge_ids` is the correct discovery seed projection; exploratory Similarity selections should not feed discovery. The worker’s correction is supported by [selection.py:263](/tmp/phy-carl-nov28-investigation/phy/cluster/_selection.py:263) and [SimilarityView.reset](/tmp/phy-carl-nov28-investigation/phy/cluster/supervisor.py:416).

- **Deduplication:** the noncomposability example follows the amplitude-priority suppression algorithm ([refractory.py:19](/tmp/phy-carl-nov28-investigation/phy/apps/large_recording/refractory.py:19)). Retain raw rows and recompute changed memberships. Original global row IDs are unnecessary solely to resolve equal-time/equal-score ties for timestamp histograms: either tied winner has the same timestamp and suppression neighborhood. Historical lineage may independently require row identity.

- **Stability:** x is already shared. The four axes register four wheel callbacks, plus a callback retained from the initial default axis; figure clearing does not disconnect them ([plot.py:287](/tmp/phy-carl-nov28-investigation/phy/plot/plot.py:287), [plot.py:309](/tmp/phy-carl-nov28-investigation/phy/plot/plot.py:309), [plot.py:334](/tmp/phy-carl-nov28-investigation/phy/plot/plot.py:334)). Preserve axes and RP artists, install one interaction owner, and reposition rather than recreate them.

  Amend the plan to preserve limits in **both** `plot()` and `_update_refractory()`: asynchronous RP updates directly reset x and y ([stability.py:594](/tmp/phy-carl-nov28-investigation/phy/apps/large_recording/stability.py:594)). Preserve the existing blit/artist-reuse tests and extend them to navigation.

- **Data and measurements:** headers confirm 469,725,567 exported rows, a 705×705 similarity matrix, and the reported v2 store schema/payload. This establishes availability, not scientific provenance or checksum validity. The store declares an elapsed-tick snapshot; its equivalence to original exported clock coordinates still needs authentication. The lineage worker’s “authentic clock metadata” wording is stronger than demonstrated validation. The plan’s engineering-only qualification is appropriate.

  The baseline measures existing window code on 68,321 selected spikes from a 500,000-row slice. Its 42.7 million all-unit nearby pairs were a separate density calculation—not the kernel’s processed pair count. It measures neither timestamp-store demand latency nor the proposed graph preparation. Keep the 28.9–29.3 ms result, historical converted-data measurements, synthetic scaling and future latency targets clearly separated.

**Verdict:** approve the stability work and bounded ranking/kernel prototypes. Before approving the full implementation, the owner should close four design gates: authoritative template membership, exact histogram algebra/grid, recoverable previous-round partitions, and authenticated progressive scheduling with resource limits. Stop after those contracts and their small independent oracles are reviewable; no additional large-data run is needed to amend this plan.