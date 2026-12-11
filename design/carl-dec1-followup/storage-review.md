# Cumulative parent history/storage design

Report destination: `/tmp/phy-carl-dec1-storage-report.md`  
Reviewed source: `ffcaaf41029bc428eca73e121a66b21bce756d7a`

Read-only investigation. No source changes, tests, benchmarks, GitHub actions, or delegation. The existing untracked `site/` directory was left untouched.

Scope: cumulative history, storage, restoration semantics, timestamp consumers, and validation. The December 1 request text also covers parallel correlogram/RP preparation and adaptive comparison batches; those remain the parent investigation’s responsibility.

## Recommendation

Use **one cumulative logical partition into refinement atoms, stored with independently decodable blocks**. For each block, choose the smallest exact representation among:

1. Per-current-unit defaults plus sparse row exceptions.
2. Dense bit-packed local codes with a local dictionary.
3. Dense bit-packed global frontier codes without a block dictionary.

Preserve immutable history nodes separately from current cluster IDs. Store merge topology as a DAG, retain historical merge records even when retired, and make the GUI’s normal Restore parents action restore **immediate parents**, rather than recursively flattening ancestry.

This combines B’s single logical partition with C’s adaptive physical encoding. It avoids per-round spike-sized token arrays and does not depend on old folders.

Acceptance requires four or more export/prepare rounds, exact one-level restoration with fresh IDs and cleared metadata, split/restore/remerge coverage, v1 import, independently checked memberships, bounded reads, and atomic budget failure. This report stops at that design and validation plan.

## Current implementation findings

The one-round limit is deliberate:

- `parent_history._round_lineage()` starts each source unit as an opaque leaf. Imported restores become current-round leaves unless their references resolve locally.
- `HistoryWriter` builds output roots from that function, rather than carrying imported topology forward.
- `test_each_successive_round_preserves_only_its_immediate_history` explicitly tests this behavior.
- Historical references use `(unit, negative event index)`. Repeating this encoding across accumulated rounds would create collisions.
- `validate_catalog()` expects a forest with globally disjoint leaf tokens and no repeated historical references. Cumulative split/remerge histories require shared nodes and overlapping historical memberships.
- The storage is a full-row unsigned `.npy` token array, capped at 65,535 atoms, with a 16 MiB catalog and default 16 GiB disk / 64 MiB working-memory limits.
- `prepare_parent_history()` copies selected tokens, embeds the catalog, and records a full-source reference. Selected history defaults to 64 MiB.
- `runtime` already preserves immutable membership nodes through restore aliases. However, the supervisor explicitly requests `recursive=True`; changing storage alone would still flatten restoration.
- `restore_parent_groups()` rejects inherited parents without retained evidence. Cumulative preparation must address this explicitly.
- Summary-store v3 contains exact timestamp offsets and `parent_token`, bound to the history catalog. RP reconstruction consumes those tokens; existing v2 timestamp stores cannot answer inherited membership.
- `tools/curation_output_contract.py` contains a separate assignment oracle, but assumes v1 catalogs, token arrays, negative historical indices, and immediate-predecessor capabilities.

The change therefore spans persistence, semantic identity, replay, GUI behavior, and offline consumers.

## Storage alternatives

| Alternative | Benefit | Limitation | Decision |
|---|---|---|---|
| A. Dense tokens per round | Straightforward immutable snapshots | Disk and decoding obligations grow with rounds; dense arrays repeat row information | Reject as primary format |
| B. One refined atom array | One partition answers every retained membership; merges need no row refinement | Fixed-width dense storage can exceed budget; stable IDs need refinement indirection | Use its logical model |
| C. Block defaults, exceptions, dense fallback | Exploits mostly consistent mappings while preserving arbitrary splits; bounded random decoding | Requires block indexes, validation, and adaptive encoding | Recommend physical format |

For 8,963,543,371 rows, payload alone is:

| Encoding width | GiB |
|---|---:|
| 8 bits | 8.348 |
| 11 bits | 11.478 |
| 16 bits | 16.696 |
| 32 bits | 33.392 |

A `uint16` history already exceeds the default 16 GiB before headers and catalog. Four such round arrays require approximately 66.8 GiB.

If the frontier actually contains 1,055 atoms, global bit packing needs 11 bits per row and fits below 16 GiB with metadata. **Unit count does not establish atom count** after historical splits.

Carl’s reported 0.1–0.5 GB assignment deltas per 4.9-billion-row round are useful evidence for testing defaults plus exceptions. They do not establish the size of the joint historical refinement: different rounds may cut different subsets of the same original unit.

## Exact logical model

### Stable rows and identities

Preserve the existing immutable spike-coordinate identity. Row `i` always refers to the same original spike; exporting must not reorder rows. History is excluded from coordinate and assignment-revision hashes, but has its own authenticated binding.

Use separate identities for:

- **Round:** hash of a domain tag, coordinate identity, predecessor history binding, source revision, canonical journal digest, and resulting assignment revision.
- **Node:** `(round_id, event_ordinal, output_ordinal, kind)`.
- **Atom:** `(birth_round_id, atom_ordinal)`.
- **Live cluster:** ordinary fresh Phy integer ID mapped to a node.

Identical round content may intentionally have identical identities. Divergent branches differ through the journal, revision, or predecessor binding. Avoid defining a round ID through its own final catalog hash.

Restoration allocates fresh live IDs but aliases the original immutable parent nodes. It does not recreate historical unit IDs. Continue enforcing the complete allocator and current int32 loader limit.

### Partition atoms

Maintain a disjoint partition of **all rows**, including units without merge history.

An atom is a set of rows indistinguishable by every retained historical membership:

- A merge creates a node referencing immediate parents; it does not refine atoms.
- A genuine split divides every affected atom that crosses the split.
- Divided atoms retain their immutable identities as internal refinement nodes; new children partition them.
- Historical memberships referencing an old atom continue to mean all its descendants.
- Each export assigns compact **frontier slots** to current leaf atoms. Slots may change between exports; stable atom identities do not.

Represent membership through an authenticated set-expression DAG containing atom-subtree references and unions. Materialize split membership into atom references during export; future restoration must not depend on evaluating old predicates against mutable external data.

Do not duplicate expanded descendant-token lists at every merge depth.

### Merge history and splits

Each node records its kind, count, membership reference, creation provenance, and ordered immediate merge parents where applicable.

Keep two distinct relationships:

- Merge-parent edges determine Restore parents.
- Split provenance records where a split child came from, without making the whole parent restorable from that fragment.

Required behavior:

- Restoring `merge(A,B)` produces fresh aliases of `A` and `B`.
- Restoring a resulting merged parent again follows its own immediate merge edges.
- Splitting `M` produces genuine split children; neither fragment can restore all of `M`.
- Remerging split children creates a new merge whose immediate parents are those children.
- Older merge records remain archived even if no live unit currently has their exact membership.

Thus “every available earlier merge” means retaining its record and exact membership. Restoration remains valid only for a live unit with the appropriate complete membership. Do not silently restore a historical superset from a split fragment.

### Historical overlap

Historical nodes need not be disjoint: an old merge overlaps its later split children, and several historic merges can reuse the same parents.

Require disjointness only for:

1. The frontier atom partition.
2. Current live roots.
3. Immediate parents of each merge.

For every merge, parents must be pairwise disjoint and their union/count must equal the target. For every current root, its membership must equal the rows carrying that output cluster ID.

Replace the current global forest/reference rejection with DAG validation, cycle detection, and these scoped partition checks.

## Proposed attachment schema

Introduce parent-history **v2**, separate from summary-store versioning:

```text
_phy_parent_history/
  catalog.json
  rounds.bin
  nodes.bin
  memberships.bin
  atoms.bin
  frontier.bin
  live_roots.bin
  blocks.idx
  blocks.pack
```

`catalog.json` contains the coordinate identity, current revision, predecessor binding, journal digest, format capabilities, declared limits, counts, file sizes/hashes, and top-level binding. Use a small bounded header; put potentially large tables in paged binary files.

Tables contain:

- `rounds`: round identity and journal/provenance references.
- `nodes`: stable identity, kind, membership reference, count, immediate-parent references.
- `memberships`: canonical atom/union records.
- `atoms`: stable identity, refinement-parent/children, count.
- `frontier`: slot-to-leaf-atom mapping.
- `live_roots`: current cluster ID to immutable node.
- `blocks.idx`: fixed-size records with row interval, payload offset/length, codec, decoded size, and frame checksum.

Use explicit little-endian types, checked lengths/offsets, bounded fan-out, and iterative traversals. Reject unknown required capabilities.

### Block encoding

Start with **262,144 rows per block**. Carl’s recording has approximately 34,193 blocks; a 96-byte index record costs about 3.13 MiB.

Encode each block using the smallest measured payload:

- **DEFAULT_SPARSE:** sorted current cluster IDs and each ID’s modal frontier slot, plus sorted exception positions and exact replacement slots. Deterministic tie-breaking uses the smallest slot.
- **DENSE_LOCAL:** dictionary of frontier slots plus bit-packed local codes.
- **DENSE_GLOBAL:** bit-packed frontier slots directly, with no block dictionary.

Allow a compressed frame only when smaller than its raw candidate; otherwise store raw. Bound decompressor windows and output lengths.

A global per-unit default alone is invalid. The same current unit can contain several historical atoms, with proportions varying by block. Exceptions or dense codes preserve those distinctions.

Dense-global fallback is essential: repeating a large dictionary in every block could otherwise dominate storage.

For frontier size `A`, an unconditional raw fallback bound is:

```text
sum_blocks ceil(block_rows × ceil(log2(A)) / 8)
+ block headers/index
+ frontier and catalog tables
```

Use zero payload bits for `A=1`. This gives a concrete size bound without promising compression. Arbitrary split memberships can approach incompressible row labels; no lossless format guarantees all histories fit 16 GiB.

## Decode, export, and import

### Bounded decoder

Expose one storage-neutral interface for contiguous row ranges and selected row IDs:

1. Locate blocks arithmetically.
2. Read and verify only those frames.
3. Decode slots into a bounded buffer.
4. Evaluate requested membership against the block’s distinct slots.
5. Produce masks or selected memberships.

Sparse selected reads group row IDs by block. Avoid allocating an `N`-row array, expanding every historical node, or walking every unit for every block.

DEFAULT_SPARSE decoding uses the **current output assignments**, whose digest is bound into the attachment. Those assignments are present in the same curated output. It does not require the original sorting’s label file.

### Export

Integrate into the existing staged replay pass:

1. Import all available nodes, memberships, atom refinements, and provenance.
2. Compile the current journal and preserve imported node identities.
3. Stream source blocks, decode inherited atoms, and evaluate current operations.
4. Allocate refinements for atoms crossing new splits.
5. Encode resulting frontier memberships against projected output assignments.
6. Accumulate exact counts and partition evidence.
7. Finalize graph tables, round identity, hashes, and lineage binding.
8. Validate and atomically publish.

Use bounded metadata discovery for refinements; spill within staging if necessary. Do not accumulate an unbounded `(old_atom, split_signature)` dictionary.

For a new merge-only or label-only round, memberships need no refinement. Reuse an old frame only if its slot dictionary and assignment-dependent decoding remain valid; otherwise re-encode it.

The completed output contains every required history file. No predecessor symlink or absolute history path is allowed. Old round folders can then be removed.

### Import and preparation

During full-source preparation, authenticate all frames and validate row ownership/counts in bounded sequential reads. This is offline work; do not make a GUI action repeat it.

Selected packages contain:

- Selected frontier slots aligned to authenticated global row IDs.
- The required cumulative graph/catalog.
- History binding and selected-content digest.
- An optional full-source reference for fallback work.

To preserve existing restoration requirements, retain evidence for every nonempty historical component that may be restored. One representative per frontier atom is sufficient for membership coverage, subject to all existing sampling requirements.

If evidence/catalog budgets cannot accommodate this, fail preparation clearly. Do not silently omit parents or publish a package claiming complete restoration.

## Explicit budgets and failure behavior

Keep existing defaults initially:

| Resource | Default and rule |
|---|---|
| History disk | 16 GiB, including all attachment files |
| Catalog/index disk | 16 MiB total, including binary graph and block-index files |
| Frontier atoms | 65,535; explicit override supported |
| History working memory | 64 MiB incremental charged buffers/caches |
| Selected history | 64 MiB, including selected memberships and catalog |
| Graph growth | Explicit node, edge, total atom-record and membership-record caps |

The frontier cap alone is insufficient: repeated refinement can create many retired atom records. Enforce all graph caps and the serialized catalog limit.

Suggested 64 MiB working allocation: 16 MiB graph/index cache, 16 MiB frame/decode/codec workspace, 16 MiB membership/predicate masks, and 16 MiB output/accounting headroom. Reduce batches to fit. Account separately for the existing application baseline and operating-system page cache; do not describe this as a 64 MiB total GUI RSS guarantee.

Perform conservative preflight estimates, then enforce actual cumulative bytes while writing. If the estimate exceeds budget but compression might fit, a bounded staging attempt may proceed; it must stop at the limit and publish nothing.

Disk-free reservation also includes replay assignments, copied source assets, and staging overhead. History’s 16 GiB allowance does not cover those other files.

Never resolve budget pressure by dropping old merges, reducing membership precision, or silently disabling history. Report required/used bytes, atom counts, and the limiting budget.

## Timestamp and offline compatibility

Do not change existing summary-store v3 semantics.

- Continue reading legacy parent-history v1 and summary-store v1/v2/v3.
- Existing v3 `parent_token` values remain bound to their v1 partition catalog.
- Introduce **summary-store v4** for cumulative history: exact timestamps plus frontier slot and matching history binding/dictionary.
- Include the required graph and slot dictionary in the authenticated prepared snapshot so offline consumers can resolve memberships without source-folder access.
- Preserve exact tick offsets and scalar precision.
- Update summary, RP, correlogram, and amplitude-range consumers through the shared membership interface.
- A store without the required history capability must use authenticated source fallback or report unavailable. It must not ignore the inherited membership filter.

Preserve chronological ordering and row/token correspondence through unit-contiguous sorting. Timestamp ties must not detach membership slots from their amplitude rows.

Legacy v1 conversion wraps each existing historical reference in a namespace derived from its attachment binding. Preserve every available node and membership. Earlier topology already discarded by v1 exports cannot be recovered; record that boundary explicitly.

Use a new restore event version, proposed **v6**, with stable node references, immediate-parent semantics, current history binding, source revision, and fresh children. Continue interpreting v3–v5 journals unchanged.

## Pruning policy

Current live tables may exclude retired units. The historical catalog may not discard an earlier merge merely because it is unreachable from current live roots.

Permitted compaction:

- Deduplicate identical membership expressions.
- Share immutable nodes.
- Repack frames and indexes.
- Remove unreachable temporary encoding records after proving they have no history references.

Pruning historical nodes must be a separate explicit operation that changes the retention contract. Normal `--keep-parent-history` accumulates history until a declared budget refuses publication.

## Concrete implementation touch points

| File | Changes |
|---|---|
| `parent_history.py` | v1 reader adapter; v2 graph validator, block reader/writer, selected extraction; replace `_round_lineage` persistence |
| `runtime.py` | Stable node identities; DAG sharing; immediate restoration; paged/bounded lineage access |
| `curation.py` | v6 references and validation; membership interface; counts/evidence; fresh IDs and cleared metadata |
| `live_summaries.py` | Storage-neutral inherited expressions; bounded slot filtering; cache/binding invalidation |
| `replay_program.py` | Compile stable references; decode history attributes instead of assuming `TOKENS` ndarray |
| `replay.py` | Cumulative staged writer, reservations, source/selected correspondence, final lineage binding |
| `summary_store.py` | v4 capabilities, dictionary attachment, estimation, exact membership carriage |
| `refractory_store.py` | Reconstruct and filter cumulative memberships from timestamp snapshots |
| `supervisor.py` | Change normal restore calls from `recursive=True` to immediate parents; preserve undo/redo |
| `source.py` | History adapter/inventory; authenticate v2 without pretending the pack is a scalar `.npy` |
| Output validators | Independent v2/v6 checks; DAG partitions, identities, attachment inventory, migration boundaries |

Audit `correlogram_store`, `range_index`, and `range_intervals` consumers as part of the timestamp migration. Keep scientific counting changes outside this storage implementation.

## Required tests and benchmarks

**Regression fixtures**

- Four/five rounds: early merge, unrelated later edits, export/prepare repeatedly, delete earlier folders, restore the early merge exactly.
- Nested merges: one action restores immediate parents; another restores the next level. Fresh IDs, cleared metadata, undo/redo, save/reopen.
- Split, partial restore, remerge, and later-round restoration. Preserve archived merges without restoring supersets from fragments.
- Repeated numeric IDs/event indices across rounds, divergent branches, shared nodes, and cycle rejection.
- Two independent current roots; overlapping historic nodes accepted; overlapping live roots or merge parents rejected.
- v1 import retains available topology; v3–v5 replay remains compatible.
- Every codec, ties, dense incompressible blocks, atom-limit transitions, and empty memberships.
- Corrupt hashes, assignments, dictionaries, offsets, lengths, counts, and selected row order.
- Every budget failure leaves no published output.
- Missing selected evidence produces the existing explicit refusal.
- Offline v4 summary/RP/correlogram membership equals source-backed results after source removal; insufficient older stores fall back or report unavailable.

Replace the existing intentional one-round-loss test with cumulative acceptance while retaining a legacy-reader test for old files.

**Bounded benchmark plan — not run here**

Compare A/B/C on fixed row windows and synthetic distributions: merge-only, sparse splits, independent multi-round cuts, random/incompressible memberships, and repeated split/remerge.

Measure:

- Actual attachment bytes, separately for payload, dictionaries, index, and topology.
- Frontier and total historical atom growth.
- Sequential encode/decode throughput.
- Cold/warm selected-block read latency.
- Bytes decoded per GUI query.
- Peak charged memory and process RSS.
- Integrity-validation cost and budget-failure cleanup.

Use identical rows and operations for every codec. Include distributed windows and dense stretches; a single quiet prefix cannot establish whole-recording compression. Treat Carl’s reported delta sizes as a hypothesis to reproduce, not a measured atom-history result.

## Implementation sequence

1. Freeze identities, split semantics, retention policy, and four-round independent oracle fixtures.
2. Add v1 adaptation and the logical DAG; prove cumulative behavior on small fixtures.
3. Implement dense-global bit-packed blocks and all bounds first.
4. Add defaults/exceptions and local dictionaries, always retaining dense fallback.
5. Integrate atomic export/import and representative sampling.
6. Add v6 immediate restoration and GUI undo/redo coverage.
7. Add v4 timestamp/offline consumers.
8. Extend independent output-contract validation; run bounded compression/read benchmarks.
9. Before code handoff, run repository-required lint, formatting, relevant/full application tests, and documentation checks.

The design provides exact cumulative retention within explicit limits. Whether Carl’s complete historical refinement fits 16 GiB remains an empirical question; it must be measured without weakening that retention contract.
