# December 1 follow-up plan: audit resolution

Application source reviewed: `ffcaaf41029bc428eca73e121a66b21bce756d7a`.
No application implementation was changed during this planning turn.

The requested independent GPT-6.1 Sol **high** audit ran through the user-authorized
`ibl` Codex profile at default tier, with read-only filesystem tools and no nested
agents. A GPT-6.1 Sol medium worker independently reviewed storage/lineage.
A cheap GPT-6-luna low worker collected inventory evidence but failed to return
its report under read-only permissions; its denied write was not retried. The
owner directly verified CPU, memory, filesystem and benchmark facts instead.

The [first high audit](sol61-high-audit.md) rejected the initial complete design
until eight contracts were fixed. It independently enumerated **224** small
boundary/tied-timestamp cases supporting the proposed later-row ownership rule.
It did not validate a parallel implementation or launch large benchmarks.

The [delta audit](sol61-high-delta-audit.md) accepted seven amended contracts and
specified one final precise rule for history membership certification. Its
in-memory probes checked late-block refinement and heap tie ordering. The owner
incorporated the exact final rule into contract 2 and its oracle gate; the auditor
explicitly stated that after this amendment the sequence is ready for gated
implementation. This is conditional roadmap acceptance satisfied by that textual
amendment, not a third independent audit of final application code.

| Required amendment | Final contract |
| --- | --- |
| Refine complete row-local history before emitting final codes | 1: complete journal projection, prefix DAG, final zero-based codes, late-block oracle |
| Reachable archived partitions and precise v1 migration | 2: explicit earlier-partition choice, exact proof/certification, verified backfill and unknown boundaries |
| No journal/round-ID hash cycle | 3: local current-round references, frozen journal, revision, round ID, qualified nodes, final binding |
| Duplicate decisions preserve actual source rows | 4: shared complete resolver with uint64 rows, stable ties and whole-unit invalidation |
| Bitmap completion and global budgets | 5: exact coverage/finalization, single byte writer, charged queues/components, shared context |
| No context-context counting | 6: validated context seed, later-row ownership, admission before mutation |
| Offline row order and bounded cursor memory | 7: incremental delta stream/raw fallback, global heap heads, admitted worst-case bytes |
| Avoid per-task histogram I/O explosion | 8: one persistent histogram per worker and one final checked reduction |

**Final certification clarification:** A new predicate can cut a prepared atom.
Sampled evidence and counts cannot prove its full membership. Only a certificate
for the exact expression/node or a bounded structural proof permits an earlier
partition to be offered. Other cases wait for explicit offline refinement/export
and preparation. This preserves the requested cross-round guarantee and rejects
unsafe in-session guesses.

The bounded codec prototype reports **12 exact** cases over 500,000 real ordered
rows with synthetic merges/splits; source stats are unchanged. The template and
cluster slices happen to match, so favorable compression is not an independent
five-round result. Runtime multicore speed, complete production storage, cold
reads and real full-scale memory remain future acceptance gates in the plan.

Artifacts:

- [Final plan](../carl-dec1-followup-plan.md)
- [Storage investigation](storage-review.md)
- [Prototype](benchmark_history_codec.py), [measurements](history-codec-prototype.json)
- [First high audit](sol61-high-audit.md), [delta audit](sol61-high-delta-audit.md)

Stopping point: a concrete audited plan and bounded feasibility evidence. No
implementation, new full test gate, PR write, merge or release is claimed here.
