# Evidence for Carl's November 28 plan

The owner's reconciled roadmap is [the plan](../carl-nov28-requests-plan.md). Reports record an investigation of PR #1428 at `e670a9a701fd881255e66f12d1572a3d4251a12b`; they do not establish that the proposed features are implemented.

- `selection-ui-review.md` and `lineage-data-review.md` are specialist reviews. The latter was corrected after the owner found that exported spike arrays remain available even though raw voltage and a temporary converted overlay are absent. Any suggestion that an expression DAG alone recovers old per-row labels is superseded by the plan's explicit partition-sidecar contract.
- `numerical-checks.json` records counterexamples in the current kernel and RP deduplication.
- `grid-oracle.py` and its JSON result independently check the selected proposed grid and merge algebra; this is not a production-kernel test.
- `slice-baseline.py`/JSON and `indexed-baseline.py`/JSON capture executed exploratory baselines. Scripts refer to local data paths and import the pinned phy source; recreate a managed checkout at the named revision and set `PYTHONPATH` to it. The original managed investigation checkout is removed after review. Indexed store paths are existing temporary lab artifacts, not portable dataset downloads. Measured phases exclude the costs explicitly listed in the plan/provenance.
- `focused-tests.log` records 62 passing baseline tests. Coverage percentages describe a narrow run and are not release evidence.
- `sol61-high-audit.md` preserves the first independent GPT-6.1 Sol high audit and its not-ready verdict; subsequent reconciliation is documented in the plan and `sol61-high-final-audit.md`, which accepts it as a gated roadmap subject to two clarifications now incorporated. Links into the temporary checkout identify exact code paths/lines at the pinned revision; use that commit after checkout cleanup.
- `provenance.json` and `SHA256SUMS.json` identify the investigation settings and retained artifacts. Benchmarks have uncontrolled page caches and do not validate the exact 1,026-hour shanks in Carl's PDFs.

Runtime repository files and source datasets were not modified. These design/evidence files are the only deliverable changes made by this investigation; no commit, push or GitHub write was performed.
