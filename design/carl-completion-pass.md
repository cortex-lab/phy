# Carl's feature completion pass

Local work started 2026-12-04 from b3c08696. Publication remains deferred until
integration review and validation; no automatic merge or release.

Priority and scope follow Carl's clarification: full-recording correlograms,
then CPU computation speed, then defects in existing parent restoration.
Installation projects and separate extended soak campaigns are excluded.
Original data is read-only; benchmarks use owned copies of Carl's recordings.

One integration owner edits the demand engine, native counter and service.
One independent worker owns identified Windows portability/resource fixes.
A GPT-6.1 Sol high audit checks difficult accounting and counting decisions.

## Acceptance checks

- Demand counts retain raw and compact default-radius evidence, with orientation,
  membership, source and timestamp authentication. Default correction switches
  after the first edited-membership demand must not scan recording rows again.
- Both counting products use one native sweep when available and exact NumPy
  fallback otherwise. Cancellation and failed authentication cannot warm caches.
- Shared counting is restricted to memberships with a structural proof of
  disjointness. Generic overlapping-membership counting remains exact.
- Cache products are bounded together, shared with the fast worker, and become
  available without waiting for another recording I/O lease.
- Diagnose and repair known platform failures without weakening integrity,
  cleanup or large-history memory admission assertions.
- Independent integer oracles, compiled/fallback parity, focused regressions,
  real-data timing and the repository's full validation gates pass on the final
  source. Record unsupported hardware/data limits explicitly.

Stop when this bounded scope is locally implemented, audited and validated,
with no known relevant failing gate. Review the final commits and evidence
before any push. The unavailable B01_1171 dataset and native Windows/macOS
execution remain external acceptance limits; never claim their performance or
platform results from Linux simulations.


## Completion

Runtime implementation is committed through `9957fe8f`. The final full gate,
Python 3.10, native Qt, compiler-free wheel, build and documentation checks pass.
The high Sol 6.1 audit reports no outstanding implementation blocker. Detailed
scope, timing boundaries and reproducible receipts are in
`design/carl-completion/README.md` and `validation.json` there. Publication follows
this final local readiness review; the PR remains a draft and unmerged.
