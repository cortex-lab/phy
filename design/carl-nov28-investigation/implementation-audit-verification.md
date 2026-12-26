Verified **`2cb4d589fa3e80f2d8207afec22b3efa2215f606`**. Both original P1 reproductions are resolved; no residual blocker found within these two fixes.

- **Ancestry:** local nested merge trees survive immediate-parent restoration. Imported components remain opaque round boundaries, so the fix does not restore deeper ancestry. The original in-memory reproduction passes; the added three-round regression checks exported assignments against original labels.
- **Delivery:** terminal demand completion blocks subsequent fast deliveries. The original integrity-error reproduction now preserves empty results and the error message. Early fast delivery and subsequent demand replacement still work.

Validation used read-only in-memory probes with the main `.venv` interpreter. Reviewed the added regressions but did not rerun their full-export/Qt execution or the owner’s reported 89 passing tests. Normal GUI import encountered the read-only Matplotlib cache restriction.

Checkout remained clean. No broader re-audit or implementation changes.