# Inherited-history performance checks

Linux x86-64, i9-14900K, Python 3.12. The input is synthetic. These are
single local runs with filesystem caching and concurrent development activity.
They do not measure interactive latencies or predict a fixed runtime on the
6.27 or 9.52 billion spike recordings.

## Two rounds

Run from the repository root in an environment with the development dependencies.
Use a disposable local directory with several GB free. Each run writes a new
output directory. Reuse the same input directory for comparisons, with a different
output name. The benchmark does not overwrite existing outputs.

```bash
export PYTHONPATH=.
bench=design/carl-dec17-validation/benchmark.py
uv run --no-sync python "$bench" /tmp/phy-rounds-20m four
uv run --no-sync python "$bench" /tmp/phy-rounds-20m one --workers 1
uv run --no-sync python "$bench" /tmp/phy-rounds-100m four --rows 100000000
```

The first round merges four groups from 615 original units. The second round
restores two groups to new IDs and merges the other two with an untouched unit.
Both applications keep parent history. The benchmark checks **every row**
against the known original ID, independent of both replay implementations.
It also resolves one inherited unit from the original source with the derived
disk cache disabled. No amplitude index is attached. The test case has
simpler ancestry and a smaller catalog than Carl's. Split and nested-restore
coverage comes from the pytest fixtures.

| Input | Workers | Total second apply | Verification span | Uncached live summary | Sampled anonymous RSS | Sampled file RSS |
|---|---:|---:|---:|---:|---:|---:|
| 19,999,800, original 62ef8c48 | 4 | 88.79 s | 78.58 s | 5.41 s | — | — |
| 19,999,800, updated | 4 | 11.79 s | 1.29 s | 1.74 s | 183 MiB | 829 MiB |
| 100,000,000, updated | 4 | 51.14 s | 6.48 s | 8.54 s | 186 MiB | 3,886 MiB |

Verification spans the first through last verification progress events and
excludes initial setup and the first batch. Total time includes those costs.
The original numbers came from the same 20M fixture before editing, with the
cold summary request measured separately. Peak process RSS for the 20M apply
was 1,041,240 KiB originally and 1,035,104 KiB after the change. The two
RSS columns above are independent maxima sampled at progress events from
Linux /proc/self/status. This is evidence of little growth in anonymous
memory on these inputs, not an upper bound or a claim that RSS is constant.

20M output spike_clusters.npy SHA-256, identical before and after and in
a one-worker cross-check:

```text
78718a21737b765d5dc054f97eaad5780b42b93b2e13ff128ccd5dca3c647afa
```

## Storage

On a copy of the 20M bounded package, a timestamped history row store and
amplitude index used 357,741,956 bytes under a 425,293,864-byte cap.
The worst-case published estimate was 583,292,264 bytes. The fixed-pattern
synthetic order compressed particularly well (895,837 bytes). The temporary
uncompressed row-order file alone needed 159,998,400 bytes during construction.
The measured build took 4.3 seconds for rows and 120.9 seconds including the
index. No index construction speedup is claimed.

Alternating full and compact saves for the same 138,615 bounded rows yielded
1,114,133 and 5,152 bytes per generation respectively. Reopens matched the
original assignment vector. The ratio depends on journal and metadata sizes.
Compact saves are opt-in and do not shrink existing generations.
