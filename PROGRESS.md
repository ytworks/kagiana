# Progress

Cross-session memory for kagiana: what exists, what is measured, what is not done, and what to
pick up next. Read this first, then `CLAUDE.md`.

Last updated 2026-12-28. All eight CUDA tests passed on `6d8b875` before the latest warning changes.

## Changes in this series

- Both modes publish all rows in `R.csv` and hits in `R_screened.csv`, without a pandas index.
  `--no-all-rows` suppresses the former. Chunks stay in the state directory until the final
  CSVs and diagnostics have been published. The key covers the filename and output format.
- 3D starts with no existing conformers. Every constrained pose gets a proper-rotation fit.
  `best_pose_rmsd` includes rejected poses. Without `--max-pose-rmsd` every confirmed pose
  counts. In that mode, a query with at least four points warns once about mirror hits if
  the RMS distance to its best-fit plane exceeds 0.05 Å. A timeout keeps only confirmed
  results, and a positive count still makes a hit.
- Strict 3D `auto` skips GPU detection. Explicit GPU screening measures `best_rmsd` using
  ETKDGv3 seed 42. Only `--approximate-prefilter` permits sampled RMSD rejection.
  When 3D runs on the CPU, it reports that the flag was ignored and reuses the same
  resume key as a strict CPU run. The JSON summary keeps the note even with `--quiet`.
- Both commands reuse one pool across chunks and grow it lazily. GPU runs always use spawn.
  The integrated device suite produced no Python 3.12 multithreaded fork warnings.
- Both commands validate numeric parameters, column conflicts and input/output path collisions
  before opening run state. Bin failures in library rows carry the reference advice.
- GPU 2D packs whole words for nvMolKit and bounds popcount batches by width. Both paths
  produced the CPU scores on a Blackwell card.

## State

Both screening modes work and are exercised on real data. The CLI is `kagiana` with four
subcommands.

| Part | State |
|---|---|
| `pharm2d` | Works. 2D pharmacophore fingerprints against one reference molecule; Tanimoto, Dice and Simpson from one intersection count |
| `pharm3d` | Works. Feature match, distance bounds, assignment enumeration, constrained embedding; scored by poses embedded |
| CPU parallelism | Works and measured. Worker processes, results in input order |
| Timeouts | Works. Worker killed on its deadline; verified on real data (Suramin at 10 s) |
| `--resume` | Works. Driven by a recorded generation key, not by file existence |
| GPU 2D | Scores identical to the CPU backend, largest difference 0 |
| GPU 3D | Same default hits as the CPU backend, `match` and `numMatch` identical on every row |
| Docker CPU | Built and run, including inside the container |
| Docker GPU | Built and run on a Blackwell card |

## What is measured

Mac CPU scaling from `ba15824`, measured with
`python scripts/benchmark_cpu.py --rows 50000 --jobs 1 4 12 --repeats 3`.
On macOS arm64, Python 3.11.17, RDKit 2026.09.2 and 12 logical CPUs, each mode found
1,000 hits at each worker count. Median wall seconds and rows per second (in parentheses)
include CLI startup and publication. The machine was shared. These times use the final
benchmark and CSV validation code. An earlier series during integration ran under higher
load and had much wider variation, up to 91.628 seconds for a single 2D worker.

| Mode | `--jobs 1` | `--jobs 4` | `--jobs 12` |
|---|---|---|---|
| `pharm2d` | 18.222 (2743.9) | 7.514 (6654.1) | 6.883 (7264.2) |
| `pharm3d` | 19.298 (2591.0) | 6.988 (7155.4) | 6.167 (8107.9) |

On the shared Linux host, the comparison at `502e56a` used one Blackwell GPU and four
logical CPUs, 4 workers, chunks of 5,000, and the same synthetic cycle as on Mac. The
60 CLI executions covered all combinations of size and policy below with three repeats.
Each cell gives median wall seconds and throughput (rows/s). The benchmark command is in
the READMEs. Subsequent changes added filename safeguards and hit-count checks.

| Rows | 2D CPU | 2D GPU | 3D CPU | 3D GPU | 3D GPU approximate |
| --- | --- | --- | --- | --- | --- |
| 1,000 | 0.676 (1478.7) | 2.883 (346.9) | 0.570 (1755.3) | 3.605 (277.4) | 3.480 (287.3) |
| 10,000 | 2.033 (4919.2) | 4.278 (2337.5) | 1.393 (7176.4) | 10.538 (948.9) | 10.472 (954.9) |
| 50,000 | 7.903 (6326.4) | 10.459 (4780.6) | 5.433 (9202.6) | 43.026 (1162.1) | 42.698 (1171.0) |
| 100,000 | 15.516 (6445.0) | 18.451 (5419.8) | 10.089 (9911.9) | 80.412 (1243.6) | 80.603 (1240.6) |

CPU and strict GPU scores and hits agreed. No sampled fit exceeded the 1.5 Å cutoff in
these runs, so approximating saved no constrained fits and lost no CPU hits. Neither GPU
path overtook CPU within the measured range. This is a low-diversity workload and the
card was shared. Keep the 2D GPU implementation for now and measure diverse inputs before
changing its default.

Historical measurement on 50,000 synthetic rows, 12 cores, in seconds. The original generator
and exact inputs were not retained, so these numbers are archived here only.

| Mode | `--jobs 1` | `--jobs 4` | `--jobs 12` |
|---|---|---|---|
| `pharm3d` | 24.8 | 8.0 | 4.0 |
| `pharm2d` | 4.3 | 1.9 | 1.3 |

Peak resident memory in `--large` mode follows the chunk width, not the hit count: 100 MB at
`--chunksize 2000` and 122 MB at `--chunksize 25000`, for a library with 14,539 hits.

On 2026-12-28 the GPU image ran the source from `6d8b875` on one NVIDIA RTX PRO 6000 Blackwell
Server Edition (compute capability 12.0, driver 595.112.07) with Python 3.12.3, nvMolKit 0.7.0,
torch 2.11.0+cu128 and RDKit 2026.03.6. All eight GPU tests passed. The full suite passed
304 tests and skipped the two that require an unavailable GPU. The run treated multithreaded
fork deprecation warnings as errors. On Mac, 298 passed and all eight GPU tests skipped.
The READMEs give the device test commands.

The repeatability check initially passed but failed on a subsequent run with a 0.00001 Å
tolerance. Across 32 repeats of the ten-row batch at 0.5 Å with seed 42, the largest
within-row range of sampled fits was 0.00001561 Å. Rejection decisions agreed every time.
The regression checks both sides of the cutoff and allows 0.0001 Å absolute diagnostic
variation. The production cutoff is unchanged.

| Check | Result |
|---|---|
| `backends` reports the device | Yes — the published wheels work on a GPU newer than their CUDA |
| 2D scores against the CPU backend | Identical, largest difference 0 |
| 3D hits against the CPU backend | The same four molecules |
| 3D `match` and `numMatch` per row | Identical on every row |
| Hits lost with the default policy | 0 |
| Approximate rejection at 0 Å | All five measured rows rejected, including the four CPU hits |
| GPU popcount on 4,197 rows of 6,396 bytes | Peak live PyTorch tensor allocation rose by 68,803,072 bytes |

An additional check used 65,536 synthetic packed rows of 6,396 bytes. Both GPU implementations
matched CPU intersection counts exactly. Peak additional PyTorch allocations were 419,437,056
bytes for nvMolKit and 67,110,400 bytes for popcount. These measurements exclude memory outside
the PyTorch allocator. They cover the comparison step only.

The previous CLI run on driver 595.99.02 took 0.1 s on CPU against 1.8 s (2D) and 2.1 s (3D)
on GPU for ten molecules. Those timings predate the review fixes.

On the GPR17 antagonist set (44 molecules), 2D similarity to SAR-2 ranks all 12 selective
meta-substituted compounds above every non-selective one; ROC AUC 0.931 for selective against
non-selective. The separation is driven by the linker class and by meta/para, not by selectivity
as such: the carboxamide meta/para pair has *identical* fingerprints, so 2D cannot tell them
apart at all with those bins.

## Decisions worth not relitigating

- **The timeout kills a process.** Nothing else can stop work inside RDKit's C++ layer. See
  `docs/reliability.md`.
- **GPU 3D cannot use constrained embedding.** The GPU embedder takes no bounds matrix and no
  coordinate map, which is how a pharmacophore constraint is expressed. Hence the two-stage
  design with diagnostic fits on explicit GPU runs.
- **GPU 2D offloads only the similarity matrix.** Building a 2D pharmacophore fingerprint is RDKit
  graph work. The gain is bounded by that, and the README says so.
- **`--timeout` does not cover the GPU prefilter.** Documented rather than fixed; a per-molecule
  interruption point inside a batched device call would defeat the batching.
- **Library cells are read as text.** Settled after a review finding: type inference turned
  `00123` into `123` and `NA` into a blank.
- **`None` in a pass-through column.** Raised as a defect, then withdrawn: `None` and a blank both
  mean "not applicable" here, and the proposed fix introduced a worse hazard (a blank SMILES cell
  becoming RDKit's atomless molecule). The blank-cell guard was kept; the rest was not.

## Things the code refuses to do, on purpose

- Guess at a molecule. A cell that does not describe one is reported.
- Fall back to the CPU when `--backend gpu` was asked for. Exit code 2 instead; nvMolKit has no
  CPU fallback of its own, and a run that asked for a device should not quietly become a CPU run.
- Accept a feature family the fdef does not define. A misspelt family matches nothing, which looks
  exactly like a library in which nothing matched.
- Accept a non-finite feature coordinate.
- Delete a state directory it cannot show it created.
- Report a pose count above `--max-poses × --conformers`.

## CI notes

- `lint` runs `ruff` and `scripts/check_readme_pair.py`.
- `test` runs on Ubuntu and macOS for Python 3.11, 3.12 and 3.13. Both platforms matter: the start
  method differs (fork on clean single-threaded Linux, spawn on macOS) and the worker pool is the part most sensitive
  to it.
- `docker` builds the CPU image and smoke-tests it. The GPU image is not built: it needs
  `linux/amd64` and its wheels are large.

## What to pick up next

1. **Export aligned poses.** Next milestone: write hit poses aligned to the query in SDF so
   users can inspect binding modes and clashes in a pocket.
2. **Measure chemically diverse libraries.** Compare CPU and GPU on feature-rich ChEMBL or
   ZINC subsets before revisiting the GPU preference for `pharm2d --backend auto` or
   default worker counts. The repeated eight-SMILES workload has a low feature pass rate.
3. **Measure the cost of 3D progress reports.** Only batch reports if a timeout midway
   through an assignment still preserves every confirmed hit and the best fit reported
   by the deadline, including the first pose.
4. **Decide the GPU image's base.** It builds on `nvidia/cuda:12.9.1-runtime-ubuntu24.04` and
   worked on a compute-capability 12.0 card, which is newer than the toolkit the wheels were built
   with. That is worth a note if a newer nvMolKit changes its pinning.
