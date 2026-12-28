# Progress

Cross-session memory for kagiana: what exists, what is measured, what is not done, and what to
pick up next. Read this first, then `CLAUDE.md`.

Last updated 2026-12-28. The revised paths for #4 through #11 passed all seven CUDA tests.

## Changes in this series

- 3D starts with no existing conformers. A timeout retains only confirmed poses. A positive
  count still makes a hit. Optional `--max-pose-rmsd` applies a proper rotation fit to each
  embedded assignment and adds `best_pose_rmsd`. The GPU ensemble's `best_rmsd` is separate.
- The default 3D GPU path checks features on the original molecule before adding H and never
  rejects by sampled RMSD. Only `--approximate-prefilter` takes that risk.
- 2D checkpoints include the selected backend, diagnostics and atomic CSV pieces until the
  final files are ready. Both commands validate numeric parameters and column conflicts
  before opening run state. Bin failures in library rows now carry the reference advice.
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

The README now reports a run of `python scripts/benchmark_cpu.py --rows 50000 --jobs 1 4 12`
on macOS arm64, Python 3.11.17, RDKit 2026.09.2, with 12 logical CPUs. Each mode found
1,000 hits at all three worker counts. The script compared all columns except elapsed time.

Historical measurement on 50,000 synthetic rows, 12 cores, in seconds. The original generator
and exact inputs were not retained, so these numbers are archived here only.

| Mode | `--jobs 1` | `--jobs 4` | `--jobs 12` |
|---|---|---|---|
| `pharm3d` | 24.8 | 8.0 | 4.0 |
| `pharm2d` | 4.3 | 1.9 | 1.3 |

Peak resident memory in `--large` mode follows the chunk width, not the hit count: 100 MB at
`--chunksize 2000` and 122 MB at `--chunksize 25000`, for a library with 14,539 hits.

On 2026-12-28 the GPU image ran the source from `bbb9783` on one NVIDIA RTX PRO 6000 Blackwell
Server Edition (compute capability 12.0, driver 595.112.07) with Python 3.12.3, nvMolKit 0.7.0,
torch 2.11.0+cu128 and RDKit 2026.03.6. After correcting three tests that assumed CPU execution
or repeatable free conformers, the full suite passed 270 tests and skipped the two that require
an unavailable GPU. The READMEs give the device test commands.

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
  design with diagnostic fits by default.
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
  method differs (fork on Linux, spawn on macOS) and the worker pool is the part most sensitive
  to it.
- `docker` builds the CPU image and smoke-tests it. The GPU image is not built: it needs
  `linux/amd64` and its wheels are large.

## What to pick up next

1. **Measure the GPU path at a size where it could pay.** The agreement runs were ten molecules,
   where CUDA start-up is the whole cost. The open question is the crossover: at what library size
   does each mode beat the CPU, and for 2D whether fingerprint generation dominates so thoroughly
   that the device never does. That decides whether the 2D GPU path is worth keeping.
2. **Investigate worker startup on CUDA hosts.** Python 3.12 warned about calling `fork()`
   from a multithreaded process. No deadlock occurred in the device runs. Keep the deadline
   and worker replacement tests in view when evaluating other start methods.
3. **Decide the GPU image's base.** It builds on `nvidia/cuda:12.9.1-runtime-ubuntu24.04` and
   worked on a compute-capability 12.0 card, which is newer than the toolkit the wheels were built
   with. That is worth a note if a newer nvMolKit changes its pinning.
