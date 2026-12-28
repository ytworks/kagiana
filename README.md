# kagiana

[![CI](https://github.com/ytworks/kagiana/actions/workflows/ci.yml/badge.svg)](https://github.com/ytworks/kagiana/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![Python 3.11](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue.svg)

**English** | [日本語](README.ja.md)

kagiana screens a SMILES library against a pharmacophore, in two modes: 2D fingerprint similarity
to one reference molecule, and 3D matching by constrained embedding. The command line is built for
programs rather than people: non-interactive, self-describing, with stable exit codes.

Give it a CSV with a SMILES column and it appends score columns, leaving every other column exactly
as it found it. Screening runs across CPU cores, no single molecule can stall a run, and a CUDA
path is available for the heavy parts.

**Which mode to reach for.** A pharmacophore is a hypothesis about the features a binder has to
present. When the hypothesis is one molecule already known to work, use `pharm2d`: it compares
topological feature signatures and ranks a library by similarity to that reference.
See [Measured scaling](#measured-scaling) for a synthetic workload. When the hypothesis is a
geometry — feature types at
coordinates, taken off a crystal structure or a docked pose — use `pharm3d`: it asks whether each
molecule can actually adopt a conformation that puts those features where the query wants them, and
reports the pose count and the best geometric fit.

> **Status: version 0.1, in development.** Both the CPU and the GPU paths have been run; see
> [Verification status](#verification-status) for what was measured on which hardware.

- [Features](#features)
- [How it works](#how-it-works)
- [Requirements](#requirements)
- [Installation](#installation)
- [Quickstart](#quickstart)
- [Input files](#input-files)
- [Output files](#output-files)
- [CLI reference](#cli-reference)
- [Parallelism and timeouts](#parallelism-and-timeouts)
- [Resuming](#resuming)
- [GPU acceleration](#gpu-acceleration)
- [Troubleshooting](#troubleshooting)
- [Development](#development)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [Verification status](#verification-status)
- [License](#license)

## Features

- **Two screening modes.** 2D pharmacophore fingerprints, and 3D matching by constrained
  embedding.
- **A deadline per molecule.** A molecule whose embedding fails to converge is abandoned and the
  run continues.
- **Multicore.** Molecules are screened across worker processes, with results in input order and
  identical whatever the job count.
- **Resumable.** An interrupted run picks up from what it recorded as finished, not from whichever
  files happen to exist.
- **Built for programs.** Data in CSV, progress on stderr, a status on every row, a reason for
  every failure, a machine-readable run summary and meaningful exit codes.
- **Your columns are yours.** Cells this tool does not score are passed through as written.

## How it works

**2D.** The reference molecule and each library molecule become 2D pharmacophore signatures. Three
similarity scores come from a single intersection count, so they always agree with one another; a
row is kept when it clears all three cutoffs.

**3D.** For each molecule: check that it carries the required feature types at all, derive its
distance-bounds matrix, enumerate the feature-to-atom assignments whose distances fit the query,
and try to embed a conformer under each. By default the score counts all embedded poses.
Pairwise distances alone cannot distinguish a non-coplanar arrangement of four or more feature
points from its mirror image. Without `--max-pose-rmsd`, the CLI warns once if the root mean
square distance of the points from their best-fit plane exceeds 0.05 Å. This tolerance
affects only the warning. The JSON summary retains the warning even when `--quiet` hides it
on stderr.

Use `--max-pose-rmsd F` to count only poses whose assigned features align to the query within
`F` Å RMSD. The fit uses the fdef feature weights, translation and a proper rotation, without
reflection. A loose threshold can still accept a mirror image. Rejected poses consume the same
generation budget. The count depends on the number of assignments and conformers explored.

Each constrained embedding task has a per-molecule deadline. The heavy part of 3D screening
happens inside RDKit's C++ layer, where a Python-level interrupt never arrives, so the parent
kills the worker outright when its deadline passes and starts a replacement.

## Requirements

- Python 3.11 or newer
- RDKit, pandas, numpy, tqdm (installed with the package)
- For the CUDA path: Linux x86_64, an NVIDIA GPU of compute capability 7.0 or newer, driver 560.28
  or newer, and a CUDA build of PyTorch

## Installation

Install from a checkout:

```bash
git clone https://github.com/ytworks/kagiana.git
cd kagiana
uv venv --python 3.11
uv pip install -e .
```

For the test suite, install the dev extra instead:

```bash
uv pip install -e ".[dev]"
```

For the CUDA path, on a machine that has one:

```bash
uv pip install --torch-backend=cu128 -e ".[gpu]"
```

Check what the machine can do:

```bash
kagiana backends --json
```

### Docker

```bash
docker build -f docker/Dockerfile.cpu -t kagiana:cpu .
docker run --rm \
    -v "$PWD/examples:/work/data:ro" -v "$PWD/results:/work/results" \
    kagiana:cpu pharm3d \
        --library /work/data/library.csv \
        --pharmacophore /work/data/pharmacophore.csv \
        --out /work/results/pharm3d.csv
```

The GPU image needs an x86_64 host with the NVIDIA Container Toolkit:

```bash
docker build --platform linux/amd64 -f docker/Dockerfile.gpu -t kagiana:gpu .
docker run --rm --gpus all kagiana:gpu backends
```

Or with Compose, which mounts `./data` and `./results`:

```bash
docker compose -f docker/docker-compose.yml --profile cpu run --rm cpu backends
docker compose -f docker/docker-compose.yml --profile gpu run --rm gpu backends
```

## Quickstart

These commands run as written from a checkout, against the inputs in [`examples/`](examples/README.md).
Output directories are created as needed.

```bash
# Check the inputs first; nothing is screened
kagiana validate --library examples/library.csv \
    --pharmacophore examples/pharmacophore.csv --json

# 2D: score a library against one reference molecule
kagiana pharm2d \
    --library examples/library.csv \
    --query examples/reference.csv \
    --params examples/params.json \
    --out results/pharm2d.csv

# 3D: count the poses each molecule can adopt that satisfy the query
kagiana pharm3d \
    --library examples/library.csv \
    --pharmacophore examples/pharmacophore.csv \
    --out results/pharm3d.csv
```

### The example inputs

| File | Used by | Contents |
| --- | --- | --- |
| `examples/library.csv` | `--library` | Ten molecules, columns `ID`, `SMILES`, `vendor_note` |
| `examples/reference.csv` | `pharm2d --query` | The reference molecule |
| `examples/pharmacophore.csv` | `pharm3d --pharmacophore` | Three feature points |
| `examples/params.json` | `pharm2d --params` | Signature parameters and the three cutoffs |

`library.csv` holds one row that is deliberately not a valid SMILES, so a first run shows what a
failing row looks like: it is reported with a reason and the run still exits 0. There is no fdef
among them, because none is needed: see [Feature definitions](#feature-definitions).

`--jobs` is left out above because these libraries are tiny; see
[Parallelism and timeouts](#parallelism-and-timeouts) for when raising it helps and when it does
not.

## Input files

### Library CSV

A `SMILES` column is required. Every other column is carried through to the output untouched: cells
are read as text, so an identifier of `00123` does not come back as `123` and a note of `NA` does
not come back empty.

Rename any input column that would collide with a score or diagnostic column before screening.
Both screening commands and `validate` report such collisions as input errors. For validation,
`--params` or `--query` selects the 2D columns and `--pharmacophore` selects the 3D columns.
Specifying both modes or neither checks both sets.

```csv
ID,SMILES,vendor_note
LIB-001,NCCc1ccc(O)cc1,dopamine-like
LIB-002,NCCc1ccccc1,phenethylamine
```

### Reference molecule CSV

For `pharm2d --query`: a `SMILES` column, of which **the first row** is the reference molecule.
Later rows are ignored, so a file with extra columns or extra molecules is accepted as it is.

```csv
SMILES,name
NCCc1ccc(O)cc1,reference ligand
```

### Feature-point CSV

For `pharm3d --pharmacophore`: one feature point per row, with the columns `feature_type`, `X`,
`Y`, `Z`. **At least two points are required.** Every coordinate must be a finite number, and
`feature_type` must be a feature family the fdef file defines; a misspelt one is an input error
rather than a run that reports no hits.

```csv
feature_type,X,Y,Z
Donor,-3.606,0.408,0.856
Acceptor,4.101,0.237,-0.398
Aromatic,1.412,-0.215,-0.031
```

Pairwise distance bounds come from these coordinates: for every pair at reference distance `d`, the
lower bound is `max(0, d - limit_lower)` and the upper bound is `d + limit_upper`. **All** feature
points must be satisfied.

### Feature definitions

Which chemical features exist at all is decided by an fdef file. Without `--fdef`, that is the
`BaseFeatures.fdef` RDKit installs with itself: 27 features over eight families — `Donor`,
`Acceptor`, `Aromatic`, `Hydrophobe`, `LumpedHydrophobe`, `NegIonizable`, `PosIonizable` and
`ZnBinder`. kagiana carries no definitions of its own, deliberately: RDKit's travel with the RDKit
a run imports, so a result stays traceable to a version of them.

Print the path in use with:

```bash
kagiana validate --library your-library.csv --json
```

`--fdef` overrides it with a file of your own, and is the way to narrow or extend the vocabulary.
The families the fdef defines are what `feature_type` in the feature-point CSV and `skip_feature`
in the params JSON may name; `validate` checks every feature type against the fdef in use before
any worker starts, so a typo is caught in under a second rather than after a library-long run.

Two consequences worth knowing. The default comes from the installed RDKit, so **upgrading RDKit
can change what a molecule matches** — `--resume` notices, because the fdef's identity is part of
the key a run records, and re-screens rather than mixing results from two sets of definitions. And
the richer a fdef is, the more likely `pharm2d` is to need wider distance bins; see
[Troubleshooting](#troubleshooting).

### params JSON

For `pharm2d --params`. All seven keys are required; there are no hidden fallbacks.

```json
{
  "n_maxpoint": 3,
  "bins": [[0, 2], [2, 3], [3, 6], [6, 7], [7, 8], [8, 9], [9, 10], [10, 11], [11, 12]],
  "skip_feature": ["ZnBinder"],
  "chunksize": 100000,
  "tanimoto_cutoff": 0.6,
  "simpson_cutoff": 0.6,
  "dice_cutoff": 0.6
}
```

`n_maxpoint` is the largest feature-point count in a signature, and must be 2 or 3. `bins` are topological distance bins, given as a non-empty list of
`[lower, upper]` pairs with finite bounds satisfying `0 ≤ lower < upper`. `skip_feature` names families to leave out and
may be a list, a single string, or null. `chunksize` is how many library rows are read at a time and
must be at least 1. All cutoffs must be finite and in [0, 1]. A row is kept only when it clears **all three** cutoffs.

The three cutoffs and `chunksize` can be overridden on the command line; `n_maxpoint`, `bins` and
`skip_feature` cannot, so a run's fingerprints always match its params file.

## Output files

### Columns

Score columns are appended to the input columns, followed by diagnostic columns.

| Mode | Score columns | Diagnostic columns |
| --- | --- | --- |
| `pharm2d` | `tanimoto`, `dice`, `simpson` | `status`, `elapsed_s` |
| `pharm3d` | `match`, `numMatch` | `status`, `elapsed_s`, `stage`, `best_rmsd`, `best_pose_rmsd` |

`match` says whether the molecule carries the required feature types at all; `numMatch` is how many
satisfying poses were embedded. `stage` records which path produced the row — `cpu`,
`gpu_prefilter_pass` or `gpu_prefilter_reject` — and `best_rmsd` the GPU prefilter's best rigid
fit, left empty on the CPU path because nothing measured it.

Both backends always report `best_pose_rmsd` in Å. It is the minimum RMSD across evaluated
constrained poses, including poses rejected by `--max-pose-rmsd`. It is blank if no fit was
measured. Sort hits by ascending `best_pose_rmsd` to inspect the closest fits first.

Both modes preserve input order and omit the unnamed index. Include an ID column to trace hits
back to the original rows.

### Row status

| Value | Meaning |
| --- | --- |
| `ok` | Scored normally |
| `no_feature` | Screened fine; the molecule does not carry the required features |
| `parse_error` | The cell does not describe a molecule: unparsable, or blank |
| `timeout` | The molecule exceeded `--timeout` and its worker was killed |
| `error` | Scoring raised; the reason is in the diagnostic log |

`no_feature` and `timeout` belong to `pharm3d` alone: 2D screening has no feature-presence test to
fail, and its workers run without a deadline because building a fingerprint cannot hang the way a
distance-geometry embedding can.

Rows that did not score cleanly are also written to `<out>_errors.jsonl`. The result CSV keeps its
schema; the explanation lives beside it.

### File naming

Both commands use the same filenames for `--out R.csv`. The 2D command always reads chunks.
The 3D command reads the whole file by default or chunks of `--chunksize` with `--large`.

| File | Contents |
| --- | --- |
| `R.csv` | Every row with scores and status, omitted with `--no-all-rows` |
| `R_screened.csv` | Hits passing all three 2D cutoffs or having `numMatch > 0` in 3D |
| `R_errors.jsonl` | Reasons for failures, only when present |

Keep the result CSVs, diagnostic log and JSON summary separate from each other and the inputs.

**Migrating during v0.1.** Read 2D hits from `R_screened.csv` and all rows from `R.csv`
(previously `R_all.csv`). Switch 3D chunk readers from numbered files and `R_screened_all.csv`
to the same final pair. Remove any `index_col=0` setting for 3D. Earlier and suppressed files
can remain on disk. Use the summary's `outputs` list to identify this run's results.

Every result file is written to a temporary name and moved into place, so a file under its final
name is complete.

### Machine-readable output

**`--json-summary PATH`** writes one object describing the run:

| Key | Value |
| --- | --- |
| `mode` | `pharm2d` or `pharm3d` |
| `backend` | the backend that actually ran, `cpu` or `gpu`, never `auto` |
| `library`, `out` | the paths as given |
| `n_total` | rows read |
| `n_screened` | rows that passed: all three cutoffs in 2D, `numMatch > 0` in 3D |
| `n_timeout`, `n_parse_error`, `n_error` | rows by failure kind; there is no counter for `ok` or `no_feature` |
| `n_chunks` | chunks the library was read in |
| `elapsed_s` | wall time of the run |
| `outputs` | every file the run wrote |
| `notes` | what also went to stderr, a backend fallback among it |

**`kagiana backends --json`** reports `kagiana_version`, `python_version`, `platform`,
`rdkit_version`, then `cpu` with `available`, `default_jobs` and `start_method`, and `gpu` with
`available`, `reasons`, `torch_version`, `nvmolkit_version`, `cuda_version`, `device_count` and
`device_names`. When the GPU is unusable, `reasons` lists all of the reasons rather than the first.

**`kagiana validate --json`** reports `ok`, `errors`, and `checks`: one object per check, with
`check`, `ok` and `detail`. The checks are `library`, `fdef`, `pharmacophore`,
`pharmacophore/fdef`, `params`, `sig_factory` and `query`, each run only when the input it needs
was given.

**`<out>_errors.jsonl`** holds one JSON object per row that did not score cleanly, with `chunk`,
`row` — its position within that chunk, counted from zero — `SMILES`, `status` and `detail`. Rows
with status `ok` or `no_feature` are not logged, and a run that records nothing deletes a log left
by an earlier run rather than leaving a stale one to be read as current.

## CLI reference

```text
kagiana pharm2d   --library L.csv --query Q.csv --out R.csv --params params.json
                  [--fdef F.fdef]
                  [--tanimoto-cutoff F] [--dice-cutoff F] [--simpson-cutoff F] [--chunksize N]
                  [--jobs N] [--backend auto|cpu|gpu] [--no-all-rows]
                  [--resume] [--json-summary S.json] [--quiet]

kagiana pharm3d   --library L.csv --pharmacophore P.csv --out R.csv
                  [--fdef F.fdef]
                  [--large] [--chunksize N] [--no-all-rows]
                  [--conformers N] [--max-poses N] [--limit-upper F] [--limit-lower F]
                  [--timeout SEC] [--jobs N] [--max-pose-rmsd F]
                  [--backend auto|cpu|gpu] [--prefilter-rmsd F] [--prefilter-conformers N]
                  [--approximate-prefilter]
                  [--resume] [--json-summary S.json] [--quiet]

kagiana backends  [--json]
kagiana validate  --library L.csv [--fdef F.fdef] [--pharmacophore P.csv]
                  [--params P.json] [--query Q.csv] [--max-pose-rmsd F] [--json]

kagiana --version
kagiana <command> --help
```

Data goes to the output CSV and progress to stderr, so a caller can parse the results without
filtering noise. `--json-summary` writes the counts, the backend used and the files produced.

### Defaults

`pharm3d` ships the settled working values.

| Option | Default | Meaning |
| --- | --- | --- |
| `--conformers` | 10 | Conformers requested per feature assignment |
| `--max-poses` | 20 | Multiplied by `--conformers` for the per-molecule ceiling |
| `--max-pose-rmsd` | off | Maximum RMSD in Å for a constrained pose to count |
| `--limit-upper` | 1.5 | Ångström added to each reference distance |
| `--limit-lower` | 0.5 | Ångström subtracted from each reference distance |
| `--timeout` | 10 | Seconds a molecule may take in the constrained-embedding stage |
| `--chunksize` | 1000000 | Rows per chunk; read only with `--large` |
| `--approximate-prefilter` | off | Allow GPU rejection on a finite conformer sample (risk of false negatives) |
| `--prefilter-rmsd` | 1.5 | Maximum sampled RMSD in Å when approximate rejection is enabled |
| `--prefilter-conformers` | 20 | GPU backend: conformers generated per molecule for the prefilter |

`--jobs` defaults to every usable core, `--backend` to `auto`, and `--fdef` to the
`BaseFeatures.fdef` RDKit installs with itself. Every other path — the library, the query, the
feature points, the params and the output — must be named: a missing one is an input error rather
than a guess or a write to somewhere unexpected.

Worker, chunk, pose and conformer counts must be positive integers. Timeouts must be positive
and finite. Distance margins and RMSD thresholds must be finite and non-negative. Invalid options
and conflicting column names are rejected before changing the run state.

### Exit codes

| Code | Meaning |
| --- | --- |
| 0 | The run finished |
| 1 | A runtime failure |
| 2 | Bad input: a missing file, a malformed CSV or params file, a failed `validate`, or an unusable backend that was explicitly requested |

A run that finished is not a run in which everything scored: individual rows fail on their own, in
the `status` column and the diagnostic log. The exit code reports the run, not the rows.

## Parallelism and timeouts

Both modes reuse workers across chunks. The pool starts only as many workers as the pending
molecules need and grows up to `--jobs` if later chunks have more work. A fully resumed run
starts no workers.

The heavy part of 3D screening happens inside
RDKit's C++ layer, where a Python-level interrupt never arrives, so a molecule whose
distance-geometry embedding fails to converge cannot be stopped from inside the worker. Instead the
parent tracks when each molecule was dispatched and **kills the worker outright** when `--timeout`
passes, then starts a replacement. The run continues, and the row is marked `timeout`, keeping
the pose count and best fit confirmed before the deadline. A row with
`numMatch > 0` still counts towards both `n_screened` and `n_timeout` and appears in the hits CSV.

A molecule that finishes after its deadline is reported as a timeout too, whether the delay was in
the work, in the worker starting up, or in the parent reading the result.

**What the limit covers.** `--timeout` applies to the constrained-embedding stage. The GPU
prefilter is not covered: it generates conformers for a whole batch in one device call, and a
per-molecule interruption point inside that call would mean giving up the batching that makes it
worth using. [docs/reliability.md](docs/reliability.md) explains the design and the ways it has
been got wrong.

### Measured scaling

The tables show median wall time in seconds and throughput in parentheses (rows per second).
Each setting ran three times in a fresh CLI process, including startup and CSV publication.
The input repeats eight distinct SMILES in a 50-row cycle. Only one row per cycle has the
required 3D features. We used the example queries, default RDKit fdef, 5,000 rows per chunk
and `--large` for 3D. Both machines were shared with other work.

**CPU scaling on Mac.** The 50,000-row run used macOS 27.0.1 arm64 with 12 logical CPUs,
Python 3.11.17 and RDKit 2026.09.2. Both modes produced the same scores and 1,000 hits
at each worker count.

| Mode | `--jobs 1` | `--jobs 4` | `--jobs 12` |
| --- | --- | --- | --- |
| `pharm2d` | 18.222 (2743.9) | 7.514 (6654.1) | 6.883 (7264.2) |
| `pharm3d` | 19.298 (2591.0) | 6.988 (7155.4) | 6.167 (8107.9) |

```bash
python scripts/benchmark_cpu.py --rows 50000 --jobs 1 4 12 --repeats 3
```

**CPU and GPU on the same Linux host.** Four workers ran on four logical CPUs with one
RTX PRO 6000 Blackwell visible. The GPU was also serving other processes. Both strict GPU
paths agreed with the CPU on hit counts, input order, scores and statuses. The approximate
3D column uses `--approximate-prefilter --prefilter-rmsd 1.5`.

| Rows | 2D CPU | 2D GPU | 3D CPU | 3D GPU | 3D GPU approximate |
| --- | --- | --- | --- | --- | --- |
| 1,000 | 0.676 (1478.7) | 2.883 (346.9) | 0.570 (1755.3) | 3.605 (277.4) | 3.480 (287.3) |
| 10,000 | 2.033 (4919.2) | 4.278 (2337.5) | 1.393 (7176.4) | 10.538 (948.9) | 10.472 (954.9) |
| 50,000 | 7.903 (6326.4) | 10.459 (4780.6) | 5.433 (9202.6) | 43.026 (1162.1) | 42.698 (1171.0) |
| 100,000 | 15.516 (6445.0) | 18.451 (5419.8) | 10.089 (9911.9) | 80.412 (1243.6) | 80.603 (1240.6) |

```bash
docker run --rm --network none --gpus "device=0" --cpuset-cpus=0-3 \
  -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e PYTHONPATH=/verify/src \
  -v "$PWD:/verify:ro" -w /verify --entrypoint python kagiana:gpu \
  scripts/benchmark_cpu.py --compare-gpu --jobs 4 --repeats 3 --rows 1000 10000 50000 100000
```

The CPU was faster at every tested size. For similar workloads, use `--backend cpu` in
2D and the default in 3D. The approximate filter rejected no rows by RMSD and missed no CPU
hits here. The zero-cutoff test in [Verification status](#verification-status) shows why
the risk remains. These repeated inputs cannot predict performance on a diverse library.

## Resuming

`--resume` skips only the work *this* combination of inputs and settings recorded as finished.
Output files on their own cannot say which run produced them, so a run keeps a small record in a
hidden `.<stem>_state/` directory beside its results: the inputs it ran on, the chunks it
completed, and the diagnostics of each.

Screening a different library into the same output directory therefore starts over instead of
inheriting half of the earlier results, and a chunk counts as finished only once its diagnostics
and all of its CSVs are on disk. Any setting that changes what a row says is part of that record's
key, so lowering `--timeout` or switching backend re-screens rather than resumes.

During either run the directory also holds each chunk's hits and, unless you pass
`--no-all-rows`, its full results. Allow disk space for both these copies and the final CSVs.
After an interruption, complete chunks are reused in order. Each final CSV is replaced atomically.
The temporary chunk CSVs are removed after publication, so a missing final file after a successful
run requires rescoring. The diagnostic files stay available for a later `--resume`.

## GPU acceleration

The CUDA path uses [nvMolKit](https://github.com/NVIDIA-BioNeMo/nvMolKit). It pins the RDKit
version it was built against.

On the ten-row test library, the CPU and GPU produced identical 2D scores and the same
3D hits with the default screening policy. See [Measured scaling](#measured-scaling) for
the comparison on up to 100,000 synthetic rows.

With `--backend auto`, `pharm3d` uses the CPU without probing CUDA. Set `--backend gpu` to
request the extra `best_rmsd` diagnostic. Free conformer generation and fitting can add time to
the constrained pass. Only `--approximate-prefilter` enables automatic GPU selection in 3D.
In 2D, `auto` always prefers a usable GPU. If no device is available, automatic selection
reports the reason on stderr and uses the CPU. An explicit `--backend gpu` exits with code 2.

If `pharm3d` runs on the CPU, it ignores `--approximate-prefilter` and keeps strict screening.
It reports the ignored flag once on stderr and in the JSON summary's `notes`. With `--quiet`,
the note still appears in JSON. Toggling this flag alone preserves completed CPU results for `--resume`.

What each mode offloads:

- **2D** — building a pharmacophore fingerprint is RDKit graph work and stays on the CPU workers;
  the GPU takes the all-against-one bit comparison. Fingerprints are padded with zero bits to
  full 32-bit words for nvMolKit. If the API cannot accept the input, the program reports the
  reason and counts intersecting bits on the GPU in batches sized for the fingerprint width.
  CUDA runtime errors are reported to the caller.
- **3D** — first the CPU checks the required features on the original molecule, before adding
  explicit hydrogens. A definite absence gives `no_feature` without GPU embedding. The GPU
  generates free conformers for candidates. Their best rigid fit (`best_rmsd`) is diagnostic by
  default. The CPU still performs constrained embedding even for poor fits.

Both GPU paths start CPU workers with `spawn` to avoid inheriting CUDA state. The 3D GPU
embedder uses ETKDGv3 with a fixed seed of 42. For repeat measurements, keep the input order,
chunk size, device and software versions the same. Changing the batch layout can change the
sampled conformers. Small numerical differences in GPU optimization can persist with a
fixed seed. A fit extremely close to the approximate cutoff can therefore change sides.

**Approximate screening can miss hits.** Only `--approximate-prefilter` enables geometric
rejection. A complete search of the sampled conformers with a best fit above `--prefilter-rmsd`
gives `match=True`, `numMatch=0` and `stage=gpu_prefilter_reject`. A finite sample can miss a
pose that constrained embedding finds. Increase `--prefilter-conformers` to sample more poses.
Without a usable fit, or if the assignment budget runs out, the CPU makes the decision in
both modes. The summary notes flag approximate runs.

## Troubleshooting

**Many `pharm2d` rows come back as `error` with "distance bin not found".** This is a limitation of
RDKit's 2D signature factory rather than a problem with the library. A feature-to-feature distance
is measured between feature *atom sets*, which can produce distance triples that a triangle
inequality forbids, and the factory prunes exactly those bin combinations when it is built. Widening
the bins, reducing `n_maxpoint` to 2, or skipping multi-atom feature families via `skip_feature` all
reduce it, and the error message names those three remedies. The default fdef makes this likelier
than a narrow one of your own, because a distance measured between multi-atom features such as
`Hydrophobe` can form a triple no bin combination is allowed to hold.

A library row that hits it is flagged and explained in `<out>_errors.jsonl` and the run completes.
The **reference** molecule hitting it is fatal instead — exit code 2, before any screening — since
there is nothing left to compare against. `validate` reports it as a failed `query` check, so the
pre-flight catches it.

**`--backend gpu` exits with code 2.** The GPU path is unavailable; run `kagiana backends --json`
to see the reasons. Use `--backend cpu` to screen on the CPU.

**A state directory collision is reported.** The hidden record `--resume` depends on takes its name
from the output path. If a directory of yours is already there, kagiana reports it instead of
deleting it; move it aside or choose another `--out`.

**`--resume` re-screens work that looks finished.** The record is keyed on the inputs and on every
setting that changes what a row says, so a changed library, fdef, query, margin, deadline or
backend starts over by design. Files under their final names are complete, but they cannot say
which run produced them.

## Development

```bash
uv pip install -e ".[dev]"
uv run pytest
uv run ruff check .
python scripts/check_readme_pair.py
```

[docs/reliability.md](docs/reliability.md) explains the design of the timeout, the resume record
and the diagnostics, which are one design rather than three.

## Roadmap

The next milestone is SDF export of hit poses aligned to the 3D query. This will let users
inspect binding modes and steric clashes in the pocket after screening.

## Contributing

Issues and pull requests are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md) for the setup, the
checks CI runs and the test policy. Two rules catch newcomers out:

- **Both READMEs change together.** `scripts/check_readme_pair.py` compares the heading outline, the
  commands in code blocks, the links and the numbers in tables, and CI runs it.
- **A test asserting current behaviour is a contract.** If a change makes one fail, decide whether
  the behaviour or the test is wrong, and say which in the commit message.

## Verification status

The CPU paths are covered by the test suite, run in CI on Ubuntu and macOS for Python 3.11 to 3.13,
and were exercised on real inputs, including inside the CPU container image.

All eight GPU tests passed on one NVIDIA RTX PRO 6000 Blackwell Server Edition
(compute capability 12.0, driver 595.112.07) with Python 3.12.3, nvMolKit 0.7.0,
torch 2.11.0+cu128 and RDKit 2026.03.6. The tests exercised both the nvMolKit
similarity kernel and the GPU popcount fallback. Two independent approximate runs with
the same input and settings rejected the same rows and agreed on sampled RMSDs within 0.0001 Å.

| Check | Result |
| --- | --- |
| Maximum absolute difference in 2D scores | 0 |
| 3D hits on both backends, default policy | 4 |
| Rows with different `match` or `numMatch`, default policy | 0 |
| Geometric rejections with `--approximate-prefilter --prefilter-rmsd 0` | 5 |
| Peak additional PyTorch tensor memory for popcount (MiB) | 65.6 |

The comparison used the ten rows in `tests/data/library.csv`. The zero threshold deliberately
exercises rejection and can discard CPU hits. The memory test used 4,197 packed rows of
6,396 bytes each. It measures the increase in tensor allocations above the baseline.
Total device memory also includes the CUDA context and other allocations.

Run from the repository root on a CUDA host. Check that `backends` reports an available
GPU and that all eight tests run without skips.

```bash
docker build -f docker/Dockerfile.gpu -t kagiana:gpu .
docker run --rm --gpus "device=0" kagiana:gpu backends --json
docker build -t kagiana:gpu-test - <<'EOF'
FROM kagiana:gpu
RUN python -m pip install pytest
EOF
docker run --rm --network none --gpus "device=0" -v "$PWD:/verify:ro" -w /verify \
  -e PYTHONPATH=/verify/src --entrypoint python kagiana:gpu-test \
  -m pytest -p no:cacheprovider -m gpu -s -rs tests/test_gpu.py tests/test_gpu2d_device.py
```

## License

Apache-2.0. See [LICENSE](LICENSE).
