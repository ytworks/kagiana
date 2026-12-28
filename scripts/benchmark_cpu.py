#!/usr/bin/env python3
"""Measure CLI elapsed time and check CPU results against a single worker."""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import subprocess
import sys
from itertools import cycle
from pathlib import Path
from tempfile import TemporaryDirectory

from rdkit import rdBase

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
CHUNKSIZE = 5_000
# One reference ligand and 49 simple molecules lacking at least one required 3D feature.
SMILES = ("NCCc1ccc(O)cc1",) + ("C", "CC", "CCC", "CCO", "CCN", "CC(=O)O", "c1ccccc1") * 7
MODES = {
    "pharm2d": ["--query", EXAMPLES / "reference.csv", "--params", EXAMPLES / "params.json"],
    "pharm3d": ["--pharmacophore", EXAMPLES / "pharmacophore.csv", "--large"],
}


def measure(folder: Path, mode: str, jobs: int, rows: int) -> list[dict[str, str]]:
    out = folder / f"{mode}-{jobs}.csv"
    summary = out.with_suffix(".json")
    subprocess.run(
        [
            sys.executable, "-m", "kagiana.cli", mode, *MODES[mode],
            "--library", folder / "library.csv", "--out", out,
            "--backend", "cpu", "--jobs", str(jobs), "--chunksize", str(CHUNKSIZE),
            "--json-summary", summary, "--quiet",
        ],
        cwd=ROOT / "src",
        check=True,
    )
    stats = json.loads(summary.read_text(encoding="utf-8"))
    if stats["n_total"] != rows or any(stats[key] for key in ("n_error", "n_parse_error", "n_timeout")):
        raise RuntimeError(f"Unexpected screening failure: {stats}")
    if mode == "pharm2d":
        paths = [folder / f"{out.stem}_all.csv"]
    else:
        paths = [folder / f"{out.stem}_{i}.csv" for i in range(stats["n_chunks"])]

    results = []
    for path in paths:
        with path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                del row["elapsed_s"]
                results.append(row)
    if len(results) != rows:
        raise RuntimeError(f"{out.name} produced {len(results)} rows, expected {rows}")
    print(f"{mode} jobs={jobs} hits={stats['n_screened']} elapsed_s={stats['elapsed_s']:.3f}", flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=50_000)
    parser.add_argument("--jobs", type=int, nargs="+", default=[1, 4, 12], help="always includes a 1-worker baseline")
    args = parser.parse_args()
    if args.rows < 1 or min(args.jobs) < 1:
        parser.error("rows and jobs must be positive")

    print(f"{platform.platform()} CPUs={os.cpu_count()} Python={platform.python_version()} RDKit={rdBase.rdkitVersion}")
    print(f"Synthetic rows={args.rows} chunksize={CHUNKSIZE}", flush=True)
    with TemporaryDirectory(prefix="kagiana-bench-") as directory:
        folder = Path(directory)
        with (folder / "library.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["ID", "SMILES"])
            writer.writerows(zip(range(args.rows), cycle(SMILES)))
        for mode in MODES:
            baseline = measure(folder, mode, 1, args.rows)
            for jobs in args.jobs:
                if jobs == 1:
                    continue
                results = measure(folder, mode, jobs, args.rows)
                for index, (expected, actual) in enumerate(zip(baseline, results, strict=True)):
                    if actual != expected:
                        raise RuntimeError(f"{mode} jobs={jobs} differs at row {index}: {expected} vs {actual}")
            print(f"{mode} scores and statuses agree across worker counts.", flush=True)


if __name__ == "__main__":
    main()
