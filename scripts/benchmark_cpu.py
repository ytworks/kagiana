#!/usr/bin/env python3
"""Measure fresh CLI processes and verify each result against a CPU baseline."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import subprocess
import sys
from itertools import cycle
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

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


def measure(folder: Path, mode: str, jobs: int, rows: int, policy: str, trial: int) -> tuple[float, Path, int]:
    """Measure process startup through exit, excluding comparison and input generation."""
    out = folder / f"{mode}-{jobs}-{policy}-{trial}.csv"
    summary = out.with_suffix(".json")
    backend = "cpu" if policy == "cpu" else "gpu"
    extra = ["--approximate-prefilter", "--prefilter-rmsd", "1.5"] if policy == "approx" else []
    started = perf_counter()
    subprocess.run(
        [
            sys.executable, "-m", "kagiana.cli", mode, *MODES[mode],
            "--library", folder / "library.csv", "--out", out,
            "--backend", backend, "--jobs", str(jobs), "--chunksize", str(CHUNKSIZE),
            "--json-summary", summary, "--quiet", *extra,
        ],
        cwd=ROOT / "src",
        check=True,
    )
    elapsed = perf_counter() - started
    stats = json.loads(summary.read_text(encoding="utf-8"))
    if stats["backend"] != backend or stats["n_total"] != rows or any(
        stats[key] for key in ("n_error", "n_parse_error", "n_timeout")
    ):
        raise RuntimeError(f"Unexpected screening failure: {stats}")
    with out.with_name(f"{out.stem}_screened.csv").open(encoding="utf-8", newline="") as screened:
        if sum(1 for _ in csv.DictReader(screened)) != stats["n_screened"]:
            raise RuntimeError(f"{out.name} hit count disagrees with its summary")
    return elapsed, out, stats["n_screened"]


def verify(baseline: Path, result: Path, rows: int, policy: str) -> tuple[int, int]:
    """Stream ordered scores. Only measured approximate rejections may change hits."""
    rejected = lost = total = fits = 0
    with baseline.open(newline="", encoding="utf-8") as ref, result.open(newline="", encoding="utf-8") as current:
        for expected, actual in zip(csv.DictReader(ref), csv.DictReader(current), strict=True):
            if actual["ID"] != str(total):
                raise RuntimeError(f"{result.name} out of order at row {total}")
            total += 1
            for row in (expected, actual):
                del row["elapsed_s"]
            if "stage" in actual and policy != "cpu":
                stage = actual.pop("stage")
                fit = actual.pop("best_rmsd")
                fits += bool(fit)
                del expected["stage"], expected["best_rmsd"]
                if policy == "approx" and stage == "gpu_prefilter_reject" and actual["status"] == "ok":
                    if not fit or float(fit) <= 1.5:
                        raise RuntimeError(f"Invalid geometric rejection at row {total}")
                    rejected += 1
                    lost += int(expected["numMatch"]) > 0
                    expected.update(numMatch="0", best_pose_rmsd="")
            if expected.get("best_pose_rmsd") and actual.get("best_pose_rmsd") and math.isclose(
                float(expected["best_pose_rmsd"]), float(actual["best_pose_rmsd"]), abs_tol=1e-6
            ):
                del expected["best_pose_rmsd"], actual["best_pose_rmsd"]
            if expected != actual:
                raise RuntimeError(f"{result.name} differs at row {total}: {expected} vs {actual}")
    if total != rows:
        raise RuntimeError(f"{result.name} produced {total} rows, expected {rows}")
    if policy != "cpu" and result.name.startswith("pharm3d") and not fits:
        raise RuntimeError("No GPU ensemble fits measured")
    return rejected, lost


def benchmark(folder: Path, mode: str, rows: int, settings: list[tuple[int, str]], repeats: int) -> None:
    timings: dict[tuple[int, str], list[float]] = {setting: [] for setting in settings}
    counts: dict[tuple[int, str], tuple[int, int, int]] = {}
    baseline = None
    baseline_hits = 0
    for trial in range(repeats):
        for jobs, policy in settings:
            elapsed, result, hits = measure(folder, mode, jobs, rows, policy, trial)
            if baseline is None:
                baseline, baseline_hits = result, hits
            rejected, lost = verify(baseline, result, rows, policy)
            if hits != baseline_hits - lost:
                raise RuntimeError(f"{result.name} hit count differs from CPU after accounting for {lost} lost hits")
            if counts.setdefault((jobs, policy), (hits, rejected, lost)) != (hits, rejected, lost):
                raise RuntimeError(f"Unstable counts for {mode} {policy}")
            timings[jobs, policy].append(elapsed)
            print(f"{mode} rows={rows} jobs={jobs} {policy} trial={trial+1} wall_s={elapsed:.3f}", flush=True)
    for (jobs, policy), samples in timings.items():
        elapsed = median(samples)
        hits, rejected, lost = counts[jobs, policy]
        print(f"{mode} rows={rows} jobs={jobs} {policy} median_s={elapsed:.3f} rows/s={rows/elapsed:.1f} "
              f"hits={hits} rejected={rejected} lost={lost}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, nargs="+", default=[50_000])
    parser.add_argument("--jobs", type=int, nargs="+", help="CPU scaling defaults to 1 4 12, GPU comparisons to 4")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--compare-gpu", action="store_true", help="pair CPU and GPU at the same worker count")
    args = parser.parse_args()
    jobs = args.jobs or ([4] if args.compare_gpu else [1, 4, 12])
    if min(*args.rows, *jobs, args.repeats) < 1:
        parser.error("rows, jobs and repeats must be positive")
    print(f"{platform.platform()} CPUs={os.cpu_count()} Python={platform.python_version()} RDKit={rdBase.rdkitVersion}")
    print(f"chunksize={CHUNKSIZE} repeats={args.repeats}", flush=True)
    for rows in args.rows:
        with TemporaryDirectory(prefix="kagiana-bench-") as directory:
            folder = Path(directory)
            with (folder / "library.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["ID", "SMILES"])
                writer.writerows(zip(range(rows), cycle(SMILES)))
            for mode in MODES:
                if args.compare_gpu:
                    policies = ["cpu", "gpu"] + (["approx"] if mode == "pharm3d" else [])
                    settings = [(j, policy) for j in dict.fromkeys(jobs) for policy in policies]
                else:
                    settings = [(j, "cpu") for j in dict.fromkeys([1, *jobs])]
                benchmark(folder, mode, rows, settings, args.repeats)


if __name__ == "__main__":
    main()
