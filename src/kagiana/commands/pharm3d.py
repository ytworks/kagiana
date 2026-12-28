"""3D pharmacophore screening.

Both reading modes use the same final filenames and internal checkpoints.

Every molecule runs under a deadline.  When it expires the worker holding it is
killed and the row is marked ``timeout``, keeping only the poses it reported
before the deadline.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from time import monotonic
from typing import Any

import pandas as pd

from ..backends import AUTO, CPU, GPU, gpu3d, resolve_backend
from ..backends.cpu3d import Score3D
from ..backends.cpu3d import init_worker as cpu_init_worker
from ..pool import KillableWorkerPool, default_jobs
from ..progress import note, progress_bar
from ..runstate import generation_key
from ..schema import (
    DIAGNOSTIC_COLUMNS_3D,
    SCORE_COLUMNS_3D,
    InputError,
    RunSummary,
    Stage,
    Status,
)
from ..validation import validate_screening_args
from .screening import run_chunks

NAN = float("nan")


def run(args: argparse.Namespace) -> RunSummary:
    started = monotonic()
    validate_screening_args(args)

    # Validate the query before starting workers: a misspelt feature family
    # would otherwise match nothing and come back as a clean run with no hits.
    from ..pharmacophore3d import (
        is_nonplanar,
        make_pharmacophore,
        read_feature_points,
        require_known_feature_types,
    )

    points = read_feature_points(args.pharmacophore)
    require_known_feature_types(points, args.fdef)
    make_pharmacophore(args.pharmacophore, args.limit_upper, args.limit_lower)

    # A free ensemble adds a diagnostic but saves no constrained fits in
    # strict mode. Avoid even initializing CUDA unless that work is wanted.
    strict_auto = args.backend == AUTO and not args.approximate_prefilter
    backend, probe, notes = resolve_backend(CPU if strict_auto else args.backend)
    if backend == GPU and not probe.available:
        raise InputError(
            "--backend gpu was requested but the GPU path is unavailable: "
            + "; ".join(probe.reasons)
        )

    summary = RunSummary(
        mode="pharm3d",
        backend=backend,
        library=str(args.library),
        out=str(args.out),
    )
    approximate_prefilter = backend == GPU and args.approximate_prefilter
    if approximate_prefilter:
        notes.append(
            f"GPU approximate prefilter enabled (RMSD cutoff {args.prefilter_rmsd:g} Å): "
            "sampling can cause false negatives"
        )
    elif args.approximate_prefilter:
        notes.append("--approximate-prefilter is ignored on the CPU backend. Using strict screening.")
    if args.max_pose_rmsd is None and is_nonplanar(points):
        notes.append(
            "Distance bounds can accept mirror images of this nonplanar query. "
            "Inspect best_pose_rmsd or set --max-pose-rmsd to limit the fit."
        )
    summary.notes.extend(notes)
    for message in notes:
        note(message, args.quiet)

    chunksize = args.chunksize if args.large else None

    # What counts as "the same run": the inputs and the settings that change
    # what the results would be.  Resuming into an output directory whose
    # results came from anything else starts over rather than mixing the two.
    key = generation_key(
        mode="pharm3d",
        output_version=2,
        out_name=Path(args.out).name,
        write_all_rows=not args.no_all_rows,
        # Earlier CPU and GPU results can lack the constrained pose fit.
        scoring_version=4,
        # An ignored approximation request leaves CPU results reusable.
        backend=backend,
        approximate_prefilter=approximate_prefilter,
        prefilter_rmsd=args.prefilter_rmsd,
        prefilter_conformers=args.prefilter_conformers,
        prefilter_seed=gpu3d.ENSEMBLE_SEED if backend == GPU else None,
        library=Path(args.library),
        pharmacophore=Path(args.pharmacophore),
        fdef=Path(args.fdef),
        large=bool(args.large),
        chunksize=chunksize,
        conformers=args.conformers,
        max_poses=args.max_poses,
        max_pose_rmsd=args.max_pose_rmsd,
        limit_upper=args.limit_upper,
        limit_lower=args.limit_lower,
        timeout=args.timeout,
    )

    def score(smiles: list[str], chunk_index: int) -> list[dict[str, Any]]:
        return _screen_chunk(smiles, args=args, backend=backend, pool=pool, chunk_index=chunk_index)

    with _worker_pool(args, backend) as pool:
        run_chunks(args, key, summary, chunksize, score, _attach_columns, lambda frame: frame[frame["numMatch"] > 0])
    summary.elapsed_s = monotonic() - started
    return summary


def _worker_pool(args: argparse.Namespace, backend: str) -> KillableWorkerPool:
    return KillableWorkerPool(
        n_workers=default_jobs() if args.jobs is None else args.jobs,
        initializer=cpu_init_worker,
        initargs=(
            str(args.fdef),
            str(args.pharmacophore),
            args.limit_upper,
            args.limit_lower,
            args.conformers,
            args.max_poses,
            args.max_pose_rmsd,
        ),
        timeout=args.timeout,
        start_method="spawn" if backend == GPU else None,
    )


def _screen_chunk(
    smiles: list[str],
    args: argparse.Namespace,
    backend: str,
    pool: KillableWorkerPool,
    chunk_index: int,
) -> list[dict[str, Any]]:
    """Screen one chunk, optionally using the GPU prefilter first."""
    prefilter: dict[int, dict[str, Any]] = {}
    prefilter_rmsd: dict[int, float] = {}
    if backend == GPU:
        prefilter, prefilter_rmsd = gpu3d.prefilter_chunk(
            smiles,
            fdef_path=str(args.fdef),
            pharmacophore_path=str(args.pharmacophore),
            limit_upper=args.limit_upper,
            limit_lower=args.limit_lower,
            prefilter_conformers=args.prefilter_conformers,
            prefilter_rmsd=args.prefilter_rmsd,
            approximate_prefilter=args.approximate_prefilter,
            quiet=args.quiet,
        )

    # Only molecules that survived the prefilter need the constrained-embedding
    # pass; the rest are already decided.
    todo = [i for i in range(len(smiles)) if i not in prefilter]
    rows: list[dict[str, Any]] = [{} for _ in smiles]
    for index, decided in prefilter.items():
        rows[index] = decided

    if todo:
        label = f"pharm3d chunk {chunk_index}"
        stage = Stage.GPU_PREFILTER_PASS if backend == GPU else Stage.CPU
        with progress_bar(len(todo), label, args.quiet) as bar:
            for result in pool.map_ordered(smiles[i] for i in todo):
                position = todo[result.index]
                row = _row_from_result(result, stage)
                # Carry the prefilter's fit through to the surviving rows.
                row["best_rmsd"] = prefilter_rmsd.get(position, NAN)
                rows[position] = row
                bar.update(1)
    return rows


def _row_from_result(result: Any, stage: str) -> dict[str, Any]:
    if result.status == Status.TIMEOUT:
        partial: Score3D | None = result.partial
        return {
            "match": bool(partial.match) if partial else False,
            "numMatch": partial.num_match if partial else 0,
            "best_pose_rmsd": partial.best_pose_rmsd if partial else None,
            "status": Status.TIMEOUT,
            "elapsed_s": result.elapsed_s,
            "stage": stage,
            "best_rmsd": NAN,
            "_detail": result.detail,
        }
    if result.status == Status.OK and result.value is None:
        return {
            "match": False,
            "numMatch": 0,
            "status": Status.PARSE_ERROR,
            "elapsed_s": result.elapsed_s,
            "stage": stage,
            "best_rmsd": NAN,
            "_detail": "RDKit could not build a molecule from the SMILES string",
        }
    if result.status != Status.OK:
        return {
            "match": False,
            "numMatch": 0,
            "status": result.status,
            "elapsed_s": result.elapsed_s,
            "stage": stage,
            "best_rmsd": NAN,
            "_detail": result.detail,
        }
    score = result.value
    return {
        "match": score.match,
        "numMatch": score.num_match,
        "best_pose_rmsd": score.best_pose_rmsd,
        "status": Status.OK if score.match else Status.NO_FEATURE,
        "elapsed_s": result.elapsed_s,
        "stage": stage,
        "best_rmsd": NAN,
        "_detail": "",
    }


def _attach_columns(frame: pd.DataFrame, rows: list[dict[str, Any]]) -> pd.DataFrame:
    scored = frame.copy()
    columns = (*SCORE_COLUMNS_3D, *DIAGNOSTIC_COLUMNS_3D)
    # Empty libraries and chunks settled entirely before embedding still
    # need the requested headers, with blank fits for all unmeasured rows.
    extra = pd.DataFrame(rows, index=scored.index, columns=columns)
    for column in columns:
        scored[column] = extra[column]
    return scored
