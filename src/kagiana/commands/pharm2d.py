"""2D pharmacophore screening.

The library is always read in chunks, using the width from the params JSON, and
the rows that clear all three cutoffs are collected and written as one file.
The per-row scores for every molecule are also kept, which makes it possible to
re-filter without screening again.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from time import monotonic
from typing import Any

import pandas as pd

from ..backends import GPU, resolve_backend
from ..backends.cpu2d import init_worker as cpu_init_worker
from ..pool import KillableWorkerPool, default_jobs
from ..progress import note, progress_bar
from ..query2d import (
    build_sig_factory,
    fingerprint_failure_advice,
    load_params,
    read_reference_smiles,
    reference_fingerprint,
)
from ..runstate import generation_key
from ..schema import (
    DIAGNOSTIC_COLUMNS_2D,
    SCORE_COLUMNS_2D,
    InputError,
    RunSummary,
    Status,
)
from ..validation import validate_screening_args
from .screening import run_chunks

NAN = float("nan")


def run(args: argparse.Namespace) -> RunSummary:
    started = monotonic()

    validate_screening_args(args)
    params = load_params(args.params).with_overrides(
        tanimoto_cutoff=args.tanimoto_cutoff,
        simpson_cutoff=args.simpson_cutoff,
        dice_cutoff=args.dice_cutoff,
        chunksize=args.chunksize,
    )
    reference_smiles = read_reference_smiles(args.query)
    # Build the signature factory and the reference fingerprint here too: a bad
    # fdef, an unknown feature family or an unreadable reference molecule should
    # be an input error before any worker is started, not a worker that fails
    # to initialise once the run is under way.
    reference_fingerprint(reference_smiles, build_sig_factory(args.fdef, params))

    backend, probe, notes = resolve_backend(args.backend)
    if backend == GPU and not probe.available:
        raise InputError(
            "--backend gpu was requested but the GPU path is unavailable: "
            + "; ".join(probe.reasons)
        )

    summary = RunSummary(
        mode="pharm2d",
        backend=backend,
        library=str(args.library),
        out=str(args.out),
    )
    summary.notes.extend(notes)
    for message in notes:
        note(message, args.quiet)

    jobs = default_jobs() if args.jobs is None else args.jobs
    key = generation_key(
        output_version=2,
        out_name=Path(args.out).name,
        mode="pharm2d",
        backend=backend,
        library=Path(args.library),
        query=Path(args.query),
        fdef=Path(args.fdef),
        params=Path(args.params),
        chunksize=params.chunksize,
        write_all_rows=not args.no_all_rows,
        cutoffs=(
            params.tanimoto_cutoff,
            params.dice_cutoff,
            params.simpson_cutoff,
        ),
    )

    def score(smiles: list[str], chunk_index: int) -> list[dict[str, Any]]:
        if backend == GPU:
            from ..backends import gpu2d

            rows = gpu2d.score_chunk(
                smiles,
                fdef_path=str(args.fdef),
                params=params,
                reference_smiles=reference_smiles,
                jobs=jobs,
                quiet=args.quiet,
            )
        else:
            rows = _score_chunk_cpu(
                smiles,
                fdef_path=str(args.fdef),
                params=params,
                reference_smiles=reference_smiles,
                jobs=jobs,
                chunk_index=chunk_index,
                quiet=args.quiet,
            )

        for row in rows:
            if row["status"] == Status.ERROR:
                detail = str(row.get("_detail", ""))
                advice = fingerprint_failure_advice(detail)
                if advice:
                    row["_detail"] = f"Could not generate fingerprint{advice}. {detail}"
        return rows

    run_chunks(
        args, key, summary, params.chunksize, score, _attach_columns, lambda frame: _apply_cutoffs(frame, params)
    )
    summary.elapsed_s = monotonic() - started
    return summary


def _score_chunk_cpu(
    smiles: list[str],
    fdef_path: str,
    params: Any,
    reference_smiles: str,
    jobs: int,
    chunk_index: int,
    quiet: bool,
) -> list[dict[str, Any]]:
    """Fingerprint and score a chunk across worker processes."""
    rows: list[dict[str, Any]] = []
    label = f"pharm2d chunk {chunk_index}"
    with progress_bar(len(smiles), label, quiet) as bar, KillableWorkerPool(
        n_workers=min(jobs, max(1, len(smiles))),
        initializer=cpu_init_worker,
        initargs=(fdef_path, params, reference_smiles),
        timeout=None,
    ) as pool:
        for result in pool.map_ordered(smiles):
            rows.append(_row_from_result(result))
            bar.update(1)
    return rows


def _row_from_result(result: Any) -> dict[str, Any]:
    if result.status == Status.OK and result.value is None:
        # RDKit could not build a molecule from this SMILES string.
        return {
            "tanimoto": NAN,
            "dice": NAN,
            "simpson": NAN,
            "status": Status.PARSE_ERROR,
            "elapsed_s": result.elapsed_s,
            "_detail": "RDKit could not parse the SMILES string",
        }
    if result.status != Status.OK:
        return {
            "tanimoto": NAN,
            "dice": NAN,
            "simpson": NAN,
            "status": result.status,
            "elapsed_s": result.elapsed_s,
            "_detail": result.detail,
        }
    score = result.value
    return {
        "tanimoto": score.tanimoto,
        "dice": score.dice,
        "simpson": score.simpson,
        "status": Status.OK,
        "elapsed_s": result.elapsed_s,
        "_detail": "",
    }


def _attach_columns(frame: pd.DataFrame, rows: list[dict[str, Any]]) -> pd.DataFrame:
    scored = frame.copy()
    if not rows:
        # A library with a header and no records still gets a result file, and
        # it has to carry the columns a caller expects to read.
        for column in (*SCORE_COLUMNS_2D, *DIAGNOSTIC_COLUMNS_2D):
            scored[column] = pd.Series(dtype="object")
        return scored
    extra = pd.DataFrame(rows, index=scored.index)
    for column in (*SCORE_COLUMNS_2D, *DIAGNOSTIC_COLUMNS_2D):
        scored[column] = extra[column]
    return scored


def _apply_cutoffs(frame: pd.DataFrame, params: Any) -> pd.DataFrame:
    """Keep the rows that clear every cutoff (an AND of the three scores)."""
    keep = frame["tanimoto"] >= params.tanimoto_cutoff
    keep &= frame["dice"] >= params.dice_cutoff
    keep &= frame["simpson"] >= params.simpson_cutoff
    return frame[keep]
