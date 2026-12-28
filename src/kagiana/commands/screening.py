"""Publish the same ordered CSVs and recover the same checkpoints in both modes."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd

from .. import csv_io
from ..errlog import ErrorLog, read_entries
from ..progress import note
from ..runstate import RunState
from ..schema import SMILES_COLUMN, RunSummary

Rows = list[dict[str, Any]]


def run_chunks(
    args: argparse.Namespace,
    key: str,
    summary: RunSummary,
    chunksize: int | None,
    score: Callable[[list[str], int], Rows],
    attach: Callable[[pd.DataFrame, Rows], pd.DataFrame],
    select_hits: Callable[[pd.DataFrame], pd.DataFrame],
) -> None:
    """Record diagnostics and both CSV pieces before committing a chunk."""
    state = RunState.open(args.out, key, resume=args.resume)
    write_all_rows = not args.no_all_rows
    hits_target = csv_io.screened_path(args.out)
    required = ([Path(args.out)] if write_all_rows else []) + [hits_target]
    # A finalized run has dropped its CSV pieces. When an output goes missing,
    # start a new record before any work so a second interruption is resumable.
    if state.finalized and (
        not all(target.is_file() for target in required)
        or not all(state.chunk_error_path(i).is_file() for i in state.completed)
        or not all(name in state.summary for name in _TALLIES)
    ):
        state = RunState.open(args.out, state.key, resume=False)
    error_log = ErrorLog(args.out, state)
    if state.finalized:
        message = f"resume: {args.out} is already complete, nothing to do"
        summary.notes.append(message)
        note(message, args.quiet)
        summary.outputs.extend(str(target) for target in required)
        _restore_summary(summary, state.summary)
        # Diagnostics collected before the interruption are published here too,
        # or a finished run would leave its reasons unreadable.
        if error_log.publish():
            summary.outputs.append(str(error_log.path))
        return

    hit_files: list[Path] = []
    all_files: list[Path] = []
    for chunk_index, frame in csv_io.read_chunks(args.library, chunksize):
        summary.n_chunks += 1
        summary.n_total += len(frame)
        hits_path = state.chunk_hits_path(chunk_index, summary.mode)
        all_path = state.chunk_all_rows_path(chunk_index, summary.mode) if write_all_rows else None
        hit_files.append(hits_path)
        if all_path is not None:
            all_files.append(all_path)

        if state.is_chunk_complete(chunk_index):
            diagnostics = state.chunk_error_path(chunk_index)
            if hits_path.is_file() and diagnostics.is_file() and (all_path is None or all_path.is_file()):
                # This also works with --no-all-rows, since every failure has
                # a diagnostic, including the ones that did not pass cutoffs.
                for entry in read_entries(diagnostics):
                    summary.count_status(entry["status"])
                message = f"resume: skipping completed chunk {chunk_index}"
                summary.notes.append(message)
                note(message, args.quiet)
                continue
            state.mark_chunk_incomplete(chunk_index)

        smiles = csv_io.smiles_values(frame, SMILES_COLUMN)

        rows = score(smiles, chunk_index)
        scored = attach(frame, rows)
        error_log.start_chunk(chunk_index)
        for position, row in enumerate(rows):
            summary.count_status(row["status"])
            detail = str(row.get("_detail", ""))
            error_log.record(
                chunk=chunk_index,
                row=position,
                smiles=smiles[position],
                status=row["status"],
                detail=detail,
            )

        error_log.finish_chunk()
        csv_io.write_frame(select_hits(scored), hits_path, index=False)
        if all_path is not None:
            csv_io.write_frame(scored, all_path, index=False)
        state.mark_chunk_complete(chunk_index)

    summary.n_screened = csv_io.combine_csv_files(hit_files, hits_target)
    if write_all_rows:
        csv_io.combine_csv_files(all_files, Path(args.out))
    summary.outputs.extend(str(target) for target in required)
    if error_log.publish():
        summary.outputs.append(str(error_log.path))
        summary.notes.append(
            f"{error_log.count} row(s) did not score cleanly; see {error_log.path}"
        )

    state.mark_finalized(_summary_tallies(summary))
    for path in hit_files + all_files:
        path.unlink(missing_ok=True)


#: The tallies a finished run records, so that resuming can repeat them.
_TALLIES = (
    "n_total",
    "n_screened",
    "n_timeout",
    "n_parse_error",
    "n_error",
    "n_chunks",
)


def _summary_tallies(summary: RunSummary) -> dict[str, int]:
    return {name: int(getattr(summary, name)) for name in _TALLIES}


def _restore_summary(summary: RunSummary, stored: dict[str, Any]) -> None:
    """Put back the counts a finished run reported."""
    for name in _TALLIES:
        value = stored.get(name)
        if isinstance(value, int):
            setattr(summary, name, value)
