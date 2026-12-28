"""Input checks shared by both screening commands and validate."""

import argparse
import math
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from .csv_io import screened_path
from .errlog import errors_path
from .schema import (
    DIAGNOSTIC_COLUMNS_2D,
    SCORE_COLUMNS_2D,
    SCORE_COLUMNS_3D,
    InputError,
    diagnostic_columns_3d,
    require_smiles_column,
)


def require_nonnegative(name: str, value: float) -> None:
    if not math.isfinite(value) or value < 0:
        raise InputError(f"{name} must be finite and non-negative, got {value}")


def require_no_inferred_index(frame: pd.DataFrame, path: Path) -> None:
    """Pandas can absorb surplus fields into an index, shifting the SMILES column."""
    if not frame.empty and not isinstance(frame.index, pd.RangeIndex):
        raise InputError(f"{path}: the first CSV record has more fields than the header")


def require_library_columns(columns: Iterable[str], args: argparse.Namespace) -> None:
    """A library-only validation needs to cover either kind of future screen."""
    header = list(columns)
    require_smiles_column(header, args.library)
    max_pose_rmsd = getattr(args, "max_pose_rmsd", None)
    check_2d = bool(getattr(args, "query", None) or getattr(args, "params", None))
    check_3d = bool(getattr(args, "pharmacophore", None)) or max_pose_rmsd is not None
    if not (check_2d or check_3d):
        check_2d = check_3d = True
    reserved: set[str] = set()
    if check_2d:
        reserved.update(SCORE_COLUMNS_2D, DIAGNOSTIC_COLUMNS_2D)
    if check_3d:
        reserved.update(SCORE_COLUMNS_3D, diagnostic_columns_3d(max_pose_rmsd))
    conflicts = sorted(reserved.intersection(header))
    if conflicts:
        raise InputError(
            f"{args.library}: rename input column(s) reserved for output: {', '.join(conflicts)}"
        )


def _check_output_paths(args: argparse.Namespace) -> None:
    """A derived filename can otherwise overwrite the library after it is read."""
    inputs = ("library", "fdef", "query", "params", "pharmacophore")
    protected = [Path(value).resolve() for name in inputs if (value := getattr(args, name, None))]
    targets = [screened_path(args.out), errors_path(args.out)]
    if not args.no_all_rows:
        targets.append(Path(args.out))
    if args.json_summary:
        targets.append(Path(args.json_summary))
    for target in targets:
        resolved = target.resolve()
        if resolved in protected or (resolved.exists() and any(
            path.exists() and path.samefile(resolved) for path in protected
        )):
            raise InputError(f"{target}: output path conflicts with an input or another output")
        protected.append(resolved)


def validate_screening_args(args: argparse.Namespace) -> None:
    """Check options and column names before a run can reset its state."""
    _check_output_paths(args)
    if args.jobs is not None and args.jobs < 1:
        raise InputError(f"--jobs must be >= 1, got {args.jobs}")
    if args.command == "pharm3d":
        for name in ("chunksize", "conformers", "max_poses", "prefilter_conformers"):
            value = getattr(args, name)
            if value < 1:
                raise InputError(f"--{name.replace('_', '-')} must be >= 1, got {value}")
        if not math.isfinite(args.timeout) or args.timeout <= 0:
            raise InputError(f"--timeout must be finite and > 0, got {args.timeout}")
        require_nonnegative("--prefilter-rmsd", args.prefilter_rmsd)
        if getattr(args, "max_pose_rmsd", None) is not None:
            require_nonnegative("--max-pose-rmsd", args.max_pose_rmsd)

    # The first record exposes an inferred index that a header-only read hides.
    path = Path(args.library)
    try:
        if not path.is_file():
            raise InputError(f"library file not found: {path}")
        first = pd.read_csv(path, nrows=1, dtype=str, keep_default_na=False, na_filter=False)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeError, OSError) as exc:
        raise InputError(f"{path}: could not read CSV header or first record: {exc}") from exc
    require_library_columns(first.columns, args)
    require_no_inferred_index(first, path)
