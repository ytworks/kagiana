"""2D pharmacophore query setup: params JSON, signature factory, reference FP.

The params JSON is the single source of truth for the signature parameters and
the score cutoffs; no value here has a hard-coded fallback.  Only the cutoffs
and the chunk width can be overridden from the command line.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from rdkit.Chem.Pharm2D import Generate
from rdkit.Chem.Pharm2D.SigFactory import SigFactory

from . import csv_io
from .features import load_feature_factory
from .molecules import mol_from_smiles
from .schema import (
    MAX_POINT_COUNT_2D,
    MIN_POINT_COUNT_2D,
    PARAMS_KEYS_2D,
    SMILES_COLUMN,
    InputError,
)
from .validation import require_no_inferred_index


def _positive_integer(value: Any, name: str) -> int:
    # int() would silently truncate a fractional JSON number or accept true as one.
    if isinstance(value, bool) or (isinstance(value, float) and not value.is_integer()):
        raise InputError(f"{name} must be a positive integer, got {value!r}")
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise InputError(f"{name} must be a positive integer, got {value!r}") from exc
    if number < 1:
        raise InputError(f"{name} must be >= 1, got {number}")
    return number


def _finite_number(value: Any, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise InputError(f"{name} must be a number, got {value!r}") from exc
    if isinstance(value, bool) or not math.isfinite(number):
        raise InputError(f"{name} must be a finite number, got {value!r}")
    return number


def _cutoff(value: Any, name: str) -> float:
    number = _finite_number(value, name)
    if not 0 <= number <= 1:
        raise InputError(f"{name} must be in [0, 1], got {number}")
    return number


@dataclass(frozen=True)
class Params2D:
    """Picklable 2D configuration, safe to hand to worker processes."""

    n_maxpoint: int
    bins: tuple[tuple[float, float], ...]
    skip_feature: tuple[str, ...]
    chunksize: int
    tanimoto_cutoff: float
    simpson_cutoff: float
    dice_cutoff: float

    def with_overrides(
        self,
        tanimoto_cutoff: float | None = None,
        simpson_cutoff: float | None = None,
        dice_cutoff: float | None = None,
        chunksize: int | None = None,
    ) -> Params2D:
        changes: dict[str, Any] = {}
        if tanimoto_cutoff is not None:
            changes["tanimoto_cutoff"] = _cutoff(tanimoto_cutoff, "--tanimoto-cutoff")
        if simpson_cutoff is not None:
            changes["simpson_cutoff"] = _cutoff(simpson_cutoff, "--simpson-cutoff")
        if dice_cutoff is not None:
            changes["dice_cutoff"] = _cutoff(dice_cutoff, "--dice-cutoff")
        if chunksize is not None:
            changes["chunksize"] = _positive_integer(chunksize, "--chunksize")
        return replace(self, **changes) if changes else self


def load_params(params_path: str | Path) -> Params2D:
    """Read and validate the params JSON."""
    path = Path(params_path)
    if not path.is_file():
        raise InputError(f"params file not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        raise InputError(f"{path}: invalid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise InputError(f"{path}: expected a JSON object at the top level")

    missing = [key for key in PARAMS_KEYS_2D if key not in data]
    if missing:
        raise InputError(f"{path}: missing required key(s): {', '.join(missing)}")

    n_maxpoint = _positive_integer(data["n_maxpoint"], f"{path}: n_maxpoint")
    chunksize = _positive_integer(data["chunksize"], f"{path}: chunksize")
    if not MIN_POINT_COUNT_2D <= n_maxpoint <= MAX_POINT_COUNT_2D:
        raise InputError(
            f"{path}: n_maxpoint must be {MIN_POINT_COUNT_2D} or {MAX_POINT_COUNT_2D}, got {n_maxpoint}"
        )

    raw_bins = data["bins"]
    if not isinstance(raw_bins, (list, tuple)) or not raw_bins:
        raise InputError(f"{path}: bins must be a non-empty list of [lower, upper] pairs")
    bins: list[tuple[float, float]] = []
    for index, entry in enumerate(raw_bins):
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise InputError(f"{path}: bins[{index}] must be a [lower, upper] pair")
        lower = _finite_number(entry[0], f"{path}: bins[{index}][0]")
        upper = _finite_number(entry[1], f"{path}: bins[{index}][1]")
        if not 0 <= lower < upper:
            raise InputError(f"{path}: bins[{index}] requires 0 <= lower < upper, got {entry}")
        bins.append((lower, upper))

    raw_skip = data["skip_feature"]
    if raw_skip is None:
        skip_feature: tuple[str, ...] = ()
    elif isinstance(raw_skip, str):
        skip_feature = (raw_skip,)
    elif isinstance(raw_skip, list) and all(isinstance(item, str) for item in raw_skip):
        skip_feature = tuple(raw_skip)
    else:
        raise InputError(f"{path}: skip_feature must be a feature family name, a list of names or null")

    cutoffs: dict[str, float] = {}
    for key in ("tanimoto_cutoff", "simpson_cutoff", "dice_cutoff"):
        cutoffs[key] = _cutoff(data[key], f"{path}: {key}")

    return Params2D(
        n_maxpoint=n_maxpoint,
        bins=tuple(bins),
        skip_feature=skip_feature,
        chunksize=chunksize,
        **cutoffs,
    )


def build_sig_factory(fdef_path: str | Path, params: Params2D) -> SigFactory:
    """Build the 2D signature factory used for every fingerprint in a run."""
    factory = load_feature_factory(fdef_path)
    unknown = sorted(set(params.skip_feature).difference(factory.GetFeatureFamilies()))
    if unknown:
        raise InputError(
            f"skip_feature family name(s) not defined by the fdef file {fdef_path}: {', '.join(unknown)}"
        )
    sig_factory = SigFactory(
        factory, minPointCount=MIN_POINT_COUNT_2D, maxPointCount=params.n_maxpoint
    )
    sig_factory.SetBins([tuple(b) for b in params.bins])
    sig_factory.skipFeats = list(params.skip_feature)
    sig_factory.Init()
    return sig_factory


def fingerprint(smiles: str, sig_factory: SigFactory) -> Any:
    """2D pharmacophore fingerprint of a SMILES string, or ``None`` if unparsable."""
    mol = mol_from_smiles(smiles)
    if mol is None:
        return None
    return Generate.Gen2DFingerprint(mol, sig_factory)


def read_reference_smiles(query_path: str | Path) -> str:
    """Return the reference SMILES: the first row of the query CSV."""
    path = Path(query_path)
    if not path.is_file():
        raise InputError(f"query file not found: {path}")
    try:
        _, frame = next(csv_io.read_chunks(path, None))
    except (UnicodeError, OSError) as exc:
        raise InputError(f"{path}: could not read the query CSV: {exc}") from exc
    if frame.empty:
        raise InputError(f"{path}: query CSV holds no rows")
    require_no_inferred_index(frame, path)
    smiles = frame[SMILES_COLUMN].iloc[0]
    if not smiles.strip():
        raise InputError(f"{path}: the first {SMILES_COLUMN} value is empty")
    return smiles


#: What to change when the signature factory has no bin for a distance combination.  The pruning
#: is a property of the factory the params build, not of the molecule, so the remedy is in the
#: params.  Richer feature definitions make it more likely, because a distance between multi-atom
#: features can form a triple a triangle inequality forbids.
BIN_REMEDY = (
    "this is a limitation of RDKit's 2D signature factory, not of the molecule: widen the bins, "
    "lower n_maxpoint to 2, or add multi-atom families such as Hydrophobe and LumpedHydrophobe "
    "to skip_feature"
)


def fingerprint_failure_advice(exc: BaseException | str) -> str:
    """A remedy to append to a fingerprint failure, for the one cause that has one.

    Only the pruned-bin failure is about the parameters; every other exception is about the
    molecule, and suggesting a params change for it would send the caller the wrong way.
    """
    return f": {BIN_REMEDY}" if "distance bin not found" in str(exc) else ""


def reference_fingerprint(smiles: str, sig_factory: SigFactory) -> Any:
    """Fingerprint of the reference molecule, as an input error when it fails.

    Generating a signature can fail on a molecule RDKit parses without
    complaint, so this is reported the same way an unreadable file is: the
    reference molecule is input, and the run cannot start without it.
    """
    try:
        reference = fingerprint(smiles, sig_factory)
    except InputError:
        raise
    except Exception as exc:  # noqa: BLE001
        # The remedy goes before RDKit's own message, which can run to hundreds of
        # characters of pruned bin combinations and would otherwise bury it.
        raise InputError(
            f"no fingerprint could be generated for the reference molecule "
            f"{smiles!r}{fingerprint_failure_advice(exc)}. {type(exc).__name__}: {exc}"
        ) from exc
    if reference is None:
        raise InputError(f"reference SMILES could not be parsed: {smiles!r}")
    return reference
