"""3D screening with a GPU conformer prefilter in front of the CPU pass.

Constrained embedding — generating conformers that are forced to satisfy the
pharmacophore — cannot be moved to the GPU: the GPU embedder takes no bounds
matrix and no coordinate map, which is exactly how the constraint is expressed.
What the GPU does well is produce a large unconstrained conformer ensemble
quickly.

The CPU feature predicate rules out molecules missing a required family
before any GPU work. A poor fit of a finite ensemble cannot rule out a
constrained hit, so the sampled RMSD is diagnostic by default. Only an
explicit request for approximate screening allows rejection on that basis.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..features import load_feature_factory
from ..geometry import best_assignment_rmsd
from ..molecules import mol_from_smiles
from ..pharmacophore3d import make_pharmacophore, read_feature_points
from ..progress import note, progress_bar
from ..schema import InputError, Stage, Status

NAN = float("nan")

#: Molecules handed to the GPU embedder at a time.
DEFAULT_BATCH_SIZE = 2000

#: Repeat sampling for a given ordering and batch layout.
ENSEMBLE_SEED = 42


def _require_gpu_modules() -> tuple[Any, Any, Any, Any]:
    try:
        import torch
        from nvmolkit.embedMolecules import EmbedMolecules
        from nvmolkit.mmffOptimization import MMFFOptimizeMoleculesConfs
        from nvmolkit.types import HardwareOptions
    except Exception as exc:  # noqa: BLE001
        raise InputError(
            "the GPU 3D backend needs torch and nvmolkit with a CUDA device: " f"{exc}"
        ) from exc
    return torch, EmbedMolecules, MMFFOptimizeMoleculesConfs, HardwareOptions


def _embed_ensemble(
    mols: list[Any],
    confs_per_molecule: int,
    hardware: Any | None,
) -> None:
    """Generate and relax a conformer ensemble for a batch, in place."""
    from rdkit.Chem.rdDistGeom import ETKDGv3

    _torch, embed_molecules, optimize_confs, _hw = _require_gpu_modules()
    params = ETKDGv3()
    params.randomSeed = ENSEMBLE_SEED
    embed_molecules(
        mols, params, confsPerMolecule=confs_per_molecule, hardwareOptions=hardware
    )
    optimize_confs(mols, hardwareOptions=hardware)


def _posed_copy(bare: Any) -> Any:
    """A copy of the hydrogen-free molecule with one conformer to write into."""
    from rdkit import Chem

    posed = Chem.Mol(bare)
    posed.RemoveAllConformers()
    conformer = Chem.Conformer(posed.GetNumAtoms())
    posed.AddConformer(conformer, assignId=True)
    return posed


def _copy_positions(source: Any, destination: Any, n_atoms: int) -> None:
    """Copy the heavy atoms' coordinates from one conformer into another.

    Adding hydrogens appends them, so the heavy atoms keep their indices and
    the two molecules can share coordinates by index.
    """
    target = destination.GetConformer()
    for index in range(n_atoms):
        target.SetAtomPosition(index, source.GetAtomPosition(index))


def _candidates_by_family(
    posed: Any, feature_factory: Any, query_types: list[str]
) -> list[list[np.ndarray]] | None:
    """Where each required family sits, as RDKit computes a feature's position.

    Features are identified and placed on the molecule *without* explicit
    hydrogens, which is the molecule the constrained pass asks about: a feature
    definition can be sensitive to them, and a definition's weights decide
    where a multi-atom feature's point lies. Averaging its atoms instead would
    move the point — RDKit's zinc binder, weighted ``1,0``, sits on the sulfur
    rather than between sulfur and carbon.

    Returns ``None`` when a required family has no candidate at all, which is
    not something to decide here.
    """
    wanted = set(query_types)
    grouped: dict[str, list[np.ndarray]] = {family: [] for family in wanted}
    for feature in feature_factory.GetFeaturesForMol(posed):
        family = feature.GetFamily()
        if family not in wanted:
            continue
        position = feature.GetPos()
        grouped[family].append(
            np.array([position.x, position.y, position.z], dtype=float)
        )
    if any(not grouped[family] for family in wanted):
        return None
    return [grouped[family] for family in query_types]


def _best_rmsd_for_mol(
    mol: Any,
    bare: Any,
    feature_factory: Any,
    query_types: list[str],
    query_coords: np.ndarray,
) -> tuple[float, bool]:
    """Best fit of any conformer of a molecule onto the query points.

    ``mol`` carries the conformers and ``bare`` is the same molecule without
    explicit hydrogens; each conformer's heavy-atom coordinates are copied onto
    ``bare`` so that the features are both identified and placed the way the
    constrained pass would.

    Returns the smallest RMSD found and whether every conformer was searched
    exhaustively.  A molecule with no conformers, or one that does not offer
    every required family, comes back as infinity; the caller sends those to
    the constrained pass rather than deciding them here.
    """
    n_atoms = bare.GetNumAtoms()
    posed = _posed_copy(bare)

    best = float("inf")
    exhaustive = True
    measured = False
    for conformer in mol.GetConformers():
        _copy_positions(conformer, posed, n_atoms)
        candidates = _candidates_by_family(posed, feature_factory, query_types)
        if candidates is None:
            return float("inf"), True
        rmsd, complete = best_assignment_rmsd(query_coords, candidates)
        exhaustive = exhaustive and complete
        measured = True
        best = min(best, rmsd)
    if not measured:
        return float("inf"), True
    return best, exhaustive


def _rejected_row(status: str, best_rmsd: float = NAN) -> dict[str, Any]:
    """Only a geometric rejection passed the CPU's feature predicate."""
    return {
        "match": status == Status.OK,
        "numMatch": 0,
        "status": status,
        "elapsed_s": 0.0,
        "stage": Stage.GPU_PREFILTER_REJECT,
        "best_rmsd": best_rmsd,
        "_detail": "RDKit could not parse the SMILES string" if status == Status.PARSE_ERROR else "",
    }


def prefilter_chunk(
    smiles: list[str],
    fdef_path: str,
    pharmacophore_path: str,
    limit_upper: float,
    limit_lower: float,
    prefilter_conformers: int,
    prefilter_rmsd: float,
    quiet: bool,
    gpu_ids: list[int] | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    approximate_prefilter: bool = False,
) -> tuple[dict[int, dict[str, Any]], dict[int, float]]:
    """Decide which molecules are worth the constrained-embedding pass.

    Returns the rows already settled (parse failures, missing features and
    any geometric rejections requested by approximate screening)
    keyed by position, plus the best fit RMSD of every molecule that was
    measured, so a surviving row can report it too.
    """
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    _torch, _embed, _optimize, hardware_options = _require_gpu_modules()

    from rdkit.Chem.Pharm3D import EmbedLib

    feature_factory = load_feature_factory(fdef_path)
    points = read_feature_points(pharmacophore_path)
    # The same query object the constrained pass builds, so that the match
    # column can be settled with the constrained pass's own predicate.
    pharmacophore = make_pharmacophore(pharmacophore_path, limit_upper, limit_lower)
    query_types = [point.feature_type for point in points]
    query_coords = np.array([[p.x, p.y, p.z] for p in points], dtype=float)

    hardware = hardware_options(gpuIds=gpu_ids or [])

    decided: dict[int, dict[str, Any]] = {}
    rmsd_by_position: dict[int, float] = {}

    with progress_bar(len(smiles), "pharm3d gpu prefilter", quiet) as bar:
        for start in range(0, len(smiles), batch_size):
            # Each batch owns both representations. The CPU predicate must
            # see the original molecule, since adding H can change features.
            window = smiles[start : start + batch_size]
            base: list[tuple[int, Any]] = []
            batch: list[Any] = []
            for position, smi in enumerate(window, start):
                try:
                    bare = mol_from_smiles(smi)
                    if bare is None:
                        decided[position] = _rejected_row(Status.PARSE_ERROR)
                        continue
                    # AddHs retains CXSMILES coordinates. Only conformers
                    # generated for this run can contribute to the fit.
                    bare.RemoveAllConformers()
                    match = EmbedLib.MatchPharmacophoreToMol(bare, feature_factory, pharmacophore)[0]
                    if match is None:
                        raise ValueError("feature match was indeterminate")
                    if not match:
                        decided[position] = _rejected_row(Status.NO_FEATURE)
                        continue
                    batch.append(Chem.AddHs(bare))
                    base.append((position, bare))
                except Exception as exc:  # noqa: BLE001 - the CPU worker can diagnose this molecule
                    note(
                        f"gpu 3D: preparation failed for row {position}, screening on the CPU "
                        f"({type(exc).__name__}: {exc})",
                        quiet,
                    )
            bar.update(len(window) - len(batch))
            if not batch:
                continue
            try:
                _embed_ensemble(batch, prefilter_conformers, hardware)
            except Exception as exc:  # noqa: BLE001
                # Without an ensemble nothing can be ruled out, so the whole
                # batch goes to the constrained pass rather than being dropped.
                note(
                    f"gpu 3D: ensemble generation failed for a batch of "
                    f"{len(batch)} molecules, screening them on the CPU instead "
                    f"({type(exc).__name__}: {exc})",
                    quiet,
                )
                bar.update(len(batch))
                continue

            for mol, (position, bare) in zip(batch, base, strict=True):
                try:
                    best, exhaustive = _best_rmsd_for_mol(
                        mol, bare, feature_factory, query_types, query_coords
                    )
                except Exception as exc:  # noqa: BLE001 - a missing fit cannot exclude a hit
                    note(
                        f"gpu 3D: fit failed for row {position}, screening on the CPU "
                        f"({type(exc).__name__}: {exc})",
                        quiet,
                    )
                    continue
                finally:
                    bar.update(1)
                if not np.isfinite(best):
                    continue
                rmsd_by_position[position] = best
                # Exhaustive refers to assignments on the sampled conformers
                # only. A different conformer could still satisfy the query.
                if approximate_prefilter and exhaustive and best > prefilter_rmsd:
                    decided[position] = _rejected_row(Status.OK, best)

    kept = len(smiles) - len(decided)
    policy = f"approximate, RMSD cutoff {prefilter_rmsd:g}" if approximate_prefilter else "diagnostic RMSD"
    note(
        f"gpu 3D prefilter: {kept} of {len(smiles)} molecules kept for "
        f"constrained embedding ({policy})",
        quiet,
    )
    return decided, rmsd_by_position
