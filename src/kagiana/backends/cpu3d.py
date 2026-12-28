"""3D pharmacophore screening on the CPU.

For each molecule: check that it carries the required features at all, derive
its distance-bounds matrix, enumerate the feature-to-atom assignments whose
distances fit the query, and try to embed a conformer under each assignment.
The score counts successful embeddings that pass the optional rigid fit.

Pose generation is capped. The worker reports the initial feature match and
each change to the accepted count or best fit, so a timeout preserves only
confirmed poses.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from rdkit import RDLogger
from rdkit.Chem import rdDistGeom
from rdkit.Chem.Pharm3D import EmbedLib

from ..features import load_feature_factory
from ..geometry import kabsch_rmsd
from ..molecules import mol_from_smiles
from ..pharmacophore3d import make_pharmacophore
from ..pool import report_progress


@dataclass(frozen=True)
class Score3D:
    match: bool
    num_match: int
    best_pose_rmsd: float | None = None


def _pose_rmsd(mol: Any, pose: Any, assignment: Sequence[Any], target: np.ndarray) -> float:
    """Reuse the original assignment and its fdef weights for each embedded pose.

    RDKit features refer to their original molecule and cache positions by
    conformer ID. Removing a temporary conformer allows the next to reuse its ID.
    """
    mobile = np.empty((len(assignment), 3))
    cid = mol.AddConformer(pose.GetConformer(), assignId=True)
    try:
        for index, feature in enumerate(assignment):
            feature.ClearCache()
            mobile[index] = tuple(feature.GetPos(cid))
    finally:
        mol.RemoveConformer(cid)
    rmsd = kabsch_rmsd(mobile, target)
    if not np.isfinite(rmsd):
        raise ValueError("non-finite constrained pose RMSD")
    return rmsd


def screen_molecule(
    smiles: str,
    feature_factory: Any,
    pharmacophore: Any,
    n_conformers: int,
    max_generate_poses: int,
    max_pose_rmsd: float | None = None,
) -> Score3D | None:
    """Screen one SMILES string, or return ``None`` if RDKit cannot parse it."""
    mol = mol_from_smiles(smiles)
    if mol is None:
        return None

    # CXSMILES can supply an existing conformer. RDKit checks chirality on
    # the first one, which must be the newly embedded pose.
    mol.RemoveAllConformers()

    # Does the molecule carry the required feature types in the first place?
    match, feature_matches = EmbedLib.MatchPharmacophoreToMol(
        mol, feature_factory, pharmacophore
    )
    report_progress(Score3D(bool(match), 0))
    if not match:
        return Score3D(False, 0)

    bounds = rdDistGeom.GetMoleculeBoundsMatrix(mol)
    assignments = EmbedLib.GetAllPharmacophoreMatches(
        feature_matches, bounds, pharmacophore
    )

    target = None
    if max_pose_rmsd is not None:
        target = np.array([tuple(f.GetPos()) for f in pharmacophore.getFeatures()])
    generated = 0
    accepted = 0
    best = None
    for assignment in assignments:
        # Tightening the fit cutoff must not buy extra attempts.
        remaining = max_generate_poses - generated
        if remaining <= 0:
            # The ceiling has been reached exactly; generating more would
            # report a count the caller did not ask for.
            break
        atom_ids = [feature.GetAtomIds() for feature in assignment]
        try:
            _bounds, embeds, _n_fail = EmbedLib.EmbedPharmacophore(
                mol,
                atom_ids,
                pharmacophore,
                # Never ask for more poses than the remaining budget, so that
                # an assignment which embeds only part of what it was asked
                # for still cannot push the total over the ceiling.
                count=min(n_conformers, remaining),
                silent=1,
            )
        except Exception:  # noqa: BLE001 - a single assignment may be unembeddable
            continue
        if not embeds:
            continue
        generated += len(embeds)
        if target is None:
            accepted = generated
            report_progress(Score3D(True, accepted))
            continue
        for pose in embeds:
            rmsd = _pose_rmsd(mol, pose, assignment, target)
            improved = best is None or rmsd < best
            passes = rmsd <= max_pose_rmsd
            if improved:
                best = rmsd
            if passes:
                accepted += 1
            if improved or passes:
                report_progress(Score3D(True, accepted, best))

    return Score3D(True, accepted, best)


def init_worker(
    fdef_path: str,
    pharmacophore_path: str,
    limit_upper: float,
    limit_lower: float,
    n_conformers: int,
    max_poses: int,
    max_pose_rmsd: float | None = None,
) -> Callable[[str], Score3D | None]:
    """Build the per-worker state and return the task callable."""
    RDLogger.DisableLog("rdApp.*")
    feature_factory = load_feature_factory(fdef_path)
    pharmacophore = make_pharmacophore(pharmacophore_path, limit_upper, limit_lower)
    # The cap scales with the per-assignment conformer count, so that asking for
    # more conformers does not silently tighten the ceiling.
    max_generate_poses = max_poses * n_conformers

    def task(smiles: str) -> Score3D | None:
        return screen_molecule(
            smiles, feature_factory, pharmacophore, n_conformers, max_generate_poses, max_pose_rmsd
        )

    return task
