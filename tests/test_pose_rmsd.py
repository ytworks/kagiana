"""Post-embedding fits must use the actual assignment and forbid reflection."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from kagiana.backends.cpu3d import init_worker
from kagiana.cli import EXIT_INPUT_ERROR, EXIT_OK, main
from kagiana.features import default_fdef_path

# Non-overlapping Acceptor, PosIonizable, ZnBinder1 and Arom6 positions from
# the first stereoisomer (RDKit ETKDG seed 42 followed by MMFF relaxation).
QUERY = Path(__file__).parent / "data" / "nonplanar.csv"
REFERENCE = "NC[C@@](C(=O)C)(c1ccccc1)CS"
MIRROR = "NC[C@](C(=O)C)(c1ccccc1)CS"


def test_distance_bounds_accept_both_but_rotation_only_fit_separates_the_pair() -> None:
    settings = (str(default_fdef_path()), str(QUERY), 0.5, 0.5, 10, 20)
    default = init_worker(*settings)
    assert default(REFERENCE).num_match > 0
    assert default(MIRROR).num_match > 0
    filtered = init_worker(*settings, max_pose_rmsd=1.0)
    good = filtered(REFERENCE)
    bad = filtered(MIRROR)
    assert good.match and good.num_match > 0 and 0 <= good.best_pose_rmsd <= 1.0
    assert bad.match and bad.num_match == 0 and bad.best_pose_rmsd > 1.0


@pytest.mark.parametrize("large", [False, True])
def test_pose_filter_changes_resume_key_and_preserves_unmeasured_rows(tmp_path: Path, large: bool) -> None:
    library = tmp_path / "library.csv"
    library.write_text(f"SMILES\n{REFERENCE}\n{MIRROR}\nC\ninvalid\n", encoding="utf-8")
    out = tmp_path / "r.csv"
    summary = tmp_path / "s.json"
    argv = ["pharm3d", "--library", str(library), "--pharmacophore", str(QUERY), "--limit-upper", "0.5",
            "--jobs", "1", "--backend", "cpu", "--out", str(out), "--resume", "--quiet",
            "--json-summary", str(summary)]
    if large:
        argv += ["--large", "--chunksize", "2"]
    assert main(argv) == EXIT_OK
    target = tmp_path / "r_0.csv" if large else out
    initial = pd.read_csv(target)
    assert "best_pose_rmsd" not in initial
    assert (initial.loc[:1, "numMatch"] > 0).all()
    assert main([*argv, "--max-pose-rmsd", "1.0"]) == EXIT_OK
    scored = pd.read_csv(target)
    assert scored.columns[-1] == "best_pose_rmsd"
    assert scored["best_rmsd"].isna().all()
    assert scored.loc[0, "best_pose_rmsd"] <= 1 < scored.loc[1, "best_pose_rmsd"]
    failed = pd.read_csv(tmp_path / "r_1.csv") if large else scored.iloc[2:]
    assert failed["best_pose_rmsd"].isna().all()
    hits = pd.read_csv(tmp_path / ("r_screened_all.csv" if large else "r_screened.csv"))
    assert hits["SMILES"].tolist() == [REFERENCE]
    assert json.loads(summary.read_text())["n_screened"] == 1
    assert main([*argv, "--max-pose-rmsd", "0"]) == EXIT_OK
    assert json.loads(summary.read_text())["n_screened"] == 0


def test_pose_column_is_only_reserved_when_requested(tmp_path: Path) -> None:
    library = tmp_path / "library.csv"
    library.write_text("SMILES,best_pose_rmsd\n", encoding="utf-8")
    common = ["--library", str(library), "--pharmacophore", str(QUERY)]
    out = tmp_path / "results.csv"
    for command in (["validate"], ["pharm3d", "--out", str(out)]):
        assert main([*command, *common, "--max-pose-rmsd", "1"]) == EXIT_INPUT_ERROR
    assert not out.exists()
    library.write_text("SMILES\n", encoding="utf-8")
    for command in (["validate"], ["pharm3d", "--out", str(out)]):
        for limit in ("inf", "nan", "-1"):
            assert main([*command, *common, "--max-pose-rmsd", limit]) == EXIT_INPUT_ERROR
        assert main([*command, *common, "--max-pose-rmsd", "1"]) == EXIT_OK
    assert pd.read_csv(out).columns[-1] == "best_pose_rmsd"


def test_rejected_poses_consume_the_generation_budget_and_progress_keeps_the_best_fit(
    monkeypatch: pytest.MonkeyPatch, fdef: Path, pharmacophore: Path
) -> None:
    from unittest.mock import Mock

    from kagiana.backends import cpu3d
    from kagiana.commands.pharm3d import _row_from_result
    from kagiana.pool import TaskResult
    from kagiana.schema import Stage, Status

    reports = []
    embed = Mock(return_value=(None, [object(), object()], 0))
    monkeypatch.setattr(cpu3d.EmbedLib, "GetAllPharmacophoreMatches", lambda *_: [[], []])
    monkeypatch.setattr(cpu3d.EmbedLib, "EmbedPharmacophore", embed)
    monkeypatch.setattr(cpu3d, "_pose_rmsd", Mock(side_effect=[1.2, 0.5]))
    monkeypatch.setattr(cpu3d, "report_progress", reports.append)
    task = init_worker(str(fdef), str(pharmacophore), 1.5, 0.5, 2, 1, max_pose_rmsd=0.5)
    score = task("NCCc1ccc(O)cc1")
    embed.assert_called_once()
    assert score == cpu3d.Score3D(True, 1, 0.5)
    assert reports[-2] == cpu3d.Score3D(True, 0, 1.2)
    result = TaskResult(0, None, Status.TIMEOUT, partial=reports[-1])
    row = _row_from_result(result, Stage.GPU_PREFILTER_PASS)
    assert row["numMatch"] == 1 and row["best_pose_rmsd"] == 0.5


def test_pose_fit_keeps_the_chosen_feature_and_its_weights() -> None:
    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import ChemicalFeatures

    from kagiana.backends.cpu3d import _pose_rmsd

    factory = ChemicalFeatures.BuildFeatureFactoryFromString(
        "DefineFeature Tip [#8]-[#6]\n Family Tip\n Weights 1,0\nEndFeature\n"
        "DefineFeature Anchor [#7]\n Family Anchor\n Weights 1\nEndFeature\n"
    )
    mol = Chem.MolFromSmiles("OCC(O)CN")
    conf = Chem.Conformer(mol.GetNumAtoms())
    for atom in range(mol.GetNumAtoms()):
        conf.SetAtomPosition(atom, (float(atom), 0.0, 0.0))
    mol.AddConformer(conf)
    first, second, anchor = factory.GetFeaturesForMol(mol)
    target = np.array([[0., 0., 0.], [5., 0., 0.]])
    assert _pose_rmsd(mol, factory, [first, anchor], target) == pytest.approx(0.0)
    assert _pose_rmsd(mol, factory, [second, anchor], target) == pytest.approx(1.5)
