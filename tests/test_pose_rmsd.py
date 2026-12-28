"""Post-embedding fits must use the actual assignment and forbid reflection."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from rdkit import Chem
from rdkit.Chem import ChemicalFeatures

from kagiana.backends.cpu3d import _pose_rmsd, init_worker, screen_molecule
from kagiana.cli import EXIT_INPUT_ERROR, EXIT_OK, main
from kagiana.features import default_fdef_path, load_feature_factory
from kagiana.pharmacophore3d import FeaturePoint, is_nonplanar, make_pharmacophore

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
    initial = pd.read_csv(out)
    assert initial.loc[0, "best_pose_rmsd"] <= 1 < initial.loc[1, "best_pose_rmsd"]
    notes = json.loads(summary.read_text())["notes"]
    assert sum("mirror" in note for note in notes) == 1
    assert (initial.loc[:1, "numMatch"] > 0).all()
    assert main([*argv, "--max-pose-rmsd", "1.0"]) == EXIT_OK
    assert "mirror" not in " ".join(json.loads(summary.read_text())["notes"])
    scored = pd.read_csv(out)
    assert scored.columns[-1] == "best_pose_rmsd"
    assert scored["best_rmsd"].isna().all()
    assert scored.loc[0, "best_pose_rmsd"] <= 1 < scored.loc[1, "best_pose_rmsd"]
    failed = scored.iloc[2:]
    assert failed["best_pose_rmsd"].isna().all()
    hits = pd.read_csv(tmp_path / "r_screened.csv")
    assert hits["SMILES"].tolist() == [REFERENCE]
    assert json.loads(summary.read_text())["n_screened"] == 1
    assert main([*argv, "--max-pose-rmsd", "0"]) == EXIT_OK
    assert json.loads(summary.read_text())["n_screened"] == 0


@pytest.mark.parametrize(
    ("deviation", "warn"),
    [(0.0, False), (0.001, False), (0.049, False), (0.05, False), (0.051, True)],
)
def test_mirror_warning_uses_rms_distance_to_the_best_fit_plane(deviation: float, warn: bool) -> None:
    # Alternating heights keep the best-fit plane at z=0, with every point equally far from it.
    coords = np.array([(x, y, x * y * deviation) for x in (-1, 1) for y in (-1, 1)])
    rotation = np.array([[0.6, 0, -0.8], [0, 1, 0], [0.8, 0, 0.6]])
    for positions in (coords, coords[::-1] @ rotation + [7, -2, 4]):
        points = [FeaturePoint("Acceptor", *xyz) for xyz in positions]
        assert is_nonplanar(points) is warn
        assert is_nonplanar(points * 2) is warn


def test_only_nonplanar_queries_warn_about_mirror_hits(
    tmp_path: Path, pharmacophore: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    planar = tmp_path / "planar.csv"
    planar.write_text(
        "feature_type,X,Y,Z\nAcceptor,0,0,1\nAcceptor,1,0,2\nAcceptor,0,1,2\nAcceptor,1,1,3\n",
        encoding="utf-8",
    )
    noisy = tmp_path / "nearly_planar.csv"
    noisy.write_text(planar.read_text().replace("1,1,3", "1,1,3.001"), encoding="utf-8")
    library = tmp_path / "library.csv"
    library.write_text("SMILES\n", encoding="utf-8")
    summary = tmp_path / "s.json"
    argv = ["pharm3d", "--backend", "cpu", "--library", str(library), "--out", str(tmp_path / "out.csv"),
            "--json-summary", str(summary)]
    for path in (pharmacophore, planar, noisy):
        assert main([*argv, "--pharmacophore", str(path)]) == EXIT_OK
        assert "mirror" not in capsys.readouterr().err
        assert not any("mirror" in note for note in json.loads(summary.read_text())["notes"])
    argv += ["--pharmacophore", str(QUERY)]
    assert main(argv) == EXIT_OK
    assert capsys.readouterr().err.count("mirror") == 1
    assert main([*argv, "--quiet"]) == EXIT_OK
    assert "mirror" not in capsys.readouterr().err


def test_pose_column_is_always_reserved_for_3d(tmp_path: Path) -> None:
    library = tmp_path / "library.csv"
    library.write_text("SMILES,best_pose_rmsd\n", encoding="utf-8")
    common = ["--library", str(library), "--pharmacophore", str(QUERY)]
    out = tmp_path / "results.csv"
    for command in (["validate"], ["pharm3d", "--out", str(out)]):
        assert main([*command, *common]) == EXIT_INPUT_ERROR
        assert main([*command, *common, "--max-pose-rmsd", "1"]) == EXIT_INPUT_ERROR
    assert not out.exists()
    library.write_text("SMILES\n", encoding="utf-8")
    for command in (["validate"], ["pharm3d", "--out", str(out)]):
        for limit in ("inf", "nan", "-1"):
            assert main([*command, *common, "--max-pose-rmsd", limit]) == EXIT_INPUT_ERROR
        assert main([*command, *common, "--max-pose-rmsd", "1"]) == EXIT_OK
    assert pd.read_csv(out).columns[-1] == "best_pose_rmsd"


def test_assignments_without_embeddings_do_not_repeat_progress(
    monkeypatch: pytest.MonkeyPatch, fdef: Path, pharmacophore: Path
) -> None:
    from kagiana.backends import cpu3d

    reports = []
    embed = Mock(side_effect=[(None, [], 1), (None, [object()], 0), (None, [], 1)])
    monkeypatch.setattr(cpu3d.EmbedLib, "GetAllPharmacophoreMatches", lambda *_: [[], [], []])
    monkeypatch.setattr(cpu3d.EmbedLib, "EmbedPharmacophore", embed)
    monkeypatch.setattr(cpu3d, "report_progress", reports.append)
    monkeypatch.setattr(cpu3d, "_pose_rmsd", lambda *_: 0.2)
    task = init_worker(str(fdef), str(pharmacophore), 1.5, 0.5, 1, 3)
    assert task("NCCc1ccc(O)cc1") == cpu3d.Score3D(True, 1, 0.2)
    assert embed.call_count == 3
    assert reports == [cpu3d.Score3D(True, 0), cpu3d.Score3D(True, 1, 0.2)]


def test_rejected_poses_consume_the_generation_budget_and_progress_keeps_the_best_fit(
    monkeypatch: pytest.MonkeyPatch, fdef: Path, pharmacophore: Path
) -> None:
    from kagiana.backends import cpu3d
    from kagiana.commands.pharm3d import _row_from_result
    from kagiana.pool import TaskResult
    from kagiana.schema import Stage, Status

    reports = []
    fits = [1.2, 1.3, 0.9, 0.9, 0.4, 0.5]
    embed = Mock(return_value=(None, [object() for _ in fits], 0))
    monkeypatch.setattr(cpu3d.EmbedLib, "GetAllPharmacophoreMatches", lambda *_: [[], []])
    monkeypatch.setattr(cpu3d.EmbedLib, "EmbedPharmacophore", embed)
    monkeypatch.setattr(cpu3d, "_pose_rmsd", Mock(side_effect=fits))
    monkeypatch.setattr(cpu3d, "report_progress", reports.append)
    task = init_worker(str(fdef), str(pharmacophore), 1.5, 0.5, len(fits), 1, max_pose_rmsd=0.5)
    score = task("NCCc1ccc(O)cc1")
    embed.assert_called_once()
    assert score == cpu3d.Score3D(True, 2, 0.4)
    assert reports == [
        cpu3d.Score3D(True, 0),
        cpu3d.Score3D(True, 0, 1.2),  # first measurement, even though rejected
        cpu3d.Score3D(True, 0, 0.9),  # better fit, still rejected
        cpu3d.Score3D(True, 1, 0.4),  # both fields change
        cpu3d.Score3D(True, 2, 0.4),  # threshold met without improving the fit
    ]
    result = TaskResult(0, None, Status.TIMEOUT, partial=reports[-1])
    row = _row_from_result(result, Stage.GPU_PREFILTER_PASS)
    assert row["numMatch"] == 2 and row["best_pose_rmsd"] == 0.4


def test_fitting_poses_does_not_repeat_the_feature_search() -> None:
    factory = Mock(wraps=load_feature_factory(default_fdef_path()))
    query = make_pharmacophore(QUERY, 0.5, 0.5)
    baseline = screen_molecule(REFERENCE, factory, query, 10, 20)
    searches = factory.GetFeaturesForMol.call_count
    factory.reset_mock()
    fitted = screen_molecule(REFERENCE, factory, query, 10, 20, max_pose_rmsd=10.0)
    assert baseline.num_match == fitted.num_match > 0
    assert fitted.best_pose_rmsd is not None
    assert factory.GetFeaturesForMol.call_count == searches


def test_pose_fit_keeps_the_chosen_feature_and_its_weights() -> None:
    factory = ChemicalFeatures.BuildFeatureFactoryFromString(
        "DefineFeature Tip [#8]-[#6]\n Family Tip\n Weights 1,0\nEndFeature\n"
        "DefineFeature Anchor [#7]\n Family Anchor\n Weights 1\nEndFeature\n"
    )
    mol = Chem.MolFromSmiles("OCC(O)CN")
    first, second, anchor = factory.GetFeaturesForMol(mol)
    pose = Chem.Mol(mol)
    conf = Chem.Conformer(mol.GetNumAtoms())
    for atom in range(mol.GetNumAtoms()):
        conf.SetAtomPosition(atom, (float(atom), 0.0, 0.0))
    pose.AddConformer(conf)
    target = np.array([[0., 0., 0.], [5., 0., 0.]])
    assert _pose_rmsd(mol, pose, [first, anchor], target) == pytest.approx(0.0)
    assert _pose_rmsd(mol, pose, [second, anchor], target) == pytest.approx(1.5)
    assert mol.GetNumConformers() == 0

    # RDKit reuses the removed conformer's ID. A cached anchor would still be at 5.
    pose.GetConformer().SetAtomPosition(5, (7., 0., 0.))
    assert _pose_rmsd(mol, pose, [first, anchor], target) == pytest.approx(1.0)
    assert mol.GetNumConformers() == 0


def test_failed_pose_fit_removes_only_the_temporary_conformer() -> None:
    mol = Chem.MolFromSmiles("CC")
    mol.AddConformer(Chem.Conformer(mol.GetNumAtoms()))
    pose = Chem.Mol(mol)
    feature = Mock()
    feature.GetPos.side_effect = ValueError("cannot locate feature")
    with pytest.raises(ValueError, match="cannot locate feature"):
        _pose_rmsd(mol, pose, [feature], np.zeros((1, 3)))
    feature.GetPos.assert_called_once_with(1)
    assert [conf.GetId() for conf in mol.GetConformers()] == [0]
