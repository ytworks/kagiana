"""GPU-backend logic that does not need a GPU.

Only the device calls in the GPU backends require CUDA: generating the
conformer ensemble and the bit-vector comparison. Everything around them — the
geometric fit, the keep/reject decision, the row shapes handed back to the
command, and the score arithmetic — is ordinary RDKit and numpy work. Those are
exercised here with the device calls stubbed out, so the paths are not shipped
entirely unrun.

The default prefilter may only remove work the constrained pass would also
reject. Even in approximate mode an inconclusive measurement goes to the CPU.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.Pharm3D import EmbedLib

from kagiana.backends import cpu3d, gpu3d
from kagiana.features import default_fdef_path, load_feature_factory
from kagiana.pharmacophore3d import make_pharmacophore, read_feature_points
from kagiana.schema import Stage, Status


class _FakeHardwareOptions:
    """Stands in for nvmolkit's hardware options struct."""

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs


def _fake_modules() -> tuple[Any, Any, Any, Any]:
    return None, None, None, _FakeHardwareOptions


@pytest.fixture
def stub_device(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace the CUDA calls with RDKit's own conformer generation."""

    def fake_ensemble(mols: list[Any], confs_per_molecule: int, hardware: Any) -> None:
        for mol in mols:
            AllChem.EmbedMultipleConfs(
                mol, numConfs=confs_per_molecule, randomSeed=0xC0FFEE
            )

    monkeypatch.setattr(gpu3d, "_require_gpu_modules", _fake_modules)
    monkeypatch.setattr(gpu3d, "_embed_ensemble", fake_ensemble)


def _query(pharmacophore: Path) -> tuple[list[str], np.ndarray]:
    points = read_feature_points(pharmacophore)
    return (
        [point.feature_type for point in points],
        np.array([[p.x, p.y, p.z] for p in points], dtype=float),
    )


def _prefilter(
    smiles: list[str], fdef: Path, pharmacophore: Path, **overrides: Any
) -> tuple[dict[int, dict[str, Any]], dict[int, float]]:
    settings: dict[str, Any] = {
        "fdef_path": str(fdef),
        "pharmacophore_path": str(pharmacophore),
        "limit_upper": 1.5,
        "limit_lower": 0.5,
        "prefilter_conformers": 10,
        "prefilter_rmsd": 1.5,
        "quiet": True,
    }
    settings.update(overrides)
    return gpu3d.prefilter_chunk(smiles, **settings)


def test_the_source_molecule_fits_its_own_query(
    fdef: Path, pharmacophore: Path
) -> None:
    """The query was derived from this molecule, so a conformer should fit it."""
    types, coords = _query(pharmacophore)
    bare = Chem.MolFromSmiles("NCCc1ccc(O)cc1")
    mol = Chem.AddHs(bare)
    AllChem.EmbedMultipleConfs(mol, numConfs=20, randomSeed=0xC0FFEE)
    best, exhaustive = gpu3d._best_rmsd_for_mol(
        mol, bare, load_feature_factory(fdef), types, coords
    )
    assert exhaustive is True
    assert np.isfinite(best)
    assert best < 1.5


def test_a_molecule_without_the_families_cannot_be_measured(
    fdef: Path, pharmacophore: Path
) -> None:
    types, coords = _query(pharmacophore)
    bare = Chem.MolFromSmiles("c1ccccc1")
    mol = Chem.AddHs(bare)
    AllChem.EmbedMultipleConfs(mol, numConfs=5, randomSeed=0xC0FFEE)
    best, exhaustive = gpu3d._best_rmsd_for_mol(
        mol, bare, load_feature_factory(fdef), types, coords
    )
    assert best == float("inf")
    assert exhaustive is True


def test_a_molecule_with_no_conformers_cannot_be_measured(
    fdef: Path, pharmacophore: Path
) -> None:
    """An empty ensemble rules nothing out and must not look like a miss."""
    types, coords = _query(pharmacophore)
    bare = Chem.MolFromSmiles("NCCc1ccc(O)cc1")
    mol = Chem.AddHs(bare)
    assert mol.GetNumConformers() == 0
    best, _exhaustive = gpu3d._best_rmsd_for_mol(
        mol, bare, load_feature_factory(fdef), types, coords
    )
    assert best == float("inf")


@pytest.mark.parametrize("approximate", [False, True])
def test_cxsmiles_coordinates_cannot_fill_an_empty_gpu_ensemble(
    monkeypatch: pytest.MonkeyPatch, stub_device: None, fdef: Path, pharmacophore: Path, approximate: bool
) -> None:
    mol = Chem.MolFromSmiles("NCCc1ccc(O)cc1")
    AllChem.Compute2DCoords(mol)
    cxsmiles = Chem.MolToCXSmiles(mol)
    assert Chem.MolFromSmiles(cxsmiles).GetNumConformers() == 1

    match = EmbedLib.MatchPharmacophoreToMol
    conformer_counts: list[int] = []

    def check_features(bare: Any, *args: Any) -> Any:
        conformer_counts.append(bare.GetNumConformers())
        return match(bare, *args)

    def empty_ensemble(mols: list[Any], *_args: Any) -> None:
        conformer_counts.extend(m.GetNumConformers() for m in mols)

    monkeypatch.setattr(EmbedLib, "MatchPharmacophoreToMol", check_features)
    monkeypatch.setattr(gpu3d, "_embed_ensemble", empty_ensemble)
    decided, rmsd = _prefilter(
        [cxsmiles], fdef, pharmacophore, approximate_prefilter=approximate, prefilter_rmsd=0.0
    )
    assert decided == {}
    assert rmsd == {}
    assert conformer_counts == [0, 0]


def test_more_conformers_cannot_make_the_fit_worse(
    fdef: Path, pharmacophore: Path
) -> None:
    types, coords = _query(pharmacophore)
    factory = load_feature_factory(fdef)

    def best_with(n_confs: int) -> float:
        bare = Chem.MolFromSmiles("NCCc1ccc(OC)cc1")
        mol = Chem.AddHs(bare)
        AllChem.EmbedMultipleConfs(mol, numConfs=n_confs, randomSeed=0xC0FFEE)
        return gpu3d._best_rmsd_for_mol(mol, bare, factory, types, coords)[0]

    assert best_with(10) <= best_with(2) + 1e-9


def test_a_poor_free_ensemble_fit_does_not_discard_a_constrained_hit(
    monkeypatch: pytest.MonkeyPatch, stub_device: None, pharmacophore: Path
) -> None:
    """All assignments were tried, but only for a sample of conformers."""
    smiles = "NCCCCCCCCCCCCc1ccc(O)cc1"
    fdef = default_fdef_path()
    score = cpu3d.screen_molecule(
        smiles, load_feature_factory(fdef), make_pharmacophore(pharmacophore, 1.5, 0.5), 10, 200
    )
    assert score is not None and score.num_match > 0
    # Hold the measured fit fixed across RDKit versions and random seeds.
    monkeypatch.setattr(gpu3d, "_best_rmsd_for_mol", lambda *_: (1.946, True))
    decided, rmsd = _prefilter([smiles], fdef, pharmacophore)
    assert decided == {}
    assert rmsd == {0: 1.946}


def test_a_geometric_rejection_is_not_recorded_as_a_missing_feature(
    stub_device: None, fdef: Path, pharmacophore: Path
) -> None:
    """A molecule whose fit was measured carries the features; the geometry is
    what failed, and only the stage column may say so."""
    decided, rmsd = _prefilter(
        ["NCCc1ccc(O)cc1"], fdef, pharmacophore, prefilter_rmsd=0.0, prefilter_conformers=20,
        approximate_prefilter=True,
    )
    row = decided[0]
    assert row["match"] is True
    assert row["numMatch"] == 0
    assert row["status"] == Status.OK
    assert row["stage"] == Stage.GPU_PREFILTER_REJECT
    assert np.isfinite(row["best_rmsd"])
    assert rmsd[0] == row["best_rmsd"]


def test_missing_features_are_confirmed_before_embedding(
    monkeypatch: pytest.MonkeyPatch, stub_device: None, fdef: Path, pharmacophore: Path
) -> None:
    def unexpected(*_args: Any) -> None:
        pytest.fail("No conformers are needed for molecules that lack the features")

    monkeypatch.setattr(gpu3d, "_embed_ensemble", unexpected)
    monkeypatch.setattr(Chem, "AddHs", unexpected)
    decided, rmsd = _prefilter(["c1ccccc1", "C"], fdef, pharmacophore)
    assert set(decided) == {0, 1}
    for row in decided.values():
        assert row["match"] is False
        assert row["numMatch"] == 0
        assert row["status"] == Status.NO_FEATURE
        assert row["stage"] == Stage.GPU_PREFILTER_REJECT
        assert np.isnan(row["best_rmsd"])
    assert rmsd == {}


@pytest.mark.parametrize("result", [(2.0, False), (float("inf"), True), (float("nan"), True)])
def test_approximate_mode_defers_inconclusive_fits(
    monkeypatch: pytest.MonkeyPatch, stub_device: None, fdef: Path, pharmacophore: Path,
    result: tuple[float, bool],
) -> None:
    monkeypatch.setattr(gpu3d, "_best_rmsd_for_mol", lambda *_: result)
    decided, rmsd = _prefilter(["NCCc1ccc(O)cc1"], fdef, pharmacophore, approximate_prefilter=True)
    assert decided == {}
    assert rmsd == ({0: result[0]} if np.isfinite(result[0]) else {})


@pytest.mark.parametrize("target", ["feature", "indeterminate", "hydrogen", "fit"])
def test_a_failed_prefilter_step_defers_only_that_row(
    monkeypatch: pytest.MonkeyPatch, stub_device: None, fdef: Path, pharmacophore: Path,
    target: str,
) -> None:
    module, name = {
        "feature": (EmbedLib, "MatchPharmacophoreToMol"),
        "indeterminate": (EmbedLib, "MatchPharmacophoreToMol"),
        "hydrogen": (Chem, "AddHs"),
        "fit": (gpu3d, "_best_rmsd_for_mol"),
    }[target]
    original = getattr(module, name)

    def fail_first(*args: Any) -> Any:
        monkeypatch.setattr(module, name, original)
        if target == "indeterminate":
            return None, None
        raise RuntimeError("one molecule failed")

    monkeypatch.setattr(module, name, fail_first)
    decided, rmsd = _prefilter(
        ["NCCc1ccc(O)cc1", "NCCc1ccc(OC)cc1"], fdef, pharmacophore,
        approximate_prefilter=True, prefilter_rmsd=0.0,
    )
    assert set(decided) == set(rmsd) == {1}
    assert decided[1]["match"] is True


def test_an_unparsable_row_is_settled_without_embedding(
    stub_device: None, fdef: Path, pharmacophore: Path
) -> None:
    decided, rmsd = _prefilter(["not-a-real-smiles", ""], fdef, pharmacophore)
    for position in (0, 1):
        assert decided[position]["status"] == Status.PARSE_ERROR
        assert "parse" in decided[position]["_detail"].lower()
        assert position not in rmsd


def test_a_survivor_is_measured_and_deferred(
    stub_device: None, fdef: Path, pharmacophore: Path
) -> None:
    decided, rmsd = _prefilter(
        ["NCCc1ccc(O)cc1"], fdef, pharmacophore, prefilter_rmsd=99.0, prefilter_conformers=20,
        approximate_prefilter=True,
    )
    assert decided == {}
    assert np.isfinite(rmsd[0])


def test_every_decided_row_carries_the_columns_the_command_needs(
    stub_device: None, fdef: Path, pharmacophore: Path
) -> None:
    """A row the prefilter settles goes straight into the result frame."""
    decided, _rmsd = _prefilter(
        ["NCCc1ccc(O)cc1", "broken", "C"], fdef, pharmacophore, prefilter_rmsd=0.0,
        approximate_prefilter=True,
    )
    required = {"match", "numMatch", "status", "elapsed_s", "stage", "best_rmsd"}
    assert set(decided) == {0, 1, 2}
    for row in decided.values():
        assert required <= row.keys()


def test_a_failed_ensemble_defers_the_batch_instead_of_dropping_it(
    monkeypatch: pytest.MonkeyPatch, fdef: Path, pharmacophore: Path
) -> None:
    """Without an ensemble nothing can be ruled out, so nothing may be."""

    def exploding_ensemble(mols: list[Any], confs: int, hardware: Any) -> None:
        raise RuntimeError("CUDA error: out of memory")

    monkeypatch.setattr(gpu3d, "_require_gpu_modules", _fake_modules)
    monkeypatch.setattr(gpu3d, "_embed_ensemble", exploding_ensemble)

    decided, rmsd = _prefilter(
        ["NCCc1ccc(O)cc1", "c1ccccc1"], fdef, pharmacophore, prefilter_rmsd=0.0,
        approximate_prefilter=True,
    )
    assert set(decided) == {1}
    assert decided[1]["status"] == Status.NO_FEATURE
    assert rmsd == {}


def test_batching_settles_or_defers_every_molecule(
    stub_device: None, fdef: Path, pharmacophore: Path
) -> None:
    smiles = ["NCCc1ccc(O)cc1", "c1ccccc1", "NCCc1ccc(OC)cc1", "broken", "CCO"]
    decided, rmsd = _prefilter(
        smiles, fdef, pharmacophore, prefilter_rmsd=0.0, batch_size=2
    )
    assert {pos: row["status"] for pos, row in decided.items()} == {
        1: Status.NO_FEATURE, 3: Status.PARSE_ERROR, 4: Status.NO_FEATURE,
    }
    assert set(rmsd) == {0, 2}
    assert all(best > 0.0 for best in rmsd.values())


def test_the_gpu_module_reports_a_clear_error_without_cuda(
    fdef: Path, pharmacophore: Path
) -> None:
    """The real import guard must explain itself rather than raising ImportError."""
    from kagiana.backends import probe_gpu
    from kagiana.schema import InputError

    if probe_gpu().available:
        pytest.skip("this machine has a usable GPU")
    with pytest.raises(InputError, match="torch and nvmolkit"):
        gpu3d._require_gpu_modules()


def test_gpu_cli_requires_opt_in_before_rejecting_a_poor_fit(
    stub_device: None, tmp_path: Path, fdef: Path, pharmacophore: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Changing the approximation policy invalidates even a finalized run."""
    import json

    import pandas as pd

    from kagiana.backends import GPU, GpuProbe
    from kagiana.cli import main
    from kagiana.commands import pharm3d

    monkeypatch.setattr(pharm3d, "resolve_backend", lambda _: (GPU, GpuProbe(available=True), []))
    library = tmp_path / "library.csv"
    library.write_text("SMILES\nNCCc1ccc(O)cc1\n", encoding="utf-8")
    out = tmp_path / "r.csv"
    summary = tmp_path / "s.json"
    argv = ["pharm3d", "--library", str(library), "--pharmacophore", str(pharmacophore),
            "--out", str(out), "--json-summary", str(summary), "--resume", "--fdef", str(fdef),
            "--backend", "gpu", "--quiet", "--prefilter-rmsd", "0", "--jobs", "1"]
    assert main(argv) == 0
    assert pd.read_csv(out).loc[0, "numMatch"] > 0
    assert main([*argv, "--approximate-prefilter"]) == 0
    assert pd.read_csv(out).loc[0, "stage"] == Stage.GPU_PREFILTER_REJECT
    assert pd.read_csv(out)["best_pose_rmsd"].isna().all()
    assert "false negatives" in " ".join(json.loads(summary.read_text())["notes"])


@pytest.mark.parametrize("backend", ["cpu", "gpu"])
def test_resume_replaces_results_from_before_default_pose_rmsd(
    stub_device: None, tmp_path: Path, fdef: Path, pharmacophore: Path, monkeypatch: pytest.MonkeyPatch,
    backend: str,
) -> None:
    from unittest.mock import Mock

    from kagiana import backends
    from kagiana.cli import main
    from kagiana.commands import pharm3d
    from kagiana.runstate import generation_key

    def old_key(**settings: Any) -> str:
        settings["scoring_version"] = 3 if settings["backend"] == backends.GPU else 2
        return generation_key(**settings)

    monkeypatch.setattr(backends, "probe_gpu", lambda: backends.GpuProbe(available=True, device_count=1))
    screen = Mock(wraps=pharm3d._screen_chunk)
    monkeypatch.setattr(pharm3d, "_screen_chunk", screen)
    library = tmp_path / "library.csv"
    library.write_text("SMILES\nNCCc1ccc(O)cc1\n", encoding="utf-8")
    argv = ["pharm3d", "--library", str(library), "--pharmacophore", str(pharmacophore),
            "--fdef", str(fdef), "--out", str(tmp_path / "r.csv"), "--jobs", "1",
            "--backend", backend, "--resume", "--quiet"]
    with monkeypatch.context() as old:
        old.setattr(pharm3d, "generation_key", old_key)
        assert main(argv) == 0
    assert main(argv) == 0
    assert screen.call_count == 2
    screen.reset_mock()
    assert main(argv) == 0
    screen.assert_not_called()
