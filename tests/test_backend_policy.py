"""The 3D default must not touch CUDA, even on a device host."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from kagiana import backends, pool
from kagiana.backends import gpu3d
from kagiana.cli import main
from kagiana.commands import pharm3d


@pytest.mark.parametrize(
    ("options", "available", "expected_backend", "probes"),
    [
        ([], True, "cpu", 0),
        (["--backend", "cpu", "--approximate-prefilter"], True, "cpu", 0),
        (["--approximate-prefilter"], True, "gpu", 1),
        (["--approximate-prefilter"], False, "cpu", 1),
        (["--backend", "gpu"], True, "gpu", 1),
        (["--backend", "gpu"], False, None, 1),
    ],
)
def test_pharm3d_probes_only_for_gpu_or_auto_approximation(
    tmp_path: Path,
    pharmacophore: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    options: list[str],
    available: bool,
    expected_backend: str | None,
    probes: int,
) -> None:
    probe = Mock(return_value=backends.GpuProbe(
        available=available, device_count=int(available), reasons=[] if available else ["no device"]
    ))
    monkeypatch.setattr(backends, "probe_gpu", probe)
    prefilter = Mock(return_value=({}, {}))
    monkeypatch.setattr(gpu3d, "prefilter_chunk", prefilter)
    if expected_backend == "gpu":
        # On a GPU the explicit spawn choice must override the platform default.
        monkeypatch.setattr(pool, "preferred_start_method", lambda: pytest.fail("unsafe default"))
    library = tmp_path / "library.csv"
    library.write_text("SMILES\nCCO\n", encoding="utf-8")
    summary = tmp_path / "summary.json"
    rc = main([
        "pharm3d", "--library", str(library), "--pharmacophore", str(pharmacophore),
        "--out", str(tmp_path / "r.csv"), "--json-summary", str(summary),
        "--jobs", "1", "--quiet", *options,
    ])
    assert probe.call_count == probes
    if expected_backend is None:
        assert rc == 2
        return
    assert rc == 0
    result = json.loads(summary.read_text())
    assert result["backend"] == expected_backend
    assert prefilter.call_count == int(expected_backend == "gpu")
    requested = "--approximate-prefilter" in options
    ignored = [note for note in result["notes"] if "--approximate-prefilter" in note and "ignored" in note]
    assert len(ignored) == int(requested and expected_backend == "cpu")
    assert any("false negatives" in note for note in result["notes"]) == (requested and expected_backend == "gpu")
    assert "--approximate-prefilter" not in capsys.readouterr().err
    if not available:
        assert any("no device" in note for note in result["notes"])


def test_ignored_cpu_approximation_preserves_completed_run(
    tmp_path: Path, pharmacophore: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    screen = Mock(wraps=pharm3d._screen_chunk)
    monkeypatch.setattr(pharm3d, "_screen_chunk", screen)
    library = tmp_path / "library.csv"
    library.write_text("SMILES\nCCO\n", encoding="utf-8")
    out = tmp_path / "r.csv"
    summary = tmp_path / "summary.json"
    args = [
        "pharm3d", "--library", str(library), "--pharmacophore", str(pharmacophore),
        "--out", str(out), "--json-summary", str(summary), "--backend", "cpu", "--jobs", "1",
    ]
    assert main(args) == 0
    original = out.read_bytes()
    capsys.readouterr()
    assert main([*args, "--resume", "--approximate-prefilter"]) == 0
    screen.assert_called_once()
    assert out.read_bytes() == original
    notes = json.loads(summary.read_text())["notes"]
    [ignored] = [note for note in notes if "--approximate-prefilter" in note]
    assert "ignored" in ignored and "CPU" in ignored
    assert capsys.readouterr().err.count(ignored) == 1


def test_linux_workers_avoid_fork_after_cuda_or_thread_initialization(monkeypatch: pytest.MonkeyPatch) -> None:
    import threading

    monkeypatch.setattr(pool.platform, "system", lambda: "Linux")
    monkeypatch.setattr(threading, "active_count", lambda: 1)
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.delitem(sys.modules, "nvmolkit", raising=False)
    assert pool.preferred_start_method() == "fork"
    monkeypatch.setitem(sys.modules, "torch", Mock())
    assert pool.preferred_start_method() == "spawn"
    monkeypatch.delitem(sys.modules, "torch")
    monkeypatch.setattr(threading, "active_count", lambda: 2)
    assert pool.preferred_start_method() == "spawn"


def test_gpu_ensemble_sets_fixed_etkdg_seed(monkeypatch: pytest.MonkeyPatch) -> None:
    embed = Mock()
    monkeypatch.setattr(gpu3d, "_require_gpu_modules", lambda: (None, embed, Mock(), None))
    gpu3d._embed_ensemble([], 10, None)
    assert embed.call_args.args[1].randomSeed == 42


def test_gpu_resume_recomputes_free_fits_if_seed_changes(
    tmp_path: Path, pharmacophore: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(backends, "probe_gpu", lambda: backends.GpuProbe(available=True, device_count=1))
    prefilter = Mock(return_value=({}, {}))
    monkeypatch.setattr(gpu3d, "prefilter_chunk", prefilter)
    library = tmp_path / "library.csv"
    library.write_text("SMILES\nCCO\n", encoding="utf-8")
    args = [
        "pharm3d", "--library", str(library), "--pharmacophore", str(pharmacophore),
        "--out", str(tmp_path / "r.csv"), "--backend", "gpu", "--resume", "--quiet",
    ]
    assert main(args) == 0
    assert main(args) == 0
    assert prefilter.call_count == 1
    monkeypatch.setattr(gpu3d, "ENSEMBLE_SEED", 43)
    assert main(args) == 0
    assert prefilter.call_count == 2


def test_pharm2d_auto_uses_gpu_with_spawn(
    tmp_path: Path, query: Path, params: Path, fdef: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(backends, "probe_gpu", lambda: backends.GpuProbe(available=True, device_count=1))
    monkeypatch.setattr(pool, "preferred_start_method", lambda: pytest.fail("unsafe default"))
    library = tmp_path / "library.csv"
    # An invalid row exercises the fingerprint worker without a device call.
    library.write_text("SMILES\nbroken\n", encoding="utf-8")
    summary = tmp_path / "summary.json"
    assert main([
        "pharm2d", "--library", str(library), "--query", str(query), "--params", str(params), "--fdef", str(fdef),
        "--out", str(tmp_path / "r.csv"), "--json-summary", str(summary), "--quiet",
    ]) == 0
    result = json.loads(summary.read_text())
    assert result["backend"] == "gpu"
    assert result["n_parse_error"] == 1
