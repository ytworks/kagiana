"""GPU-path tests.

These are skipped unless the machine actually has CUDA, torch and nvmolkit, so
the suite stays runnable where the GPU extension cannot be installed.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from kagiana.backends import probe_gpu

pytestmark = pytest.mark.gpu

gpu_required = pytest.mark.skipif(
    not probe_gpu().available, reason="no usable CUDA GPU with torch and nvmolkit"
)


@gpu_required
def test_the_probe_reports_a_device() -> None:
    probe = probe_gpu()
    assert probe.device_count >= 1
    assert probe.torch_version
    assert probe.nvmolkit_version


@gpu_required
def test_gpu_2d_scores_agree_with_the_cpu_backend(
    tmp_path: Path, library: Path, query: Path, fdef: Path, params: Path
) -> None:
    from kagiana.cli import main

    common = [
        "--library", str(library), "--query", str(query),
        "--fdef", str(fdef), "--params", str(params),
        "--tanimoto-cutoff", "0.0", "--dice-cutoff", "0.0",
        "--simpson-cutoff", "0.0", "--quiet",
    ]
    assert main(["pharm2d", *common, "--out", str(tmp_path / "cpu.csv"), "--backend", "cpu"]) == 0
    assert main(["pharm2d", *common, "--out", str(tmp_path / "gpu.csv"), "--backend", "gpu"]) == 0

    cpu = pd.read_csv(tmp_path / "cpu.csv")
    gpu = pd.read_csv(tmp_path / "gpu.csv")
    assert list(cpu["status"]) == list(gpu["status"])
    columns = ["tanimoto", "dice", "simpson"]
    for column in columns:
        pd.testing.assert_series_equal(
            cpu[column], gpu[column], check_exact=False, atol=1e-9
        )
    print("2D maximum absolute differences:", (cpu[columns] - gpu[columns]).abs().max().to_dict())


@gpu_required
def test_gpu_3d_keeps_the_hits_the_cpu_backend_finds(
    tmp_path: Path, library: Path, fdef: Path, pharmacophore: Path
) -> None:
    """Even a poor fit of the sampled conformers must reach constrained embedding."""
    from kagiana.cli import main

    common = [
        "--library", str(library),
        "--pharmacophore", str(pharmacophore),
        "--fdef", str(fdef),
        "--quiet",
    ]
    assert main(["pharm3d", *common, "--out", str(tmp_path / "cpu.csv"), "--backend", "cpu"]) == 0
    assert main(
        ["pharm3d", *common, "--out", str(tmp_path / "gpu.csv"), "--backend", "gpu",
         "--prefilter-rmsd", "0"]
    ) == 0

    cpu = pd.read_csv(tmp_path / "cpu.csv")
    gpu = pd.read_csv(tmp_path / "gpu.csv")
    cpu_hits = set(cpu[cpu["numMatch"] > 0]["ID"])
    gpu_hits = set(gpu[gpu["numMatch"] > 0]["ID"])
    assert cpu_hits
    assert gpu_hits == cpu_hits
    columns = ["ID", "match", "numMatch", "status"]
    pd.testing.assert_frame_equal(cpu[columns], gpu[columns])
    assert ((gpu["best_rmsd"] > 0) & (gpu["numMatch"] > 0)).any()
    print(f"3D hits on both backends: {len(cpu_hits)} of {len(cpu)} rows")


@gpu_required
def test_gpu_3d_approximate_mode_can_reject_a_measured_fit(
    tmp_path: Path, library: Path, fdef: Path, pharmacophore: Path
) -> None:
    from kagiana.cli import main
    from kagiana.schema import Stage, Status

    out = tmp_path / "approximate.csv"
    assert main([
        "pharm3d", "--library", str(library), "--pharmacophore", str(pharmacophore),
        "--fdef", str(fdef), "--out", str(out), "--backend", "gpu", "--quiet",
        "--approximate-prefilter", "--prefilter-rmsd", "0",
    ]) == 0
    gpu = pd.read_csv(out)
    rejected = gpu[(gpu["stage"] == Stage.GPU_PREFILTER_REJECT) & (gpu["status"] == Status.OK)]
    assert not rejected.empty
    assert rejected["match"].all()
    assert (rejected["numMatch"] == 0).all()
    assert (rejected["best_rmsd"] > 0).all()
    print(f"3D geometric rejections at 0 Å in approximate mode: {len(rejected)}")


@gpu_required
def test_gpu_3d_approximation_repeats_with_the_same_batch_and_options(
    tmp_path: Path, library: Path, fdef: Path, pharmacophore: Path
) -> None:
    """Compare independent runs, with no opportunity for checkpoint reuse."""
    from kagiana.cli import main

    def screen(path: Path) -> pd.DataFrame:
        assert main([
            "pharm3d", "--library", str(library), "--pharmacophore", str(pharmacophore),
            "--fdef", str(fdef), "--out", str(path), "--backend", "auto", "--quiet",
            "--approximate-prefilter", "--prefilter-rmsd", "0.5", "--jobs", "2",
        ]) == 0
        return pd.read_csv(path)

    first, second = screen(tmp_path / "first.csv"), screen(tmp_path / "second.csv")
    measured = first["best_rmsd"].dropna()
    assert (measured <= 0.5).any() and (measured > 0.5).any()
    pd.testing.assert_frame_equal(first[["ID", "stage"]], second[["ID", "stage"]])
    # A fixed seed controls sampling. GPU relaxation still varied by up to
    # 1.6e-5 angstroms over 32 repeats of this batch on Blackwell.
    pd.testing.assert_series_equal(first["best_rmsd"], second["best_rmsd"], atol=1e-4, rtol=0)
