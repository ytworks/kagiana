"""Fail the comparison if faster processing loses results."""

from pathlib import Path

import pytest

from scripts import benchmark_cpu


def test_same_all_rows_but_missing_hits_is_a_mismatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def measure(folder: Path, mode: str, jobs: int, rows: int, policy: str, trial: int) -> tuple[float, Path, int]:
        path = folder / f"{mode}-{policy}.csv"
        path.write_text("ID,tanimoto,dice,simpson,status,elapsed_s\n0,1,1,1,ok,0.1\n", encoding="utf-8")
        return 0.5, path, int(policy == "cpu")

    monkeypatch.setattr(benchmark_cpu, "measure", measure)
    with pytest.raises(RuntimeError, match="hit count"):
        benchmark_cpu.benchmark(tmp_path, "pharm2d", 1, [(1, "cpu"), (1, "gpu")], 1)


def test_approximate_comparison_counts_only_lost_cpu_hits(tmp_path: Path) -> None:
    header = "ID,match,numMatch,status,elapsed_s,stage,best_rmsd,best_pose_rmsd\n"
    cpu, gpu = tmp_path / "pharm3d-cpu.csv", tmp_path / "pharm3d-gpu.csv"
    cpu.write_text(header + "0,True,2,ok,0.1,cpu,,0.3\n1,True,0,ok,0.1,cpu,,\n", encoding="utf-8")
    gpu.write_text(header + "".join(
        f"{index},True,0,ok,0.0,gpu_prefilter_reject,2.0,\n" for index in (0, 1)
    ), encoding="utf-8")
    assert benchmark_cpu.verify(cpu, gpu, 2, "approx") == (2, 1)
    with pytest.raises(RuntimeError, match="differs"):
        benchmark_cpu.verify(cpu, gpu, 2, "gpu")
