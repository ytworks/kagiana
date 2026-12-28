"""A screening run owns one pool, even when the CPU workload varies by chunk."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from kagiana import backends
from kagiana.backends import gpu2d, gpu3d
from kagiana.cli import EXIT_OK, main
from kagiana.pool import KillableWorkerPool
from kagiana.schema import Status

from .helpers import init_pid


def test_pool_grows_only_as_needed_and_reuses_workers_across_maps() -> None:
    with KillableWorkerPool(2, init_pid) as pool:
        assert list(pool.map_ordered(iter(()))) == []
        assert not pool._slots
        first, = pool.map_ordered(iter([0]))
        assert [slot.process.pid for slot in pool._slots] == [first.value]
        more = list(pool.map_ordered(0 for _ in range(3)))
        assert [item.index for item in more] == [0, 1, 2]
        processes = [slot.process for slot in pool._slots]
        assert len(processes) == 2
        assert processes[0].pid == first.value
        last, = pool.map_ordered([0])
        assert last.index == 0
        assert [slot.process for slot in pool._slots] == processes
    assert all(not process.is_alive() for process in processes)


def test_a_new_map_cannot_mix_row_indices_with_an_unfinished_chunk() -> None:
    with KillableWorkerPool(1, init_pid) as pool:
        results = pool.map_ordered([0, 0])
        assert next(results).index == 0
        with pytest.raises(RuntimeError, match="consume all results"):
            list(pool.map_ordered([0]))
        assert [r.index for r in results] == [1]
        assert [r.index for r in pool.map_ordered([0])] == [0]


def test_timeout_replacement_serves_the_next_chunk() -> None:
    with KillableWorkerPool(1, init_pid, timeout=0.5) as pool:
        first, = pool.map_ordered([0])
        late, = pool.map_ordered([10])
        last, = pool.map_ordered([0])
        assert late.status == Status.TIMEOUT
        assert last.status == Status.OK and last.index == 0
        assert first.value != last.value
        assert pool.kills == 1


def test_failure_while_growing_the_pool_closes_started_workers() -> None:
    with pytest.raises(OSError, match="cannot start"):
        with KillableWorkerPool(2, init_pid) as pool:
            list(pool.map_ordered([0]))
            process = pool._slots[0].process
            with patch.object(pool, "_spawn", side_effect=OSError("cannot start")):
                list(pool.map_ordered([0, 0]))
    assert not process.is_alive()


@pytest.mark.parametrize("mode", ["pharm2d", "pharm3d"])
@pytest.mark.parametrize("backend", ["cpu", "gpu"])
def test_multichunk_screening_starts_one_worker_per_slot(
    mode: str, backend: str, tmp_path: Path, query: Path, params: Path, fdef: Path,
    pharmacophore: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    library = tmp_path / "input.csv"
    library.write_text("SMILES\nC\nCC\nCCC\n", encoding="utf-8")
    args = [mode, "--library", str(library), "--fdef", str(fdef), "--out", str(tmp_path / "r.csv"),
            "--backend", backend, "--chunksize", "1", "--jobs", "1", "--quiet"]
    if mode == "pharm2d":
        args.extend(["--query", str(query), "--params", str(params)])
    else:
        args.extend(["--pharmacophore", str(pharmacophore), "--large"])

    monkeypatch.setattr(backends, "probe_gpu", lambda: backends.GpuProbe(available=True))
    monkeypatch.setattr(gpu2d, "_intersections_with_nvmolkit", lambda ref, lib, *_: gpu2d.intersections_numpy(ref, lib))
    monkeypatch.setattr(gpu3d, "prefilter_chunk", lambda *_args, **_kwargs: ({}, {}))

    with patch.object(KillableWorkerPool, "_spawn", autospec=True, side_effect=KillableWorkerPool._spawn) as spawn:
        assert main(args) == EXIT_OK
        assert spawn.call_count == 1
        spawn.reset_mock()
        assert main([*args, "--resume"]) == EXIT_OK
        spawn.assert_not_called()
        if mode == "pharm3d" and backend == "gpu":
            decided = {0: gpu3d._rejected_row(Status.NO_FEATURE)}
            monkeypatch.setattr(gpu3d, "prefilter_chunk", lambda *_args, **_kwargs: (decided, {}))
            assert main(args) == EXIT_OK
            spawn.assert_not_called()
