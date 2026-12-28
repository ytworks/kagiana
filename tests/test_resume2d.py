"""2D checkpoints, publication failures and per-row diagnostics."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from kagiana import csv_io
from kagiana.backends import CPU, GPU, GpuProbe, gpu2d
from kagiana.cli import EXIT_OK, EXIT_RUNTIME_ERROR, main
from kagiana.commands import pharm2d
from kagiana.errlog import read_entries
from kagiana.runstate import RunState, generation_key, state_directory
from kagiana.schema import Status


@pytest.fixture
def argv(tmp_path: Path, query: Path, fdef: Path, params: Path) -> list[str]:
    library = tmp_path / "library.csv"
    library.write_text(
        'ID,SMILES,"multi\nline"\n'
        '001,CC,"first\nline"\n'
        "002,broken,NA\n"
        "003,CCC,foo\n"
        "004,C,bar\n"
        "005,O,baz\n",
        encoding="utf-8",
    )
    return [
        "pharm2d", "--library", str(library), "--query", str(query),
        "--fdef", str(fdef), "--params", str(params), "--chunksize", "3",
        "--out", str(tmp_path / "r.csv"), "--quiet",
        "--json-summary", str(tmp_path / "summary.json"),
    ]


def _scores(smiles: list[str], **_kwargs: Any) -> list[dict[str, Any]]:
    failures = {
        # Even a matching diagnostic substring cannot turn a parse error into a bin error.
        "broken": (Status.PARSE_ERROR, "bad SMILES: distance bin not found"),
        "CCC": (Status.ERROR, "IndexError: distance bin not found"),
    }
    rows = []
    for value in smiles:
        status, detail = failures.get(value, (Status.OK, ""))
        score = float(value != "C") if status == Status.OK else float("nan")
        rows.append({
            "status": status, "elapsed_s": 0.1, "_detail": detail,
            "tanimoto": score, "dice": score, "simpson": score,
        })
    return rows


@pytest.fixture
def scorer(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Keep failure injection deterministic, including on machines with CUDA."""
    score = Mock(side_effect=_scores)
    monkeypatch.setattr(pharm2d, "_score_chunk_cpu", score)
    monkeypatch.setattr(pharm2d, "resolve_backend", lambda _: (CPU, GpuProbe(), []))
    return score


def _interrupt_second_chunk(argv: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    mark = RunState.mark_chunk_complete

    def interrupt(state: RunState, chunk: int) -> None:
        if chunk == 1:
            raise KeyboardInterrupt
        mark(state, chunk)

    with monkeypatch.context() as patch:
        patch.setattr(RunState, "mark_chunk_complete", interrupt)
        assert main(argv) == EXIT_RUNTIME_ERROR


@pytest.mark.parametrize("all_rows", [True, False])
def test_resume_scores_only_unrecorded_chunks(
    argv: list[str], scorer: Mock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, all_rows: bool
) -> None:
    if not all_rows:
        argv.append("--no-all-rows")
    _interrupt_second_chunk(argv, monkeypatch)
    if not all_rows:
        assert not list(state_directory(tmp_path / "r.csv").glob("pharm2d_all_*.csv"))
    scorer.reset_mock()
    assert main([*argv, "--resume"]) == EXIT_OK
    assert [call.kwargs["chunk_index"] for call in scorer.call_args_list] == [1]
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert (summary["n_total"], summary["n_screened"], summary["n_chunks"]) == (5, 2, 2)
    assert (summary["n_parse_error"], summary["n_error"]) == (1, 1)
    assert [entry["row"] for entry in read_entries(tmp_path / "r_errors.jsonl")] == [1, 2]
    hits = list(csv_io.iter_records(tmp_path / "r_screened.csv"))
    assert hits[0][1][2] == "multi\nline"
    assert hits[1][1][:3] == ["001", "CC", "first\nline"]
    assert [row[0] for _, row in hits[1:]] == ["001", "005"]
    full = tmp_path / "r.csv"
    assert full.exists() == all_rows
    if all_rows:
        assert [row[0] for _, row in csv_io.iter_records(full)] == ["ID", "001", "002", "003", "004", "005"]
    assert not list(state_directory(tmp_path / "r.csv").glob("*.csv"))


@pytest.mark.parametrize("quiet", [True, False])
def test_summary_records_only_chunks_reused_during_this_resume(
    argv: list[str], scorer: Mock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str], quiet: bool,
) -> None:
    _interrupt_second_chunk(argv, monkeypatch)
    capsys.readouterr()
    if not quiet:
        argv.remove("--quiet")
    message = "resume: skipping completed chunk 0"
    assert main([*argv, "--resume"]) == EXIT_OK
    notes = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))["notes"]
    assert [note for note in notes if note.startswith("resume:")] == [message]
    assert (message in capsys.readouterr().err.splitlines()) == (not quiet)

    assert main([*argv, "--resume"]) == EXIT_OK
    notes = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))["notes"]
    assert message not in notes
    assert any("already complete" in note for note in notes)


def test_interruption_leaves_previous_all_rows_intact(
    argv: list[str], scorer: Mock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    full = tmp_path / "r.csv"
    full.write_bytes(b"previous\n")
    _interrupt_second_chunk(argv, monkeypatch)
    assert full.read_bytes() == b"previous\n"


def test_failed_publication_retries_without_rescoring(
    argv: list[str], scorer: Mock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    full = tmp_path / "r.csv"
    full.write_bytes(b"previous\n")
    replace = os.replace

    def fail_all_rows(source: Path, target: Path) -> None:
        if target == full:
            raise OSError("interrupted publication")
        replace(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", fail_all_rows)
        assert main(argv) == EXIT_RUNTIME_ERROR
    assert full.read_bytes() == b"previous\n"
    assert not list(tmp_path.glob("*.part"))
    scorer.reset_mock()
    assert main([*argv, "--resume"]) == EXIT_OK
    scorer.assert_not_called()
    assert csv_io.count_records(full) == 5


def test_new_generation_discards_only_its_own_pieces(
    argv: list[str], scorer: Mock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _interrupt_second_chunk(argv, monkeypatch)
    directory = state_directory(tmp_path / "r.csv")
    mine = directory / "pharm2d_all_manual.csv"
    mine.write_bytes(b"keep\n")
    assert main([*argv, "--resume", "--no-all-rows"]) == EXIT_OK
    assert sorted(directory.glob("*.csv")) == [mine]
    assert mine.read_bytes() == b"keep\n"


def test_new_generation_removes_only_abandoned_chunk_temporaries(tmp_path: Path) -> None:
    out = tmp_path / "r.csv"
    state = RunState.open(out, generation_key(backend=CPU), resume=False)
    abandoned = []
    for target in (state.chunk_hits_path(0, "pharm2d"), state.chunk_all_rows_path(12, "pharm3d")):
        # Recreate the actual temporary name left by an uncatchable interruption.
        with csv_io._atomic_csv(target) as handle:
            temporary = Path(handle.name)
        temporary.write_bytes(b"partial")
        abandoned.append(temporary)

    keep = [
        state.directory / ".pharm2d_hits_0-manual.csv.part",
        state.directory / ".pharm2d_all_12-copy-123.csv.part",
        state.directory / ".pharm2d_hits_0-ab12cd34.csv.part.bak",
        tmp_path / abandoned[0].name,
    ]
    for path in keep:
        path.write_bytes(b"keep")

    RunState.open(out, state.key, resume=True)
    assert all(path.exists() for path in abandoned)
    RunState.open(out, generation_key(backend=GPU), resume=True)
    assert not any(path.exists() for path in abandoned)
    assert all(path.read_bytes() == b"keep" for path in keep)


def test_a_repaired_checkpoint_is_unusable_until_recorded_again(
    argv: list[str], scorer: Mock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _interrupt_second_chunk(argv, monkeypatch)
    directory = state_directory(tmp_path / "r.csv")
    (directory / "errors_0.jsonl").unlink()
    # The rebuilt diagnostics and old CSVs will all exist on disk at this
    # point. They cannot be used together until the chunk is committed again.
    with monkeypatch.context() as patch:
        patch.setattr(csv_io, "write_frame", Mock(side_effect=KeyboardInterrupt))
        assert main([*argv, "--resume"]) == EXIT_RUNTIME_ERROR
    scorer.reset_mock()
    assert main([*argv, "--resume"]) == EXIT_OK
    assert [call.kwargs["chunk_index"] for call in scorer.call_args_list] == [0, 1]


@pytest.mark.parametrize("missing", ["errors_0.jsonl", "pharm2d_hits_0.csv", "pharm2d_all_0.csv"])
def test_missing_chunk_piece_requires_rescoring(
    argv: list[str], scorer: Mock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    _interrupt_second_chunk(argv, monkeypatch)
    directory = state_directory(tmp_path / "r.csv")
    (directory / missing).unlink()
    scorer.reset_mock()
    assert main([*argv, "--resume"]) == EXIT_OK
    assert [call.kwargs["chunk_index"] for call in scorer.call_args_list] == [0, 1]
    assert len(read_entries(tmp_path / "r_errors.jsonl")) == 2


def test_rebuilding_a_missing_output_can_itself_resume(
    argv: list[str], scorer: Mock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert main(argv) == EXIT_OK
    (tmp_path / "r.csv").unlink()
    _interrupt_second_chunk([*argv, "--resume"], monkeypatch)
    record = state_directory(tmp_path / "r.csv") / "state.json"
    state = json.loads(record.read_text(encoding="utf-8"))
    assert not state["finalized"]
    assert state["completed"] == [0]
    scorer.reset_mock()
    assert main([*argv, "--resume"]) == EXIT_OK
    assert [call.kwargs["chunk_index"] for call in scorer.call_args_list] == [1]
    assert csv_io.count_records(tmp_path / "r_screened.csv") == 2


def test_resume_rechecks_the_backend_selected_by_auto(
    argv: list[str], scorer: Mock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert main(argv) == EXIT_OK
    gpu_score = Mock(side_effect=_scores)
    monkeypatch.setattr(pharm2d, "resolve_backend", lambda _: (GPU, GpuProbe(available=True), []))
    monkeypatch.setattr(gpu2d, "score_chunk", gpu_score)
    assert main([*argv, "--resume"]) == EXIT_OK
    assert gpu_score.call_count == 2
    assert json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))["backend"] == GPU


@pytest.mark.parametrize("backend", [CPU, GPU])
def test_only_distance_bin_failures_get_params_advice(
    argv: list[str], scorer: Mock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    monkeypatch.setattr(pharm2d, "resolve_backend", lambda _: (backend, GpuProbe(available=True), []))
    monkeypatch.setattr(gpu2d, "score_chunk", _scores)
    assert main(argv) == EXIT_OK
    parse_error, bin_error = read_entries(tmp_path / "r_errors.jsonl")
    assert parse_error["detail"] == "bad SMILES: distance bin not found"
    for term in ("widen the bins", "n_maxpoint", "skip_feature", "IndexError: distance bin not found"):
        assert term in bin_error["detail"]


def test_same_stem_different_suffix_never_reuses_another_output(
    argv: list[str], scorer: Mock, tmp_path: Path,
) -> None:
    assert main(argv) == EXIT_OK
    alternate = tmp_path / "r.txt"
    library = tmp_path / "library.csv"
    library.write_text("ID,SMILES\nnew,CC\n", encoding="utf-8")
    assert main([*argv, "--out", str(alternate)]) == EXIT_OK
    scorer.reset_mock()
    assert main([*argv, "--resume"]) == EXIT_OK
    scorer.assert_called_once()
    assert csv_io.count_records(tmp_path / "r.csv") == 1
