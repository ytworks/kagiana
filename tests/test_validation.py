"""Bad options and inputs must be rejected before a run can replace earlier results."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from kagiana import csv_io, pharmacophore3d
from kagiana.cli import EXIT_INPUT_ERROR, EXIT_OK, build_parser, main
from kagiana.commands.validate import collect
from kagiana.query2d import load_params, read_reference_smiles
from kagiana.runstate import RunState, generation_key, state_directory
from kagiana.schema import InputError
from kagiana.validation import validate_screening_args


@pytest.fixture
def inputs(fdef: Path, pharmacophore: Path, params: Path, query: Path) -> dict[str, list[str]]:
    return {
        "pharm2d": ["--fdef", str(fdef), "--params", str(params), "--query", str(query)],
        "pharm3d": ["--fdef", str(fdef), "--pharmacophore", str(pharmacophore)],
    }


@pytest.mark.parametrize(
    ("mode", "options"),
    [
        ("pharm2d", ["--jobs", "0"]),
        ("pharm2d", ["--jobs", "-1"]),
        ("pharm2d", ["--chunksize", "0"]),
        ("pharm2d", ["--tanimoto-cutoff", "nan"]),
        ("pharm2d", ["--dice-cutoff", "inf"]),
        ("pharm2d", ["--simpson-cutoff", "-0.1"]),
        ("pharm2d", ["--tanimoto-cutoff", "1.1"]),
        ("pharm3d", ["--jobs", "0"]),
        ("pharm3d", ["--jobs", "-1"]),
        ("pharm3d", ["--large", "--chunksize", "0"]),
        ("pharm3d", ["--chunksize", "-1"]),
        ("pharm3d", ["--conformers", "0"]),
        ("pharm3d", ["--max-poses", "0"]),
        ("pharm3d", ["--timeout", "nan"]),
        ("pharm3d", ["--timeout", "inf"]),
        ("pharm3d", ["--timeout", "0"]),
        ("pharm3d", ["--limit-upper", "inf"]),
        ("pharm3d", ["--limit-lower", "nan"]),
        ("pharm3d", ["--prefilter-rmsd", "-1"]),
        ("pharm3d", ["--prefilter-rmsd", "nan"]),
        ("pharm3d", ["--prefilter-conformers", "0"]),
    ],
)
def test_invalid_options_preserve_the_previous_run(
    tmp_path: Path, inputs: dict[str, list[str]], mode: str, options: list[str]
) -> None:
    library = tmp_path / "lib.csv"
    library.write_text("SMILES\nC\n", encoding="utf-8")
    out = tmp_path / "r.csv"
    out.write_text("old result", encoding="utf-8")
    state = RunState.open(out, generation_key(mode=mode), resume=False)
    state.mark_chunk_complete(0)
    record = state.directory / "state.json"
    previous = record.read_bytes()
    assert main([
        mode, *inputs[mode], "--library", str(library), "--out", str(out),
        "--backend", "cpu", "--quiet", *options,
    ]) == EXIT_INPUT_ERROR
    assert record.read_bytes() == previous
    assert out.read_text(encoding="utf-8") == "old result"


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("n_maxpoint", 4),
        ("n_maxpoint", 2.5),
        ("chunksize", float("inf")),
        ("chunksize", True),
        ("bins", [[-1, 2]]),
        ("bins", [[0, float("inf")]]),
        ("bins", [[float("nan"), 1]]),
        ("tanimoto_cutoff", float("nan")),
        ("simpson_cutoff", float("-inf")),
        ("dice_cutoff", 1.01),
        ("dice_cutoff", -0.01),
    ],
)
def test_invalid_params_are_input_errors(tmp_path: Path, params: Path, key: str, value: object) -> None:
    data = json.loads(params.read_text(encoding="utf-8"))
    data[key] = value
    invalid = tmp_path / "params.json"
    invalid.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(InputError, match=key):
        load_params(invalid)


def test_skip_feature_is_checked_against_the_selected_fdef(
    tmp_path: Path, library: Path, fdef: Path, params: Path, query: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = json.loads(params.read_text(encoding="utf-8"))
    # ZnBinder exists in RDKit's default definitions, but not in the test fdef.
    data["skip_feature"] = "ZnBinder"
    path = tmp_path / "params.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    common = ["--library", str(library), "--params", str(path)]
    assert main(["validate", *common, "--fdef", str(fdef), "--json"]) == EXIT_INPUT_ERROR
    assert "ZnBinder" in str(json.loads(capsys.readouterr().out)["errors"])
    assert main(["pharm2d", *common, "--fdef", str(fdef), "--query", str(query),
                 "--out", str(tmp_path / "r.csv")]) == EXIT_INPUT_ERROR
    assert main(["validate", *common, "--json"]) == EXIT_OK


@pytest.mark.parametrize("contents", ["", "SMILES\n", 'SMILES\n"C\n', "ID,SMILES\n1,\n", "ID,SMILES\n1,CO,C\n"])
def test_bad_reference_csv_is_reported_by_both_commands(
    tmp_path: Path, library: Path, fdef: Path, params: Path, contents: str, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "q.csv"
    path.write_text(contents, encoding="utf-8")
    common = ["--library", str(library), "--query", str(path), "--fdef", str(fdef), "--params", str(params)]
    assert main(["validate", *common, "--json"]) == EXIT_INPUT_ERROR
    assert "q.csv" in str(json.loads(capsys.readouterr().out)["errors"])
    assert main(["pharm2d", *common, "--out", str(tmp_path / "r.csv")]) == EXIT_INPUT_ERROR


def test_reference_smiles_is_read_as_text(tmp_path: Path) -> None:
    path = tmp_path / "q.csv"
    path.write_text("SMILES\n00123\n", encoding="utf-8")
    assert read_reference_smiles(path) == "00123"


@pytest.mark.parametrize("failure", ["encoding", "permission"])
def test_unreadable_pharmacophore_is_an_input_error_before_opening_state(
    tmp_path: Path, library: Path, failure: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "points.csv"
    coord = b"\xff" if failure == "encoding" else b"3"
    path.write_bytes(b"feature_type,X,Y,Z\nDonor,0,0,0\nAcceptor,1,2," + coord + b"\n")
    if failure == "permission":
        # A chmod-based test would still allow reads when running as root.
        denied = Mock(side_effect=PermissionError("access denied"))
        monkeypatch.setattr(pharmacophore3d, "open", denied, raising=False)
    common = ["--library", str(library), "--pharmacophore", str(path)]
    assert main(["validate", *common, "--json"]) == EXIT_INPUT_ERROR
    report = json.loads(capsys.readouterr().out)
    checks = {item["check"]: item for item in report["checks"]}
    assert checks["library"]["ok"] and not checks["pharmacophore"]["ok"]
    assert str(path) in checks["pharmacophore"]["detail"]

    out = tmp_path / "r.csv"
    state = RunState.open(out, generation_key(mode="previous"), resume=False)
    state.mark_chunk_complete(0)
    record = state.directory / "state.json"
    before = record.read_bytes()
    assert main(["pharm3d", *common, "--out", str(out)]) == EXIT_INPUT_ERROR
    assert str(path) in capsys.readouterr().err
    assert record.read_bytes() == before


@pytest.fixture
def late_invalid_utf8(tmp_path: Path) -> Path:
    # Keep the bad byte beyond pandas' header read-ahead, with each field
    # small enough for the standard CSV reader used by validate.
    path = tmp_path / "late.csv"
    path.write_bytes(b"SMILES,note\n" + (b"C," + b"x" * 32768 + b"\n") * 32 + b"C,\xff\n")
    return path


def test_validate_names_the_library_with_a_late_decoding_failure(
    late_invalid_utf8: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["validate", "--library", str(late_invalid_utf8), "--json"]) == EXIT_INPUT_ERROR
    assert str(late_invalid_utf8) in str(json.loads(capsys.readouterr().out)["errors"])


@pytest.mark.parametrize(("mode", "options"), [
    ("pharm2d", ["--chunksize", "32"]),
    ("pharm3d", ["--large", "--chunksize", "32"]),
    ("pharm3d", []),
])
def test_late_decoding_failure_leaves_only_completed_chunks(
    late_invalid_utf8: Path, inputs: dict[str, list[str]], mode: str, options: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = late_invalid_utf8.with_name("out.csv")
    assert main([
        mode, *inputs[mode], *options, "--library", str(late_invalid_utf8), "--out", str(out),
        "--backend", "cpu", "--jobs", "1", "--quiet",
    ]) == EXIT_INPUT_ERROR
    assert str(late_invalid_utf8) in capsys.readouterr().err
    state = json.loads((state_directory(out) / "state.json").read_text(encoding="utf-8"))
    assert state["completed"] == ([0] if options else [])
    assert not state["finalized"] and not out.exists()


def test_library_read_error_preserves_the_path_and_cause(library: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(csv_io.pd, "read_csv", Mock(side_effect=PermissionError("access denied")))
    with pytest.raises(InputError) as exc:
        next(csv_io.read_chunks(library, None))
    assert str(library) in str(exc.value)
    assert isinstance(exc.value.__cause__, PermissionError)


@pytest.mark.parametrize("mode", ["pharm2d", "pharm3d"])
def test_extra_library_fields_cannot_shift_smiles_into_another_column(
    tmp_path: Path, inputs: dict[str, list[str]], mode: str
) -> None:
    path = tmp_path / "lib.csv"
    # Pandas interprets "1" as the index and silently reads C instead of CO.
    path.write_text("ID,SMILES\n1,CO,C\n", encoding="utf-8")
    common = ["--library", str(path), *inputs[mode]]
    assert main(["validate", *common]) == EXIT_INPUT_ERROR
    assert main([mode, *common, "--out", str(tmp_path / "r.csv"), "--backend", "cpu"]) == EXIT_INPUT_ERROR
    assert not (tmp_path / ".r_state").exists()


@pytest.mark.parametrize("record", ["", '"quoted,\ntext",CO\n'])
def test_library_preflight_reads_one_csv_record_even_with_multiline_cells(
    tmp_path: Path, inputs: dict[str, list[str]], record: str
) -> None:
    path = tmp_path / "lib.csv"
    path.write_text('"vendor\nnote",SMILES\n' + record, encoding="utf-8")
    args = build_parser().parse_args([
        "pharm2d", *inputs["pharm2d"], "--library", str(path), "--out", str(tmp_path / "r.csv"),
    ])
    validate_screening_args(args)
    if record:
        assert read_reference_smiles(path) == "CO"


@pytest.mark.parametrize(
    ("mode", "column"),
    [
        ("pharm2d", "tanimoto"),
        ("pharm2d", "status"),
        ("pharm3d", "match"),
        ("pharm3d", "numMatch"),
        ("pharm3d", "stage"),
        ("pharm3d", "best_rmsd"),
        ("pharm3d", "best_pose_rmsd"),
        ("pharm3d", "elapsed_s"),
    ],
)
def test_output_columns_cannot_overwrite_input(
    tmp_path: Path, inputs: dict[str, list[str]], mode: str, column: str, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "lib.csv"
    path.write_text(f"SMILES,{column}\nC,APPROVED\n", encoding="utf-8")
    common = ["--library", str(path), *inputs[mode]]
    assert main(["validate", *common, "--json"]) == EXIT_INPUT_ERROR
    assert column in str(json.loads(capsys.readouterr().out)["errors"])
    assert main([mode, *common, "--out", str(tmp_path / "r.csv")]) == EXIT_INPUT_ERROR
    assert not (tmp_path / ".r_state").exists()


def test_validate_reserves_only_columns_the_mode_writes(
    tmp_path: Path, inputs: dict[str, list[str]]
) -> None:
    path = tmp_path / "lib.csv"
    path.write_text("SMILES,match\n", encoding="utf-8")
    common = ["validate", "--library", str(path)]
    assert main(common) == EXIT_INPUT_ERROR
    assert main([*common, *inputs["pharm2d"]]) == EXIT_OK
    assert main([*common, *inputs["pharm2d"], *inputs["pharm3d"]]) == EXIT_INPUT_ERROR


def test_pose_column_is_reserved_unless_validation_is_2d_only(
    tmp_path: Path, inputs: dict[str, list[str]]
) -> None:
    path = tmp_path / "lib.csv"
    path.write_text("SMILES,best_pose_rmsd\n", encoding="utf-8")
    args = build_parser().parse_args(["validate", "--library", str(path)])
    assert "best_pose_rmsd" in str(collect(args)["errors"])
    assert main(["validate", "--library", str(path), *inputs["pharm2d"]]) == EXIT_OK
    args.max_pose_rmsd = 0.0
    assert "best_pose_rmsd" in str(collect(args)["errors"])
    path.write_text("SMILES\n", encoding="utf-8")
    assert collect(args)["ok"]
    for bad in (-1.0, float("nan"), float("inf")):
        args.max_pose_rmsd = bad
        assert "--max-pose-rmsd" in str(collect(args)["errors"])


@pytest.mark.parametrize("mode", ["pharm2d", "pharm3d"])
@pytest.mark.parametrize("collision", ["hits", "log", "summary", "summary-hits"])
def test_output_collisions_fail_before_state_creation(
    tmp_path: Path, inputs: dict[str, list[str]], mode: str, collision: str,
) -> None:
    out = tmp_path / "r.csv"
    hits = tmp_path / "r_screened.csv"
    path = {"hits": hits, "log": tmp_path / "r_errors.jsonl"}.get(collision, tmp_path / "library.csv")
    path.write_bytes(b"SMILES\nCCO\n")
    summary = {"summary": path, "summary-hits": hits}.get(collision, tmp_path / "run.json")
    assert main([
        mode, *inputs[mode], "--library", str(path), "--out", str(out),
        "--backend", "cpu", "--quiet", "--json-summary", str(summary),
    ]) == EXIT_INPUT_ERROR
    assert path.read_bytes() == b"SMILES\nCCO\n"
    assert not state_directory(out).exists()
