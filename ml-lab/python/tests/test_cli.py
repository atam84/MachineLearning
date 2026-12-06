"""Interface en ligne de commande : codes de sortie et flux standard."""

from __future__ import annotations

import json

import pytest
from conftest import FIXTURES, parse_jsonl

from ml_lab.cli import main
from ml_lab.errors import EXIT_MODEL, EXIT_NOT_IMPLEMENTED, EXIT_OK, EXIT_USAGE


def test_predict_writes_jsonl_on_stdout_and_logs_on_stderr(capsys) -> None:
    code = main(
        ["predict", "--model", str(FIXTURES / "model.json"), "--input", str(FIXTURES / "input.jsonl")]
    )
    captured = capsys.readouterr()
    assert code == EXIT_OK
    assert len(parse_jsonl(captured.out)) == 5
    events = parse_jsonl(captured.err)
    assert events[-1]["event"] == "predict_complete"
    assert events[-1]["accepted"] == 5


def test_predict_missing_model(capsys) -> None:
    code = main(["predict", "--model", "absent.json", "--input", str(FIXTURES / "input.jsonl")])
    assert code == EXIT_MODEL
    assert parse_jsonl(capsys.readouterr().err)[0]["event"] == "model_invalid"


def test_usage_error_exits_with_2() -> None:
    with pytest.raises(SystemExit) as exc:
        main(["predict", "--model", "m.json", "--on-error", "ignore"])
    assert exc.value.code == EXIT_USAGE


@pytest.mark.parametrize(
    "argv",
    [
        ["prepare", "--config", "c.yaml"],
        ["train", "--config", "c.yaml", "--dataset", "tabular-v1"],
        ["evaluate", "--run", "runs/tabular/run-001", "--split", "test"],
        ["export", "--run", "runs/tabular/run-001", "--format", "linear-json"],
    ],
)
def test_pipeline_steps_are_stubs(argv, capsys) -> None:
    assert main(argv) == EXIT_NOT_IMPLEMENTED
    assert parse_jsonl(capsys.readouterr().err)[0]["event"] == "not_implemented"


def test_check_without_torch(capsys) -> None:
    code = main(["check", "--skip-torch", "--json"])
    report = json.loads(capsys.readouterr().out)
    assert code == EXIT_OK, report
    assert report["ok"] is True
    assert {c["name"] for c in report["checks"]} == {
        "dependances",
        "scikit-learn",
        "contrat-lineaire",
        "matplotlib",
    }
