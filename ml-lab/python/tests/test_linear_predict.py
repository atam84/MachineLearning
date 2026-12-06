"""Prédiction linéaire : mêmes cas que Go et Rust (fixtures/linear/cases.json)."""

from __future__ import annotations

import io
import json
import math

import pytest
from conftest import FIXTURES, compare_predictions, load_cases, parse_jsonl, rejected_from_log

from ml_lab.inference.linear import (
    InputError,
    ModelError,
    load_model,
    parse_model,
    predict_record,
    run_predict,
)

CASES = load_cases()


@pytest.mark.parametrize("case", CASES["cases"], ids=[c["name"] for c in CASES["cases"]])
def test_fixture_case(case: dict) -> None:
    out, err = io.StringIO(), io.StringIO()
    code = run_predict(FIXTURES / case["model"], FIXTURES / case["input"], case["on_error"], out, err)
    assert code == case["exit_code"], err.getvalue()

    actual = parse_jsonl(out.getvalue())
    if case["expected"] is None:
        assert actual == []
    else:
        expected = parse_jsonl((FIXTURES / case["expected"]).read_text(encoding="utf-8"))
        tol = CASES["tolerance"]
        assert compare_predictions(actual, expected, tol["rel"], tol["abs"]) == []

    assert rejected_from_log(err.getvalue()) == case["rejected"]
    # Chaque ligne de stderr est un événement JSON avec les champs communs.
    for event in parse_jsonl(err.getvalue()):
        assert {"ts", "level", "step", "event"} <= set(event)


def test_scaled_model_matches_raw_model() -> None:
    raw = load_model(FIXTURES / "model.json")
    scaled = load_model(FIXTURES / "model-scaled.json")
    for values in ([70.0, 3.0], [45.5, 2.0], [33.3, 1.0], [0.0, 0.0]):
        a = raw.predict(values)["prix_eur"]
        b = scaled.predict(values)["prix_eur"]
        assert math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-6)


def test_feature_order_does_not_matter() -> None:
    model = load_model(FIXTURES / "model.json")
    a = predict_record('{"id":"a","features":{"surface_m2":70,"pieces":3}}', model)
    b = predict_record('{"id":"a","features":{"pieces":3,"surface_m2":70}}', model)
    assert a == b == {"id": "a", "model_id": "tabular/run-001", "prediction": {"prix_eur": 161000.0}}


def test_bool_is_not_a_number() -> None:
    """En Python, True est un int : le contrôle doit être explicite pour rester aligné sur Go/Rust."""
    model = load_model(FIXTURES / "model.json")
    with pytest.raises(InputError) as exc:
        predict_record('{"id":"x","features":{"surface_m2":true,"pieces":1}}', model)
    assert exc.value.code == "invalid_value"
    assert exc.value.record_id == "x"


def _valid_doc() -> dict:
    return json.loads((FIXTURES / "model.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda d: d.update(schema_version=2), "schema_version"),
        (lambda d: d.update(schema_version=True), "schema_version"),
        (lambda d: d.update(model_id=""), "model_id"),
        (lambda d: d.update(kind="logistic_regression"), "kind"),
        (lambda d: d.update(extra=1), "champ inconnu 'extra'"),
        (lambda d: d["features"].append({"name": "pieces"}), "en double"),
        (lambda d: d["features"][0].update(name="surface m2"), "identifiant"),
        (lambda d: d["outputs"][0].pop("intercept"), "intercept"),
        (lambda d: d["outputs"][0].update(weights=[1, "2"]), "nombre attendu"),
        (lambda d: d["outputs"][0].update(weights=[1]), r"1 valeur\(s\) pour 2 feature\(s\)"),
        (lambda d: d.update(preprocessing={"type": "minmax"}), "preprocessing.type"),
        (
            lambda d: d.update(preprocessing={"type": "standard_scaler", "mean": [0, 0], "scale": [1, 0]}),
            "strictement positive",
        ),
        (lambda d: d.update(outputs=[]), "outputs"),
    ],
)
def test_invalid_models_are_rejected(mutate, message: str) -> None:
    doc = _valid_doc()
    mutate(doc)
    with pytest.raises(ModelError, match=message):
        parse_model(doc)


def test_model_with_nan_is_rejected(tmp_path) -> None:
    path = tmp_path / "nan.json"
    path.write_text(
        (FIXTURES / "model.json").read_text(encoding="utf-8").replace("20000", "NaN"),
        encoding="utf-8",
    )
    with pytest.raises(ModelError, match="JSON invalide"):
        load_model(path)


def test_utf8_bom_and_crlf_are_accepted(tmp_path) -> None:
    path = tmp_path / "windows.jsonl"
    path.write_bytes(
        b"\xef\xbb\xbf"
        + b'{"id":"logement-001","features":{"surface_m2":70,"pieces":3}}\r\n'
        + b'{"id":"logement-004","features":{"surface_m2":0,"pieces":0}}\r\n'
    )
    out, err = io.StringIO(), io.StringIO()
    assert run_predict(FIXTURES / "model.json", path, "fail", out, err) == 0
    assert [r["id"] for r in parse_jsonl(out.getvalue())] == ["logement-001", "logement-004"]


def test_invalid_utf8_line_is_rejected(tmp_path) -> None:
    path = tmp_path / "latin1.jsonl"
    path.write_bytes(b'{"id":"caf\xe9","features":{"surface_m2":1,"pieces":1}}\n')
    out, err = io.StringIO(), io.StringIO()
    assert run_predict(FIXTURES / "model.json", path, "skip", out, err) == 0
    assert rejected_from_log(err.getvalue()) == [{"line": 1, "code": "invalid_json"}]
