"""Les fixtures et les exports respectent les schémas de contracts/."""

from __future__ import annotations

import json

import pytest
from conftest import CONTRACTS, FIXTURES, parse_jsonl
from jsonschema import Draft202012Validator

from ml_lab.inference.linear import ModelError, load_model


def _validator(name: str) -> Draft202012Validator:
    schema = json.loads((CONTRACTS / name).read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


MODEL_SCHEMA = _validator("linear-model.v1.schema.json")
PREDICTION_SCHEMA = _validator("prediction.v1.schema.json")


@pytest.mark.parametrize("name", ["model.json", "model-scaled.json"])
def test_model_fixtures_match_schema(name: str) -> None:
    doc = json.loads((FIXTURES / name).read_text(encoding="utf-8"))
    MODEL_SCHEMA.validate(doc)


@pytest.mark.parametrize("name", ["expected.jsonl", "expected-scaled.jsonl", "expected-invalid.jsonl"])
def test_expected_outputs_match_schema(name: str) -> None:
    for record in parse_jsonl((FIXTURES / name).read_text(encoding="utf-8")):
        PREDICTION_SCHEMA.validate(record)


def test_length_rule_is_outside_the_schema() -> None:
    """Le schéma ne peut pas comparer deux longueurs : c'est le chargeur qui l'impose."""
    doc = json.loads((FIXTURES / "model-bad-weights.json").read_text(encoding="utf-8"))
    MODEL_SCHEMA.validate(doc)  # valide pour le schéma…
    with pytest.raises(ModelError, match="1 valeur"):  # …mais refusé par le chargeur
        load_model(FIXTURES / "model-bad-weights.json")


def test_schema_rejects_unknown_preprocessing() -> None:
    doc = json.loads((FIXTURES / "model.json").read_text(encoding="utf-8"))
    doc["preprocessing"] = {"type": "minmax", "min": [0, 0], "max": [1, 1]}
    assert list(MODEL_SCHEMA.iter_errors(doc))
