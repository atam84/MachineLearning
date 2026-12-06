"""Outils partagés par les tests : chemins du dépôt, cas de parité et comparaison numérique."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES = REPO_ROOT / "fixtures" / "linear"
CONTRACTS = REPO_ROOT / "contracts"


def load_cases() -> dict[str, Any]:
    return json.loads((FIXTURES / "cases.json").read_text(encoding="utf-8"))


def parse_jsonl(text: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def compare_predictions(
    actual: list[dict[str, Any]], expected: list[dict[str, Any]], rel: float, abs_: float
) -> list[str]:
    """Liste des écarts (vide si identique à la tolérance près)."""
    problems: list[str] = []
    if len(actual) != len(expected):
        return [f"{len(actual)} ligne(s) produite(s), {len(expected)} attendue(s)"]
    for i, (a, e) in enumerate(zip(actual, expected, strict=True), start=1):
        for key in ("id", "model_id"):
            if a.get(key) != e.get(key):
                problems.append(f"ligne {i} : {key}={a.get(key)!r}, attendu {e.get(key)!r}")
        pa, pe = a.get("prediction", {}), e.get("prediction", {})
        if set(pa) != set(pe):
            problems.append(f"ligne {i} : sorties {sorted(pa)}, attendu {sorted(pe)}")
            continue
        for name, ev in pe.items():
            av = pa[name]
            if not math.isclose(av, ev, rel_tol=rel, abs_tol=abs_):
                problems.append(f"ligne {i} : {name}={av!r}, attendu {ev!r}")
    return problems


def rejected_from_log(stderr_text: str) -> list[dict[str, Any]]:
    events = parse_jsonl(stderr_text)
    return [{"line": e["line"], "code": e["code"]} for e in events if e.get("event") == "input_rejected"]


@pytest.fixture(scope="session")
def cases() -> dict[str, Any]:
    return load_cases()
