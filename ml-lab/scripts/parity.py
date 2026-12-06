#!/usr/bin/env python3
"""Parité Python / Go / Rust : lance les trois CLI sur les fixtures et compare les sorties.

Usage (bibliothèque standard uniquement, Python 3.10+) :

    cd python && uv run python ../scripts/parity.py            # build + comparaison
    cd python && uv run python ../scripts/parity.py --no-build # binaires déjà construits
    python3 scripts/parity.py --langs go,rust -v               # sous-ensemble, détail des écarts

Pour chaque cas de fixtures/linear/cases.json, chaque langage doit produire :
le code de sortie attendu, les mêmes prédictions (tolérance relative/absolue du fichier)
et la même liste de rejets (numéro de ligne, code d'erreur).
Code de sortie : 0 si tout concorde, 1 sinon, 2 si un outil manque.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "fixtures" / "linear"
EXE = ".exe" if os.name == "nt" else ""
LANGS = ("python", "go", "rust")


def _tool(name: str) -> str:
    path = shutil.which(name)
    if not path:
        print(f"[KO] outil introuvable dans le PATH : {name}", file=sys.stderr)
        raise SystemExit(2)
    return path


def _build(cmd: list[str], cwd: Path, label: str) -> None:
    proc = subprocess.run(
        cmd, check=False, cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    if proc.returncode != 0:
        print(f"[KO] compilation {label} : {' '.join(cmd)}\n{proc.stdout}{proc.stderr}", file=sys.stderr)
        raise SystemExit(1)


def commands(langs: list[str], build: bool) -> dict[str, list[str]]:
    cmds: dict[str, list[str]] = {}
    if "python" in langs:
        if importlib.util.find_spec("ml_lab") is not None:
            cmds["python"] = [sys.executable, "-m", "ml_lab", "predict"]
        else:
            uv = _tool("uv")
            cmds["python"] = [uv, "run", "--no-sync", "--project", str(ROOT / "python"),
                              "python", "-m", "ml_lab", "predict"]
    if "go" in langs:
        binary = ROOT / "go" / "bin" / f"lab-predict{EXE}"
        if build or not binary.exists():
            _build([_tool("go"), "build", "-o", str(binary), "./cmd/lab-predict"], ROOT / "go", "Go")
        cmds["go"] = [str(binary)]
    if "rust" in langs:
        binary = ROOT / "rust" / "target" / "release" / f"lab-predict{EXE}"
        if build or not binary.exists():
            _build([_tool("cargo"), "build", "--release", "--quiet"], ROOT / "rust", "Rust")
        cmds["rust"] = [str(binary)]
    return cmds


def parse_jsonl(text: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def check_case(case: dict[str, Any], cmd: list[str], tol: dict[str, float]) -> tuple[list[str], float]:
    """Retourne (écarts, plus grand écart numérique observé par rapport à la référence)."""
    args = [*cmd, "--model", str(FIXTURES / case["model"]), "--input", str(FIXTURES / case["input"]),
            "--on-error", case["on_error"]]
    proc = subprocess.run(args, check=False, cwd=ROOT, capture_output=True, timeout=120)
    out = proc.stdout.decode("utf-8", errors="replace")
    err = proc.stderr.decode("utf-8", errors="replace")
    problems: list[str] = []
    max_diff = 0.0

    if proc.returncode != case["exit_code"]:
        problems.append(f"code de sortie {proc.returncode}, attendu {case['exit_code']}")
    try:
        actual = parse_jsonl(out)
        events = parse_jsonl(err)
    except json.JSONDecodeError as exc:
        return [*problems, f"sortie non JSONL : {exc}"], max_diff

    expected = (
        parse_jsonl((FIXTURES / case["expected"]).read_text(encoding="utf-8"))
        if case["expected"] else []
    )
    if len(actual) != len(expected):
        problems.append(f"{len(actual)} prédiction(s), {len(expected)} attendue(s)")
    else:
        for i, (a, e) in enumerate(zip(actual, expected), start=1):
            if (a.get("id"), a.get("model_id")) != (e.get("id"), e.get("model_id")):
                problems.append(f"ligne {i} : id/model_id {a.get('id')}/{a.get('model_id')}")
            for name, ev in e["prediction"].items():
                av = a.get("prediction", {}).get(name)
                if not isinstance(av, (int, float)):
                    problems.append(f"ligne {i} : sortie {name} absente")
                    continue
                max_diff = max(max_diff, abs(av - ev))
                if not math.isclose(av, ev, rel_tol=tol["rel"], abs_tol=tol["abs"]):
                    problems.append(f"ligne {i} : {name}={av!r}, attendu {ev!r}")

    rejected = [{"line": e.get("line"), "code": e.get("code")} for e in events
                if e.get("event") == "input_rejected"]
    if rejected != case["rejected"]:
        problems.append(f"rejets {rejected}, attendu {case['rejected']}")
    return problems, max_diff


def main() -> int:
    parser = argparse.ArgumentParser(description="Parité Python / Go / Rust sur fixtures/linear.")
    parser.add_argument("--langs", default=",".join(LANGS), help="ex. python,go,rust")
    parser.add_argument("--no-build", action="store_true", help="réutiliser les binaires existants")
    parser.add_argument("-v", "--verbose", action="store_true", help="afficher le détail des écarts")
    args = parser.parse_args()
    langs = [lang.strip() for lang in args.langs.split(",") if lang.strip()]
    unknown = set(langs) - set(LANGS)
    if unknown:
        parser.error(f"langage(s) inconnu(s) : {', '.join(sorted(unknown))}")

    spec = json.loads((FIXTURES / "cases.json").read_text(encoding="utf-8"))
    cmds = commands(langs, build=not args.no_build)
    tol = spec["tolerance"]

    width = max(len(c["name"]) for c in spec["cases"]) + 2
    print(f"Parité {spec['contract']} — tolérance rel={tol['rel']:g}, abs={tol['abs']:g}")
    print("cas".ljust(width) + "".join(lang.ljust(10) for lang in langs))
    failures = 0
    details: list[str] = []
    worst = dict.fromkeys(langs, 0.0)
    for case in spec["cases"]:
        row = case["name"].ljust(width)
        for lang in langs:
            problems, diff = check_case(case, cmds[lang], tol)
            worst[lang] = max(worst[lang], diff)
            row += ("OK" if not problems else "KO").ljust(10)
            if problems:
                failures += 1
                details.extend(f"  [{lang}] {case['name']} : {p}" for p in problems)
        print(row)
    print("écart max".ljust(width) + "".join(f"{worst[lang]:.1e}".ljust(10) for lang in langs))
    if details and (args.verbose or failures):
        print("\nÉcarts :")
        print("\n".join(details))
    total = len(spec["cases"]) * len(langs)
    print(f"\nBilan : {total - failures}/{total} vérifications conformes.")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
