#!/usr/bin/env python3
"""Diagnostic de l'installation : outils, environnement Python, CPU/GPU, tests et parité.

Usage (bibliothèque standard uniquement, Python 3.10+) :

    cd python && uv run python ../scripts/doctor.py           # diagnostic complet
    cd python && uv run python ../scripts/doctor.py --quick   # versions + check, sans tests
    python3 scripts/doctor.py --skip go,rust                  # installation partielle

Code de sortie : 0 si aucune vérification n'échoue, 1 sinon.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY_DIR = ROOT / "python"


@dataclass
class Result:
    name: str
    status: str  # OK, KO, WARN, INFO, SKIP
    detail: str


def run(cmd: list[str], cwd: Path = ROOT, timeout: int = 900) -> tuple[int, str, str]:
    exe = shutil.which(cmd[0])
    if exe is None:
        return 127, "", f"{cmd[0]} introuvable dans le PATH"
    try:
        proc = subprocess.run(
            [exe, *cmd[1:]], check=False, cwd=cwd, capture_output=True, timeout=timeout,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
    except subprocess.TimeoutExpired:
        return 124, "", f"délai dépassé ({timeout} s)"
    return (
        proc.returncode,
        proc.stdout.decode("utf-8", errors="replace").strip(),
        proc.stderr.decode("utf-8", errors="replace").strip(),
    )


def first_line(text: str) -> str:
    return text.splitlines()[0] if text else ""


def last_line(text: str) -> str:
    lines = [line for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else ""


def version_check(name: str, cmd: list[str], required: bool = True) -> Result:
    code, out, err = run(cmd)
    if code == 0:
        return Result(name, "OK", first_line(out or err))
    return Result(name, "KO" if required else "WARN", first_line(err or out) or f"code {code}")


def read_env_file() -> dict[str, str]:
    values: dict[str, str] = {}
    path = ROOT / ".env"
    if path.is_file():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip().strip("'\"")
    return values


def gpu_info() -> Result:
    smi = shutil.which("nvidia-smi")
    if smi is None and Path("/usr/lib/wsl/lib/nvidia-smi").exists():
        smi = "/usr/lib/wsl/lib/nvidia-smi"
    if smi is None:
        return Result("gpu-nvidia", "INFO", "aucun nvidia-smi : profil CPU")
    code, out, err = run([smi, "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"])
    if code != 0:
        return Result("gpu-nvidia", "WARN", f"nvidia-smi échoue : {first_line(err or out)}")
    _, header, _ = run([smi])
    match = re.search(r"CUDA Version:\s*([0-9]+\.[0-9]+)", header)
    cuda = f", CUDA max pilote {match.group(1)}" if match else ""
    return Result("gpu-nvidia", "INFO", f"{first_line(out)}{cuda}")


def python_env(env: dict[str, str]) -> Result:
    code, out, err = run(
        ["uv", "run", "--no-sync", "--project", str(PY_DIR), "python", "-m", "ml_lab", "check", "--json"],
        cwd=PY_DIR,
    )
    try:
        report = json.loads(out)
    except json.JSONDecodeError:
        return Result("python-env", "KO", last_line(err) or last_line(out) or f"code {code}")
    failed = [c for c in report["checks"] if c["status"] != "ok"]
    dev = report.get("device", {})
    pk = report.get("packages", {})
    torch = pk.get("torch", "absent")
    where = dev.get("resolved", "?")
    if dev.get("gpu_name"):
        where += f" ({dev['gpu_name']})"
    detail = (
        f"Python {report['python']}, torch {torch} [extra {env.get('ML_LAB_TORCH_EXTRA', '?')}], "
        f"calcul sur {where}"
    )
    if failed:
        detail += " ; échecs : " + "; ".join(f"{c['name']}: {c['detail']}" for c in failed)
        return Result("python-env", "KO", detail)
    return Result("python-env", "OK", detail)


def cargo_summary(text: str) -> str:
    passed = sum(int(m) for m in re.findall(r"test result: \w+\. (\d+) passed", text))
    failed = sum(int(m) for m in re.findall(r"(\d+) failed", text))
    return f"{passed} test(s) réussi(s), {failed} échec(s)" if "test result" in text else ""


def test_step(name: str, cmd: list[str], cwd: Path) -> Result:
    code, out, err = run(cmd, cwd=cwd)
    summary = (cargo_summary(out) if cmd[0] == "cargo" else "") or last_line(out) or last_line(err)
    return Result(name, "OK" if code == 0 else "KO", summary or f"code {code}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Diagnostic de l'installation du laboratoire.")
    parser.add_argument("--quick", action="store_true", help="sans tests ni parité")
    parser.add_argument("--skip", default="", help="parties ignorées : python,go,rust")
    parser.add_argument("--json", action="store_true", help="résultat en JSON")
    args = parser.parse_args()
    skip = {s.strip() for s in args.skip.split(",") if s.strip()}
    env = {**read_env_file(), **{k: v for k, v in os.environ.items() if k.startswith("ML_LAB_")}}

    results: list[Result] = [
        version_check("git", ["git", "--version"]),
        version_check("uv", ["uv", "--version"]) if "python" not in skip else Result("uv", "SKIP", ""),
    ]
    if "python" not in skip:
        results.append(python_env(env))
    if "go" not in skip:
        results.append(version_check("go", ["go", "version"]))
    if "rust" not in skip:
        results.append(version_check("rustc", ["rustc", "--version"]))
        results.append(version_check("cargo", ["cargo", "--version"]))
        results.append(version_check("rustfmt", ["cargo", "fmt", "--version"], required=False))
        results.append(version_check("clippy", ["cargo", "clippy", "--version"], required=False))
    results.append(gpu_info())
    results.append(Result(
        "config", "INFO",
        f".env : ML_LAB_DEVICE={env.get('ML_LAB_DEVICE', 'auto')}, "
        f"ML_LAB_TORCH_EXTRA={env.get('ML_LAB_TORCH_EXTRA', '?')}",
    ))

    if not args.quick:
        if "python" not in skip:
            results.append(test_step(
                "tests-python", ["uv", "run", "--no-sync", "--project", str(PY_DIR), "pytest", "-q"], PY_DIR
            ))
        if "go" not in skip:
            results.append(test_step("tests-go", ["go", "test", "./..."], ROOT / "go"))
        if "rust" not in skip:
            results.append(test_step("tests-rust", ["cargo", "test", "--quiet"], ROOT / "rust"))
        langs = [lang for lang in ("python", "go", "rust") if lang not in skip]
        if len(langs) >= 2:
            parity = [str(ROOT / "scripts" / "parity.py"), "--langs", ",".join(langs)]
            if "python" in langs:
                cmd = ["uv", "run", "--no-sync", "--project", str(PY_DIR), "python", *parity]
            else:
                cmd = [sys.executable, *parity]
            results.append(test_step("parite", cmd, ROOT))

    if args.json:
        print(json.dumps([r.__dict__ for r in results], ensure_ascii=False, indent=2))
    else:
        print(f"Diagnostic ml-lab — {ROOT}")
        for r in results:
            print(f"[{r.status:<4}] {r.name:<13} {r.detail}")
        n_ko = sum(r.status == "KO" for r in results)
        n_warn = sum(r.status == "WARN" for r in results)
        print(f"Bilan : {n_ko} échec(s), {n_warn} avertissement(s).")
    return 1 if any(r.status == "KO" for r in results) else 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
