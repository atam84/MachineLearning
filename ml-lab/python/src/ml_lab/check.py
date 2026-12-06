"""Commande ``check`` : vérifie que l'environnement Python du laboratoire fonctionne.

Chaque vérification exécute un petit calcul réel (pas seulement un import) :
régression retrouvant des coefficients connus, export vers le contrat linéaire,
rendu Matplotlib et passage avant du CNN sur le matériel choisi.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import io
import math
import os
import platform
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

PACKAGES = (
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("pyarrow", "pyarrow"),
    ("scikit-learn", "sklearn"),
    ("joblib", "joblib"),
    ("matplotlib", "matplotlib"),
    ("pyyaml", "yaml"),
    ("jsonschema", "jsonschema"),
)


def _close(a: float, b: float, rel: float = 1e-6, abs_: float = 1e-6) -> bool:
    return math.isclose(a, b, rel_tol=rel, abs_tol=abs_)


def _check_dependencies(report: dict[str, Any]) -> str:
    versions: dict[str, str] = {}
    missing: list[str] = []
    for label, module in PACKAGES:
        try:
            importlib.import_module(module)
            versions[label] = importlib.metadata.version(label)
        except Exception as exc:  # noqa: BLE001
            missing.append(f"{label} ({type(exc).__name__})")
    report["packages"].update(versions)
    if missing:
        raise RuntimeError("import impossible : " + ", ".join(missing))
    return ", ".join(f"{k} {v}" for k, v in versions.items())


def _check_sklearn(report: dict[str, Any]) -> str:
    import joblib
    from sklearn.linear_model import LinearRegression

    from ml_lab.data.synthetic import TRUE_INTERCEPT, TRUE_WEIGHTS, make_housing

    df = make_housing(n=300, seed=7, noise_std=0.0)
    X, y = df[["surface_m2", "pieces"]].to_numpy(), df["prix_eur"].to_numpy()
    model = LinearRegression().fit(X, y)
    expected = [TRUE_WEIGHTS["surface_m2"], TRUE_WEIGHTS["pieces"]]
    if not all(_close(c, e) for c, e in zip(model.coef_, expected, strict=True)):
        raise RuntimeError(f"coefficients inattendus : {model.coef_}")
    if not _close(model.intercept_, TRUE_INTERCEPT, rel=1e-6, abs_=1e-3):
        raise RuntimeError(f"intercept inattendu : {model.intercept_}")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "pipeline.joblib"
        joblib.dump(model, path)
        reloaded = joblib.load(path)
    pred = float(reloaded.predict([[70.0, 3.0]])[0])
    if not _close(pred, 161000.0):
        raise RuntimeError(f"prédiction après rechargement : {pred}")
    return (
        f"coefficients retrouvés (intercept={model.intercept_:.1f}, "
        f"surface_m2={model.coef_[0]:.1f}, pieces={model.coef_[1]:.1f}), joblib OK"
    )


def _check_contract(report: dict[str, Any]) -> str:
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from ml_lab.data.synthetic import make_housing
    from ml_lab.inference.linear import contract_from_sklearn, parse_model

    df = make_housing(n=300, seed=11, noise_std=5000.0)
    X, y = df[["surface_m2", "pieces"]].to_numpy(), df["prix_eur"].to_numpy()
    pipeline = make_pipeline(StandardScaler(), LinearRegression()).fit(X, y)
    doc = contract_from_sklearn(pipeline, ["surface_m2", "pieces"], ["prix_eur"], "check/run")
    model = parse_model(doc)
    ours = model.predict([70.0, 3.0])["prix_eur"]
    ref = float(pipeline.predict([[70.0, 3.0]])[0])
    if not _close(ours, ref, rel=1e-9, abs_=1e-6):
        raise RuntimeError(f"écart contrat / scikit-learn : {ours} vs {ref}")
    return f"Pipeline(StandardScaler, LinearRegression) exporté, même prédiction ({ours:.2f})"


def _check_matplotlib(report: dict[str, Any]) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(2, 2))
    ax.plot([0, 1, 2], [0, 1, 4])
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    if buf.tell() == 0:
        raise RuntimeError("image vide")
    return f"rendu PNG {buf.tell()} octets (backend Agg)"


def _check_torch(report: dict[str, Any], device_pref: str | None) -> str:
    import torch

    from ml_lab.device import requested_device, resolve_device
    from ml_lab.models.cnn import SmallCNN

    info: dict[str, Any] = {
        "requested": requested_device(device_pref),
        "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
    }
    report["packages"]["torch"] = torch.__version__
    try:
        import torchvision

        report["packages"]["torchvision"] = torchvision.__version__
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"torchvision introuvable : {exc}") from exc
    report["device"] = info

    device = resolve_device(device_pref)
    info["resolved"] = device.type
    if device.type == "cuda":
        idx = torch.cuda.current_device()
        info["gpu_name"] = torch.cuda.get_device_name(idx)
        major, minor = torch.cuda.get_device_capability(idx)
        info["compute_capability"] = f"{major}.{minor}"
        info["cudnn"] = torch.backends.cudnn.version()

    torch.manual_seed(0)
    model = SmallCNN().to(device).eval()
    with torch.no_grad():
        out = model(torch.randn(2, 1, 28, 28, device=device))
    if tuple(out.shape) != (2, 10) or not torch.isfinite(out).all():
        raise RuntimeError(f"sortie CNN inattendue : {tuple(out.shape)}")
    a = torch.randn(256, 256, device=device)
    _ = (a @ a).sum().item()

    where = device.type
    if device.type == "cuda":
        where = f"cuda ({info['gpu_name']}, sm_{info['compute_capability'].replace('.', '')})"
    build = f"CUDA {torch.version.cuda}" if torch.version.cuda else "CPU"
    return f"torch {torch.__version__} [{build}] sur {where} : CNN (2,1,28,28) -> (2,10)"


def run_checks(device_pref: str | None = None, with_torch: bool = True) -> dict[str, Any]:
    report: dict[str, Any] = {
        "python": platform.python_version(),
        "executable": sys.executable,
        "platform": platform.platform(),
        "packages": {},
        "device": {"requested": device_pref or os.environ.get("ML_LAB_DEVICE", "auto")},
        "torch_extra": os.environ.get("ML_LAB_TORCH_EXTRA"),
        "checks": [],
    }
    steps: list[tuple[str, Callable[[], str]]] = [
        ("dependances", lambda: _check_dependencies(report)),
        ("scikit-learn", lambda: _check_sklearn(report)),
        ("contrat-lineaire", lambda: _check_contract(report)),
        ("matplotlib", lambda: _check_matplotlib(report)),
    ]
    if with_torch:
        steps.append(("pytorch", lambda: _check_torch(report, device_pref)))
    for name, fn in steps:
        try:
            report["checks"].append({"name": name, "status": "ok", "detail": fn()})
        except Exception as exc:  # noqa: BLE001
            report["checks"].append(
                {"name": name, "status": "fail", "detail": f"{type(exc).__name__}: {exc}"}
            )
    report["ok"] = all(c["status"] == "ok" for c in report["checks"])
    return report


def format_report(report: dict[str, Any]) -> str:
    lines = [f"ml-lab check — Python {report['python']} ({report['platform']})"]
    for check in report["checks"]:
        tag = "[OK]  " if check["status"] == "ok" else "[KO]  "
        lines.append(f"{tag}{check['name']:<17} {check['detail']}")
    n_ok = sum(c["status"] == "ok" for c in report["checks"])
    n_ko = len(report["checks"]) - n_ok
    lines.append(f"Bilan : {n_ok} OK, {n_ko} échec(s)")
    return "\n".join(lines)
