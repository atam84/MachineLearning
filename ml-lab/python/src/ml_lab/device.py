"""Choix du matériel de calcul : ``auto`` (CUDA si disponible, sinon CPU), ``cpu`` ou ``cuda``.

Priorité : argument explicite > variable ``ML_LAB_DEVICE`` (écrite dans ``.env`` par bootstrap)
> ``auto``. Demander ``cuda`` sans GPU utilisable est une erreur, jamais un repli silencieux.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    import torch

VALID_DEVICES = ("auto", "cpu", "cuda")


def requested_device(preference: str | None = None) -> str:
    value = (preference or os.environ.get("ML_LAB_DEVICE") or "auto").strip().lower()
    if value not in VALID_DEVICES:
        raise ValueError(f"device inconnu '{value}' (attendu : {', '.join(VALID_DEVICES)})")
    return value


def resolve_device(preference: str | None = None) -> torch.device:
    """Retourne le ``torch.device`` à utiliser. Lève ``RuntimeError`` si CUDA est exigé mais absent."""
    import torch

    wanted = requested_device(preference)
    if wanted == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if wanted == "cuda":
        build = torch.version.cuda or "CPU uniquement"
        raise RuntimeError(
            f"CUDA demandé mais indisponible (PyTorch {torch.__version__}, build CUDA : {build}). "
            "Relance scripts/bootstrap avec --device auto, ou vérifie le pilote NVIDIA (nvidia-smi)."
        )
    return torch.device("cpu")
