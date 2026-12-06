"""Localisation de la racine du dépôt et chargement du fichier .env."""

from __future__ import annotations

import os
from pathlib import Path

_MARKERS = ("contracts", "fixtures", "python")


def repo_root() -> Path:
    """Racine du dépôt ml-lab.

    Ordre de recherche : variable ``ML_LAB_ROOT``, dossiers parents du répertoire courant,
    puis emplacement du paquet (installation éditable faite par ``uv sync``).
    """
    env = os.environ.get("ML_LAB_ROOT")
    if env:
        return Path(env).resolve()
    candidates = [Path.cwd(), *Path.cwd().parents, *Path(__file__).resolve().parents]
    for candidate in candidates:
        if all((candidate / marker).is_dir() for marker in _MARKERS):
            return candidate
    # python/src/ml_lab/paths.py -> parents[3] = racine
    return Path(__file__).resolve().parents[3]


def load_dotenv(path: Path | None = None) -> dict[str, str]:
    """Charge ``.env`` (KEY=VALUE) sans écraser les variables déjà définies.

    Volontairement minimal : pas d'interpolation, guillemets simples ou doubles retirés.
    Retourne les paires lues (utile pour les journaux).
    """
    env_path = path or repo_root() / ".env"
    loaded: dict[str, str] = {}
    if not env_path.is_file():
        return loaded
    for raw in env_path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip().removeprefix("export ").strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        loaded[key] = value
        if value != "":
            os.environ.setdefault(key, value)
    return loaded
