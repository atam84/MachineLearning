"""Jeux de données synthétiques et déterministes (aucun téléchargement)."""

from __future__ import annotations

import numpy as np
import pandas as pd

TRUE_INTERCEPT = 20000.0
TRUE_WEIGHTS = {"surface_m2": 1800.0, "pieces": 5000.0}


def make_housing(n: int = 1000, seed: int = 42, noise_std: float = 15000.0) -> pd.DataFrame:
    """Logements fictifs : ``prix_eur = 20000 + 1800 × surface_m2 + 5000 × pieces + bruit``.

    Les vrais coefficients sont connus : une régression linéaire correcte doit les retrouver
    (exactement si ``noise_std=0``). Colonnes : ``id``, ``surface_m2``, ``pieces``, ``prix_eur``.
    """
    if n <= 0:
        raise ValueError("n doit être positif")
    rng = np.random.default_rng(seed)
    surface = np.round(rng.uniform(15.0, 200.0, n), 1)
    pieces = np.clip(np.round(surface / 25.0 + rng.normal(0.0, 0.8, n)), 1, 10).astype(int)
    noise = rng.normal(0.0, noise_std, n) if noise_std > 0 else np.zeros(n)
    prix = TRUE_INTERCEPT + TRUE_WEIGHTS["surface_m2"] * surface + TRUE_WEIGHTS["pieces"] * pieces + noise
    return pd.DataFrame(
        {
            "id": [f"logement-{i:05d}" for i in range(n)],
            "surface_m2": surface,
            "pieces": pieces,
            "prix_eur": np.round(prix, 0),
        }
    )
