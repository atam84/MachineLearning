"""CNN de départ : reconnaissance de chiffres manuscrits (MNIST).

Entrée : lot de tenseurs ``(N, 1, 28, 28)`` normalisés avec ``MNIST_MEAN`` / ``MNIST_STD``.
Sortie : ``(N, 10)`` scores (logits). La prédiction est l'indice du score maximal (0 à 9).
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

MNIST_MEAN = 0.1307
MNIST_STD = 0.3081
CLASSES = tuple(str(i) for i in range(10))


class SmallCNN(nn.Module):
    """Deux blocs convolution + ReLU + max-pooling, puis deux couches denses."""

    def __init__(
        self,
        num_classes: int = 10,
        channels: tuple[int, int] = (16, 32),
        hidden: int = 64,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        c1, c2 = channels
        self._config = {
            "num_classes": num_classes,
            "channels": [c1, c2],
            "hidden": hidden,
            "dropout": dropout,
        }
        self.features = nn.Sequential(
            nn.Conv2d(1, c1, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 28 -> 14
            nn.Conv2d(c1, c2, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 14 -> 7
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c2 * 7 * 7, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))

    def config(self) -> dict[str, Any]:
        """Paramètres nécessaires pour reconstruire l'architecture (à sauver avec les poids)."""
        return dict(self._config)

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> SmallCNN:
        params = dict(config)
        params["channels"] = tuple(params.get("channels", (16, 32)))
        return cls(**params)


def save_model(model: SmallCNN, path: str, *, classes: tuple[str, ...] = CLASSES) -> None:
    """Sauve poids + architecture + ordre des classes + normalisation dans un seul fichier."""
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": model.config(),
            "classes": list(classes),
            "normalization": {"mean": MNIST_MEAN, "std": MNIST_STD},
        },
        path,
    )


def load_model(path: str, map_location: str | torch.device = "cpu") -> SmallCNN:
    """Recharge un modèle sauvé par :func:`save_model` (``weights_only=True`` : pas de pickle arbitraire)."""
    payload = torch.load(path, map_location=map_location, weights_only=True)
    model = SmallCNN.from_config(payload["config"])
    model.load_state_dict(payload["state_dict"])
    return model
