"""Modèles.

- ``cnn`` : petit CNN de départ pour MNIST (nécessite PyTorch).
- À implémenter pour la commande ``train`` : construction du pipeline scikit-learn
  (imputation, standardisation, régression) à partir de ``config.yaml``, boucle
  d'entraînement PyTorch avec historique par époque et checkpoints.

Ce module n'importe pas PyTorch : les commandes tabulaires restent utilisables sans lui.
"""
