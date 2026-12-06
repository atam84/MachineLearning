"""Préparation des données.

À implémenter pour la commande ``prepare`` (voir docs/GUIDE.md, « Déroulement d'une expérience ») :

- lecture de la source décrite dans ``projects/<projet>/config.yaml`` ;
- contrôles qualité (valeurs manquantes, doublons, unités) et rapport ;
- découpage ``train`` / ``val`` / ``test`` (aléatoire fixé, par groupe ou chronologique) ;
- écriture de ``data/prepared/<projet>/<dataset_id>/`` avec ``manifest.json``.

``synthetic`` fournit un jeu de données déterministe, sans téléchargement, pour les tests
et le premier exercice tabulaire.
"""
