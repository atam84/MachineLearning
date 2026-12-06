"""Évaluation.

À implémenter pour la commande ``evaluate`` :

- relire le modèle d'un run et la partition demandée (``val`` ou ``test``) ;
- calculer la métrique principale du projet et celle d'une règle de référence (*baseline*) ;
- écrire ``metrics/<split>.json``, ``predictions/<split>.parquet`` et les graphiques.

Rappel : choisis le modèle sur ``val`` ; ``test`` ne sert qu'à la mesure finale.
"""
