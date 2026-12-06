# Fixtures du contrat `linear-model.v1`

Petits fichiers versionnés, lus à l'identique par les tests Python, Go et Rust et par `scripts/parity.py`. La liste des cas et la tolérance numérique sont dans `cases.json`.

| Fichier | Rôle |
|---|---|
| `model.json` | Modèle fictif : `prix = 20000 + 1800 × surface_m2 + 5000 × pieces`. |
| `model-scaled.json` | Le même modèle exprimé après standardisation (`preprocessing.standard_scaler`). Mêmes prédictions attendues, aux arrondis près. |
| `model-bad-weights.json` | Modèle incohérent (un seul poids pour deux features) → code de sortie 3. |
| `input.jsonl` | Cinq entrées valides, dont une avec les clés dans le désordre et une valeur décimale (`33.3`) qui produit un arrondi. |
| `expected.jsonl`, `expected-scaled.jsonl` | Sorties de référence (valeurs mathématiques exactes). |
| `invalid.jsonl` | Une entrée valide, un défaut par ligne, une ligne blanche, puis une seconde entrée valide. |
| `expected-invalid.jsonl` | Sorties attendues en mode `--on-error skip` (seules les lignes valides). |

## Défauts couverts par `invalid.jsonl`

| Ligne | Défaut | Code attendu |
|---|---|---|
| 2 | Feature `pieces` absente | `missing_feature` |
| 3 | Valeur texte `"50"` | `invalid_value` |
| 4 | Booléen `true` (Python le traiterait comme `1` sans contrôle explicite) | `invalid_value` |
| 5 | `null` | `invalid_value` |
| 6 | Feature inconnue `etage` | `unknown_feature` |
| 7 | `id` absent | `missing_id` |
| 8 | `features` n'est pas un objet | `missing_features` |
| 9 | La ligne est un tableau JSON | `invalid_record` |
| 10 | JSON tronqué | `invalid_json` |
| 11 | `NaN` (accepté par défaut par `json.loads` en Python, refusé par Go et Rust) | `invalid_json` |
| 12 | `1e400` (devient `inf` en Python, erreur en Go et Rust) | `invalid_json` |
| 13 | `1e308 × 1800` déborde en `inf` | `non_finite_prediction` |
| 14 | Ligne d'espaces | ignorée |
| 15 | `id` vide | `missing_id` |

Les lignes sont numérotées à partir de 1, lignes blanches comprises.
