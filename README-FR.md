# ml-lab — laboratoire personnel de Machine Learning et Deep Learning

[English](README.md) · **Français**

Un laboratoire local pour préparer des données, entraîner, évaluer et exporter des modèles en **Python**, puis servir ces mêmes modèles depuis **Go** et **Rust** grâce à un contrat commun et versionné. Des tests de parité vérifient que les trois langages donnent les mêmes réponses.

Un seul script installe tout sous **Linux, WSL2 ou Windows**. Il utilise **le CPU par défaut** et bascule **automatiquement sur CUDA** quand un GPU NVIDIA compatible est détecté.

---

## Sommaire

1. [Ce que tu obtiens](#1-ce-que-tu-obtiens)
2. [Prérequis](#2-prérequis)
3. [Démarrage rapide](#3-démarrage-rapide)
4. [Ce que fait le script d'installation](#4-ce-que-fait-le-script-dinstallation)
5. [CPU ou GPU](#5-cpu-ou-gpu)
6. [Utiliser le laboratoire](#6-utiliser-le-laboratoire)
7. [Commandes du quotidien](#7-commandes-du-quotidien)
8. [Structure du dépôt](#8-structure-du-dépôt)
9. [Contrat commun (Python, Go, Rust)](#9-contrat-commun-python-go-rust)
10. [Tests et parité](#10-tests-et-parité)
11. [Politique de versions](#11-politique-de-versions)
12. [Dépannage](#12-dépannage)
13. [Feuille de route](#13-feuille-de-route)
14. [Pour aller plus loin](#14-pour-aller-plus-loin)

---

## 1. Ce que tu obtiens

| Langage | Rôle | Dans ce dépôt |
|---|---|---|
| **Python** | Préparation des données, entraînement ML et DL, évaluation, prédictions de référence | CLI `python -m ml_lab`. `predict` et `check` fonctionnent ; `prepare`, `train`, `evaluate` et `export` ont une interface fixée et sont à écrire. Comprend un petit CNN, un export scikit-learn → contrat et un jeu de données synthétique. |
| **Go** | Charger un modèle linéaire exporté et prédire via une CLI | CLI `lab-predict` complète, testée sur les fixtures communes |
| **Rust** | Même modèle, mêmes options, mêmes sorties | CLI `lab-predict` complète, testée sur les fixtures communes |

### Possibilités

- **Installation en une commande** sous Linux (Debian/Ubuntu, Fedora/RHEL, Arch, openSUSE), WSL2 et Windows 10/11. Tu peux la relancer sans risque, et `--dry-run` affiche les actions sans rien modifier.
- **Choix automatique CPU/GPU** : le script détecte le pilote NVIDIA et la génération du GPU, choisit le build PyTorch adapté, teste réellement CUDA, et repasse sur le CPU si CUDA ne fonctionne pas.
- **Environnements reproductibles** : Python 3.12 avec des dépendances verrouillées (`uv.lock`). Les versions de Go et de Rust sont figées dans le dépôt dès la première installation.
- **Contrat de modèle commun** (`linear-model.v1`) : un JSON Schema et des coefficients exportés, avec les paramètres d'un `StandardScaler` en option, lus de la même façon par Python, Go et Rust.
- **Vérification de parité entre langages** : 7 cas partagés, 21 vérifications, une tolérance numérique, et pour les entrées rejetées les mêmes codes d'erreur et numéros de ligne.
- **CLI strictes et prévisibles** : résultats JSONL sur `stdout`, journaux JSONL sur `stderr`, codes de sortie documentés, modes « tout ou rien » ou « ignorer les lignes invalides ».
- **Point de départ en deep learning** : un petit CNN MNIST avec sauvegarde et rechargement (poids, architecture, ordre des classes et normalisation dans un seul fichier), et le choix du matériel par `ML_LAB_DEVICE`.
- **Données tabulaires synthétiques à coefficients connus**, pour vérifier toute la chaîne avant d'utiliser de vraies données.
- **Diagnostic** : `scripts/doctor.py` présente dans un seul tableau les outils, l'environnement Python, le GPU, les tests et la parité.
- **Configurations d'exemple** pour quatre types de projets : tabulaire, images, séries temporelles, texte.
- **Notebook de démarrage** qui parcourt données → modèle → évaluation → export du contrat → prédiction.

### État

| Prêt | Reste à écrire |
|---|---|
| Scripts d'installation, choix CPU/GPU, diagnostic | `prepare`, `train`, `evaluate`, `export` (interface et codes de sortie fixés) |
| Prédiction linéaire en Python, Go et Rust + parité (21/21) | Boucle d'entraînement du CNN MNIST |
| Export scikit-learn → contrat, CNN, données synthétiques, notebook | Projets séries temporelles et texte (configurations fournies, données à apporter) |

---

## 2. Prérequis

| | Linux / WSL2 | Windows |
|---|---|---|
| **Système** | Debian/Ubuntu, Fedora/RHEL, Arch ou openSUSE ; x86_64 ou arm64. WSL2 sous Windows 10/11. | Windows 10 22H2 ou Windows 11 ; x64 ou ARM64 |
| **Outils de base** | `bash` ; `sudo` seulement si git, curl ou un compilateur C manquent | `winget` (« App Installer » du Microsoft Store) ; Windows PowerShell 5.1 (fourni) ou PowerShell 7 |
| **Droits administrateur** | Seulement pour les paquets système manquants. uv, Go et Rust s'installent dans ton dossier personnel. | Seulement pour Git et les Build Tools MSVC (fenêtre de contrôle de compte). uv, Go et Rust s'installent dans ton profil. |
| **Espace disque** (ordre de grandeur) | ≈ 6 Go en CPU, ≈ 14 Go avec CUDA (cache uv compris) | Idem, plus 5 à 8 Go pour les Build Tools |
| **GPU** (facultatif) | Carte NVIDIA et pilote récent. Sous WSL2, installe **seulement le pilote Windows**. | Carte NVIDIA et pilote récent |
| **Réseau** | Accès HTTPS à `astral.sh`, `github.com`, `pypi.org`, `files.pythonhosted.org`, `download.pytorch.org`, `go.dev`, `dl.google.com`, `static.rust-lang.org`, `index.crates.io`, `static.crates.io`, `proxy.golang.org` | Idem, plus les sources winget et le programme d'installation de Visual Studio |

Derrière un proxy d'entreprise, définis `HTTPS_PROXY` (et `HTTP_PROXY`) avant de lancer le script. uv, Go, rustup et cargo les respectent.

---

## 3. Démarrage rapide

### Linux et WSL2

```bash
git clone <url-du-depot> ml-lab     # ou décompresse l'archive
cd ml-lab
./scripts/bootstrap.sh              # ajoute --dry-run pour une simulation
```

Sous WSL2, garde le dépôt sur le système de fichiers Linux (par exemple `~/ml-lab`), pas sous `/mnt/c/…`, qui est bien plus lent.

### Windows 10 / 11

```powershell
cd C:\dev\ml-lab
powershell -ExecutionPolicy Bypass -File .\scripts\bootstrap.ps1
```

`-ExecutionPolicy Bypass` ne vaut que pour ce lancement : la politique de la machine n'est pas modifiée. Place le dépôt près de la racine du disque, et hors de OneDrive.

### Résultat attendu

Le script se termine par un diagnostic complet. Sortie réelle, sur une machine sans GPU :

```text
Diagnostic ml-lab — /home/moi/ml-lab
[OK  ] git           git version 2.43.0
[OK  ] uv            uv 0.11.32 (x86_64-unknown-linux-gnu)
[OK  ] python-env    Python 3.12.13, torch 2.15.0 [extra cpu], calcul sur cpu
[OK  ] go            go version go1.24.7 linux/amd64
[OK  ] rustc         rustc 1.97.0 (2d8144b78 2026-07-07)
[OK  ] cargo         cargo 1.97.0 (c980f4866 2026-06-30)
[OK  ] rustfmt       rustfmt 1.9.0-stable (2d8144b788 2026-07-07)
[OK  ] clippy        clippy 0.1.97 (2d8144b788 2026-07-07)
[INFO] gpu-nvidia    aucun nvidia-smi : profil CPU
[INFO] config        .env : ML_LAB_DEVICE=cpu, ML_LAB_TORCH_EXTRA=cpu
[OK  ] tests-python  50 passed, 1 skipped in 7.62s
[OK  ] tests-go      ok  	mllab/internal/model	0.006s
[OK  ] tests-rust    6 test(s) réussi(s), 0 échec(s)
[OK  ] parite        Bilan : 21/21 vérifications conformes.
Bilan : 0 échec(s), 0 avertissement(s).
```

### Premiers pas

```bash
source ~/.profile                   # Linux : ou ouvre un nouveau terminal pour mettre le PATH à jour
cd python
uv run python -m ml_lab check       # environnement Python, CPU/GPU
uv run jupyter lab                  # ouvre notebooks/00-prise-en-main.ipynb
```

Après le premier lancement, **commite** `python/uv.lock`, `go/go.mod` et `rust/rust-toolchain.toml` : ils contiennent les versions qui viennent d'être installées.

---

## 4. Ce que fait le script d'installation

Les deux scripts suivent les mêmes étapes et les mêmes règles. Chaque étape vérifie l'existant avant d'agir.

| # | Étape | Linux / WSL2 (`bootstrap.sh`) | Windows (`bootstrap.ps1`) |
|---|---|---|---|
| 1 | Outils système | Installe git, curl, tar, un compilateur C et make via apt, dnf, pacman ou zypper, s'ils manquent | Git via winget |
| 2 | uv | Installateur officiel dans `~/.local/bin` | Installateur officiel dans `%USERPROFILE%\.local\bin` |
| 3 | Go | Garde le Go existant s'il respecte le minimum de `go.mod`. Sinon, télécharge la dernière version stable depuis go.dev, **vérifie son SHA-256** et l'installe dans `~/.local/go`. | Même logique, installation dans `%LOCALAPPDATA%\Programs\Go` |
| 4 | Rust | rustup sans toolchain par défaut, puis installation de **la** version de `rust/rust-toolchain.toml` (un seul téléchargement) | Build Tools MSVC (charge de travail « VCTools », requise par l'éditeur de liens de Rust), puis rustup |
| 5 | Détection du GPU | `nvidia-smi` (ou `/usr/lib/wsl/lib/nvidia-smi`) : nom, pilote, version CUDA maximale, compute capability | Identique |
| 6 | Variante PyTorch | `cpu`, `cu132`, `cu130` ou `cu126` (voir [section 5](#5-cpu-ou-gpu)) | Mêmes règles |
| 7 | Environnement Python | `uv python install` (3.12), `uv sync --extra <variante>`, puis `python -m ml_lab check`. En mode `auto`, repli sur le CPU si CUDA ne fonctionne pas. | Identique |
| 8 | Compilation | `go vet` + `go build`, `cargo build --release` | Identique (`.exe`) |
| 9 | PATH | Ajoute une seule fois un bloc balisé (`# >>> ml-lab >>>`) à `~/.profile`, `~/.bashrc`, et `~/.zshrc` s'il existe | PATH utilisateur (registre) |
| 10 | Diagnostic | `scripts/doctor.py` : versions, `check`, tests Python/Go/Rust, parité | Identique |

### Options

| Linux / WSL2 | Windows | Effet |
|---|---|---|
| `--device auto\|cpu\|cuda` | `-Device auto\|cpu\|cuda` | `auto` (défaut) : CUDA si compatible, sinon CPU. `cuda` : échouer plutôt que repasser sur le CPU. |
| `--torch-variant cpu\|cu132\|cu130\|cu126` | `-TorchVariant …` | Imposer une variante et ignorer la détection |
| `--skip-system` | — | N'installer aucun paquet système |
| — | `-SkipBuildTools` | Ne pas installer les Build Tools (Rust ne pourra pas lier sans eux) |
| `--skip-python`, `--skip-go`, `--skip-rust` | `-SkipPython`, `-SkipGo`, `-SkipRust` | Installation partielle ; le diagnostic s'adapte |
| `--skip-checks` | `-SkipChecks` | Pas de diagnostic final |
| `--no-pin` | `-NoPin` | Ne pas figer les versions de Go et de Rust dans le dépôt |
| `--dry-run` | `-DryRun` | Détection réelle, aucune modification |
| — | `-WithVSCode` | Installer aussi Visual Studio Code |

### Fichiers créés ou modifiés

| Fichier | Contenu | À commiter ? |
|---|---|---|
| `.env` | Copie de `.env.example` avec `ML_LAB_DEVICE` et `ML_LAB_TORCH_EXTRA` | Non (local) |
| `python/uv.lock` | Versions exactes de toutes les dépendances Python, pour les quatre variantes PyTorch | **Oui** |
| `go/go.mod` | Une ligne `toolchain goX.Y.Z` | **Oui** |
| `rust/rust-toolchain.toml` | `channel = "1.xx.y"` à la place de `"stable"` | **Oui** |
| `python/.venv/`, `go/bin/`, `rust/target/` | Environnement et binaires | Non |
| `.bootstrap/bootstrap-<horodatage>.log` | Journal complet du lancement, sans codes couleur | Non |

---

## 5. CPU ou GPU

PyTorch publie un build par version de CUDA. Chaque build exige un pilote NVIDIA assez récent et une génération de GPU prise en charge. En décembre 2026 :

- **PyTorch 2.15** (28 octobre 2026) ne publie plus que des builds **CUDA 13.2** et **CUDA 13.4**. Les builds CUDA 12.6 et 13.0 s'arrêtent à **PyTorch 2.14**.
- CUDA 13 exige un GPU **Turing (sm_75) ou plus récent** et un pilote **R580+**. CUDA 13.2 exige un pilote **R595+**.
- Les GPU **Maxwell, Pascal et Volta** (GTX 900/1000, Titan V…) n'ont plus que le build CUDA 12.6, qui ne couvre pas Blackwell (RTX 50xx).

| Variante | Condition (GPU / pilote) | PyTorch | Exemple |
|---|---|---|---|
| `cu132` | sm_75+ et pilote CUDA ≥ 13.2 | dernière version (2.15+) | RTX 4090 ou RTX 5090 avec un pilote récent |
| `cu130` | sm_75+ et pilote CUDA 13.0–13.1 | 2.14 | RTX 3080 avec un pilote R580 |
| `cu126` | sm_50 à sm_90 et pilote CUDA ≥ 12.6 | 2.14 | GTX 1080, ou RTX 3080 avec un pilote R570 |
| `cpu` | Aucun GPU NVIDIA, pilote ou GPU trop ancien, ou CUDA inutilisable après installation | dernière version | Portable sans carte NVIDIA |

La « version CUDA » est celle qu'affiche l'en-tête de `nvidia-smi` : c'est la version **maximale** prise en charge par le pilote. Tu n'as pas besoin d'installer le CUDA Toolkit, car les paquets PyTorch fournissent les bibliothèques CUDA. Avec plusieurs GPU, le premier de la liste sert à la décision.

`python/pyproject.toml` déclare une *extra* par variante, mutuellement exclusives, chacune reliée à son index PyTorch. Un seul `uv.lock` contient les quatre résolutions : changer de machine ou de GPU revient à choisir une autre extra, sans modifier le projet.

### Matériel utilisé à l'exécution

`ML_LAB_DEVICE`, dans `.env`, pilote `ml_lab.device.resolve_device()` :

| Valeur | Comportement |
|---|---|
| `auto` | CUDA si `torch.cuda.is_available()`, sinon CPU. Valeur écrite par le script quand une variante CUDA fonctionne. |
| `cpu` | Toujours le CPU |
| `cuda` | CUDA obligatoire : erreur explicite s'il est indisponible, jamais de repli silencieux |

L'option `--device` des commandes et le champ `device` d'une configuration de projet sont prioritaires sur `.env`.

### Changer de variante

```bash
./scripts/bootstrap.sh --torch-variant cu126      # relance complète (recommandée)
# ou à la main :
cd python && uv sync --extra cu126                # puis mets ML_LAB_TORCH_EXTRA=cu126 dans .env
uv run python -m ml_lab check --device cuda
```

> ⚠️ **`uv sync` sans `--extra` désinstalle PyTorch**, car la synchronisation est exacte. Utilise `make sync` (qui lit la variante dans `.env`) ou précise toujours `--extra`. `uv run`, lui, ne retire jamais rien.

---

## 6. Utiliser le laboratoire

### Vérifier l'environnement

```bash
cd python
uv run python -m ml_lab check          # lisible
uv run python -m ml_lab check --json   # rapport machine (versions, matériel, GPU)
```

Chaque vérification exécute un vrai calcul, pas seulement un import :

- une régression qui doit retrouver des coefficients connus ;
- un pipeline scikit-learn exporté vers le contrat, qui doit donner la même prédiction ;
- un rendu Matplotlib ;
- un passage avant du CNN sur le matériel choisi.

### Prédire avec le même modèle dans trois langages

```bash
# depuis python/
uv run python -m ml_lab predict --model ../fixtures/linear/model.json --input ../fixtures/linear/input.jsonl
# depuis go/
go run ./cmd/lab-predict --model ../fixtures/linear/model.json --input ../fixtures/linear/input.jsonl
# depuis rust/
cargo run -- --model ../fixtures/linear/model.json --input ../fixtures/linear/input.jsonl
```

| Option | Valeur | Défaut |
|---|---|---|
| `--model` | Fichier `linear-model.v1` | obligatoire |
| `--input` | Fichier JSONL, ou `-` pour l'entrée standard | `-` |
| `--on-error` | `fail` (tout ou rien, code 4) ou `skip` (ignorer les lignes invalides, code 0) | `fail` |
| `--version`, `--help` | — | — |

Les résultats vont sur `stdout` et les journaux sur `stderr` : tu peux les rediriger séparément.

```bash
uv run python -m ml_lab predict --model m.json --input in.jsonl --on-error skip > predictions.jsonl 2> predict.log.jsonl
```

### Exporter un modèle scikit-learn vers le contrat

```python
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ml_lab.data.synthetic import make_housing
from ml_lab.inference.linear import contract_from_sklearn

df = make_housing(n=1000, seed=0)            # prix = 20000 + 1800·surface + 5000·pièces + bruit
pipe = make_pipeline(StandardScaler(), LinearRegression()).fit(df[["surface_m2", "pieces"]], df["prix_eur"])
doc = contract_from_sklearn(pipe, ["surface_m2", "pieces"], ["prix_eur"], "tabular/run-001",
                            feature_units=["m2", "count"], output_units=["EUR"])
# json.dump(doc, …) -> un fichier que les CLI Go et Rust lisent tel quel
```

Fonctionne avec `LinearRegression`, `Ridge` et `Lasso`, seuls ou précédés d'un `StandardScaler`, avec une ou plusieurs sorties (par exemple une par horizon de prévision).

### Deep learning

```python
import torch
from ml_lab.device import resolve_device
from ml_lab.models.cnn import SmallCNN, save_model, load_model

device = resolve_device()                  # suit ML_LAB_DEVICE : CUDA si disponible, sinon CPU
model = SmallCNN().to(device)              # entrée (N, 1, 28, 28) -> sortie (N, 10)
save_model(model, "weights.pt")            # poids + architecture + ordre des classes + normalisation
model = load_model("weights.pt")           # rechargement sûr (weights_only=True)
```

### Notebook et configurations de projets

- `notebooks/00-prise-en-main.ipynb` parcourt un cycle complet sur des données synthétiques : données, découpage train/validation, modèle comparé à une référence (la médiane), export du contrat, prédiction, puis CNN sur le matériel choisi.
- `projects/{tabular,vision,timeseries,text}/config.yaml` décrivent, pour chaque type de problème, la source, la stratégie de découpage, le prétraitement, le modèle, les métriques et l'export. Le projet tabulaire utilise par défaut le jeu synthétique : aucun téléchargement n'est nécessaire.

### Commandes du pipeline (interface prête, implémentation à écrire)

```bash
uv run python -m ml_lab prepare  --config ../projects/tabular/config.yaml
uv run python -m ml_lab train    --config ../projects/tabular/config.yaml --dataset tabular-v1
uv run python -m ml_lab evaluate --run ../runs/tabular/run-001 --split test
uv run python -m ml_lab export   --run ../runs/tabular/run-001 --format linear-json
```

Pour l'instant, elles journalisent un événement `not_implemented` et sortent avec le code 5. [docs/GUIDE.md](docs/GUIDE.md) détaille les entrées et sorties attendues, les journaux, `manifest.json` et `run.json`.

### Codes de sortie (communs aux trois langages et aux scripts)

| Code | Sens |
|---|---|
| 0 | Succès, y compris en `--on-error skip` avec des lignes rejetées |
| 1 | Erreur interne inattendue, ou vérification échouée (`check`, `doctor`, `parity`) |
| 2 | Arguments invalides |
| 3 | Modèle introuvable, illisible ou non conforme au contrat |
| 4 | Entrées introuvables, ou ligne invalide en mode `--on-error fail` |
| 5 | Étape du pipeline pas encore implémentée |

---

## 7. Commandes du quotidien

| Action | Linux / WSL2 | Windows (PowerShell, depuis la racine) |
|---|---|---|
| Lister les commandes | `make help` | — |
| Installer ou réparer | `make bootstrap` | `powershell -ExecutionPolicy Bypass -File .\scripts\bootstrap.ps1` |
| Resynchroniser Python | `make sync` | `cd python; uv sync --extra cpu` (ta variante) |
| Vérifier l'environnement | `make check` | `cd python; uv run python -m ml_lab check` |
| Tous les tests + parité | `make test` | `cd python; uv run pytest -q; cd ..\go; go test ./...; cd ..\rust; cargo test; cd ..\python; uv run python ..\scripts\parity.py` |
| Parité seule | `make parity` | `cd python; uv run python ..\scripts\parity.py` |
| Diagnostic complet | `make doctor` | `cd python; uv run python ..\scripts\doctor.py` |
| Analyse statique | `make lint` | `uv run ruff check src tests` ; `go vet ./...` ; `cargo clippy --all-targets` |
| Formatage | `make fmt` | `uv run ruff format src tests` ; `gofmt -w .` ; `cargo fmt` |
| Notebooks | `make jupyter` | `cd python; uv run jupyter lab --notebook-dir=..\notebooks` |
| Nettoyer les builds | `make clean` | `Remove-Item -Recurse go\bin, rust\target` |

**VS Code** : ouvre la racine du dépôt et accepte les extensions proposées (`.vscode/extensions.json`). Choisis ensuite l'interpréteur `python/.venv` (*Python: Select Interpreter*). Les tests pytest apparaissent dans l'onglet Tests.

---

## 8. Structure du dépôt

```text
ml-lab/
├── README.md  README-FR.md  Makefile  .env.example  .gitignore  .gitattributes
├── .vscode/                  # extensions et réglages conseillés
├── docs/GUIDE.md             # guide complet
├── scripts/
│   ├── bootstrap.sh          # installation Linux / WSL2
│   ├── bootstrap.ps1         # installation Windows
│   ├── doctor.py             # diagnostic (bibliothèque standard uniquement)
│   └── parity.py             # parité Python / Go / Rust (bibliothèque standard uniquement)
├── python/
│   ├── pyproject.toml  uv.lock  .python-version
│   ├── src/ml_lab/           # cli, check, device, logs, data/, models/, evaluation/, inference/
│   └── tests/
├── go/                       # cmd/lab-predict, internal/model
├── rust/                     # src/lib.rs, src/main.rs, tests/parity.rs, rust-toolchain.toml
├── projects/                 # tabular, vision, timeseries, text : config.yaml
├── notebooks/                # 00-prise-en-main.ipynb
├── contracts/                # JSON Schemas linear-model.v1 et prediction.v1
├── fixtures/linear/          # modèles, entrées, sorties attendues, cases.json
├── data/raw/  data/prepared/ # données locales (non versionnées)
└── runs/                     # un dossier par essai (non versionné)
```

**Nommage** :

- `<dataset_id>` : par exemple `tabular-v1` ou `housing_20261206_a1b2c3d4` ;
- `<run_id>` : par exemple `run-20261206T161001Z-a1b2c3` ;
- `model_id` : `<projet>/<run_id>`.

**Git** conserve le code, les configurations, les fichiers de verrouillage, les versions de toolchain, les contrats et les petites fixtures. Les données, les poids (`*.pt`, `*.onnx`, `*.joblib`), `runs/`, `.env` et les environnements locaux sont ignorés. `.gitattributes` impose LF pour `*.sh` et `*.py`, et CRLF pour `*.ps1` : un dépôt cloné sous Windows reste ainsi exécutable sous WSL2.

---

## 9. Contrat commun (Python, Go, Rust)

`contracts/linear-model.v1.schema.json` est le schéma, et `fixtures/linear/model.json` un exemple de modèle :

```json
{
  "schema_version": 1,
  "model_id": "tabular/run-001",
  "kind": "linear_regression",
  "features": [{"name": "surface_m2", "unit": "m2"}, {"name": "pieces", "unit": "count"}],
  "outputs": [{"name": "prix_eur", "unit": "EUR", "intercept": 20000, "weights": [1800, 5000]}]
}
```

`prix_eur = intercept + Σ weights[i] × x[i]` : 70 m² et 3 pièces donnent `161000`.

Un bloc `preprocessing`, facultatif, porte les paramètres d'un `StandardScaler` (`x' = (x - mean) / scale`). Les CLI reçoivent donc les features brutes :

```json
"preprocessing": {"type": "standard_scaler", "mean": [80, 3.5], "scale": [25, 1.2]}
```

Entrée et sortie en JSONL :

```json
{"id":"logement-001","features":{"surface_m2":70,"pieces":3}}
{"id":"logement-001","model_id":"tabular/run-001","prediction":{"prix_eur":161000}}
```

Compare les nombres **en valeur, avec une tolérance, jamais comme du texte** : Go écrit `161000`, alors que Python et Rust écrivent `161000.0`.

### Validation des entrées (même ordre et mêmes codes dans les trois langages)

| Code | Cause |
|---|---|
| `invalid_json` | Pas du JSON UTF-8 valide, `NaN`/`Infinity`, ou nombre qui déborde d'un double (`1e400`) |
| `invalid_record` | JSON valide mais pas un objet |
| `missing_id` | `id` absent, vide ou non textuel |
| `missing_features` | `features` absent ou non objet |
| `missing_feature` | Une feature du modèle manque |
| `invalid_value` | Valeur non numérique (texte, booléen, `null`…) |
| `unknown_feature` | Clé inconnue du modèle |
| `non_finite_prediction` | Le résultat vaut `inf` ou `NaN` |

Les lignes vides sont ignorées. Les lignes sont numérotées à partir de 1, lignes vides comprises. Un BOM UTF-8 et les fins de ligne CRLF sont acceptés.

Les trois chargeurs imposent aussi des règles que JSON Schema ne peut pas exprimer :

- les tableaux de poids et du scaler ont la même longueur que `features` ;
- les valeurs de `scale` sont strictement positives ;
- les noms de features et de sorties sont uniques.

---

## 10. Tests et parité

| Suite | Ce qu'elle couvre |
|---|---|
| `python/tests/` (pytest) | Cas partagés, contrats confrontés aux schémas, export scikit-learn, CNN (formes, entraînement court, sauvegarde et rechargement, CPU contre GPU si disponible), codes de sortie de la CLI |
| `go/internal/model/linear_test.go` | Cas partagés, modèle standardisé contre modèle brut, modèles invalides |
| `rust/tests/parity.rs` + tests unitaires | Comme en Go |
| `scripts/parity.py` | Lance les trois **binaires réels** sur chaque cas et compare codes de sortie, prédictions et rejets |

`fixtures/linear/cases.json` définit 7 cas :

- modèle brut ;
- modèle standardisé ;
- entrées invalides en mode `skip` (13 rejets attendus, chacun avec sa ligne et son code) ;
- entrées invalides en mode `fail` ;
- modèle incohérent ;
- modèle absent ;
- entrée absente.

Tolérance : `|a - b| ≤ max(1e-9 × max(|a|, |b|), 1e-6)`.

```text
$ cd python && uv run python ../scripts/parity.py
Parité linear-model.v1 — tolérance rel=1e-09, abs=1e-06
cas                python    go        rust
brut               OK        OK        OK
standardise        OK        OK        OK
invalides-skip     OK        OK        OK
invalides-fail     OK        OK        OK
modele-incoherent  OK        OK        OK
modele-absent      OK        OK        OK
entree-absente     OK        OK        OK
écart max          0.0e+00   0.0e+00   0.0e+00

Bilan : 21/21 vérifications conformes.
```

`parity.py -v` détaille les écarts, `--langs go,rust` restreint la comparaison, et `--no-build` réutilise les binaires existants.

---

## 11. Politique de versions

| Composant | Où la version est fixée | Comment monter de version |
|---|---|---|
| Python | `python/.python-version` (`3.12`) et `requires-python` | Modifier les deux, puis `uv sync --extra <variante>` |
| Bibliothèques Python | `python/uv.lock` | `uv lock --upgrade` (ou `--upgrade-package <nom>`), puis lancer les tests |
| PyTorch | Extra choisie + `uv.lock` | Relancer le script, ou `uv lock --upgrade-package torch` |
| Go | `go.mod` : `go 1.23.0` (minimum) + `toolchain go1.x.y` (figée) | Installer un Go plus récent, retirer la ligne `toolchain`, relancer le script |
| Rust | `rust/rust-toolchain.toml` + `Cargo.lock` | Remettre `channel = "stable"` et relancer le script, ou écrire la version voulue |

---

## 12. Dépannage

| Symptôme | Solution |
|---|---|
| `uv`, `go` ou `cargo` introuvable après l'installation | Ouvre un nouveau terminal, ou lance `source ~/.profile` |
| « L'exécution de scripts est désactivée sur ce système » | `powershell -ExecutionPolicy Bypass -File .\scripts\bootstrap.ps1` |
| `linker 'link.exe' not found` (Windows) | Relance sans `-SkipBuildTools`, ou ajoute « Développement Desktop en C++ » dans Visual Studio Installer |
| `check` : CUDA demandé mais indisponible | `nvidia-smi` doit répondre. Mets à jour le pilote, puis relance le script. |
| `no kernel image is available for execution on the device` | Le build PyTorch ne prend pas en charge ton GPU. Laisse le script choisir (`--device auto`) ou impose la bonne variante ([section 5](#5-cpu-ou-gpu)). |
| GPU invisible sous WSL2 | N'installe **aucun** pilote NVIDIA dans WSL. Mets à jour le pilote Windows, puis lance `wsl --update`. |
| PyTorch a disparu après `uv sync` | Utilise `make sync` ou `uv sync --extra <variante>` |
| Installation lente sous WSL2 | Déplace le dépôt de `/mnt/c/…` vers `~` |
| Chemin trop long (Windows) | Utilise un chemin court comme `C:\dev\ml-lab`, ou active `LongPathsEnabled` |
| `go: downloading go1.x.y` à chaque commande | La ligne `toolchain` de `go.mod` est plus récente que ton Go. Relance le script. |
| La parité échoue après une modification | `parity.py -v`, puis corrige les trois implémentations (ou les fixtures si la règle change volontairement) |
| Espace disque insuffisant | `uv cache prune` ; la variante CPU est bien plus légère que CUDA |

Chaque lancement écrit un journal complet dans `.bootstrap/`. Joins-le à toute demande d'aide.

---

## 13. Feuille de route

| Étape | Objectif |
|---|---|
| 0 ✅ | Installation reproductible, choix CPU/GPU, parité d'inférence Python/Go/Rust |
| 1 | `prepare` : données synthétiques puis CSV, contrôles qualité, découpage, `manifest.json` |
| 2 | `train` + `evaluate` : pipeline scikit-learn, MAE comparée à la référence, `run.json`, graphique des résidus |
| 3 | `export` : `linear.v1.json` + parité automatique sur les prédictions de test |
| 4 | CNN MNIST : boucle d'entraînement, checkpoints, reprise, matrice de confusion |
| 5 | Profil GPU : même entraînement sur CUDA, comparaison des durées et des métriques |
| 6 | ONNX : export du CNN, comparaison PyTorch / ONNX Runtime (`--extra onnx`) |
| 7 | **Parité d'entraînement** : moindres carrés en Go (`gonum`) et en Rust (`nalgebra`), coefficients comparés à scikit-learn |
| 8 | Projets séries temporelles et texte |
| 9 | Intégration continue : `make test` sous Linux et Windows à chaque commit |

---

## 14. Pour aller plus loin

- **[docs/GUIDE.md](docs/GUIDE.md)** : le guide complet. Il couvre le déroulement d'une expérience, les formats de `run.json` et `manifest.json`, les événements de journal et les pièges de portabilité.
- [uv et PyTorch](https://docs.astral.sh/uv/guides/integration/pytorch/) · [Sélecteur d'installation PyTorch](https://pytorch.org/get-started/locally/) · [Notes de version PyTorch 2.15](https://github.com/pytorch/pytorch/releases/tag/v2.15.0)
- [Persistance des modèles scikit-learn](https://scikit-learn.org/stable/model_persistence.html) · [Sauvegarde et chargement PyTorch](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)
- [Téléchargements Go](https://go.dev/dl/) · [rust-toolchain.toml](https://rust-lang.github.io/rustup/overrides.html) · [CUDA sous WSL](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)
