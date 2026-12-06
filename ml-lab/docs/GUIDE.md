# Laboratoire personnel de Machine Learning et Deep Learning

> **Version 2 — décembre 2026.** Ce guide décrit le dépôt `ml-lab` : son installation automatisée (Linux, WSL2, Windows), le choix CPU/GPU, les conventions communes à Python, Go et Rust, et la méthode de travail pour chaque expérience.
> Il reprend le document d'origine, corrige ses incohérences (schéma du contrat, règle de normalisation sans champ, comparaison textuelle des sorties) et y ajoute ce qu'il fallait pour passer de la description à un dépôt qui fonctionne.

## Sommaire

1. [Vue d'ensemble](#1-vue-densemble)
2. [Démarrage rapide](#2-démarrage-rapide)
3. [Prérequis](#3-prérequis)
4. [Ce que fait le script d'installation](#4-ce-que-fait-le-script-dinstallation)
5. [CPU ou GPU : choix de la variante PyTorch](#5-cpu-ou-gpu--choix-de-la-variante-pytorch)
6. [Structure du dépôt et conventions](#6-structure-du-dépôt-et-conventions)
7. [Outils installés et politique de versions](#7-outils-installés-et-politique-de-versions)
8. [Déroulement d'une expérience](#8-déroulement-dune-expérience)
9. [Commandes, fichiers produits et journaux](#9-commandes-fichiers-produits-et-journaux)
10. [Contrat commun Python, Go et Rust](#10-contrat-commun-python-go-et-rust)
11. [Tests et parité](#11-tests-et-parité)
12. [Commandes du quotidien](#12-commandes-du-quotidien)
13. [Dépannage](#13-dépannage)
14. [Feuille de route](#14-feuille-de-route)
15. [Références](#15-références)

---

## 1. Vue d'ensemble

Le laboratoire tourne en local et permet de préparer des données, d'entraîner des modèles, de les évaluer et de les appeler depuis plusieurs langages. Il couvre les données tabulaires, les images, le texte et les séries temporelles. Chaque projet définit ses sources, son modèle et sa méthode d'évaluation dans une configuration (`projects/<projet>/config.yaml`). La structure des commandes, des résultats et des journaux est commune à tous les projets.

| Langage | Rôle au démarrage | Premier exercice | État dans le dépôt |
|---|---|---|---|
| **Python** | Préparation des données, entraînement ML et DL, évaluation et prédiction de référence. | Entraîner une régression linéaire et un petit CNN sur CPU. | CLI `python -m ml_lab` en place. `predict` et `check` fonctionnent, `prepare`/`train`/`evaluate`/`export` sont à écrire (interface fixée). CNN, export du contrat et données synthétiques fournis. |
| **Go** | Lecture d'un modèle linéaire exporté et prédiction par une CLI. | Charger les coefficients JSON et prédire sur les mêmes exemples que Python. | CLI `lab-predict` complète, testée sur les fixtures communes. |
| **Rust** | Lecture du même modèle et prédiction par une CLI. | Reproduire les sorties de Python et de Go avec des tests communs. | CLI `lab-predict` complète, testée sur les fixtures communes. |

Les trois environnements sont installés dès le départ par un seul script. Le premier entraînement en Go ou en Rust pourra ensuite reprendre la régression par moindres carrés du projet tabulaire. On compare ainsi deux choses distinctes sur les mêmes données : la **parité d'inférence** (déjà en place) et la **parité d'entraînement** (exercice suivant).

```mermaid
flowchart LR
    raw[("data/raw")] --> prepare["prepare"]
    prepare --> prepared[("data/prepared/dataset_id")]
    prepared --> train["train"]
    train --> run[("runs/projet/run_id")]
    run --> evaluate["evaluate"]
    run --> export["export"]
    export --> contract["linear.v1.json"]
    contract --> py["Python predict"]
    contract --> go["Go lab-predict"]
    contract --> rs["Rust lab-predict"]
    fixtures[("fixtures/linear")] -.-> parity{"parité"}
    py --> parity
    go --> parity
    rs --> parity
```

### Ce qui est prêt, ce qui reste à écrire

| Élément | État |
|---|---|
| Installation Linux / WSL2 / Windows, choix CPU ou GPU, diagnostic | Prêt (`scripts/bootstrap.sh`, `scripts/bootstrap.ps1`, `scripts/doctor.py`) |
| Contrat `linear-model.v1` (schéma, fixtures, 7 cas de test) | Prêt |
| Prédiction linéaire en Python, Go et Rust + test de parité | Prêt (21/21 vérifications) |
| Export scikit-learn → contrat (`contract_from_sklearn`), StandardScaler compris | Prêt |
| CNN MNIST (architecture, sauvegarde, rechargement), choix du matériel | Prêt |
| Données synthétiques à coefficients connus | Prêt |
| Commandes `prepare`, `train`, `evaluate`, `export` | **À écrire** (interface et codes de sortie fixés, renvoient le code 5) |
| Projets séries temporelles et texte | Configurations d'exemple, données à fournir |

---

## 2. Démarrage rapide

### Linux et WSL2

```bash
git clone <url-du-depot> ml-lab   # ou décompresse l'archive
cd ml-lab
./scripts/bootstrap.sh            # --dry-run pour voir les actions sans rien modifier
```

### Windows 10 / 11

```powershell
cd C:\dev\ml-lab
powershell -ExecutionPolicy Bypass -File .\scripts\bootstrap.ps1
```

> L'option `-ExecutionPolicy Bypass` ne s'applique qu'à ce lancement : elle ne modifie pas la politique d'exécution de la machine.

### Résultat attendu

Le script se termine par le diagnostic complet. Exemple réel, sur une machine sans GPU :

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

### Premiers pas après l'installation

```bash
source ~/.profile                       # Linux : ou ouvre un nouveau terminal
cd python
uv run python -m ml_lab check           # environnement Python, CPU/GPU
uv run jupyter lab                      # ouvre notebooks/00-prise-en-main.ipynb
uv run python -m ml_lab predict --model ../fixtures/linear/model.json --input ../fixtures/linear/input.jsonl
```

Après le premier lancement, **commite** `python/uv.lock`, `go/go.mod` et `rust/rust-toolchain.toml`. Ces fichiers figent les versions installées (voir §7).

---

## 3. Prérequis

| Élément | Linux / WSL2 | Windows |
|---|---|---|
| Système | Debian/Ubuntu, Fedora/RHEL, Arch, openSUSE ; x86_64 ou arm64. WSL2 sous Windows 10/11. | Windows 10 22H2 ou Windows 11 ; x64 ou ARM64. |
| Outils de base | `bash`, `sudo` si des paquets système manquent (git, curl, compilateur C). | `winget` (« App Installer » du Microsoft Store). Windows PowerShell 5.1 (fourni) ou PowerShell 7. |
| Droits administrateur | Seulement pour les paquets système manquants. uv, Go et Rust s'installent dans ton dossier personnel. | Seulement pour Git et les Build Tools MSVC (fenêtre de contrôle de compte). uv, Go et Rust s'installent dans ton profil. |
| Espace disque (ordre de grandeur) | ≈ 6 Go en CPU, ≈ 14 Go avec CUDA (environnement Python ≈ 6 Go à lui seul), cache uv compris. | Idem, plus 5 à 8 Go pour les Build Tools. |
| GPU (facultatif) | Carte NVIDIA et pilote récent. Sous WSL2, **seul le pilote Windows** est nécessaire. | Carte NVIDIA et pilote récent. |
| Réseau | Accès HTTPS à : `astral.sh`, `github.com` (Python géré par uv), `pypi.org` et `files.pythonhosted.org`, `download.pytorch.org`, `go.dev` et `dl.google.com`, `static.rust-lang.org`, `index.crates.io` et `static.crates.io`, `proxy.golang.org`. | Idem, plus les sources winget et le programme d'installation de Visual Studio. |

Derrière un proxy d'entreprise, définis `HTTPS_PROXY` (et `HTTP_PROXY`) avant le lancement : uv, Go, rustup et cargo les respectent.

---

## 4. Ce que fait le script d'installation

Les deux scripts suivent les mêmes étapes et les mêmes règles. Chaque étape vérifie l'existant avant d'agir : on peut les relancer autant de fois que nécessaire (mise à jour, changement de GPU, réparation).

| # | Étape | Linux / WSL2 (`bootstrap.sh`) | Windows (`bootstrap.ps1`) |
|---|---|---|---|
| 1 | Outils système | Installe git, curl, tar, compilateur C et make via apt, dnf, pacman ou zypper, s'ils manquent. | Git via winget. |
| 2 | uv | Installateur officiel dans `~/.local/bin`. | Installateur officiel dans `%USERPROFILE%\.local\bin`. |
| 3 | Go | Garde le Go existant s'il respecte le minimum de `go.mod`. Sinon, télécharge la dernière version stable depuis go.dev, **vérifie son SHA-256** et l'installe dans `~/.local/go`. | Même logique, installation dans `%LOCALAPPDATA%\Programs\Go`. |
| 4 | Rust | rustup sans toolchain par défaut, puis installation de **la** version de `rust/rust-toolchain.toml`, en un seul téléchargement. | Build Tools MSVC (charge de travail « VCTools », requise par l'éditeur de liens de Rust), puis rustup comme sous Linux. |
| 5 | GPU | `nvidia-smi` (ou `/usr/lib/wsl/lib/nvidia-smi`) : nom, pilote, version CUDA maximale, compute capability. | Même détection. |
| 6 | Variante PyTorch | `cpu`, `cu132`, `cu130` ou `cu126` selon les règles du §5. | Mêmes règles. |
| 7 | Python | `uv python install` (3.12), `uv sync --extra <variante>`, puis `python -m ml_lab check`. Si CUDA ne fonctionne pas en mode `auto`, **repli automatique sur le CPU**. | Identique. |
| 8 | Builds | `go vet` + `go build`, `cargo build --release`. | Identique (`.exe`). |
| 9 | PATH | Bloc balisé `# >>> ml-lab >>>` ajouté une seule fois à `~/.profile`, `~/.bashrc` (et `~/.zshrc` s'il existe). | PATH utilisateur (registre). |
| 10 | Diagnostic | `scripts/doctor.py` : versions, `check`, tests Python/Go/Rust, parité. | Identique. |

### Options

| Linux / WSL2 | Windows | Effet |
|---|---|---|
| `--device auto\|cpu\|cuda` | `-Device auto\|cpu\|cuda` | `auto` (défaut) : CUDA si compatible, sinon CPU. `cuda` : échoue au lieu de se replier sur le CPU. |
| `--torch-variant cpu\|cu132\|cu130\|cu126` | `-TorchVariant …` | Impose la variante et ignore la détection. |
| `--skip-system` | — | Aucun paquet système. |
| — | `-SkipBuildTools` | N'installe pas les Build Tools (Rust ne compilera pas sans eux). |
| `--skip-python`, `--skip-go`, `--skip-rust` | `-SkipPython`, `-SkipGo`, `-SkipRust` | Installation partielle. Le diagnostic s'adapte. |
| `--skip-checks` | `-SkipChecks` | Pas de diagnostic final. |
| `--no-pin` | `-NoPin` | Ne fige pas les versions de Go et de Rust dans le dépôt. |
| `--dry-run` | `-DryRun` | Simulation : détection réelle, aucune modification. |
| — | `-WithVSCode` | Installe aussi Visual Studio Code. |

### Fichiers créés ou modifiés

| Fichier | Contenu | À versionner ? |
|---|---|---|
| `.env` | Copie de `.env.example` + `ML_LAB_DEVICE` et `ML_LAB_TORCH_EXTRA`. | Non (local) |
| `python/uv.lock` | Versions exactes de toutes les dépendances Python, pour les quatre variantes PyTorch. | **Oui** |
| `go/go.mod` | Ligne `toolchain goX.Y.Z` (version de Go utilisée). | **Oui** |
| `rust/rust-toolchain.toml` | `channel = "1.xx.y"` à la place de `"stable"`. | **Oui** |
| `python/.venv/`, `go/bin/`, `rust/target/` | Environnement et binaires. | Non |
| `.bootstrap/bootstrap-<horodatage>.log` | Journal complet du lancement (sans codes couleur). | Non |

---

## 5. CPU ou GPU : choix de la variante PyTorch

### Pourquoi plusieurs variantes

PyTorch publie un build par version de CUDA, et chaque build exige un pilote NVIDIA suffisamment récent et une génération de GPU prise en charge. Sous Linux, `pip install torch` depuis PyPI installe un build CUDA de plusieurs Go, même sans GPU. Le laboratoire déclare donc ses variantes explicitement.

La situation au moment de la rédaction :

- **PyTorch 2.15** (28 octobre 2026) ne publie plus que des builds **CUDA 13.2** (défaut) et **CUDA 13.4**. Les builds CUDA 12.6 et 13.0 s'arrêtent à **PyTorch 2.14**.
- CUDA 13 exige un GPU **Turing (sm_75) ou plus récent** et un pilote de la branche **R580 ou ultérieure**. CUDA 13.2 demande un pilote **R595 ou ultérieur**.
- Les GPU **Maxwell, Pascal et Volta** (GTX 900/1000, Titan V…) n'ont plus que le build CUDA 12.6, qui ne prend pas en charge Blackwell (RTX 50xx).

### Règle de décision

| Variante | Condition (GPU / pilote) | PyTorch installé | Exemple |
|---|---|---|---|
| `cu132` | sm_75 ou plus et pilote CUDA ≥ 13.2 | dernière version (2.15+) | RTX 4090 ou RTX 5090 avec un pilote récent |
| `cu130` | sm_75 ou plus et pilote CUDA 13.0 ou 13.1 | 2.14 | RTX 3080 avec un pilote R580 |
| `cu126` | sm_50 à sm_90 et pilote CUDA ≥ 12.6 | 2.14 | GTX 1080 (Pascal), ou RTX 3080 avec un pilote R570 |
| `cpu` | aucun GPU NVIDIA, pilote trop ancien, GPU trop ancien (sm < 5.0), ou CUDA inutilisable après installation | dernière version | portable sans carte NVIDIA |

```mermaid
flowchart TD
    A{"nvidia-smi répond ?"} -- non --> CPU["cpu"]
    A -- oui --> B{"sm_75+ et pilote CUDA ≥ 13.2 ?"}
    B -- oui --> C132["cu132 · PyTorch récent"]
    B -- non --> C{"sm_75+ et pilote CUDA ≥ 13.0 ?"}
    C -- oui --> C130["cu130 · PyTorch 2.14"]
    C -- non --> D{"sm_50 à sm_90 et pilote CUDA ≥ 12.6 ?"}
    D -- oui --> C126["cu126 · PyTorch 2.14"]
    D -- non --> CPU
    C132 --> V{"torch.cuda fonctionne ?"}
    C130 --> V
    C126 --> V
    V -- oui --> GPU["ML_LAB_DEVICE=auto : calcul sur CUDA"]
    V -- non --> CPU
```

La « version CUDA » considérée est celle qu'affiche `nvidia-smi` en en-tête (`CUDA Version: 13.0`). C'est la version **maximale** prise en charge par le pilote : aucun CUDA Toolkit n'est à installer, les bibliothèques CUDA sont fournies par les paquets PyTorch.

Avec plusieurs GPU, le premier listé par `nvidia-smi` sert à la décision.

### Comment c'est codé

`python/pyproject.toml` déclare une *extra* par variante, mutuellement exclusives, chacune reliée à l'index PyTorch correspondant :

```toml
[project.optional-dependencies]
cpu   = ["torch>=2.10", "torchvision>=0.25"]
cu132 = ["torch>=2.15", "torchvision>=0.29"]
cu130 = ["torch>=2.10,<2.15", "torchvision>=0.25"]
cu126 = ["torch>=2.10,<2.15", "torchvision>=0.25"]

[tool.uv]
environments = ["sys_platform == 'linux'", "sys_platform == 'win32'"]
conflicts = [[{ extra = "cpu" }, { extra = "cu132" }, { extra = "cu130" }, { extra = "cu126" }]]

[tool.uv.sources]
torch = [
  { index = "pytorch-cpu", extra = "cpu" },
  { index = "pytorch-cu132", extra = "cu132" },
  # …
]

[[tool.uv.index]]
name = "pytorch-cpu"
url = "https://download.pytorch.org/whl/cpu"
explicit = true   # cet index ne sert qu'à torch et torchvision
```

Un seul `uv.lock` contient les quatre résolutions. Changer de machine ou de GPU revient à choisir une autre *extra*, pas à modifier le projet.

### Matériel utilisé à l'exécution

`ML_LAB_DEVICE` (dans `.env`) pilote `ml_lab.device.resolve_device()` :

| Valeur | Comportement |
|---|---|
| `auto` | CUDA si `torch.cuda.is_available()`, sinon CPU. Valeur écrite par le bootstrap quand une variante CUDA fonctionne. |
| `cpu` | Toujours le CPU. |
| `cuda` | CUDA obligatoire : erreur explicite si indisponible, jamais de repli silencieux. |

L'option `--device` des commandes et le champ `device` d'une configuration de projet sont prioritaires sur `.env`.

### Changer de variante

```bash
./scripts/bootstrap.sh --torch-variant cu126   # relance complète, recommandée
# ou, à la main :
cd python && uv sync --extra cu126             # puis mettre ML_LAB_TORCH_EXTRA=cu126 dans .env
uv run python -m ml_lab check --device cuda
```

> ⚠️ **`uv sync` sans `--extra` désinstalle PyTorch**, car la synchronisation est exacte. Utilise `make sync` (qui lit la variante dans `.env`) ou précise toujours `--extra`. `uv run` ne retire rien : il complète seulement ce qui manque.

---

## 6. Structure du dépôt et conventions

```text
ml-lab/
├── README.md  README-FR.md     # présentation en anglais et en français
├── Makefile                      # commandes du quotidien (Linux / WSL2)
├── .env.example                  # modèle des variables locales (copié en .env)
├── .gitignore  .gitattributes    # exclusions ; fins de ligne LF/CRLF par type de fichier
├── .vscode/                      # extensions conseillées, réglages du dépôt
├── docs/
│   └── GUIDE.md                  # ce document
├── scripts/
│   ├── bootstrap.sh              # installation Linux / WSL2
│   ├── bootstrap.ps1             # installation Windows
│   ├── doctor.py                 # diagnostic (bibliothèque standard uniquement)
│   └── parity.py                 # parité Python / Go / Rust (idem)
├── python/
│   ├── pyproject.toml  uv.lock  .python-version
│   ├── src/ml_lab/
│   │   ├── __main__.py  cli.py   # python -m ml_lab <commande>
│   │   ├── check.py  device.py  errors.py  logs.py  paths.py
│   │   ├── data/                 # synthetic.py ; préparation à écrire
│   │   ├── models/               # cnn.py ; entraînement à écrire
│   │   ├── evaluation/           # à écrire
│   │   └── inference/            # linear.py : contrat, prédiction, export scikit-learn
│   └── tests/
├── go/
│   ├── go.mod
│   ├── cmd/lab-predict/main.go
│   └── internal/model/           # linear.go, run.go, linear_test.go
├── rust/
│   ├── Cargo.toml  Cargo.lock  rust-toolchain.toml
│   ├── src/                      # lib.rs (contrat), main.rs (CLI)
│   └── tests/parity.rs
├── projects/
│   ├── tabular/config.yaml
│   ├── vision/config.yaml
│   ├── timeseries/config.yaml
│   └── text/config.yaml
├── notebooks/
│   └── 00-prise-en-main.ipynb
├── contracts/
│   ├── linear-model.v1.schema.json
│   └── prediction.v1.schema.json
├── fixtures/
│   └── linear/                   # modèles, entrées, sorties attendues, cases.json
├── data/
│   ├── raw/
│   └── prepared/
└── runs/
```

| Répertoire / fichier | Contenu et rôle |
|---|---|
| `projects/<projet>/` | Configurations des expériences : source, cible, stratégie de découpage, paramètres du modèle, métrique principale et règles d'export. |
| `python/src/ml_lab/` | Code commun et point d'entrée des commandes. Les notebooks appellent ce code quand une expérience doit être reproductible. |
| `go/` et `rust/` | Deux programmes indépendants qui implémentent le même contrat de prédiction. `go.sum` est versionné dès qu'il existe (aucune dépendance externe pour l'instant). |
| `contracts/` | Schémas JSON (draft 2020-12) versionnés. Un changement incompatible crée un nouveau fichier (`v2`), jamais une modification du `v1`. |
| `fixtures/` | Petits fichiers communs aux tests des trois langages. `fixtures/linear/cases.json` liste les cas et la tolérance numérique. |
| `data/raw/<projet>/<version>/` | Copie locale des données originales, accompagnée de leur provenance (CSV, images JPEG/PNG + annotations, JSONL). |
| `data/prepared/<projet>/<dataset_id>/` | Données transformées, identifiants des partitions et manifeste (`manifest.json`). Pour les images, le manifeste peut référencer les originaux pour éviter de dupliquer les pixels. |
| `runs/<projet>/<run_id>/` | Résultats d'un essai, y compris en cas d'échec. Chaque essai a son propre dossier. |
| `scripts/` | Installation, diagnostic et parité. `doctor.py` et `parity.py` n'utilisent que la bibliothèque standard : ils tournent même si l'environnement est cassé. |
| `.env.example` | Modèle des variables locales : appareil de calcul, variante PyTorch, graine, chemins de cache, threads CPU. |
| `.bootstrap/` | Journaux d'installation (non versionnés). |

### Conventions d'identifiants

* **`<dataset_id>`** : identifiant lisible et unique du jeu préparé, par exemple `<nom>-v<n>` ou `<nom>_<YYYYMMDD>_<hash8>` (ex. `housing-v1` ou `housing_20261206_a1b2c3d4`).
* **`<run_id>`** : identifiant unique d'exécution, par exemple `run-<YYYYMMDDTHHMMSSZ>-<shortid>` (ou `run-001` en test local ou dans une fixture).
* **`model_id`** : `<projet>/<run_id>`, recopié dans chaque prédiction.
* **Noms de features et de sorties** : identifiants `[A-Za-z_][A-Za-z0-9_]*`, unité dans un champ séparé (`surface_m2` + `unit: m2`).

### Ce que Git conserve

Git conserve le code, les configurations, les fichiers de dépendances verrouillées (`uv.lock`, `Cargo.lock`, `go.sum`), les versions de toolchain (`.python-version`, `go.mod`, `rust-toolchain.toml`), les contrats et les petites fixtures. Les données volumineuses, les poids des modèles (`*.pt`, `*.onnx`, `*.joblib`), les résultats (`runs/`), `.env` et les environnements locaux sont exclus par `.gitignore`. Garde une copie hors du dépôt des données et des exécutions que tu veux pouvoir relire.

`.gitattributes` impose des fins de ligne LF pour `*.sh` et `*.py`, et CRLF pour `*.ps1`. Ainsi, un dépôt cloné sous Windows puis utilisé sous WSL2 reste exécutable.

---

## 7. Outils installés et politique de versions

| Outil | Usage | Installé par | Vérification |
|---|---|---|---|
| **Git** et un éditeur (VS Code conseillé) | Naviguer dans le projet et identifier le code utilisé pour chaque essai. | Paquet système / winget | `git --version` |
| **uv** et **Python 3.12** | Créer l'environnement Python et verrouiller les dépendances (`uv.lock`). | Installateur officiel ; Python géré par uv | `uv --version`, puis `uv run python --version` dans `python/` |
| **JupyterLab, NumPy, pandas, Matplotlib** | Explorer les données, préparer les tableaux et visualiser les résultats. | `uv sync` | `notebooks/00-prise-en-main.ipynb` |
| **scikit-learn, joblib** | Modèles classiques, sérialisation du pipeline Python. | `uv sync` | `uv run python -m ml_lab check` (régression aux coefficients connus) |
| **PyYAML, pyarrow, jsonschema** | Lire les configurations, écrire les prédictions en Parquet, valider les contrats. | `uv sync` | `check` (dépendances) |
| **pytest, ruff** | Tests ; analyse et formatage du code Python (équivalent de rustfmt et Clippy). | `uv sync` (groupe `dev`) | `uv run pytest -q`, `uv run ruff check src tests` |
| **PyTorch, torchvision** | Réseau de neurones, préparation des images. CPU par défaut, CUDA si compatible. | `uv sync --extra <variante>` | `check` (passage avant du CNN sur le matériel choisi) |
| **ONNX, ONNX Runtime** (plus tard) | Exporter le CNN et comparer ses sorties à PyTorch. | `uv sync --extra cpu --extra onnx` | — |
| **Go** | CLI d'inférence (`encoding/json`) ; `gonum` pour l'exercice d'entraînement. | Archive officielle go.dev (SHA-256 vérifié) | `go version`, puis `go test ./...` dans `go/` |
| **Rust** : rustup, Cargo, rustfmt, Clippy | CLI Rust avec `serde` et `serde_json` ; `nalgebra` pour l'exercice d'entraînement. | rustup | `rustc --version`, `cargo --version`, puis `cargo test` dans `rust/` |
| **Build Tools MSVC** (Windows) | Éditeur de liens `link.exe` et SDK Windows utilisés par Rust. | winget | `cargo build` |

### Politique de versions

Les numéros de version sont fixés à l'installation dans les fichiers du projet, et tracés dans chaque exécution (`run.json`, §9).

| Composant | Où la version est fixée | Comment monter de version |
|---|---|---|
| Python | `python/.python-version` (`3.12`) et `requires-python` | Modifier les deux, puis `uv sync --extra <variante>` |
| Bibliothèques Python | `python/uv.lock` | `uv lock --upgrade` (ou `--upgrade-package numpy`), puis tests |
| PyTorch | extra choisie + `uv.lock` | Relancer le bootstrap, ou `uv lock --upgrade-package torch` |
| Go | `go.mod` : `go 1.23.0` (minimum) + `toolchain go1.x.y` (figée) | Installer un Go plus récent, retirer la ligne `toolchain`, relancer le bootstrap |
| Rust | `rust/rust-toolchain.toml` (`channel = "1.xx.y"`) et `Cargo.lock` | Remettre `channel = "stable"` et relancer le bootstrap, ou écrire le numéro voulu |

### Le CNN de départ

Le **CNN de départ** (`ml_lab.models.cnn.SmallCNN`) reconnaît des chiffres manuscrits sur MNIST. L'entrée du modèle est un lot de tenseurs d'images normalisées `(N, 1, 28, 28)` (moyenne 0,1307, écart type 0,3081) et la sortie contient dix scores par image `(N, 10)`. La prédiction associe le score le plus élevé à un chiffre entre 0 et 9. L'architecture comprend deux blocs convolution + ReLU + max-pooling (28 → 14 → 7), puis deux couches denses (≈ 106 000 paramètres). `save_model` enregistre dans un seul fichier les poids, la configuration de l'architecture, l'ordre des classes et la normalisation. `load_model` recharge avec `weights_only=True`. Un second exercice peut utiliser un MLP sur des données tabulaires.

---

## 8. Déroulement d'une expérience

| Étape | Entrées | Sorties | Informations dans les journaux |
|---|---|---|---|
| **Préparer** | Données brutes, configuration, cible, règles de découpage et graine si utilisée. | Jeu préparé (`<dataset_id>`) et manifeste, identifiants des partitions (`train`, `val`, `test`), rapport de qualité. | Versions et nombre d'exemples, valeurs manquantes, rejets, doublons, tailles des partitions et durée. |
| **Entraîner** | Jeu préparé (`<dataset_id>`), partition `train`, configuration du modèle et graine. `val` peut guider le choix des hyperparamètres ou du meilleur checkpoint. | Pipeline `scikit-learn` ou poids PyTorch, historique d'entraînement et contrat d'entrée/sortie. | Modèle, hyperparamètres, CPU ou GPU, versions, durée. Pour le réseau, perte et métriques par époque (*epoch*). |
| **Évaluer** | Modèle enregistré, partition choisie (`val` ou `test`) et règle simple de référence (*baseline*). | Métriques, prédictions associées aux valeurs réelles, et graphiques selon le projet. | Partition, nombre d'exemples, score de référence, score du modèle, erreurs et durée. |
| **Exporter** | Modèle entraîné et contrat de données. | Coefficients JSON (`linear.v1.json`) pour la régression linéaire, ou ONNX si compatible. | Format, version du contrat, taille, empreinte SHA-256 du fichier et résultat du test de parité. |
| **Prédire** | Modèle et entrées nouvelles (JSONL ou images). | Prédiction par entrée avec son `id` et son `model_id`. | Nombre d'entrées acceptées ou rejetées, latence, code d'erreur et version du modèle. |

Les étapes peuvent être exécutées séparément. Une évaluation peut ainsi relire un modèle déjà entraîné, et plusieurs essais peuvent utiliser le même `<dataset_id>`. Pour un réentraînement, crée un nouveau `run_id` et indique le modèle précédent si tu reprends un *checkpoint* (`train --resume`).

### Règles qui évitent les résultats trompeurs

1. **Choisis le modèle sur `val`**, et garde `test` pour la mesure finale. Un score de test consulté plusieurs fois devient un score de validation.
2. **Apprends les transformations sur `train` uniquement** (normalisation, imputation, vocabulaire TF-IDF), puis applique-les aux autres partitions et aux données nouvelles. Avec scikit-learn, mets-les dans le `Pipeline` : l'export du contrat les récupère automatiquement.
3. **Compare toujours à une baseline.** Une MAE de 12 800 EUR ne veut rien dire seule. Face à 19 500 EUR pour « prédire la médiane », elle montre ce que le modèle apporte.
4. **Fixe et note la graine.** Un écart entre deux essais doit pouvoir être attribué à un changement, pas au hasard.

| Projet | Découpage | Métriques et livrables |
|---|---|---|
| **Tabulaire** | Aléatoire fixé, ou par groupe (`group_id`) si plusieurs lignes concernent la même entité. | Erreur absolue moyenne (MAE), avec prédictions et résidus. |
| **Images** | Par image indépendante, ou par groupe si plusieurs images montrent le même objet ou proviennent de la même session. | *Accuracy*, F1 macro si chaque classe compte, matrice de confusion et exemples mal classés. |
| **Séries temporelles** | Découpage chronologique. Une cible future doit être connue avant la coupure de la partition qui l'utilise. | Erreur par horizon et comparaison à une prévision de référence (naïve saisonnière). |
| **Texte** | Par document, conversation ou source si des exemples sont liés. | Précision, rappel et F1 par classe pour un exercice de classification. |

### Configuration d'un projet (extrait de `projects/tabular/config.yaml`)

```yaml
project: tabular
seed: 42
data:
  source: {kind: synthetic, generator: housing, n_samples: 2000, noise_std: 15000}
  dataset_id: tabular-v1
  target: prix_eur
  features:
    - {name: surface_m2, unit: m2, dtype: float}
    - {name: pieces, unit: count, dtype: int}
split:
  strategy: random             # random | group | time
  ratios: {train: 0.70, val: 0.15, test: 0.15}
preprocessing:                 # appris sur train uniquement
  impute: median
  scale: standard              # exporté dans le contrat linear-model.v1
model:
  kind: linear_regression
evaluation:
  primary_metric: mae
  baseline: median_train
export:
  formats: [linear-json]
```

Le projet tabulaire utilise par défaut des **données synthétiques à coefficients connus** (`ml_lab.data.synthetic.make_housing`) : `prix = 20000 + 1800 × surface_m2 + 5000 × pieces + bruit`. On vérifie ainsi la chaîne complète avant d'utiliser de vraies données : une régression correcte doit retrouver 1 800 et 5 000. Les autres configurations (`vision`, `timeseries`, `text`) donnent un exemple complet pour chaque type de problème.

### Manifeste d'un jeu préparé (`data/prepared/tabular/tabular-v1/manifest.json`)

```json
{
  "dataset_id": "tabular-v1",
  "project": "tabular",
  "created_at": "2026-12-06T16:09:58Z",
  "source": {"kind": "synthetic", "generator": "housing", "n_samples": 2000, "seed": 42},
  "config_sha256": "9f2c…",
  "splits": {"train": 1400, "val": 300, "test": 300},
  "files": {"train": "train.parquet", "val": "val.parquet", "test": "test.parquet"},
  "sha256": {"train.parquet": "1b7e…", "val.parquet": "c04a…", "test.parquet": "77d1…"},
  "quality": {"missing": 0, "duplicates": 0, "rejected": 0, "out_of_range": 0}
}
```

---

## 9. Commandes, fichiers produits et journaux

Les commandes ci-dessous définissent **l'interface du dépôt**. `predict` et `check` sont implémentées. Les quatre premières commandes existent déjà avec leurs options, mais renvoient le code 5 (« à implémenter ») tant que tu ne les as pas écrites. Les commandes Python se lancent depuis `python/`. La première produit le `<dataset_id>` (ex. `tabular-v1`), la deuxième le `<run_id>` (ex. `run-001`), réutilisés par les suivantes.

```bash
uv run python -m ml_lab prepare --config ../projects/tabular/config.yaml
uv run python -m ml_lab train --config ../projects/tabular/config.yaml --dataset tabular-v1
uv run python -m ml_lab evaluate --run ../runs/tabular/run-001 --split test
uv run python -m ml_lab export --run ../runs/tabular/run-001 --format linear-json --out ../runs/tabular/run-001/model/linear.v1.json
uv run python -m ml_lab predict --model ../runs/tabular/run-001/model/linear.v1.json --input ../fixtures/linear/input.jsonl
uv run python -m ml_lab check            # environnement, CPU/GPU (--json pour un rapport machine)
```

*(Si `--out` n'est pas précisé lors de `export`, la cible par défaut est `runs/<projet>/<run_id>/model/linear.v1.json` ou `model.onnx` selon `--format`. Pour écrire `export`, appuie-toi sur `ml_lab.inference.linear.contract_from_sklearn`, qui fait déjà la conversion.)*

```text
runs/tabular/run-001/
├── run.json
├── config.resolved.yaml
├── logs/
│   ├── prepare.jsonl            # référence ou copie du rapport de préparation
│   ├── train.jsonl
│   └── evaluate-test.jsonl
├── metrics/
│   ├── history.csv
│   └── test.json
├── model/
│   ├── pipeline.joblib
│   └── linear.v1.json
├── predictions/
│   └── test.parquet
└── plots/
    └── residuals.png
```

Dans un essai de vision, `model/` contient les poids du CNN (`weights.pt`, écrit par `ml_lab.models.cnn.save_model`), qui incluent la configuration de l'architecture, l'ordre des classes et la normalisation. Pour reprendre un entraînement, garde un *checkpoint* distinct (`checkpoint-epoch-N.pt`) avec l'état de l'optimiseur, le numéro d'époque et l'état du planificateur du taux d'apprentissage (*scheduler*) si tu en utilises un. Pour reproduire une reprise aussi fidèlement que possible, conserve également les états aléatoires (`random`, `numpy`, `torch`) et les réglages de calcul (`torch.backends.cudnn.deterministic`, nombre de threads).

### `run.json`

```json
{
  "schema_version": 1,
  "project": "tabular",
  "run_id": "run-20261206T161001Z-a1b2c3",
  "status": "succeeded",
  "started_at": "2026-12-06T16:10:01Z",
  "finished_at": "2026-12-06T16:10:05Z",
  "dataset": {"dataset_id": "tabular-v1", "manifest_sha256": "4e0d…"},
  "git": {"commit": "3f9c2e1", "dirty": false},
  "seed": 42,
  "config": "config.resolved.yaml",
  "environment": {
    "python": "3.12.13",
    "torch_extra": "cpu",
    "device": "cpu",
    "packages": {"numpy": "2.5.5", "pandas": "3.1.2", "scikit-learn": "1.9.1"}
  },
  "hardware": {"cpu": "AMD Ryzen 7 7840U", "gpu": null},
  "resumed_from": null,
  "artifacts": {
    "model": "model/pipeline.joblib",
    "export": "model/linear.v1.json",
    "metrics": ["metrics/test.json"]
  }
}
```

Le fichier contient le projet, le `run_id`, l'identifiant du jeu de données et l'empreinte de son manifeste, la révision Git et l'indication de changements locaux (`dirty`), la configuration effective, les versions des dépendances, la graine, le matériel et les heures UTC de début et de fin. Il indique aussi le statut courant (`running`, `succeeded`, `failed`) et les chemins des artefacts terminés. `ml_lab.check.run_checks()` fournit déjà les versions et le matériel à recopier.

### Journaux, flux standard et erreurs

- **`logs/*.jsonl`** : un événement JSON par ligne. Champs communs : horodatage UTC (`ts`), niveau (`INFO`, `WARN`, `ERROR`), étape (`step`), événement (`event`). S'y ajoutent, si pertinent, la durée ou l'erreur. `ml_lab.logs.log_event` produit ce format, et Go et Rust écrivent exactement les mêmes champs, dans le même ordre.
- **`metrics/`** : les résultats à comparer, avec la partition, l'unité, le nombre d'exemples et la valeur de référence. L'historique par époque est surtout utile pour les réseaux de neurones.
- **Flux standard** : les CLI de prédiction écrivent les résultats JSONL sur `stdout` et la progression et les erreurs sur `stderr`. Tu peux ainsi rediriger ou comparer facilement les sorties (`… > predictions.jsonl 2> predict.log.jsonl`).
- **Erreurs fatales** (fichier introuvable, schéma invalide, champ requis manquant) : code de sortie non nul, erreur journalisée, étape marquée en échec.
- **Mode tolérant** (`--on-error skip`) : un événement `input_rejected` par ligne rejetée, sans corrompre les prédictions valides.
- **Interruption brutale** : une étape peut rester à l'état `running`. Vérifie l'état avant de réutiliser des fichiers, et publie les artefacts finaux de manière atomique (écriture dans un fichier temporaire, puis renommage).

Exemple d'événement :

```json
{"ts":"2026-12-06T16:10:05Z","level":"INFO","run_id":"run-001","step":"evaluate","event":"evaluation_complete","split":"test","samples":200,"mae":12800,"baseline_mae":19500,"unit":"EUR","duration_ms":72}
```

### Codes de sortie (communs aux trois langages et aux scripts)

| Code | Sens |
|---|---|
| 0 | Succès, y compris en `--on-error skip` avec des lignes rejetées |
| 1 | Erreur interne inattendue, ou vérification échouée (`check`, `doctor`, `parity`) |
| 2 | Arguments invalides (convention d'argparse, du paquet `flag` de Go et de clap) |
| 3 | Modèle introuvable, illisible ou non conforme au contrat |
| 4 | Entrées introuvables, ou ligne invalide en mode `--on-error fail` |
| 5 | Étape du pipeline pas encore implémentée |

### Événements émis par `predict`

| `event` | Niveau | Champs |
|---|---|---|
| `model_invalid` | ERROR | `model`, `message` |
| `input_unreadable` | ERROR | `input`, `message` |
| `input_rejected` | WARN (skip) / ERROR (fail) | `line`, `id`, `code`, `message` |
| `predict_failed` | ERROR | `model_id`, `accepted`, `rejected`, `duration_ms` |
| `predict_complete` | INFO | `model_id`, `accepted`, `rejected`, `duration_ms` |

---

## 10. Contrat commun Python, Go et Rust

Pour la première régression, le pipeline Python reste la référence pour reproduire les essais, et un fichier de coefficients est exporté pour les autres langages. Le contrat associe chaque entrée à un nom (et à une unité optionnelle) et fixe l'ordre des sorties.

### Fichiers

| Fichier | Rôle |
|---|---|
| `contracts/linear-model.v1.schema.json` | **Le schéma** (JSON Schema 2020-12) : structure autorisée, types, champs requis. |
| `contracts/prediction.v1.schema.json` | Schéma d'une ligne de prédiction. |
| `fixtures/linear/model.json` | **Un exemple de modèle** conforme au schéma (le document d'origine confondait les deux). |

### Modèle (`fixtures/linear/model.json`)

```json
{
  "schema_version": 1,
  "model_id": "tabular/run-001",
  "kind": "linear_regression",
  "features": [
    {"name": "surface_m2", "unit": "m2"},
    {"name": "pieces", "unit": "count"}
  ],
  "outputs": [
    {"name": "prix_eur", "unit": "EUR", "intercept": 20000, "weights": [1800, 5000]}
  ]
}
```

Formule : `prix_eur = intercept + Σ weights[i] × x[i]`, soit `20000 + 1800 × 70 + 5000 × 3 = 161000` pour 70 m² et 3 pièces.

### Règle sur les transformations : le bloc `preprocessing`

Si le modèle a été entraîné avec une mise à l'échelle (`StandardScaler`), l'export **intègre ses paramètres**, et les CLI appliquent la formule sur les features brutes. Le document d'origine posait cette règle sans prévoir de champ pour la porter. Le contrat v1 le définit :

```json
"preprocessing": {
  "type": "standard_scaler",
  "mean":  [80, 3.5],
  "scale": [25, 1.2]
}
```

Formule : `x'[i] = (x[i] - mean[i]) / scale[i]`, puis le produit scalaire avec `weights`. Valeurs possibles de `type` : `none` (ou bloc absent) et `standard_scaler`. `fixtures/linear/model-scaled.json` est l'équivalent exact de `model.json` après standardisation (`w' = w × scale`, `b' = b + Σ w × mean`). Les tests vérifient que les deux donnent les mêmes prédictions.

L'autre option (fichier d'entrée déjà prétraité) reste possible, mais le contrat doit alors le dire explicitement. Mieux vaut un nouveau `kind` ou un champ dédié en v2 qu'une convention implicite.

### Règles vérifiées par les chargeurs, hors schéma

JSON Schema ne sait pas comparer deux longueurs. Les trois chargeurs vérifient donc aussi :

1. chaque `outputs[].weights` contient autant de valeurs que `features` ;
2. `preprocessing.mean` et `preprocessing.scale` aussi, et `scale` est strictement positif ;
3. les noms de features sont uniques, ceux des sorties aussi ;
4. tous les nombres sont finis (pas de `NaN` ni de débordement).

`fixtures/linear/model-bad-weights.json` est valide pour le schéma mais refusé par les chargeurs : le test `test_length_rule_is_outside_the_schema` le démontre.

### Entrée et sortie JSONL

Entrée (`fixtures/linear/input.jsonl`), puis sortie attendue (`fixtures/linear/expected.jsonl`) :

```json
{"id":"logement-001","features":{"surface_m2":70,"pieces":3}}
```

```json
{"id":"logement-001","model_id":"tabular/run-001","prediction":{"prix_eur":161000}}
```

Les nombres se comparent **en valeur, avec une tolérance, jamais comme du texte** : Go écrit `161000`, Python et Rust écrivent `161000.0`. Un `diff` textuel des sorties signalerait donc de faux écarts.

### Validation des entrées

Les trois implémentations appliquent les mêmes contrôles, dans le même ordre, et signalent le premier défaut trouvé avec un code stable :

| Ordre | Code | Cause |
|---|---|---|
| 1 | `invalid_json` | Ligne qui n'est pas du JSON UTF-8 valide, avec `NaN`/`Infinity`, ou avec un nombre qui déborde d'un double (`1e400`) |
| 2 | `invalid_record` | JSON valide mais pas un objet (ex. un tableau) |
| 3 | `missing_id` | `id` absent, vide ou non textuel |
| 4 | `missing_features` | `features` absent ou non objet |
| 5 | `missing_feature` | Une feature du modèle manque (contrôle dans l'ordre du modèle) |
| 6 | `invalid_value` | Valeur non numérique : texte, booléen, `null`, objet, tableau |
| 7 | `unknown_feature` | Clé inconnue du modèle (la première par ordre alphabétique est signalée) |
| 8 | `non_finite_prediction` | Le calcul produit `inf` ou `NaN` (ex. `1e308 × 1800`) |

Les lignes vides ou faites d'espaces sont ignorées. Les lignes sont numérotées à partir de 1, lignes vides comprises. Un BOM UTF-8 en début de fichier et les fins de ligne CRLF (fichiers Windows) sont acceptés.

### Les deux modes

| Mode | Comportement | Code |
|---|---|---|
| `--on-error fail` (défaut) | **Tout ou rien** : à la première ligne invalide, rien n'est écrit sur `stdout`. On évite ainsi un fichier partiel pris pour un résultat complet. | 4 |
| `--on-error skip` | Les lignes valides sont écrites au fil de l'eau ; chaque rejet produit un événement `input_rejected` sur `stderr`. | 0 |

### Les trois CLI acceptent les mêmes options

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
| `--on-error` | `fail` ou `skip` | `fail` |
| `--version`, `--help` | — | — |

### Pièges de portabilité déjà traités

| Piège | Langage | Traitement |
|---|---|---|
| `True` est un `int` : un booléen passerait pour 1 | Python | Contrôle explicite `type(v) is float` |
| `json.loads` accepte `NaN` et transforme `1e400` en `inf` | Python | `parse_constant` et `parse_float` stricts, comme Go et Rust |
| Le compilateur peut fusionner `w*x + acc` en une seule instruction FMA (arm64…) et changer le dernier bit | Go | Conversion explicite `float64(w * x)`, qui impose l'arrondi |
| Ordre des clés de `stdout` différent (map Go et Rust triées) | Go, Rust | Comparaison par contenu, pas par texte |
| BOM UTF-8 et CRLF des fichiers créés sous Windows | tous | Retirés à la lecture |
| Sous Windows, Python écrit `\r\n` et dans l'encodage de la console | Python | `stdout` reconfiguré en UTF-8 avec des fins de ligne `\n` |

### Évolutions prévues

Pour une régression multi-horizon, ajoute une entrée dans `outputs` pour chaque horizon, avec ses propres coefficients (`contract_from_sklearn` le gère déjà, voir `test_multi_output_export`). Pour un réseau de neurones entraîné en Python, teste ONNX une fois le modèle CPU validé, en comparant la sortie exportée à celle de PyTorch. Conserve la forme attendue du tenseur, le prétraitement des entrées et les noms de classes dans le contrat ou dans les métadonnées associées au modèle exporté.

---

## 11. Tests et parité

| Test | Vérification | Où |
|---|---|---|
| **Données** | Détecter les champs absents, les unités incohérentes et les doublons. Vérifier qu'un exemple ou un groupe (`group_id`) ne se retrouve pas dans deux partitions. | À écrire avec `prepare` |
| **Transformations** | Comparer la préparation d'un exemple à l'entraînement et à la prédiction (absence de fuite de données, *data leakage*). Pour les séries temporelles, vérifier les limites horaires et les trous entre observations. | À écrire ; l'export du scaler est déjà testé (`test_export.py`) |
| **Cycle complet** | Sur une petite fixture : préparer, entraîner, sauvegarder, recharger, évaluer et prédire. Vérifier la présence des artefacts et la forme des sorties. | Amorcé dans `check` et le notebook ; à écrire avec le pipeline |
| **Contrats** | Fixtures et exports conformes aux schémas ; règles hors schéma refusées par le chargeur. | `test_contracts.py` |
| **Parité Python, Go et Rust** | Mêmes fixtures dans les trois langages : sorties numériques comparées avec une tolérance explicite, rejet des entrées invalides ou manquantes avec le même code et le même numéro de ligne. | `test_linear_predict.py`, `linear_test.go`, `tests/parity.rs`, `scripts/parity.py` |
| **Réseau de neurones** | Forme des tenseurs d'entrée et de sortie, entraînement court sur CPU, rechargement des poids et cohérence des prédictions avant et après sauvegarde. CPU contre GPU si CUDA est disponible. | `test_cnn.py` |
| **Interface** | Codes de sortie, séparation `stdout`/`stderr`, commandes encore à écrire. | `test_cli.py` |

### Les cas partagés

`fixtures/linear/cases.json` décrit 7 cas, joués à l'identique par pytest, `go test`, `cargo test` et `scripts/parity.py` : modèle brut, modèle standardisé, entrées invalides en mode `skip` (13 rejets attendus, chacun avec sa ligne et son code), entrées invalides en mode `fail`, modèle incohérent, modèle absent, entrée absente.

**Tolérance** : `|a - b| ≤ max(1e-9 × max(|a|, |b|), 1e-6)`. La partie relative couvre les grandes valeurs, la partie absolue les valeurs proches de zéro. Le document d'origine proposait `1e-6` ou `1e-9` selon le type : les deux sont désormais combinées dans `cases.json`, au même endroit pour les trois langages.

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

`parity.py -v` détaille les écarts ; `--langs go,rust` restreint la comparaison ; `--no-build` réutilise les binaires.

### Une première version du labo est opérationnelle quand tu peux :

1. ☐ **Entraîner et évaluer une régression** avec traçabilité complète (`run.json`, métriques, journaux) — commandes `prepare`, `train`, `evaluate`, `export` à écrire.
2. ☐ **Entraîner et recharger le CNN** sur CPU — architecture, sauvegarde et rechargement prêts ; boucle d'entraînement MNIST à écrire.
3. ☑ **Lancer la même prédiction linéaire depuis Python, Go et Rust** sur les mêmes fixtures en validant la parité — fait.

---

## 12. Commandes du quotidien

| Action | Linux / WSL2 | Windows (PowerShell, depuis la racine) |
|---|---|---|
| Aide | `make help` | — |
| Installer ou réparer | `make bootstrap` | `powershell -ExecutionPolicy Bypass -File .\scripts\bootstrap.ps1` |
| Resynchroniser Python | `make sync` | `cd python; uv sync --extra cpu` (ta variante) |
| Vérifier l'environnement | `make check` | `cd python; uv run python -m ml_lab check` |
| Tous les tests + parité | `make test` | `cd python; uv run pytest -q; cd ..\go; go test ./...; cd ..\rust; cargo test; cd ..\python; uv run python ..\scripts\parity.py` |
| Parité seule | `make parity` | `cd python; uv run python ..\scripts\parity.py` |
| Diagnostic complet | `make doctor` | `cd python; uv run python ..\scripts\doctor.py` |
| Analyse statique | `make lint` | `cd python; uv run ruff check src tests` ; `go vet ./...` ; `cargo clippy --all-targets` |
| Formatage | `make fmt` | `uv run ruff format src tests` ; `gofmt -w .` ; `cargo fmt` |
| Notebooks | `make jupyter` | `cd python; uv run jupyter lab --notebook-dir=..\notebooks` |
| Nettoyer les builds | `make clean` | `Remove-Item -Recurse go\bin, rust\target` |

**VS Code** : ouvre la racine du dépôt, accepte les extensions proposées (`.vscode/extensions.json`), puis choisis l'interpréteur `python/.venv` (*Python: Select Interpreter*). Les tests pytest apparaissent dans l'onglet Tests.

---

## 13. Dépannage

| Symptôme | Cause probable | Solution |
|---|---|---|
| `uv: command not found` (ou `go`, `cargo`) après l'installation | Le terminal a été ouvert avant la mise à jour du PATH. | `source ~/.profile`, ou ouvre un nouveau terminal. Sous Windows, ouvre une nouvelle fenêtre PowerShell. |
| « L'exécution de scripts est désactivée sur ce système » | Politique d'exécution PowerShell. | `powershell -ExecutionPolicy Bypass -File .\scripts\bootstrap.ps1` |
| `linker 'link.exe' not found` (Rust, Windows) | Build Tools MSVC absents ou incomplets. | Relance sans `-SkipBuildTools`, ou ajoute « Développement Desktop en C++ » dans Visual Studio Installer. |
| `check` : « CUDA demandé mais indisponible » | Pilote absent, trop ancien ou non chargé, ou variante CPU installée. | `nvidia-smi` doit répondre ; mets à jour le pilote puis relance le bootstrap. |
| `no kernel image is available for execution on the device` | Build PyTorch qui ne contient pas le code de ton GPU (ex. Blackwell avec `cu126`, Pascal avec `cu130`). | Laisse le bootstrap choisir (`--device auto`) ou impose la bonne variante (§5). |
| GPU non vu sous WSL2 | Pilote Linux installé dans WSL, ou pilote Windows trop ancien. | N'installe **aucun** pilote NVIDIA dans WSL. Mets à jour le pilote Windows, puis `wsl --update`. `/usr/lib/wsl/lib/nvidia-smi` doit répondre. |
| PyTorch a disparu après `uv sync` | `uv sync` sans `--extra` retire ce qui n'est pas demandé. | `make sync`, ou `uv sync --extra <variante>`. |
| Installation lente sous WSL2 | Dépôt sur `/mnt/c/…` (disque Windows). | Clone le dépôt dans `~` (système de fichiers Linux). |
| Erreurs de chemin trop long (Windows) | Limite historique de 260 caractères. | Place le dépôt près de la racine (`C:\dev\ml-lab`), ou active `LongPathsEnabled` (stratégie de groupe ou registre, droits administrateur). |
| Lenteur ou fichiers verrouillés dans OneDrive | Synchronisation de `.venv` et `rust/target`. | Sors le dépôt de OneDrive. |
| `go: downloading go1.x.y` à chaque commande | La ligne `toolchain` de `go.mod` est plus récente que ton Go. | Relance le bootstrap (il installe un Go à jour), ou ajuste la ligne `toolchain`. |
| Téléchargement d'une toolchain Rust au premier bootstrap alors que Rust était déjà installé | Le dépôt fige la version exacte (`1.xx.y`), distincte de ta toolchain `stable`. | Normal, une seule fois. `--no-pin` pour garder `stable`. |
| `parity.py` signale un écart après une modification | Règle de validation ou calcul modifié dans un seul langage. | `parity.py -v` pour le détail ; corrige les trois implémentations, ou les fixtures si la règle change volontairement. |
| Espace disque insuffisant | Variante CUDA (≈ 6 Go d'environnement Python) plus le cache uv. | `uv cache prune`, ou libère de l'espace ; la variante CPU est bien plus légère. |
| Proxy d'entreprise | Téléchargements bloqués. | Définis `HTTPS_PROXY` et `HTTP_PROXY`, et ajoute le certificat de l'entreprise au magasin système. |

Le journal complet de chaque lancement se trouve dans `.bootstrap/`. Joins-le à toute demande d'aide.

---

## 14. Feuille de route

| Étape | Objectif | Point de départ dans le dépôt |
|---|---|---|
| 0 ✅ | Installation reproductible, choix CPU/GPU, parité d'inférence Python/Go/Rust | Livré |
| 1 | `prepare` tabulaire : synthétique puis CSV, contrôles qualité, découpage, `manifest.json` | `projects/tabular/config.yaml`, `ml_lab.data.synthetic` |
| 2 | `train` + `evaluate` : pipeline scikit-learn, MAE contre la baseline, `run.json`, résidus | `ml_lab.cli`, `ml_lab.logs`, `ml_lab.check.run_checks` (versions, matériel) |
| 3 | `export` : `linear.v1.json` + parité automatique sur les prédictions de test | `contract_from_sklearn`, `scripts/parity.py` |
| 4 | CNN MNIST : boucle d'entraînement, checkpoints, reprise, matrice de confusion | `ml_lab.models.cnn`, `projects/vision/config.yaml` |
| 5 | Profil GPU : même entraînement sur CUDA, comparaison des durées et des métriques | `ML_LAB_DEVICE`, `test_cuda_forward_matches_cpu` |
| 6 | ONNX : export du CNN, comparaison PyTorch / ONNX Runtime | extra `onnx` |
| 7 | **Parité d'entraînement** : moindres carrés en Go (`gonum`) et en Rust (`nalgebra`) sur le jeu préparé, coefficients comparés à scikit-learn | jeu `tabular-v1` en Parquet ou CSV |
| 8 | Projets séries temporelles et texte | `projects/timeseries`, `projects/text` |
| 9 | Intégration continue : `make test` sous Linux et Windows à chaque commit | scripts existants |

---

## 15. Références

- Gestion des dépendances et environnements Python : [Synchronisation des projets uv](https://docs.astral.sh/uv/concepts/projects/sync/) · [uv et PyTorch (index, extras, conflits)](https://docs.astral.sh/uv/guides/integration/pytorch/)
- PyTorch : [Installation CPU ou GPU](https://pytorch.org/get-started/locally/) · [Notes de version 2.15 (variantes CUDA)](https://github.com/pytorch/pytorch/releases/tag/v2.15.0) · [Sauvegarde et chargement](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)
- Persistance des modèles : [Documentation scikit-learn](https://scikit-learn.org/stable/model_persistence.html)
- Go : [Téléchargements officiels](https://go.dev/dl/) · [Écrire un test](https://go.dev/doc/tutorial/add-a-test)
- Rust : [Fichier rust-toolchain.toml](https://rust-lang.github.io/rustup/overrides.html) · [Tests avec Cargo](https://doc.rust-lang.org/cargo/commands/cargo-test.html)
- Windows : [Identifiants des composants Build Tools](https://learn.microsoft.com/visualstudio/install/workload-component-id-vs-build-tools)
- GPU sous WSL2 : [Guide CUDA sur WSL (NVIDIA)](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)
- Contrats : [JSON Schema 2020-12](https://json-schema.org/draft/2020-12)
