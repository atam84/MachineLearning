# ml-lab — a personal Machine Learning & Deep Learning lab

**English** · [Français](README-FR.md)

A local lab to prepare data, train, evaluate and export models in **Python**, then serve the same models from **Go** and **Rust** through a shared, versioned contract. Parity tests check that all three languages give the same answers.

One script installs everything on **Linux, WSL2 or Windows**. It uses **CPU by default** and switches to **CUDA automatically** when a compatible NVIDIA GPU is detected.

---

## Contents

1. [What you get](#1-what-you-get)
2. [Requirements](#2-requirements)
3. [Quick start](#3-quick-start)
4. [What the setup script does](#4-what-the-setup-script-does)
5. [CPU or GPU](#5-cpu-or-gpu)
6. [Using the lab](#6-using-the-lab)
7. [Everyday commands](#7-everyday-commands)
8. [Repository layout](#8-repository-layout)
9. [Shared contract (Python, Go, Rust)](#9-shared-contract-python-go-rust)
10. [Tests and parity](#10-tests-and-parity)
11. [Version policy](#11-version-policy)
12. [Troubleshooting](#12-troubleshooting)
13. [Roadmap](#13-roadmap)
14. [Further reading](#14-further-reading)

---

## 1. What you get

| Language | Role | In this repository |
|---|---|---|
| **Python** | Data preparation, ML and DL training, evaluation, reference predictions | `python -m ml_lab` CLI. `predict` and `check` work; `prepare`, `train`, `evaluate`, `export` have a fixed interface and are left for you to write. Includes a small CNN, a scikit-learn → contract exporter and a synthetic dataset. |
| **Go** | Load an exported linear model and predict from a CLI | Complete `lab-predict` CLI, tested on the shared fixtures |
| **Rust** | Same model, same CLI options, same outputs | Complete `lab-predict` CLI, tested on the shared fixtures |

### Capabilities

- **One-command setup** on Linux (Debian/Ubuntu, Fedora/RHEL, Arch, openSUSE), WSL2 and Windows 10/11. You can re-run it safely, and `--dry-run` shows what it would do without changing anything.
- **Automatic CPU/GPU selection**: the script detects the NVIDIA driver and GPU generation, picks the matching PyTorch build, tests CUDA for real, and falls back to CPU if CUDA does not work.
- **Reproducible environments**: Python 3.12 with locked dependencies (`uv.lock`), and Go and Rust versions pinned in the repository at first install.
- **Shared model contract** (`linear-model.v1`): a JSON Schema plus exported coefficients, with optional `StandardScaler` parameters, read the same way by Python, Go and Rust.
- **Cross-language parity check**: 7 shared test cases, 21 checks, numeric tolerance, identical error codes and line numbers for rejected inputs.
- **Strict, predictable CLIs**: JSONL results on `stdout`, JSONL logs on `stderr`, documented exit codes, all-or-nothing or skip-invalid modes.
- **Deep learning starter**: a small MNIST CNN with save/reload (weights, architecture, class order and normalization in one file), and device selection through `ML_LAB_DEVICE`.
- **Synthetic tabular data with known coefficients**, so you can check the whole chain before using real data.
- **Diagnostics**: `scripts/doctor.py` reports tools, Python environment, GPU, tests and parity in one table.
- **Example configurations** for four project types: tabular, vision, time series, text.
- **Starter notebook** that walks through data → model → evaluation → contract export → prediction.

### Status

| Ready | Left for you to write |
|---|---|
| Setup scripts, CPU/GPU selection, diagnostics | `prepare`, `train`, `evaluate`, `export` (interface and exit codes already set) |
| Linear prediction in Python, Go and Rust + parity (21/21) | MNIST CNN training loop |
| scikit-learn → contract export, CNN, synthetic data, notebook | Time-series and text projects (configs provided, data needed) |

---

## 2. Requirements

| | Linux / WSL2 | Windows |
|---|---|---|
| **OS** | Debian/Ubuntu, Fedora/RHEL, Arch or openSUSE; x86_64 or arm64. WSL2 on Windows 10/11. | Windows 10 22H2 or Windows 11; x64 or ARM64 |
| **Base tools** | `bash`; `sudo` only if git, curl or a C compiler is missing | `winget` ("App Installer" from the Microsoft Store); Windows PowerShell 5.1 (built in) or PowerShell 7 |
| **Admin rights** | Only for missing system packages. uv, Go and Rust install into your home directory. | Only for Git and the MSVC Build Tools (UAC prompt). uv, Go and Rust install into your profile. |
| **Disk space** (rough) | ~6 GB on CPU, ~14 GB with CUDA (uv cache included) | Same, plus 5–8 GB for the Build Tools |
| **GPU** (optional) | NVIDIA card and a recent driver. On WSL2, install **only the Windows driver**. | NVIDIA card and a recent driver |
| **Network** | HTTPS access to `astral.sh`, `github.com`, `pypi.org`, `files.pythonhosted.org`, `download.pytorch.org`, `go.dev`, `dl.google.com`, `static.rust-lang.org`, `index.crates.io`, `static.crates.io`, `proxy.golang.org` | Same, plus the winget sources and the Visual Studio installer |

Behind a corporate proxy, set `HTTPS_PROXY` (and `HTTP_PROXY`) before running the script. uv, Go, rustup and cargo all honour them.

---

## 3. Quick start

### Linux and WSL2

```bash
git clone <repository-url> ml-lab   # or unzip the archive
cd ml-lab
./scripts/bootstrap.sh              # add --dry-run to preview
```

On WSL2, keep the repository on the Linux file system (for example `~/ml-lab`), not under `/mnt/c/…`, which is much slower.

### Windows 10 / 11

```powershell
cd C:\dev\ml-lab
powershell -ExecutionPolicy Bypass -File .\scripts\bootstrap.ps1
```

`-ExecutionPolicy Bypass` applies to this run only; it does not change the machine's policy. Keep the repository near the drive root and outside OneDrive.

### Expected result

The script ends with a full diagnostic. Real output from a machine without a GPU:

```text
Diagnostic ml-lab — /home/me/ml-lab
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

> Tool messages and logs are in French; the commands and file formats are language-neutral.

### First steps

```bash
source ~/.profile                   # Linux: or open a new terminal so PATH is up to date
cd python
uv run python -m ml_lab check       # Python environment, CPU/GPU
uv run jupyter lab                  # open notebooks/00-prise-en-main.ipynb
```

After the first run, **commit** `python/uv.lock`, `go/go.mod` and `rust/rust-toolchain.toml`: they hold the versions that were just installed.

---

## 4. What the setup script does

Both scripts follow the same steps and rules. Each step checks what is already there before acting.

| # | Step | Linux / WSL2 (`bootstrap.sh`) | Windows (`bootstrap.ps1`) |
|---|---|---|---|
| 1 | System tools | Installs git, curl, tar, a C compiler and make through apt, dnf, pacman or zypper, if missing | Git through winget |
| 2 | uv | Official installer into `~/.local/bin` | Official installer into `%USERPROFILE%\.local\bin` |
| 3 | Go | Keeps an existing Go that meets the `go.mod` minimum. Otherwise downloads the latest stable release from go.dev, **verifies its SHA-256** and installs it into `~/.local/go`. | Same logic, installed into `%LOCALAPPDATA%\Programs\Go` |
| 4 | Rust | rustup with no default toolchain, then installs **the** version from `rust/rust-toolchain.toml` (one download only) | MSVC Build Tools ("VCTools" workload, needed by Rust's linker), then rustup |
| 5 | GPU detection | `nvidia-smi` (or `/usr/lib/wsl/lib/nvidia-smi`): name, driver, maximum CUDA version, compute capability | Same |
| 6 | PyTorch variant | `cpu`, `cu132`, `cu130` or `cu126` (see [section 5](#5-cpu-or-gpu)) | Same rules |
| 7 | Python environment | `uv python install` (3.12), `uv sync --extra <variant>`, then `python -m ml_lab check`. In `auto` mode, falls back to CPU if CUDA does not work. | Same |
| 8 | Builds | `go vet` + `go build`, `cargo build --release` | Same (`.exe`) |
| 9 | PATH | Adds a marked block (`# >>> ml-lab >>>`) once to `~/.profile`, `~/.bashrc` and `~/.zshrc` if present | User PATH (registry) |
| 10 | Diagnostic | `scripts/doctor.py`: versions, `check`, Python/Go/Rust tests, parity | Same |

### Options

| Linux / WSL2 | Windows | Effect |
|---|---|---|
| `--device auto\|cpu\|cuda` | `-Device auto\|cpu\|cuda` | `auto` (default): CUDA if compatible, otherwise CPU. `cuda`: fail instead of falling back to CPU. |
| `--torch-variant cpu\|cu132\|cu130\|cu126` | `-TorchVariant …` | Force a variant and skip detection |
| `--skip-system` | — | Install no system packages |
| — | `-SkipBuildTools` | Do not install the Build Tools (Rust will not link without them) |
| `--skip-python`, `--skip-go`, `--skip-rust` | `-SkipPython`, `-SkipGo`, `-SkipRust` | Partial install; the diagnostic adapts |
| `--skip-checks` | `-SkipChecks` | No final diagnostic |
| `--no-pin` | `-NoPin` | Do not pin the Go and Rust versions in the repository |
| `--dry-run` | `-DryRun` | Real detection, no changes |
| — | `-WithVSCode` | Also install Visual Studio Code |

### Files created or changed

| File | Content | Commit it? |
|---|---|---|
| `.env` | Copy of `.env.example` plus `ML_LAB_DEVICE` and `ML_LAB_TORCH_EXTRA` | No (local) |
| `python/uv.lock` | Exact versions of every Python dependency, for all four PyTorch variants | **Yes** |
| `go/go.mod` | A `toolchain goX.Y.Z` line | **Yes** |
| `rust/rust-toolchain.toml` | `channel = "1.xx.y"` instead of `"stable"` | **Yes** |
| `python/.venv/`, `go/bin/`, `rust/target/` | Environment and binaries | No |
| `.bootstrap/bootstrap-<timestamp>.log` | Full log of the run, without colour codes | No |

---

## 5. CPU or GPU

PyTorch ships one build per CUDA version. Each build needs a recent enough NVIDIA driver and a supported GPU generation. As of December 2026:

- **PyTorch 2.15** (28 October 2026) only ships **CUDA 13.2** and **CUDA 13.4** builds. CUDA 12.6 and 13.0 builds stop at **PyTorch 2.14**.
- CUDA 13 requires a **Turing (sm_75) or newer** GPU and an **R580+** driver. CUDA 13.2 requires an **R595+** driver.
- **Maxwell, Pascal and Volta** GPUs (GTX 900/1000, Titan V…) only have the CUDA 12.6 build, which does not cover Blackwell (RTX 50xx).

| Variant | GPU / driver condition | PyTorch | Example |
|---|---|---|---|
| `cu132` | sm_75+ and driver CUDA ≥ 13.2 | latest (2.15+) | RTX 4090 or RTX 5090 with a recent driver |
| `cu130` | sm_75+ and driver CUDA 13.0–13.1 | 2.14 | RTX 3080 with an R580 driver |
| `cu126` | sm_50 to sm_90 and driver CUDA ≥ 12.6 | 2.14 | GTX 1080, or RTX 3080 with an R570 driver |
| `cpu` | No NVIDIA GPU, driver or GPU too old, or CUDA not working after install | latest | Laptop without an NVIDIA card |

The "CUDA version" is the one shown in the `nvidia-smi` header: the **maximum** version the driver supports. You do not need to install the CUDA Toolkit, because the PyTorch packages ship the CUDA libraries. With several GPUs, the first one listed is used for the decision.

`python/pyproject.toml` declares one mutually exclusive *extra* per variant, each tied to its PyTorch index. A single `uv.lock` holds all four resolutions, so changing machine or GPU means picking another extra, not editing the project.

### Device at runtime

`ML_LAB_DEVICE` in `.env` drives `ml_lab.device.resolve_device()`:

| Value | Behaviour |
|---|---|
| `auto` | CUDA if `torch.cuda.is_available()`, otherwise CPU. Written by the setup script when a CUDA variant works. |
| `cpu` | Always CPU |
| `cuda` | CUDA required: a clear error if unavailable, never a silent fallback |

The `--device` option of the commands and the `device` field of a project config take precedence over `.env`.

### Switching variant

```bash
./scripts/bootstrap.sh --torch-variant cu126      # full re-run (recommended)
# or by hand:
cd python && uv sync --extra cu126                # then set ML_LAB_TORCH_EXTRA=cu126 in .env
uv run python -m ml_lab check --device cuda
```

> ⚠️ **`uv sync` without `--extra` uninstalls PyTorch**, because sync is exact. Use `make sync` (it reads the variant from `.env`) or always pass `--extra`. `uv run` never removes packages.

---

## 6. Using the lab

### Check the environment

```bash
cd python
uv run python -m ml_lab check          # human-readable
uv run python -m ml_lab check --json   # machine-readable report (versions, device, GPU)
```

Each check runs a real computation, not just an import:

- a regression that must recover known coefficients;
- a scikit-learn pipeline exported to the contract that must give the same prediction;
- a Matplotlib render;
- a CNN forward pass on the selected device.

### Predict with the same model in three languages

```bash
# from python/
uv run python -m ml_lab predict --model ../fixtures/linear/model.json --input ../fixtures/linear/input.jsonl
# from go/
go run ./cmd/lab-predict --model ../fixtures/linear/model.json --input ../fixtures/linear/input.jsonl
# from rust/
cargo run -- --model ../fixtures/linear/model.json --input ../fixtures/linear/input.jsonl
```

| Option | Value | Default |
|---|---|---|
| `--model` | `linear-model.v1` file | required |
| `--input` | JSONL file, or `-` for stdin | `-` |
| `--on-error` | `fail` (all or nothing, exit code 4) or `skip` (drop invalid lines, exit code 0) | `fail` |
| `--version`, `--help` | — | — |

Results go to `stdout` and logs to `stderr`, so you can redirect them separately:

```bash
uv run python -m ml_lab predict --model m.json --input in.jsonl --on-error skip > predictions.jsonl 2> predict.log.jsonl
```

### Export a scikit-learn model to the contract

```python
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ml_lab.data.synthetic import make_housing
from ml_lab.inference.linear import contract_from_sklearn

df = make_housing(n=1000, seed=0)            # price = 20000 + 1800·surface + 5000·rooms + noise
pipe = make_pipeline(StandardScaler(), LinearRegression()).fit(df[["surface_m2", "pieces"]], df["prix_eur"])
doc = contract_from_sklearn(pipe, ["surface_m2", "pieces"], ["prix_eur"], "tabular/run-001",
                            feature_units=["m2", "count"], output_units=["EUR"])
# json.dump(doc, …) -> a file the Go and Rust CLIs can read as-is
```

This works with `LinearRegression`, `Ridge` and `Lasso`, alone or behind a `StandardScaler`, with one or more outputs (for example, one per forecast horizon).

### Deep learning

```python
import torch
from ml_lab.device import resolve_device
from ml_lab.models.cnn import SmallCNN, save_model, load_model

device = resolve_device()                  # follows ML_LAB_DEVICE: CUDA if available, otherwise CPU
model = SmallCNN().to(device)              # input (N, 1, 28, 28) -> output (N, 10)
save_model(model, "weights.pt")            # weights + architecture + class order + normalization
model = load_model("weights.pt")           # safe reload (weights_only=True)
```

### Notebook and project configs

- `notebooks/00-prise-en-main.ipynb` walks through a full cycle on synthetic data: data, train/validation split, model compared with a median baseline, contract export, prediction, then a CNN on the selected device.
- `projects/{tabular,vision,timeseries,text}/config.yaml` describe a source, split strategy, preprocessing, model, metrics and export for each problem type. The tabular project uses the synthetic dataset by default, so it needs no download.

### Pipeline commands (interface ready, implementation left to you)

```bash
uv run python -m ml_lab prepare  --config ../projects/tabular/config.yaml
uv run python -m ml_lab train    --config ../projects/tabular/config.yaml --dataset tabular-v1
uv run python -m ml_lab evaluate --run ../runs/tabular/run-001 --split test
uv run python -m ml_lab export   --run ../runs/tabular/run-001 --format linear-json
```

They currently log a `not_implemented` event and exit with code 5. [docs/GUIDE.md](docs/GUIDE.md) (in French) describes their expected inputs, outputs, logs, `manifest.json` and `run.json`.

### Exit codes (shared by the three languages and the scripts)

| Code | Meaning |
|---|---|
| 0 | Success, including `--on-error skip` with rejected lines |
| 1 | Unexpected internal error, or a failed check (`check`, `doctor`, `parity`) |
| 2 | Invalid arguments |
| 3 | Model missing, unreadable or not compliant with the contract |
| 4 | Input missing, or an invalid line in `--on-error fail` mode |
| 5 | Pipeline step not implemented yet |

---

## 7. Everyday commands

| Action | Linux / WSL2 | Windows (PowerShell, from the repo root) |
|---|---|---|
| List commands | `make help` | — |
| Install or repair | `make bootstrap` | `powershell -ExecutionPolicy Bypass -File .\scripts\bootstrap.ps1` |
| Re-sync Python | `make sync` | `cd python; uv sync --extra cpu` (your variant) |
| Check the environment | `make check` | `cd python; uv run python -m ml_lab check` |
| All tests + parity | `make test` | `cd python; uv run pytest -q; cd ..\go; go test ./...; cd ..\rust; cargo test; cd ..\python; uv run python ..\scripts\parity.py` |
| Parity only | `make parity` | `cd python; uv run python ..\scripts\parity.py` |
| Full diagnostic | `make doctor` | `cd python; uv run python ..\scripts\doctor.py` |
| Static analysis | `make lint` | `uv run ruff check src tests`; `go vet ./...`; `cargo clippy --all-targets` |
| Formatting | `make fmt` | `uv run ruff format src tests`; `gofmt -w .`; `cargo fmt` |
| Notebooks | `make jupyter` | `cd python; uv run jupyter lab --notebook-dir=..\notebooks` |
| Clean builds | `make clean` | `Remove-Item -Recurse go\bin, rust\target` |

**VS Code**: open the repository root and accept the suggested extensions (`.vscode/extensions.json`). Then pick the `python/.venv` interpreter (*Python: Select Interpreter*). The pytest tests appear in the Testing tab.

---

## 8. Repository layout

```text
ml-lab/
├── README.md  README-FR.md  Makefile  .env.example  .gitignore  .gitattributes
├── .vscode/                  # recommended extensions and settings
├── docs/GUIDE.md             # full guide (French)
├── scripts/
│   ├── bootstrap.sh          # setup: Linux / WSL2
│   ├── bootstrap.ps1         # setup: Windows
│   ├── doctor.py             # diagnostic (standard library only)
│   └── parity.py             # Python / Go / Rust parity (standard library only)
├── python/
│   ├── pyproject.toml  uv.lock  .python-version
│   ├── src/ml_lab/           # cli, check, device, logs, data/, models/, evaluation/, inference/
│   └── tests/
├── go/                       # cmd/lab-predict, internal/model
├── rust/                     # src/lib.rs, src/main.rs, tests/parity.rs, rust-toolchain.toml
├── projects/                 # tabular, vision, timeseries, text: config.yaml
├── notebooks/                # 00-prise-en-main.ipynb
├── contracts/                # linear-model.v1 and prediction.v1 JSON Schemas
├── fixtures/linear/          # models, inputs, expected outputs, cases.json
├── data/raw/  data/prepared/ # local data (not committed)
└── runs/                     # one folder per run (not committed)
```

**Naming**:

- `<dataset_id>`: for example `tabular-v1` or `housing_20261206_a1b2c3d4`.
- `<run_id>`: for example `run-20261206T161001Z-a1b2c3`.
- `model_id`: `<project>/<run_id>`.

**Git** keeps code, configs, lock files, toolchain versions, contracts and small fixtures. Data, weights (`*.pt`, `*.onnx`, `*.joblib`), `runs/`, `.env` and local environments are ignored. `.gitattributes` forces LF for `*.sh`/`*.py` and CRLF for `*.ps1`, so a repository cloned on Windows still runs under WSL2.

---

## 9. Shared contract (Python, Go, Rust)

`contracts/linear-model.v1.schema.json` is the schema, and `fixtures/linear/model.json` is an example model:

```json
{
  "schema_version": 1,
  "model_id": "tabular/run-001",
  "kind": "linear_regression",
  "features": [{"name": "surface_m2", "unit": "m2"}, {"name": "pieces", "unit": "count"}],
  "outputs": [{"name": "prix_eur", "unit": "EUR", "intercept": 20000, "weights": [1800, 5000]}]
}
```

`prix_eur = intercept + Σ weights[i] × x[i]`, so 70 m² and 3 rooms give `161000`.

An optional `preprocessing` block carries `StandardScaler` parameters (`x' = (x - mean) / scale`). The CLIs therefore take raw features:

```json
"preprocessing": {"type": "standard_scaler", "mean": [80, 3.5], "scale": [25, 1.2]}
```

Input and output are JSONL:

```json
{"id":"logement-001","features":{"surface_m2":70,"pieces":3}}
{"id":"logement-001","model_id":"tabular/run-001","prediction":{"prix_eur":161000}}
```

Compare numbers **by value with a tolerance, never as text**: Go prints `161000` while Python and Rust print `161000.0`.

### Input validation (same order, same codes in all three languages)

| Code | Cause |
|---|---|
| `invalid_json` | Not valid UTF-8 JSON, `NaN`/`Infinity`, or a number that overflows a double (`1e400`) |
| `invalid_record` | Valid JSON, but not an object |
| `missing_id` | `id` missing, empty or not a string |
| `missing_features` | `features` missing or not an object |
| `missing_feature` | A model feature is missing |
| `invalid_value` | A value that is not a number (string, boolean, `null`…) |
| `unknown_feature` | A key the model does not know |
| `non_finite_prediction` | The result is `inf` or `NaN` |

Blank lines are skipped. Line numbers start at 1 and count blank lines. A UTF-8 BOM and CRLF line endings are accepted.

The three loaders also enforce rules JSON Schema cannot express:

- weights and scaler arrays have the same length as `features`;
- `scale` values are strictly positive;
- feature and output names are unique.

---

## 10. Tests and parity

| Suite | What it covers |
|---|---|
| `python/tests/` (pytest) | Shared cases, contracts against schemas, scikit-learn export, CNN (shapes, short training, save/reload, CPU vs GPU when available), CLI exit codes |
| `go/internal/model/linear_test.go` | Shared cases, scaled vs raw model, invalid models |
| `rust/tests/parity.rs` + unit tests | Same as Go |
| `scripts/parity.py` | Runs the three **real binaries** on every case and compares exit codes, predictions and rejections |

`fixtures/linear/cases.json` defines 7 cases:

- raw model;
- scaled model;
- invalid inputs in `skip` mode (13 expected rejections, each with its line and code);
- invalid inputs in `fail` mode;
- inconsistent model;
- missing model;
- missing input.

Tolerance: `|a - b| ≤ max(1e-9 × max(|a|, |b|), 1e-6)`.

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

Use `parity.py -v` for details, `--langs go,rust` to compare a subset, and `--no-build` to reuse existing binaries.

---

## 11. Version policy

| Component | Pinned in | How to upgrade |
|---|---|---|
| Python | `python/.python-version` (`3.12`) and `requires-python` | Edit both, then `uv sync --extra <variant>` |
| Python libraries | `python/uv.lock` | `uv lock --upgrade` (or `--upgrade-package <name>`), then run the tests |
| PyTorch | Chosen extra + `uv.lock` | Re-run the setup script, or `uv lock --upgrade-package torch` |
| Go | `go.mod`: `go 1.23.0` (minimum) + `toolchain go1.x.y` (pinned) | Install a newer Go, remove the `toolchain` line, re-run the setup script |
| Rust | `rust/rust-toolchain.toml` + `Cargo.lock` | Set `channel = "stable"` and re-run the setup script, or write the version you want |

---

## 12. Troubleshooting

| Symptom | Fix |
|---|---|
| `uv`, `go` or `cargo` not found after setup | Open a new terminal, or run `source ~/.profile` |
| "Running scripts is disabled on this system" | `powershell -ExecutionPolicy Bypass -File .\scripts\bootstrap.ps1` |
| `linker 'link.exe' not found` (Windows) | Re-run without `-SkipBuildTools`, or add "Desktop development with C++" in Visual Studio Installer |
| `check`: CUDA requested but unavailable | `nvidia-smi` must work. Update the driver, then re-run the setup script. |
| `no kernel image is available for execution on the device` | The PyTorch build does not support your GPU. Let the script choose (`--device auto`) or force the right variant ([section 5](#5-cpu-or-gpu)). |
| GPU not visible in WSL2 | Do **not** install an NVIDIA driver inside WSL. Update the Windows driver, then run `wsl --update`. |
| PyTorch disappeared after `uv sync` | Use `make sync` or `uv sync --extra <variant>` |
| Slow setup on WSL2 | Move the repository from `/mnt/c/…` to `~` |
| Path too long (Windows) | Use a short path such as `C:\dev\ml-lab`, or enable `LongPathsEnabled` |
| `go: downloading go1.x.y` on every command | The `toolchain` line in `go.mod` is newer than your Go. Re-run the setup script. |
| Parity fails after a change | `parity.py -v`, then update all three implementations (or the fixtures if the rule changed on purpose) |
| Low disk space | `uv cache prune`; the CPU variant is much smaller than CUDA |

Each run writes a full log in `.bootstrap/`. Attach it when asking for help.

---

## 13. Roadmap

| Step | Goal |
|---|---|
| 0 ✅ | Reproducible setup, CPU/GPU selection, Python/Go/Rust inference parity |
| 1 | `prepare`: synthetic then CSV data, quality checks, split, `manifest.json` |
| 2 | `train` + `evaluate`: scikit-learn pipeline, MAE vs baseline, `run.json`, residual plot |
| 3 | `export`: `linear.v1.json` + automatic parity on test predictions |
| 4 | MNIST CNN: training loop, checkpoints, resume, confusion matrix |
| 5 | GPU profile: same training on CUDA, compare timings and metrics |
| 6 | ONNX: export the CNN and compare PyTorch with ONNX Runtime (`--extra onnx`) |
| 7 | **Training parity**: least squares in Go (`gonum`) and Rust (`nalgebra`), coefficients compared with scikit-learn |
| 8 | Time-series and text projects |
| 9 | CI: `make test` on Linux and Windows on every commit |

---

## 14. Further reading

- **[docs/GUIDE.md](docs/GUIDE.md)**: the full guide (in French), covering experiment workflow, `run.json` and `manifest.json` formats, log events and detailed portability notes.
- [uv with PyTorch](https://docs.astral.sh/uv/guides/integration/pytorch/) · [PyTorch install selector](https://pytorch.org/get-started/locally/) · [PyTorch 2.15 release notes](https://github.com/pytorch/pytorch/releases/tag/v2.15.0)
- [scikit-learn model persistence](https://scikit-learn.org/stable/model_persistence.html) · [PyTorch saving and loading](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)
- [Go downloads](https://go.dev/dl/) · [rust-toolchain.toml](https://rust-lang.github.io/rustup/overrides.html) · [CUDA on WSL](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)
