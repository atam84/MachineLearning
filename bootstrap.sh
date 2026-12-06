#!/usr/bin/env bash
# =============================================================================
# bootstrap.sh — installe et vérifie l'environnement du laboratoire ML/DL
# Cible : Linux (Debian/Ubuntu, Fedora/RHEL, Arch, openSUSE) et WSL2.
# Windows natif : scripts\bootstrap.ps1
#
#   ./scripts/bootstrap.sh                 # tout installer ; GPU NVIDIA utilisé s'il est compatible
#   ./scripts/bootstrap.sh --device cpu    # forcer le CPU
#   ./scripts/bootstrap.sh --dry-run       # afficher les actions sans rien modifier
#   ./scripts/bootstrap.sh --help
#
# Relançable sans risque : chaque étape vérifie l'existant avant d'agir.
# Journal complet : .bootstrap/bootstrap-<horodatage>.log
# =============================================================================
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
readonly ROOT
readonly PATH_MARKER_BEGIN="# >>> ml-lab >>>"
readonly PATH_MARKER_END="# <<< ml-lab <<<"
readonly GO_PARENT="$HOME/.local"          # Go installé dans ~/.local/go (sans sudo)
readonly VALID_VARIANTS="cpu cu132 cu130 cu126"

DEVICE="auto"        # auto | cpu | cuda
TORCH_VARIANT=""     # vide = choix automatique ; sinon cpu | cu132 | cu130 | cu126
WITH_SYSTEM=1
WITH_PYTHON=1
WITH_GO=1
WITH_RUST=1
RUN_CHECKS=1
PIN=1
DRY_RUN=0
WARNINGS=()

# Variables remplies par la détection
DISTRO="?"
PKG=""
SUDO=""
GO_ARCH=""
IS_WSL=0
GPU_FOUND=0
GPU_NAME=""
GPU_DRIVER=""
GPU_CC=""
GPU_CUDA=""
TORCH_EXTRA="cpu"
VARIANT_REASON=""
DEVICE_SETTING="cpu"

C_RESET="" C_BOLD="" C_GREEN="" C_YELLOW="" C_RED=""

usage() {
  cat <<'EOF'
Usage : scripts/bootstrap.sh [options]

Installe Git, uv (Python 3.12), Go et Rust (rustup), choisit la variante de PyTorch
(CPU ou CUDA), synchronise l'environnement Python, compile les CLI Go et Rust,
puis lance le diagnostic complet (tests + parité).

Options :
  --device auto|cpu|cuda     auto (défaut) : CUDA si un GPU NVIDIA compatible est détecté,
                             sinon CPU. cuda : échoue si aucun GPU n'est utilisable.
  --torch-variant VARIANTE   forcer cpu | cu132 | cu130 | cu126 (ignore la détection)
  --skip-system              ne pas installer de paquets système (git, curl, compilateur C)
  --skip-python              ne pas installer uv ni l'environnement Python
  --skip-go                  ne pas installer Go
  --skip-rust                ne pas installer Rust
  --skip-checks              ne pas lancer le diagnostic final (tests + parité)
  --no-pin                   ne pas figer les versions de Go et Rust dans le dépôt
  --dry-run                  afficher les actions sans rien modifier
  -h, --help                 afficher cette aide

Variantes PyTorch :
  cu132  PyTorch récent, pilote NVIDIA CUDA >= 13.2 (R595+), GPU Turing (sm_75) ou plus récent
  cu130  PyTorch 2.14, pilote CUDA >= 13.0 (R580+), GPU Turing ou plus récent
  cu126  PyTorch 2.14, pilote CUDA >= 12.6, GPU Maxwell à Hopper (sm_50 à sm_90)
  cpu    tout le reste
EOF
}

# ----------------------------------------------------------------------------- affichage

setup_colors() {
  if [[ -t 1 && -z "${NO_COLOR:-}" ]]; then
    C_RESET=$'\e[0m' C_BOLD=$'\e[1m' C_GREEN=$'\e[32m' C_YELLOW=$'\e[33m' C_RED=$'\e[31m'
  fi
}

step() { printf '\n%s==> %s%s\n' "$C_BOLD" "$*" "$C_RESET"; }
info() { printf '    %s\n' "$*"; }
ok()   { printf '    %s[OK]%s %s\n' "$C_GREEN" "$C_RESET" "$*"; }
warn() { printf '    %s[!!]%s %s\n' "$C_YELLOW" "$C_RESET" "$*"; WARNINGS+=("$*"); }
die()  { printf '%s[KO]%s %s\n' "$C_RED" "$C_RESET" "$*" >&2; exit 1; }

have() { command -v "$1" >/dev/null 2>&1; }

# version_ge A B : vrai si A >= B (numéros de version pointés, ex. 13.2 >= 12.6)
version_ge() {
  [[ "$(printf '%s\n%s\n' "$2" "$1" | sort -V | head -n1)" == "$2" ]]
}

# run CMD… : exécute, ou affiche seulement en --dry-run
run() {
  if (( DRY_RUN )); then
    printf '    [dry-run] %s\n' "$*"
  else
    "$@"
  fi
}

# run_shell "pipeline" : pour les commandes avec tube (curl … | sh)
run_shell() {
  if (( DRY_RUN )); then
    printf '    [dry-run] %s\n' "$1"
  else
    bash -c "$1"
  fi
}

on_error() {
  local code=$1 line=$2 cmd=$3
  printf '\n%s[KO]%s échec (code %s) ligne %s : %s\n' "$C_RED" "$C_RESET" "$code" "$line" "$cmd" >&2
  [[ -n "${LOG_FILE:-}" ]] && printf '     Journal complet : %s\n' "$LOG_FILE" >&2
}

start_log() {
  local dir="$ROOT/.bootstrap"
  mkdir -p "$dir"
  LOG_FILE="$dir/bootstrap-$(date -u +%Y%m%dT%H%M%SZ).log"
  # Copie de toute la sortie dans le journal, sans les codes couleur.
  exec > >(tee >(sed -u $'s/\e\\[[0-9;]*m//g' >>"$LOG_FILE")) 2>&1
}

# ----------------------------------------------------------------------------- arguments

parse_args() {
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --device) DEVICE="${2:-}"; shift 2 ;;
      --device=*) DEVICE="${1#*=}"; shift ;;
      --torch-variant) TORCH_VARIANT="${2:-}"; shift 2 ;;
      --torch-variant=*) TORCH_VARIANT="${1#*=}"; shift ;;
      --skip-system) WITH_SYSTEM=0; shift ;;
      --skip-python) WITH_PYTHON=0; shift ;;
      --skip-go) WITH_GO=0; shift ;;
      --skip-rust) WITH_RUST=0; shift ;;
      --skip-checks) RUN_CHECKS=0; shift ;;
      --no-pin) PIN=0; shift ;;
      --dry-run) DRY_RUN=1; shift ;;
      -h|--help) usage; exit 0 ;;
      *) die "option inconnue : $1 (voir --help)" ;;
    esac
  done
  case "$DEVICE" in auto|cpu|cuda) ;; *) die "--device : auto, cpu ou cuda attendu (reçu '$DEVICE')" ;; esac
  if [[ -n "$TORCH_VARIANT" && " $VALID_VARIANTS " != *" $TORCH_VARIANT "* ]]; then
    die "--torch-variant : une valeur parmi '$VALID_VARIANTS' attendue (reçu '$TORCH_VARIANT')"
  fi
  if [[ "$DEVICE" == "cuda" && "$TORCH_VARIANT" == "cpu" ]]; then
    die "--device cuda et --torch-variant cpu sont contradictoires"
  fi
  if [[ "$DEVICE" == "cpu" && -n "$TORCH_VARIANT" && "$TORCH_VARIANT" != "cpu" ]]; then
    die "--device cpu et --torch-variant $TORCH_VARIANT sont contradictoires"
  fi
}

# ----------------------------------------------------------------------------- système

detect_system() {
  [[ "$(uname -s)" == "Linux" ]] || die "Ce script cible Linux et WSL2. Sous Windows : scripts\\bootstrap.ps1"
  case "$(uname -m)" in
    x86_64|amd64) GO_ARCH="amd64" ;;
    aarch64|arm64) GO_ARCH="arm64" ;;
    *) die "architecture non prise en charge : $(uname -m)" ;;
  esac
  if [[ -r /etc/os-release ]]; then
    # shellcheck disable=SC1091
    DISTRO="$(. /etc/os-release && printf '%s' "${PRETTY_NAME:-$ID}")"
  fi
  if grep -qiE 'microsoft|wsl' /proc/version 2>/dev/null; then IS_WSL=1; fi
  if have apt-get; then PKG="apt"
  elif have dnf; then PKG="dnf"
  elif have pacman; then PKG="pacman"
  elif have zypper; then PKG="zypper"
  fi
  if [[ $EUID -eq 0 ]]; then SUDO=""
  elif have sudo; then SUDO="sudo"
  fi
  info "Système : $DISTRO ($(uname -m))$( ((IS_WSL)) && printf ', WSL2')"
  info "Dépôt   : $ROOT"
  if (( IS_WSL )) && [[ "$ROOT" == /mnt/* ]]; then
    warn "Dépôt sur un disque Windows ($ROOT) : les accès fichiers y sont lents sous WSL2. Clone-le plutôt dans ~ (ex. ~/ml-lab)."
  fi
}

install_system_packages() {
  step "Outils système (git, curl, compilateur C pour Rust)"
  local missing=() cmd
  for cmd in git curl tar gzip cc make; do
    have "$cmd" || missing+=("$cmd")
  done
  if (( ${#missing[@]} == 0 )); then
    ok "déjà présents : git, curl, tar, gzip, cc, make"
    return
  fi
  if (( ! WITH_SYSTEM )); then
    warn "manquants : ${missing[*]} (installation ignorée avec --skip-system)"
    return
  fi
  info "manquants : ${missing[*]}"
  if [[ $EUID -ne 0 && -z "$SUDO" ]]; then
    die "sudo est introuvable : installe ${missing[*]} en root, puis relance avec --skip-system"
  fi
  case "$PKG" in
    apt)
      run $SUDO apt-get update -qq
      run $SUDO env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
        git curl ca-certificates tar gzip xz-utils build-essential pkg-config ;;
    dnf)
      run $SUDO dnf install -y git curl ca-certificates tar gzip xz gcc gcc-c++ make pkgconf-pkg-config ;;
    pacman)
      run $SUDO pacman -S --needed --noconfirm git curl ca-certificates tar gzip xz base-devel ;;
    zypper)
      run $SUDO zypper --non-interactive install git curl ca-certificates tar gzip xz gcc gcc-c++ make pkg-config ;;
    *)
      die "gestionnaire de paquets non reconnu : installe ${missing[*]} puis relance avec --skip-system" ;;
  esac
  ok "paquets système installés"
}

# ----------------------------------------------------------------------------- PATH

add_to_path() {
  local dir=$1
  case ":$PATH:" in *":$dir:"*) ;; *) export PATH="$dir:$PATH" ;; esac
}

persist_path() {
  step "PATH des nouveaux terminaux"
  local block rc written=0
  block="$PATH_MARKER_BEGIN
# Ajouté par ml-lab/scripts/bootstrap.sh : outils du laboratoire (uv, Go, Rust)
for _ml_lab_dir in \"\$HOME/.local/bin\" \"\$HOME/.local/go/bin\" \"\$HOME/go/bin\" \"\$HOME/.cargo/bin\"; do
  case \":\$PATH:\" in *\":\$_ml_lab_dir:\"*) ;; *) [ -d \"\$_ml_lab_dir\" ] && PATH=\"\$_ml_lab_dir:\$PATH\" ;; esac
done
unset _ml_lab_dir
export PATH
$PATH_MARKER_END"
  for rc in "$HOME/.profile" "$HOME/.bashrc" "$HOME/.zshrc"; do
    [[ "$rc" == "$HOME/.zshrc" && ! -f "$rc" ]] && continue
    if [[ -f "$rc" ]] && grep -qF "$PATH_MARKER_BEGIN" "$rc"; then
      continue
    fi
    if (( DRY_RUN )); then
      info "[dry-run] ajout du bloc ml-lab dans $rc"
    else
      printf '\n%s\n' "$block" >>"$rc"
      info "bloc PATH ajouté à $rc"
    fi
    written=1
  done
  (( written )) || ok "bloc PATH déjà présent"
}

# ----------------------------------------------------------------------------- uv

install_uv() {
  step "uv (Python et dépendances verrouillées)"
  add_to_path "$HOME/.local/bin"
  if have uv; then
    ok "$(uv --version)"
    return
  fi
  run_shell "curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh"
  if (( ! DRY_RUN )); then
    have uv || die "uv introuvable après installation (attendu dans ~/.local/bin)"
    ok "$(uv --version)"
  fi
}

# ----------------------------------------------------------------------------- Go

python_for_json() {
  if have python3; then echo "python3"
  elif have uv; then echo "uv run --no-project --quiet python"
  fi
}

install_go() {
  step "Go"
  add_to_path "$GO_PARENT/go/bin"
  add_to_path "$HOME/go/bin"
  local go_min current=""
  go_min="$(awk '/^go /{print $2; exit}' "$ROOT/go/go.mod")"
  if have go; then
    current="$(go env GOVERSION 2>/dev/null | sed -E 's/^go//; s/[^0-9.].*$//')"
  fi
  if [[ -n "$current" ]] && version_ge "$current" "$go_min"; then
    ok "go $current (minimum du dépôt : $go_min) — $(command -v go)"
    return
  fi
  [[ -n "$current" ]] && info "go $current trop ancien (minimum $go_min) : installation de la dernière version stable"

  local py json file sha tmp
  py="$(python_for_json)"
  [[ -n "$py" ]] || die "python3 (ou uv) requis pour lire la liste des versions de Go"
  if (( DRY_RUN )); then
    info "[dry-run] téléchargement de la dernière version stable depuis https://go.dev/dl/ vers $GO_PARENT/go"
    return
  fi
  json="$(curl -fsSL --retry 3 'https://go.dev/dl/?mode=json')" || die "impossible de joindre go.dev"
  # shellcheck disable=SC2086  # $py peut valoir « uv run … python » (plusieurs mots)
  read -r file sha < <(printf '%s' "$json" | $py -c '
import json, sys
arch = sys.argv[1]
for release in json.load(sys.stdin):
    if not release.get("stable"):
        continue
    for f in release["files"]:
        if f["os"] == "linux" and f["arch"] == arch and f["kind"] == "archive":
            print(f["filename"], f["sha256"])
            raise SystemExit(0)
raise SystemExit(1)
' "$GO_ARCH") || die "aucune archive Go stable trouvée pour linux-$GO_ARCH"
  tmp="$(mktemp -d)"
  info "téléchargement de $file"
  curl -fL --retry 3 --progress-bar -o "$tmp/$file" "https://go.dev/dl/$file"
  printf '%s  %s\n' "$sha" "$tmp/$file" | sha256sum -c --quiet - || die "empreinte SHA-256 invalide pour $file"
  if [[ -d "$GO_PARENT/go" ]]; then
    [[ -f "$GO_PARENT/go/VERSION" ]] || die "$GO_PARENT/go existe mais ne ressemble pas à une installation de Go : supprime-le à la main"
    rm -rf "$GO_PARENT/go"
  fi
  mkdir -p "$GO_PARENT"
  tar -C "$GO_PARENT" -xzf "$tmp/$file"
  rm -rf "$tmp"
  hash -r
  ok "$("$GO_PARENT/go/bin/go" version) installé dans $GO_PARENT/go"
}

# ----------------------------------------------------------------------------- Rust

# Version de la toolchain stable : celle déjà installée, sinon celle annoncée par le canal.
rust_stable_version() {
  if rustup run stable rustc --version >/dev/null 2>&1; then
    rustup run stable rustc --version | awk '{print $2}'
    return
  fi
  curl -fsSL --retry 3 https://static.rust-lang.org/dist/channel-rust-stable.toml |
    awk '/^\[pkg\.rustc\]/ {f = 1; next} f && /^version = / {gsub(/"/, ""); print $3; exit}'
}

install_rust() {
  step "Rust (rustup, cargo, rustfmt, clippy)"
  add_to_path "$HOME/.cargo/bin"
  local fresh=0 file="$ROOT/rust/rust-toolchain.toml" channel version
  if ! have rustup; then
    if have cargo; then
      warn "Rust est installé sans rustup ($(command -v cargo)) : rustup sera ajouté et prioritaire dans le PATH"
    fi
    # Aucune toolchain ici : celle du dépôt (rust-toolchain.toml) est installée juste après,
    # ce qui évite de télécharger deux fois la même version.
    run_shell "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain none --no-modify-path"
    fresh=1
  fi
  if (( DRY_RUN )); then
    info "[dry-run] installation de la toolchain de rust/rust-toolchain.toml (version figée si --no-pin absent)"
    return
  fi
  have rustup || die "rustup introuvable après installation (attendu dans ~/.cargo/bin)"
  channel="$(sed -nE 's/^channel = "([^"]+)".*/\1/p' "$file")"
  if (( PIN )) && [[ "$channel" == "stable" ]]; then
    version="$(rust_stable_version || true)"
    if [[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
      sed -i -E "s/^channel = \"stable\"/channel = \"$version\"/" "$file"
      info "rust-toolchain.toml : version fixée à $version"
      channel="$version"
    else
      warn "version stable de Rust introuvable : rust-toolchain.toml reste sur « stable »"
    fi
  fi
  # rustup >= 1.28 : « toolchain install » sans argument lit rust-toolchain.toml ;
  # les versions antérieures installent la toolchain du fichier via « rustup show ».
  local rustup_version
  rustup_version="$(rustup --version 2>/dev/null | awk '{print $2}')"
  if version_ge "${rustup_version:-0}" "1.28.0"; then
    ( cd "$ROOT/rust" && rustup toolchain install )
  else
    ( cd "$ROOT/rust" && rustup show )
  fi
  (( fresh )) && rustup default "$channel" >/dev/null
  ok "$(cd "$ROOT/rust" && rustc --version) / $(cd "$ROOT/rust" && cargo --version)"
}

# ----------------------------------------------------------------------------- GPU

find_nvidia_smi() {
  if have nvidia-smi; then command -v nvidia-smi
  elif [[ -x /usr/lib/wsl/lib/nvidia-smi ]]; then echo /usr/lib/wsl/lib/nvidia-smi
  fi
}

detect_gpu() {
  step "Détection du GPU"
  local smi line header
  smi="$(find_nvidia_smi)"
  if [[ -z "$smi" ]]; then
    info "aucun nvidia-smi : pas de GPU NVIDIA utilisable (ou pilote absent)"
    return
  fi
  if ! line="$("$smi" --query-gpu=name,driver_version,compute_cap --format=csv,noheader 2>/dev/null | head -n1)" || [[ -z "$line" ]]; then
    # Pilotes anciens : compute_cap n'existe pas dans --query-gpu
    if ! line="$("$smi" --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null | head -n1)" || [[ -z "$line" ]]; then
      warn "nvidia-smi est présent mais ne répond pas (pilote non chargé ?) : profil CPU"
      return
    fi
  fi
  IFS=',' read -r GPU_NAME GPU_DRIVER GPU_CC <<<"$line"
  GPU_NAME="$(echo "$GPU_NAME" | xargs)"
  GPU_DRIVER="$(echo "$GPU_DRIVER" | xargs)"
  GPU_CC="$(echo "${GPU_CC:-}" | xargs)"
  [[ "$GPU_CC" =~ ^[0-9]+\.[0-9]+$ ]] || GPU_CC=""
  header="$("$smi" 2>/dev/null || true)"
  if [[ "$header" =~ CUDA\ Version:\ *([0-9]+\.[0-9]+) ]]; then
    GPU_CUDA="${BASH_REMATCH[1]}"
  fi
  GPU_FOUND=1
  ok "$GPU_NAME — pilote $GPU_DRIVER, CUDA max ${GPU_CUDA:-?}, compute capability ${GPU_CC:-?}"
}

# cuda_variant_for CUDA_PILOTE COMPUTE_CAP -> affiche "variante|raison"
# Règles (PyTorch, décembre 2026) :
#   cu132 : dernière version de PyTorch ; pilote CUDA >= 13.2 ; GPU sm_75 (Turing) ou plus récent
#   cu130 : PyTorch 2.14 maximum ; pilote CUDA >= 13.0 ; sm_75 ou plus récent
#   cu126 : PyTorch 2.14 maximum ; pilote CUDA >= 12.6 ; sm_50 à sm_90 (pas Blackwell)
cuda_variant_for() {
  local cuda=$1 cc=$2 turing=1 legacy=1
  if [[ -n "$cc" ]]; then
    version_ge "$cc" "7.5" || turing=0
    if ! version_ge "$cc" "5.0" || version_ge "$cc" "10.0"; then legacy=0; fi
  fi
  if [[ -z "$cuda" ]]; then
    echo "cpu|version CUDA du pilote illisible dans nvidia-smi"
  elif (( turing )) && version_ge "$cuda" "13.2"; then
    echo "cu132|pilote CUDA $cuda >= 13.2"
  elif (( turing )) && version_ge "$cuda" "13.0"; then
    echo "cu130|pilote CUDA $cuda (13.0 ou 13.1) : PyTorch 2.14 ; mets le pilote à jour (R595+) pour la dernière version"
  elif (( legacy )) && version_ge "$cuda" "12.6"; then
    echo "cu126|pilote CUDA $cuda${cc:+, GPU sm_${cc/./}} : build CUDA 12.6 (PyTorch 2.14)"
  elif [[ -n "$cc" ]] && ! version_ge "$cc" "5.0"; then
    echo "cpu|GPU trop ancien (compute capability $cc < 5.0) pour les builds PyTorch actuels"
  elif (( turing )); then
    echo "cpu|pilote trop ancien (CUDA $cuda) pour ce GPU : installe un pilote R580 ou plus récent (CUDA 13) puis relance"
  else
    echo "cpu|pilote trop ancien (CUDA $cuda) : installe un pilote >= R560 (CUDA 12.6) ; la branche R580 est la dernière à prendre en charge ce GPU"
  fi
}

choose_variant() {
  step "Variante de PyTorch"
  local decision
  if [[ -n "$TORCH_VARIANT" ]]; then
    TORCH_EXTRA="$TORCH_VARIANT"
    VARIANT_REASON="imposée par --torch-variant"
  elif [[ "$DEVICE" == "cpu" ]]; then
    TORCH_EXTRA="cpu"
    VARIANT_REASON="imposée par --device cpu"
  elif (( ! GPU_FOUND )); then
    [[ "$DEVICE" == "cuda" ]] && die "--device cuda : aucun GPU NVIDIA détecté (nvidia-smi absent ou en échec)"
    TORCH_EXTRA="cpu"
    VARIANT_REASON="aucun GPU NVIDIA détecté"
  else
    decision="$(cuda_variant_for "$GPU_CUDA" "$GPU_CC")"
    TORCH_EXTRA="${decision%%|*}"
    VARIANT_REASON="${decision#*|}"
    if [[ "$TORCH_EXTRA" == "cpu" && "$DEVICE" == "cuda" ]]; then
      die "--device cuda impossible : $VARIANT_REASON"
    fi
  fi
  case "$TORCH_EXTRA" in
    cpu) DEVICE_SETTING="cpu" ;;
    *) if [[ "$DEVICE" == "cuda" ]]; then DEVICE_SETTING="cuda"; else DEVICE_SETTING="auto"; fi ;;
  esac
  ok "extra « $TORCH_EXTRA » — $VARIANT_REASON"
  [[ "$TORCH_EXTRA" == "cpu" && $GPU_FOUND -eq 1 && "$DEVICE" == "auto" && -z "$TORCH_VARIANT" ]] &&
    warn "GPU détecté mais non utilisable avec PyTorch : $VARIANT_REASON"
  check_disk_space
}

check_disk_space() {
  local need_gb=6 avail_kb
  [[ "$TORCH_EXTRA" != "cpu" ]] && need_gb=14
  avail_kb="$(df -Pk "$ROOT" | awk 'NR==2 {print $4}')"
  if [[ -n "$avail_kb" ]] && (( avail_kb < need_gb * 1024 * 1024 )); then
    warn "espace libre faible : $((avail_kb / 1024 / 1024)) Go disponibles, environ $need_gb Go conseillés pour la variante $TORCH_EXTRA"
  fi
}

# ----------------------------------------------------------------------------- Python

set_env_var() {
  local key=$1 value=$2 file="$ROOT/.env"
  if (( DRY_RUN )); then
    info "[dry-run] .env : $key=$value"
    return
  fi
  [[ -f "$file" ]] || cp "$ROOT/.env.example" "$file"
  if grep -qE "^${key}=" "$file"; then
    sed -i -E "s|^${key}=.*|${key}=${value}|" "$file"
  else
    printf '%s=%s\n' "$key" "$value" >>"$file"
  fi
}

python_check() {
  local device=$1
  ( cd "$ROOT/python" && uv run --no-sync python -m ml_lab check --device "$device" )
}

sync_python() {
  step "Environnement Python (uv sync --extra $TORCH_EXTRA)"
  if (( DRY_RUN )); then
    info "[dry-run] cd python && uv python install && uv sync --extra $TORCH_EXTRA"
    set_env_var ML_LAB_DEVICE "$DEVICE_SETTING"
    set_env_var ML_LAB_TORCH_EXTRA "$TORCH_EXTRA"
    return
  fi
  ( cd "$ROOT/python" && uv python install )
  if ! ( cd "$ROOT/python" && uv sync --extra "$TORCH_EXTRA" ); then
    if [[ "$TORCH_EXTRA" != "cpu" && "$DEVICE" == "auto" && -z "$TORCH_VARIANT" ]]; then
      warn "échec de l'installation de PyTorch $TORCH_EXTRA : repli sur le CPU"
      TORCH_EXTRA="cpu" DEVICE_SETTING="cpu"
      ( cd "$ROOT/python" && uv sync --extra cpu )
    else
      die "uv sync --extra $TORCH_EXTRA a échoué (voir le journal)"
    fi
  fi
  set_env_var ML_LAB_DEVICE "$DEVICE_SETTING"
  set_env_var ML_LAB_TORCH_EXTRA "$TORCH_EXTRA"

  local check_device="cpu"
  [[ "$TORCH_EXTRA" != "cpu" ]] && check_device="cuda"
  if python_check "$check_device"; then
    ok "PyTorch fonctionne sur $check_device"
    return
  fi
  if [[ "$check_device" == "cuda" && "$DEVICE" == "auto" && -z "$TORCH_VARIANT" ]]; then
    warn "PyTorch $TORCH_EXTRA installé mais CUDA inutilisable : repli sur le CPU"
    TORCH_EXTRA="cpu" DEVICE_SETTING="cpu"
    ( cd "$ROOT/python" && uv sync --extra cpu )
    set_env_var ML_LAB_DEVICE cpu
    set_env_var ML_LAB_TORCH_EXTRA cpu
    python_check cpu || die "la vérification Python échoue aussi sur CPU"
    ok "PyTorch fonctionne sur cpu"
  else
    die "la vérification de l'environnement Python a échoué (voir ci-dessus)"
  fi
}

# ----------------------------------------------------------------------------- builds

build_go() {
  step "CLI Go (go vet + build)"
  if (( DRY_RUN )); then
    info "[dry-run] cd go && go vet ./... && go build -o bin/lab-predict ./cmd/lab-predict"
    return
  fi
  local version
  version="$(cd "$ROOT/go" && go env GOVERSION)"
  if (( PIN )) && ! grep -q '^toolchain ' "$ROOT/go/go.mod"; then
    ( cd "$ROOT/go" && go mod edit -toolchain="$version" )
    info "go.mod : toolchain fixée à $version"
  fi
  ( cd "$ROOT/go" && go vet ./... && go build -o bin/lab-predict ./cmd/lab-predict )
  ok "go/bin/lab-predict compilé ($version)"
}

build_rust() {
  step "CLI Rust (cargo build --release)"
  if (( DRY_RUN )); then
    info "[dry-run] cd rust && cargo build --release"
    return
  fi
  local version
  version="$(cd "$ROOT/rust" && rustc --version | awk '{print $2}')"
  ( cd "$ROOT/rust" && cargo build --release --quiet )
  ok "rust/target/release/lab-predict compilé (rustc $version)"
}

# ----------------------------------------------------------------------------- diagnostic

run_doctor() {
  step "Diagnostic final (tests + parité Python/Go/Rust)"
  if (( DRY_RUN )); then
    info "[dry-run] cd python && uv run --no-sync python ../scripts/doctor.py"
    return
  fi
  local skip=()
  (( WITH_PYTHON )) || skip+=(python)
  (( WITH_GO )) || skip+=(go)
  (( WITH_RUST )) || skip+=(rust)
  local skip_arg
  skip_arg="$(IFS=,; echo "${skip[*]:-}")"
  if (( WITH_PYTHON )); then
    ( cd "$ROOT/python" && uv run --no-sync python ../scripts/doctor.py --skip "$skip_arg" )
  else
    python3 "$ROOT/scripts/doctor.py" --skip "$skip_arg"
  fi
}

summary() {
  step "Terminé"
  info "Variante PyTorch : $TORCH_EXTRA ($VARIANT_REASON)"
  info "Appareil par défaut (.env) : ML_LAB_DEVICE=$DEVICE_SETTING"
  info "Journal : $LOG_FILE"
  if (( ${#WARNINGS[@]} )); then
    printf '\n    %sAvertissements :%s\n' "$C_YELLOW" "$C_RESET"
    printf '      - %s\n' "${WARNINGS[@]}"
  fi
  cat <<EOF

    Pour la suite :
      source ~/.profile                 # ou ouvre un nouveau terminal (PATH à jour)
      cd python && uv run jupyter lab   # notebooks
      make test                         # tests Python, Go, Rust + parité
      make doctor                       # diagnostic complet
EOF
}

main() {
  parse_args "$@"
  setup_colors
  start_log
  trap 'on_error $? $LINENO "$BASH_COMMAND"' ERR
  step "Laboratoire ML/DL — installation$( ((DRY_RUN)) && printf ' (simulation)')"
  detect_system
  install_system_packages
  (( WITH_PYTHON )) && install_uv
  (( WITH_GO )) && install_go
  (( WITH_RUST )) && install_rust
  if (( WITH_PYTHON )); then
    detect_gpu
    choose_variant
    sync_python
  else
    VARIANT_REASON="environnement Python non installé (--skip-python)"
  fi
  (( WITH_GO )) && build_go
  (( WITH_RUST )) && build_rust
  persist_path
  (( RUN_CHECKS )) && run_doctor
  summary
}

# Permet de « sourcer » le script pour tester ses fonctions sans lancer l'installation.
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  main "$@"
fi
