# Commandes du quotidien (Linux / WSL2). Équivalents PowerShell : docs/GUIDE.md, section 12.
SHELL := /bin/bash
.DEFAULT_GOAL := help

-include .env
ML_LAB_TORCH_EXTRA ?= cpu
UV_RUN := uv run --extra $(ML_LAB_TORCH_EXTRA)

.PHONY: help bootstrap sync check test test-python test-go test-rust parity doctor lint fmt jupyter clean

help: ## Afficher cette aide
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[1m%-12s\033[0m %s\n", $$1, $$2}'

bootstrap: ## Installer ou mettre à jour tout l'environnement
	./scripts/bootstrap.sh

sync: ## Resynchroniser l'environnement Python (variante PyTorch du .env)
	cd python && uv sync --extra $(ML_LAB_TORCH_EXTRA)

check: ## Vérifier l'environnement Python (dépendances, CPU/GPU)
	cd python && $(UV_RUN) python -m ml_lab check

test: test-python test-go test-rust parity ## Tous les tests + parité

test-python: ## Tests Python (pytest)
	cd python && $(UV_RUN) pytest -q

test-go: ## Tests Go
	cd go && go test ./...

test-rust: ## Tests Rust
	cd rust && cargo test --quiet

parity: ## Parité Python / Go / Rust sur fixtures/linear
	cd python && $(UV_RUN) python ../scripts/parity.py

doctor: ## Diagnostic complet de l'installation
	cd python && $(UV_RUN) python ../scripts/doctor.py

lint: ## Analyse statique (ruff, go vet, clippy)
	cd python && $(UV_RUN) ruff check src tests
	cd go && go vet ./...
	cd rust && cargo clippy --all-targets -- -D warnings

fmt: ## Formater le code (ruff, gofmt, rustfmt)
	cd python && $(UV_RUN) ruff format src tests
	cd go && gofmt -w .
	cd rust && cargo fmt

jupyter: ## Lancer JupyterLab sur notebooks/
	cd python && $(UV_RUN) jupyter lab --notebook-dir=../notebooks

clean: ## Supprimer les artefacts de build (garde data/ et runs/)
	rm -rf go/bin rust/target python/.pytest_cache python/.ruff_cache
	find python -name __pycache__ -type d -prune -exec rm -rf {} +
