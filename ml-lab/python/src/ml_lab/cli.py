"""Interface en ligne de commande : ``uv run python -m ml_lab <commande>`` (depuis ``python/``).

Commandes implémentées : ``predict`` (contrat linéaire) et ``check`` (environnement).
Commandes à écrire : ``prepare``, ``train``, ``evaluate``, ``export`` — leur interface est
fixée ici pour que les scripts et la documentation restent stables pendant que tu les codes.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from collections.abc import Sequence

from ml_lab import __version__
from ml_lab.errors import EXIT_FAILURE, EXIT_NOT_IMPLEMENTED, EXIT_OK
from ml_lab.logs import log_event
from ml_lab.paths import load_dotenv


def _utf8_streams() -> None:
    """Sorties en UTF-8 avec fins de ligne ``\\n`` sur tous les systèmes (Windows compris)."""
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(AttributeError, ValueError):
            stream.reconfigure(encoding="utf-8", newline="\n")  # type: ignore[union-attr]


def _todo(step: str, what: str) -> int:
    log_event(
        None,
        "ERROR",
        step,
        "not_implemented",
        message=f"Étape '{step}' à implémenter : {what}. Voir docs/GUIDE.md.",
    )
    return EXIT_NOT_IMPLEMENTED


def cmd_prepare(args: argparse.Namespace) -> int:
    return _todo("prepare", f"lire {args.config}, contrôler, découper, écrire data/prepared/")


def cmd_train(args: argparse.Namespace) -> int:
    return _todo("train", f"entraîner sur {args.dataset} et écrire runs/<projet>/<run_id>/")


def cmd_evaluate(args: argparse.Namespace) -> int:
    return _todo("evaluate", f"évaluer {args.run} sur la partition {args.split}")


def cmd_export(args: argparse.Namespace) -> int:
    return _todo(
        "export",
        f"exporter {args.run} au format {args.format} "
        "(ml_lab.inference.linear.contract_from_sklearn fait déjà la conversion)",
    )


def cmd_predict(args: argparse.Namespace) -> int:
    from ml_lab.inference.linear import run_predict

    return run_predict(args.model, args.input, args.on_error)


def cmd_check(args: argparse.Namespace) -> int:
    from ml_lab.check import format_report, run_checks

    report = run_checks(args.device, with_torch=not args.skip_torch)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(format_report(report))
    return EXIT_OK if report["ok"] else EXIT_FAILURE


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m ml_lab",
        description="Laboratoire ML/DL : préparer, entraîner, évaluer, exporter, prédire.",
    )
    parser.add_argument("--version", action="version", version=f"ml-lab {__version__}")
    sub = parser.add_subparsers(dest="command", required=True, metavar="<commande>")

    p = sub.add_parser("prepare", help="préparer un jeu de données (produit un dataset_id)")
    p.add_argument("--config", required=True, help="projects/<projet>/config.yaml")
    p.add_argument("--dataset-id", help="identifiant imposé (sinon dérivé de la config)")
    p.set_defaults(func=cmd_prepare)

    p = sub.add_parser("train", help="entraîner un modèle (produit un run_id)")
    p.add_argument("--config", required=True)
    p.add_argument("--dataset", required=True, help="dataset_id produit par prepare")
    p.add_argument("--run-id", help="identifiant imposé (sinon run-<horodatage>-<court>)")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), help="défaut : ML_LAB_DEVICE")
    p.add_argument("--resume", help="checkpoint à reprendre")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("evaluate", help="évaluer un run sur val ou test")
    p.add_argument("--run", required=True, help="runs/<projet>/<run_id>")
    p.add_argument("--split", choices=("val", "test"), default="val")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("export", help="exporter un modèle (linear-json ou onnx)")
    p.add_argument("--run", required=True)
    p.add_argument("--format", choices=("linear-json", "onnx"), required=True)
    p.add_argument("--out", help="défaut : <run>/model/linear.v1.json ou model.onnx")
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("predict", help="prédire des entrées JSONL avec un modèle linéaire exporté")
    p.add_argument("--model", required=True, help="fichier linear-model.v1 (JSON)")
    p.add_argument("--input", default="-", help="fichier JSONL, ou - pour stdin (défaut)")
    p.add_argument(
        "--on-error",
        choices=("fail", "skip"),
        default="fail",
        help="fail : tout ou rien (code 4) ; skip : ignorer les lignes invalides",
    )
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser("check", help="vérifier l'environnement (dépendances, CPU/GPU)")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), help="défaut : ML_LAB_DEVICE")
    p.add_argument("--json", action="store_true", help="rapport JSON sur stdout")
    p.add_argument("--skip-torch", action="store_true", help="ne pas vérifier PyTorch")
    p.set_defaults(func=cmd_check)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    _utf8_streams()
    load_dotenv()
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
