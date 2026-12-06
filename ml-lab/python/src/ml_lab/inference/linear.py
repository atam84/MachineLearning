"""Contrat ``linear-model.v1`` : chargement, validation, prédiction JSONL et export scikit-learn.

C'est l'implémentation de référence. Go (``go/internal/model``) et Rust (``rust/src/lib.rs``)
appliquent exactement les mêmes règles, dans le même ordre ; les fixtures de
``fixtures/linear`` vérifient la parité.

Règles de validation d'une ligne d'entrée (le premier défaut trouvé est signalé) :

1. ``invalid_json``      la ligne n'est pas du JSON UTF-8 valide, contient NaN/Infinity,
                         ou un nombre qui déborde d'un double (1e400) ;
2. ``invalid_record``    le JSON n'est pas un objet ;
3. ``missing_id``        ``id`` absent, vide ou non textuel ;
4. ``missing_features``  ``features`` absent ou non objet ;
5. ``missing_feature``   une feature du modèle manque (ordre du modèle) ;
6. ``invalid_value``     une valeur n'est pas un nombre (texte, booléen, null…) ;
7. ``unknown_feature``   une clé ne correspond à aucune feature (première par ordre alphabétique) ;
8. ``non_finite_prediction`` le calcul produit inf ou NaN.
"""

from __future__ import annotations

import json
import math
import re
import sys
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any, TextIO

from ml_lab.errors import EXIT_INPUT, EXIT_MODEL, EXIT_OK
from ml_lab.logs import log_event

SCHEMA_VERSION = 1
KIND = "linear_regression"
NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

_TOP_KEYS = {"schema_version", "model_id", "kind", "features", "preprocessing", "outputs", "metadata"}
_FEATURE_KEYS = {"name", "unit", "description"}
_OUTPUT_KEYS = {"name", "unit", "description", "intercept", "weights"}


class ModelError(Exception):
    """Fichier modèle absent, illisible ou non conforme au contrat (code de sortie 3)."""


class InputError(Exception):
    """Ligne d'entrée rejetée. ``code`` est stable et partagé avec Go et Rust."""

    def __init__(self, code: str, message: str, record_id: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.record_id = record_id


# --------------------------------------------------------------------------- JSON strict


def _reject_constant(name: str) -> float:
    raise ValueError(f"constante non standard {name}")


def _finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"nombre hors des limites d'un double : {text}")
    return value


def strict_loads(text: str, *, ints_as_float: bool = False) -> Any:
    """``json.loads`` aligné sur Go et Rust : refuse NaN/Infinity et les débordements."""
    kwargs: dict[str, Any] = {"parse_constant": _reject_constant, "parse_float": _finite_float}
    if ints_as_float:
        kwargs["parse_int"] = _finite_float
    return json.loads(text, **kwargs)


# --------------------------------------------------------------------------- modèle


@dataclass(frozen=True)
class LinearOutput:
    name: str
    intercept: float
    weights: tuple[float, ...]
    unit: str | None = None


@dataclass(frozen=True)
class LinearModel:
    model_id: str
    feature_names: tuple[str, ...]
    outputs: tuple[LinearOutput, ...]
    mean: tuple[float, ...] | None = None
    scale: tuple[float, ...] | None = None
    metadata: dict[str, Any] = field(default_factory=dict, compare=False)

    def transform(self, values: Sequence[float]) -> tuple[float, ...]:
        """Applique la standardisation éventuelle : x' = (x - mean) / scale."""
        if self.mean is None or self.scale is None:
            return tuple(values)
        return tuple((x - m) / s for x, m, s in zip(values, self.mean, self.scale, strict=True))

    def predict(self, values: Sequence[float]) -> dict[str, float]:
        """Somme séquentielle intercept + w1*x1 + w2*x2… (même ordre qu'en Go et Rust)."""
        x = self.transform(values)
        result: dict[str, float] = {}
        for out in self.outputs:
            acc = out.intercept
            for w, xi in zip(out.weights, x, strict=True):
                acc += w * xi
            result[out.name] = acc
        return result


def _number(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ModelError(f"{where} : nombre attendu")
    try:
        number = float(value)
    except OverflowError:
        raise ModelError(f"{where} : nombre hors limites") from None
    if not math.isfinite(number):
        raise ModelError(f"{where} : nombre fini attendu")
    return number


def _numbers(value: Any, where: str, expected_len: int) -> tuple[float, ...]:
    if not isinstance(value, list):
        raise ModelError(f"{where} : tableau attendu")
    if len(value) != expected_len:
        raise ModelError(f"{where} : {len(value)} valeur(s) pour {expected_len} feature(s)")
    return tuple(_number(v, f"{where}[{i}]") for i, v in enumerate(value))


def _check_keys(obj: dict[str, Any], allowed: set[str], where: str) -> None:
    unknown = sorted(set(obj) - allowed)
    if unknown:
        raise ModelError(f"{where} : champ inconnu '{unknown[0]}'")


def _optional_text(obj: dict[str, Any], key: str, where: str) -> str | None:
    # null est toléré comme « absent », comme le font les décodeurs de Go et Rust.
    value = obj.get(key)
    if value is not None and not isinstance(value, str):
        raise ModelError(f"{where}.{key} : texte attendu")
    return value


def parse_model(doc: Any) -> LinearModel:
    """Valide un document ``linear-model.v1`` déjà décodé et retourne le modèle."""
    if not isinstance(doc, dict):
        raise ModelError("le modèle doit être un objet JSON")
    _check_keys(doc, _TOP_KEYS, "modèle")

    version = doc.get("schema_version")
    if type(version) is not int or version != SCHEMA_VERSION:
        raise ModelError(f"schema_version doit valoir {SCHEMA_VERSION}")
    model_id = doc.get("model_id")
    if not isinstance(model_id, str) or not model_id:
        raise ModelError("model_id : texte non vide attendu")
    if doc.get("kind") != KIND:
        raise ModelError(f"kind doit valoir '{KIND}'")

    features = doc.get("features")
    if not isinstance(features, list) or not features:
        raise ModelError("features : tableau non vide attendu")
    names: list[str] = []
    for i, feat in enumerate(features):
        where = f"features[{i}]"
        if not isinstance(feat, dict):
            raise ModelError(f"{where} : objet attendu")
        _check_keys(feat, _FEATURE_KEYS, where)
        name = feat.get("name")
        if not isinstance(name, str) or not NAME_RE.match(name):
            raise ModelError(f"{where}.name : identifiant attendu ([A-Za-z_][A-Za-z0-9_]*)")
        if name in names:
            raise ModelError(f"{where}.name : '{name}' en double")
        _optional_text(feat, "unit", where)
        _optional_text(feat, "description", where)
        names.append(name)
    n = len(names)

    mean: tuple[float, ...] | None = None
    scale: tuple[float, ...] | None = None
    prep = doc.get("preprocessing")
    if prep is not None:
        if not isinstance(prep, dict):
            raise ModelError("preprocessing : objet attendu")
        kind = prep.get("type")
        if kind == "none":
            _check_keys(prep, {"type"}, "preprocessing")
        elif kind == "standard_scaler":
            _check_keys(prep, {"type", "mean", "scale"}, "preprocessing")
            mean = _numbers(prep.get("mean"), "preprocessing.mean", n)
            scale = _numbers(prep.get("scale"), "preprocessing.scale", n)
            for i, s in enumerate(scale):
                if s <= 0:
                    raise ModelError(f"preprocessing.scale[{i}] : valeur strictement positive attendue")
        else:
            raise ModelError("preprocessing.type : 'none' ou 'standard_scaler' attendu")

    outputs_doc = doc.get("outputs")
    if not isinstance(outputs_doc, list) or not outputs_doc:
        raise ModelError("outputs : tableau non vide attendu")
    outputs: list[LinearOutput] = []
    for i, out in enumerate(outputs_doc):
        where = f"outputs[{i}]"
        if not isinstance(out, dict):
            raise ModelError(f"{where} : objet attendu")
        _check_keys(out, _OUTPUT_KEYS, where)
        name = out.get("name")
        if not isinstance(name, str) or not NAME_RE.match(name):
            raise ModelError(f"{where}.name : identifiant attendu ([A-Za-z_][A-Za-z0-9_]*)")
        if any(o.name == name for o in outputs):
            raise ModelError(f"{where}.name : '{name}' en double")
        if "intercept" not in out:
            raise ModelError(f"{where}.intercept : champ requis")
        unit = _optional_text(out, "unit", where)
        _optional_text(out, "description", where)
        outputs.append(
            LinearOutput(
                name=name,
                intercept=_number(out["intercept"], f"{where}.intercept"),
                weights=_numbers(out.get("weights"), f"{where}.weights", n),
                unit=unit,
            )
        )

    metadata = doc.get("metadata", {})
    if not isinstance(metadata, dict):
        raise ModelError("metadata : objet attendu")

    return LinearModel(
        model_id=model_id,
        feature_names=tuple(names),
        outputs=tuple(outputs),
        mean=mean,
        scale=scale,
        metadata=metadata,
    )


def load_model(path: str | Path) -> LinearModel:
    """Lit et valide un fichier ``linear-model.v1``. Lève :class:`ModelError`."""
    p = Path(path)
    try:
        text = p.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        raise ModelError(f"fichier modèle introuvable : {p}") from None
    except (OSError, UnicodeDecodeError) as exc:
        raise ModelError(f"fichier modèle illisible : {exc}") from None
    try:
        doc = strict_loads(text)
    except (ValueError, RecursionError) as exc:
        raise ModelError(f"JSON invalide : {exc}") from None
    return parse_model(doc)


# --------------------------------------------------------------------------- entrées


def parse_record(text: str, model: LinearModel) -> tuple[str, list[float]]:
    """Valide une ligne JSONL et retourne ``(id, valeurs dans l'ordre du modèle)``."""
    try:
        obj = strict_loads(text, ints_as_float=True)
    except (ValueError, RecursionError) as exc:
        raise InputError("invalid_json", f"JSON invalide : {exc}") from None
    if not isinstance(obj, dict):
        raise InputError("invalid_record", "la ligne doit être un objet JSON")
    record_id = obj.get("id")
    if not isinstance(record_id, str) or not record_id:
        raise InputError("missing_id", "champ 'id' absent, vide ou non textuel")
    features = obj.get("features")
    if not isinstance(features, dict):
        raise InputError("missing_features", "champ 'features' absent ou non objet", record_id)
    values: list[float] = []
    for name in model.feature_names:
        if name not in features:
            raise InputError("missing_feature", f"feature '{name}' absente", record_id)
        value = features[name]
        # Avec ints_as_float, tout nombre JSON devient float ; bool, str, None, list, dict sont rejetés.
        if type(value) is not float:
            raise InputError("invalid_value", f"feature '{name}' : nombre attendu", record_id)
        values.append(value)
    unknown = sorted(set(features) - set(model.feature_names))
    if unknown:
        raise InputError("unknown_feature", f"feature inconnue '{unknown[0]}'", record_id)
    return record_id, values


def predict_record(text: str, model: LinearModel) -> dict[str, Any]:
    """Ligne JSONL d'entrée -> ligne de prédiction (dict conforme à ``prediction.v1``)."""
    record_id, values = parse_record(text, model)
    prediction = model.predict(values)
    for name, value in prediction.items():
        if not math.isfinite(value):
            raise InputError("non_finite_prediction", f"sortie '{name}' non finie ({value})", record_id)
    return {"id": record_id, "model_id": model.model_id, "prediction": prediction}


def _iter_lines(stream: IO[bytes]) -> Iterator[tuple[int, str | None]]:
    """Numérote les lignes (à partir de 1) ; ``None`` signale une ligne non UTF-8."""
    for line_no, raw in enumerate(stream, start=1):
        if line_no == 1 and raw.startswith(b"\xef\xbb\xbf"):
            raw = raw[3:]
        try:
            yield line_no, raw.decode("utf-8")
        except UnicodeDecodeError:
            yield line_no, None


def run_predict(
    model_path: str | Path,
    input_path: str | Path = "-",
    on_error: str = "fail",
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    """Commande ``predict`` : prédictions JSONL sur stdout, journal JSONL sur stderr.

    - ``on_error="fail"`` : tout ou rien. À la première ligne invalide, rien n'est écrit
      sur stdout et le code de sortie vaut 4.
    - ``on_error="skip"`` : chaque ligne invalide produit un événement ``input_rejected``
      (niveau WARN) et les lignes valides sont écrites au fil de l'eau ; code 0.
    """
    out = stdout if stdout is not None else sys.stdout
    err = stderr if stderr is not None else sys.stderr
    if on_error not in ("fail", "skip"):
        raise ValueError("on_error doit valoir 'fail' ou 'skip'")
    started = time.perf_counter()

    def elapsed_ms() -> int:
        return int((time.perf_counter() - started) * 1000)

    try:
        model = load_model(model_path)
    except ModelError as exc:
        log_event(err, "ERROR", "predict", "model_invalid", model=str(model_path), message=str(exc))
        return EXIT_MODEL

    from_stdin = str(input_path) == "-"
    try:
        stream: IO[bytes] = sys.stdin.buffer if from_stdin else open(input_path, "rb")  # noqa: SIM115
    except OSError as exc:
        log_event(err, "ERROR", "predict", "input_unreadable", input=str(input_path), message=str(exc))
        return EXIT_INPUT

    accepted = rejected = 0
    buffered: list[str] = []
    try:
        for line_no, text in _iter_lines(stream):
            if text is not None and not text.strip():
                continue
            try:
                if text is None:
                    raise InputError("invalid_json", "ligne non encodée en UTF-8")
                result = predict_record(text.strip(), model)
            except InputError as exc:
                rejected += 1
                level = "WARN" if on_error == "skip" else "ERROR"
                log_event(
                    err,
                    level,
                    "predict",
                    "input_rejected",
                    line=line_no,
                    id=exc.record_id,
                    code=exc.code,
                    message=exc.message,
                )
                if on_error == "fail":
                    log_event(
                        err,
                        "ERROR",
                        "predict",
                        "predict_failed",
                        model_id=model.model_id,
                        accepted=accepted,
                        rejected=rejected,
                        duration_ms=elapsed_ms(),
                    )
                    return EXIT_INPUT
                continue
            accepted += 1
            line = json.dumps(result, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            if on_error == "skip":
                out.write(line + "\n")
            else:
                buffered.append(line)
    finally:
        if not from_stdin:
            stream.close()

    for line in buffered:
        out.write(line + "\n")
    out.flush()
    log_event(
        err,
        "INFO",
        "predict",
        "predict_complete",
        model_id=model.model_id,
        accepted=accepted,
        rejected=rejected,
        duration_ms=elapsed_ms(),
    )
    return EXIT_OK


# --------------------------------------------------------------------------- export


def contract_from_sklearn(
    estimator: Any,
    feature_names: Sequence[str],
    output_names: Sequence[str],
    model_id: str,
    *,
    feature_units: Sequence[str | None] | None = None,
    output_units: Sequence[str | None] | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Convertit un modèle linéaire scikit-learn en document ``linear-model.v1``.

    Accepte ``LinearRegression``/``Ridge``/``Lasso`` seuls, ou un ``Pipeline`` de la forme
    ``[StandardScaler], régression``. Les paramètres du scaler sont exportés dans
    ``preprocessing`` : la CLI applique alors la formule aux features brutes.
    """
    import numpy as np
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    scaler = None
    regressor = estimator
    if isinstance(estimator, Pipeline):
        steps = [step for _, step in estimator.steps if step not in (None, "passthrough")]
        if len(steps) == 2 and isinstance(steps[0], StandardScaler):
            scaler, regressor = steps
        elif len(steps) == 1:
            regressor = steps[0]
        else:
            raise ValueError("pipeline non exportable : attendu [StandardScaler], régression")
    if not hasattr(regressor, "coef_") or not hasattr(regressor, "intercept_"):
        raise ValueError("estimateur non entraîné ou non linéaire (coef_ / intercept_ absents)")

    coef = np.atleast_2d(np.asarray(regressor.coef_, dtype=float))
    intercept = np.atleast_1d(np.asarray(regressor.intercept_, dtype=float))
    n_features = len(feature_names)
    if coef.shape != (len(output_names), n_features):
        raise ValueError(f"coefficients de forme {coef.shape}, attendu ({len(output_names)}, {n_features})")
    if intercept.shape[0] == 1 and len(output_names) > 1:
        intercept = np.repeat(intercept, len(output_names))

    f_units = list(feature_units) if feature_units is not None else [None] * n_features
    o_units = list(output_units) if output_units is not None else [None] * len(output_names)
    doc: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "model_id": model_id,
        "kind": KIND,
        "features": [
            {"name": name, **({"unit": unit} if unit else {})}
            for name, unit in zip(feature_names, f_units, strict=True)
        ],
    }
    if scaler is not None:
        mean = scaler.mean_ if scaler.with_mean else np.zeros(n_features)
        scale = scaler.scale_ if scaler.with_std else np.ones(n_features)
        doc["preprocessing"] = {
            "type": "standard_scaler",
            "mean": [float(v) for v in mean],
            "scale": [float(v) for v in scale],
        }
    doc["outputs"] = [
        {
            "name": name,
            **({"unit": unit} if unit else {}),
            "intercept": float(intercept[i]),
            "weights": [float(w) for w in coef[i]],
        }
        for i, (name, unit) in enumerate(zip(output_names, o_units, strict=True))
    ]
    if metadata:
        doc["metadata"] = metadata
    parse_model(doc)  # garantit que l'export respecte le contrat
    return doc
