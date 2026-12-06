"""Export scikit-learn -> contrat linéaire : mêmes prédictions que scikit-learn."""

from __future__ import annotations

import json

import numpy as np
import pytest
from conftest import CONTRACTS
from jsonschema import Draft202012Validator
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ml_lab.data.synthetic import make_housing
from ml_lab.inference.linear import contract_from_sklearn, parse_model

FEATURES = ["surface_m2", "pieces"]
SCHEMA = Draft202012Validator(
    json.loads((CONTRACTS / "linear-model.v1.schema.json").read_text(encoding="utf-8"))
)


@pytest.fixture(scope="module")
def housing():
    df = make_housing(n=400, seed=3)
    return df[FEATURES].to_numpy(), df["prix_eur"].to_numpy()


@pytest.mark.parametrize(
    "estimator",
    [
        LinearRegression(),
        make_pipeline(StandardScaler(), LinearRegression()),
        make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
    ],
    ids=["linear", "scaler+linear", "scaler+ridge"],
)
def test_export_matches_sklearn(estimator, housing) -> None:
    X, y = housing
    estimator.fit(X, y)
    doc = contract_from_sklearn(
        estimator,
        FEATURES,
        ["prix_eur"],
        "test/run",
        feature_units=["m2", "count"],
        output_units=["EUR"],
    )
    SCHEMA.validate(doc)
    model = parse_model(json.loads(json.dumps(doc)))  # aller-retour JSON
    ref = estimator.predict(X[:50])
    ours = np.array([model.predict(row)["prix_eur"] for row in X[:50]])
    np.testing.assert_allclose(ours, ref, rtol=1e-9, atol=1e-6)


def test_multi_output_export(housing) -> None:
    """Deux sorties (ex. deux horizons) : une entrée par sortie dans ``outputs``."""
    X, y = housing
    Y = np.column_stack([y, 0.5 * y + 1000])
    est = make_pipeline(StandardScaler(), LinearRegression()).fit(X, Y)
    doc = contract_from_sklearn(est, FEATURES, ["h1", "h2"], "test/multi")
    model = parse_model(doc)
    ref = est.predict(X[:10])
    ours = np.array([[model.predict(r)["h1"], model.predict(r)["h2"]] for r in X[:10]])
    np.testing.assert_allclose(ours, ref, rtol=1e-9, atol=1e-6)


def test_synthetic_coefficients_are_recovered() -> None:
    df = make_housing(n=500, seed=1, noise_std=0.0)
    est = LinearRegression().fit(df[FEATURES], df["prix_eur"])
    np.testing.assert_allclose(est.coef_, [1800.0, 5000.0], rtol=1e-9)
    assert est.intercept_ == pytest.approx(20000.0, abs=1e-4)
