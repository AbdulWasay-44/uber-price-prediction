"""
Unit tests for the Uber price prediction pipeline.

Run:
    pytest tests/
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from sklearn.linear_model import LinearRegression

from src.data_generator import generate_dataset
from src.train import CATEGORICAL_FEATURES, NUMERIC_FEATURES, build_pipeline
from src.predict import predict_price


def test_generate_dataset_shape():
    df = generate_dataset(n=100)
    assert len(df) == 100
    assert "price" in df.columns
    assert (df["price"] > 0).all()


def test_fuel_used_calculation():
    df = generate_dataset(n=50)
    expected = df["distance_km"] / df["fuel_efficiency_kmpl"]
    assert ((df["fuel_used_liters"] - expected).abs() < 0.01).all()


def test_pipeline_trains_and_predicts():
    df = generate_dataset(n=200)
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df["price"]

    pipe = build_pipeline(LinearRegression())
    pipe.fit(X, y)
    preds = pipe.predict(X)

    assert len(preds) == len(y)


def test_predict_price_function():
    df = generate_dataset(n=300)
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df["price"]

    pipe = build_pipeline(LinearRegression())
    pipe.fit(X, y)

    price, fuel_used = predict_price(
        pipe,
        distance_km=10,
        fuel_efficiency_kmpl=15,
        fuel_price_per_liter=100,
    )

    assert price > 0
    assert round(fuel_used, 3) == round(10 / 15, 3)
