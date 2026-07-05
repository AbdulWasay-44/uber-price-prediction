"""
Train regression models to predict Uber ride fares and save the best one.

Run:
    python src/train.py
"""

import os

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

DATA_PATH = os.path.join("data", "rides.csv")
MODEL_PATH = os.path.join("models", "uber_price_model.pkl")

NUMERIC_FEATURES = [
    "distance_km",
    "fuel_efficiency_kmpl",
    "fuel_price_per_liter",
    "fuel_used_liters",
    "duration_min",
    "surge_multiplier",
]
CATEGORICAL_FEATURES = ["traffic_level", "time_of_day", "ride_type"]
TARGET = "price"


def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run `python src/data_generator.py` first."
        )
    return pd.read_csv(path)


def build_pipeline(model) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])


def evaluate(name: str, y_test, y_pred) -> dict:
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    print(f"\n📊 {name} Performance")
    print(f"   MAE  : {mae:.2f}")
    print(f"   RMSE : {rmse:.2f}")
    print(f"   R²   : {r2:.4f}")
    return {"mae": mae, "rmse": rmse, "r2": r2}


def main():
    df = load_data()
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    candidates = {
        "LinearRegression": LinearRegression(),
        "RandomForest": RandomForestRegressor(
            n_estimators=200, max_depth=12, random_state=42, n_jobs=-1
        ),
    }

    results, pipelines = {}, {}
    for name, model in candidates.items():
        pipe = build_pipeline(model)
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        results[name] = evaluate(name, y_test, preds)
        pipelines[name] = pipe

    best_name = max(results, key=lambda n: results[n]["r2"])
    best_pipe = pipelines[best_name]
    print(f"\n🏆 Best model: {best_name} (R²={results[best_name]['r2']:.4f})")

    os.makedirs("models", exist_ok=True)
    joblib.dump(best_pipe, MODEL_PATH)
    print(f"💾 Saved best model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
