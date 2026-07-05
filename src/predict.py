"""
Predict the price of an Uber ride from distance, fuel efficiency, and fuel price.

Run:
    python src/predict.py --distance 12.5 --fuel_efficiency 15 --fuel_price 105
"""

import argparse
import os

import joblib
import pandas as pd

MODEL_PATH = os.path.join("models", "uber_price_model.pkl")

TRAFFIC_FACTORS = {"Low": 1.0, "Medium": 1.15, "High": 1.35}


def load_model(path: str = MODEL_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Model not found at {path}. Run `python src/train.py` first."
        )
    return joblib.load(path)


def predict_price(
    model,
    distance_km: float,
    fuel_efficiency_kmpl: float,
    fuel_price_per_liter: float,
    duration_min: float = None,
    traffic_level: str = "Medium",
    time_of_day: str = "Afternoon",
    ride_type: str = "Sedan",
    surge_multiplier: float = 1.0,
):
    """Return (predicted_price, fuel_used_liters)."""
    fuel_used_liters = distance_km / fuel_efficiency_kmpl

    if duration_min is None:
        traffic_factor = TRAFFIC_FACTORS.get(traffic_level, 1.15)
        avg_speed = 25 / traffic_factor  # assumed average city speed (km/h)
        duration_min = (distance_km / avg_speed) * 60

    row = pd.DataFrame(
        [
            {
                "distance_km": distance_km,
                "fuel_efficiency_kmpl": fuel_efficiency_kmpl,
                "fuel_price_per_liter": fuel_price_per_liter,
                "fuel_used_liters": fuel_used_liters,
                "duration_min": duration_min,
                "surge_multiplier": surge_multiplier,
                "traffic_level": traffic_level,
                "time_of_day": time_of_day,
                "ride_type": ride_type,
            }
        ]
    )

    price = model.predict(row)[0]
    return round(float(price), 2), round(fuel_used_liters, 3)


def main():
    parser = argparse.ArgumentParser(description="Predict Uber ride price.")
    parser.add_argument("--distance", type=float, required=True, help="Distance in km")
    parser.add_argument(
        "--fuel_efficiency", type=float, required=True, help="Fuel efficiency in km/l"
    )
    parser.add_argument(
        "--fuel_price", type=float, required=True, help="Fuel price per liter"
    )
    parser.add_argument(
        "--duration", type=float, default=None, help="Trip duration in minutes (optional)"
    )
    parser.add_argument(
        "--traffic", type=str, default="Medium", choices=["Low", "Medium", "High"]
    )
    parser.add_argument(
        "--time_of_day",
        type=str,
        default="Afternoon",
        choices=["Morning", "Afternoon", "Evening", "Night"],
    )
    parser.add_argument(
        "--ride_type", type=str, default="Sedan", choices=["Mini", "Sedan", "SUV"]
    )
    parser.add_argument("--surge", type=float, default=1.0, help="Surge multiplier")

    args = parser.parse_args()
    model = load_model()

    price, fuel_used = predict_price(
        model,
        distance_km=args.distance,
        fuel_efficiency_kmpl=args.fuel_efficiency,
        fuel_price_per_liter=args.fuel_price,
        duration_min=args.duration,
        traffic_level=args.traffic,
        time_of_day=args.time_of_day,
        ride_type=args.ride_type,
        surge_multiplier=args.surge,
    )

    print("\n🚕 Uber Fare Prediction")
    print(f"   Distance          : {args.distance} km")
    print(f"   Fuel Efficiency   : {args.fuel_efficiency} km/l")
    print(f"   Fuel Used         : {fuel_used} L")
    print(f"   Fuel Price        : {args.fuel_price} per liter")
    print(f"   Ride Type         : {args.ride_type}")
    print(f"   Predicted Price   : {price}")


if __name__ == "__main__":
    main()
