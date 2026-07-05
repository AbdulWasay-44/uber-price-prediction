"""
Synthetic Uber Ride Dataset Generator
--------------------------------------
Generates a realistic synthetic dataset for Uber ride fare prediction,
driven primarily by distance traveled, vehicle fuel efficiency, and the
fuel consumed over that distance.

Run:
    python src/data_generator.py
"""

import os

import numpy as np
import pandas as pd

RANDOM_SEED = 42
N_SAMPLES = 5000

RIDE_TYPES = {
    "Mini":  {"base_fare": 40, "per_km": 8,  "fuel_eff_range": (16, 22)},
    "Sedan": {"base_fare": 60, "per_km": 11, "fuel_eff_range": (12, 17)},
    "SUV":   {"base_fare": 90, "per_km": 15, "fuel_eff_range": (8, 12)},
}

TRAFFIC_LEVELS = ["Low", "Medium", "High"]
TRAFFIC_FACTORS = {"Low": 1.0, "Medium": 1.15, "High": 1.35}
TIME_OF_DAY = ["Morning", "Afternoon", "Evening", "Night"]


def generate_dataset(n: int = N_SAMPLES, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Generate `n` synthetic Uber ride records."""
    rng = np.random.default_rng(seed)
    rows = []

    for _ in range(n):
        ride_type = rng.choice(list(RIDE_TYPES.keys()), p=[0.5, 0.35, 0.15])
        cfg = RIDE_TYPES[ride_type]

        # Distance: mostly short city trips, occasional long ones
        distance_km = round(min(rng.exponential(scale=6) + 0.5, 60), 2)

        fuel_efficiency_kmpl = round(rng.uniform(*cfg["fuel_eff_range"]), 2)
        fuel_price_per_liter = round(rng.uniform(95, 110), 2)

        fuel_used_liters = round(distance_km / fuel_efficiency_kmpl, 3)
        fuel_cost = fuel_used_liters * fuel_price_per_liter

        traffic_level = rng.choice(TRAFFIC_LEVELS, p=[0.4, 0.4, 0.2])
        traffic_factor = TRAFFIC_FACTORS[traffic_level]

        time_of_day = rng.choice(TIME_OF_DAY)
        surge_multiplier = rng.choice(
            [1.0, 1.0, 1.0, 1.2, 1.5, 2.0],
            p=[0.55, 0.15, 0.10, 0.10, 0.07, 0.03],
        )

        avg_speed_kmph = rng.uniform(15, 45) / traffic_factor
        duration_min = round((distance_km / avg_speed_kmph) * 60, 1)

        base_fare = cfg["base_fare"]
        per_km = cfg["per_km"]

        price = (
            base_fare
            + per_km * distance_km * traffic_factor
            + fuel_cost * 1.2
            + duration_min * 1.5
        ) * surge_multiplier

        # small realistic noise
        price += rng.normal(0, price * 0.03)
        price = max(round(price, 2), base_fare)

        rows.append(
            {
                "distance_km": distance_km,
                "fuel_efficiency_kmpl": fuel_efficiency_kmpl,
                "fuel_price_per_liter": fuel_price_per_liter,
                "fuel_used_liters": fuel_used_liters,
                "traffic_level": traffic_level,
                "time_of_day": time_of_day,
                "ride_type": ride_type,
                "surge_multiplier": float(surge_multiplier),
                "duration_min": duration_min,
                "price": price,
            }
        )

    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = generate_dataset()
    os.makedirs("data", exist_ok=True)
    out_path = os.path.join("data", "rides.csv")
    df.to_csv(out_path, index=False)
    print(f"✅ Generated {len(df)} synthetic rides -> {out_path}")
    print(df.head())
