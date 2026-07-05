# 🚕 Uber Ride Price Prediction

A machine learning project that predicts the price of an Uber ride using
**distance traveled**, **vehicle fuel efficiency**, and **fuel consumed**
(along with a few supporting ride-context features such as traffic, time
of day, and ride type).

Since real Uber trip-level fare data isn't publicly available, this project
includes a **synthetic data generator** that models realistic fare behavior,
so the whole pipeline — data → training → prediction — works out of the box.

---

## 📌 How Price Is Modeled

The core idea requested for this project: the fare should depend on how far
the vehicle traveled, how fuel-efficient it is, and how much fuel that trip
actually consumed.

```
fuel_used_liters = distance_km / fuel_efficiency_kmpl
fuel_cost        = fuel_used_liters * fuel_price_per_liter

price ≈ base_fare
      + (per_km_rate * distance_km * traffic_factor)
      + (fuel_cost * fuel_markup)
      + (duration_min * per_min_rate)
      → adjusted by surge_multiplier, plus small random noise
```

The synthetic generator (`src/data_generator.py`) implements this formula
with randomized, realistic ranges. The ML model then **learns** the
underlying relationship purely from the generated data (it is never given
the formula directly) — so it behaves like a genuine regression project.

### Features used by the model

| Feature | Description |
|---|---|
| `distance_km` | Distance from pickup to drop-off |
| `fuel_efficiency_kmpl` | Vehicle's fuel efficiency (km per liter) |
| `fuel_price_per_liter` | Current fuel price |
| `fuel_used_liters` | Derived: `distance_km / fuel_efficiency_kmpl` |
| `duration_min` | Estimated trip duration |
| `surge_multiplier` | Demand-based surge pricing factor |
| `traffic_level` | Low / Medium / High |
| `time_of_day` | Morning / Afternoon / Evening / Night |
| `ride_type` | Mini / Sedan / SUV |

**Target:** `price`

---

## 🗂 Project Structure

```
uber-price-prediction/
├── data/
│   └── rides.csv                 # generated dataset (created by data_generator.py)
├── models/
│   └── uber_price_model.pkl      # trained model (created by train.py)
├── notebooks/
│   └── EDA.ipynb                 # optional exploratory data analysis
├── src/
│   ├── __init__.py
│   ├── data_generator.py         # synthetic dataset generator
│   ├── train.py                  # trains & evaluates regression models
│   └── predict.py                # CLI prediction script
├── templates/
│   └── index.html                # web UI for Flask app
├── static/
│   └── style.css
├── tests/
│   └── test_predict.py           # unit tests (pytest)
├── app.py                        # Flask web app
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

---

## ⚙️ Setup

```bash
# 1. Clone the repo
git clone https://github.com/<your-username>/uber-price-prediction.git
cd uber-price-prediction

# 2. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate     # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 🚀 Usage

### 1. Generate the synthetic dataset

```bash
python src/data_generator.py
```
This creates `data/rides.csv` with 5,000 synthetic rides.

### 2. Train the model

```bash
python src/train.py
```
Trains both a Linear Regression and a Random Forest model, prints
evaluation metrics (MAE, RMSE, R²), and saves the best-performing pipeline
to `models/uber_price_model.pkl`.

### 3. Predict a fare from the command line

```bash
python src/predict.py --distance 12.5 --fuel_efficiency 15 --fuel_price 105
```

Optional flags:

```bash
python src/predict.py \
  --distance 20 \
  --fuel_efficiency 18 \
  --fuel_price 108 \
  --traffic High \
  --time_of_day Evening \
  --ride_type SUV \
  --surge 1.5
```

### 4. Run the web app (optional)

```bash
python app.py
```
Then open **http://127.0.0.1:5000** in your browser and fill in the form.

### 5. Run tests

```bash
pytest tests/
```

---

## 📊 Example Output

```
📊 RandomForest Performance
   MAE  : 3.42
   RMSE : 5.10
   R²   : 0.9731

🏆 Best model: RandomForest (R²=0.9731)
💾 Saved best model to models/uber_price_model.pkl
```

```
🚕 Uber Fare Prediction
   Distance          : 12.5 km
   Fuel Efficiency   : 15 km/l
   Fuel Used         : 0.833 L
   Fuel Price        : 105 per liter
   Predicted Price   : 218.47
```

---

## 🔧 Customization

- **Use real data:** replace `data/rides.csv` with your own dataset that has
  the same column names, then re-run `python src/train.py`.
- **Adjust pricing assumptions:** edit `RIDE_TYPES`, `TRAFFIC_LEVELS`, or the
  pricing formula in `src/data_generator.py`.
- **Try other models:** add entries to the `candidates` dict in
  `src/train.py` (e.g. `GradientBoostingRegressor`, `XGBRegressor`).

---

## 🛠 Tech Stack

- Python 3.9+
- pandas, numpy
- scikit-learn (Linear Regression, Random Forest)
- Flask (web UI)
- pytest (testing)

---

## 📄 License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
