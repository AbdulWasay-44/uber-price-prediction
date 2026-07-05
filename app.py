"""
Simple Flask web app for Uber ride fare prediction.

Run:
    python app.py
Then open http://127.0.0.1:5000
"""

from flask import Flask, render_template, request

from src.predict import load_model, predict_price

app = Flask(__name__)
model = None  # loaded in __main__ / on first request


def get_model():
    global model
    if model is None:
        model = load_model()
    return model


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    form_data = request.form if request.method == "POST" else {}

    if request.method == "POST":
        try:
            distance = float(request.form["distance"])
            fuel_efficiency = float(request.form["fuel_efficiency"])
            fuel_price = float(request.form["fuel_price"])
            traffic = request.form.get("traffic", "Medium")
            time_of_day = request.form.get("time_of_day", "Afternoon")
            ride_type = request.form.get("ride_type", "Sedan")
            surge = float(request.form.get("surge", 1.0))

            price, fuel_used = predict_price(
                get_model(),
                distance_km=distance,
                fuel_efficiency_kmpl=fuel_efficiency,
                fuel_price_per_liter=fuel_price,
                traffic_level=traffic,
                time_of_day=time_of_day,
                ride_type=ride_type,
                surge_multiplier=surge,
            )
            result = {"price": price, "fuel_used": fuel_used}
        except FileNotFoundError as e:
            result = {"error": str(e)}
        except Exception as e:
            result = {"error": f"Invalid input: {e}"}

    return render_template("index.html", result=result, form_data=form_data)


if __name__ == "__main__":
    get_model()
    app.run(debug=True)
