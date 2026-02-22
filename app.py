"""
app.py
Flask backend for Cricket Match Win Prediction Web App.

Run: python app.py
Then open http://127.0.0.1:5000 in your browser.
"""
from flask import Flask, render_template, request
import pickle
import os
import numpy as np

app = Flask(__name__)

# Load model at startup
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.pkl")
model = None
if os.path.exists(MODEL_PATH):
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
else:
    # If model isn't present, instructive message; model.py should be run first.
    print("Warning: model.pkl not found. Run 'python model.py' to create it.")


def safe_float(val, default=None):
    try:
        return float(val)
    except (ValueError, TypeError):
        return default


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    # Read and validate inputs
    try:
        target_runs = int(request.form.get("target_runs", ""))
        current_score = int(request.form.get("current_score", ""))
        overs_completed = safe_float(request.form.get("overs_completed", ""))
        wickets_lost = int(request.form.get("wickets_lost", ""))
    except Exception:
        return render_template("result.html", error="Invalid input. Please enter numeric values.")

    # Basic validation
    errors = []
    if target_runs <= 0:
        errors.append("Target runs must be positive.")
    if current_score < 0:
        errors.append("Current score cannot be negative.")
    if overs_completed is None or overs_completed < 0 or overs_completed > 50:
        errors.append("Overs completed must be between 0 and 50.")
    if wickets_lost < 0 or wickets_lost > 10:
        errors.append("Wickets lost must be between 0 and 10.")
    if current_score >= target_runs:
        errors.append("Current score already meets or exceeds target; chase is complete.")

    if errors:
        return render_template("result.html", error="; ".join(errors))

    # Calculations
    required_runs = max(0, target_runs - current_score)
    remaining_overs = max(0.0, 50.0 - overs_completed)
    if remaining_overs <= 0:
        required_rr = float('inf')
    else:
        required_rr = required_runs / remaining_overs

    # Prediction
    if model is None:
        return render_template("result.html", error="Model not loaded. Run 'python model.py' first.")

    X = np.array([[target_runs, current_score, overs_completed, wickets_lost]])
    try:
        proba = model.predict_proba(X)[0][1]
        pred = int(model.predict(X)[0])
    except Exception:
        return render_template("result.html", error="Prediction failed due to model error.")

    win_text = "WIN" if pred == 1 else "LOSE"
    win_color = "green" if pred == 1 else "red"
    prob_percent = round(proba * 100, 2)

    # Situation message logic
    if prob_percent >= 70 and required_rr <= 6 and wickets_lost <= 4:
        situation = "Chase looks comfortable"
    elif prob_percent >= 40 and (required_rr <= 8 or wickets_lost <= 6):
        situation = "Chase is challenging"
    else:
        situation = "Chase is very difficult"

    return render_template(
        "result.html",
        target_runs=target_runs,
        current_score=current_score,
        overs_completed=overs_completed,
        wickets_lost=wickets_lost,
        required_runs=required_runs,
        required_rr=("%.2f" % required_rr) if np.isfinite(required_rr) else "-",
        win_text=win_text,
        win_color=win_color,
        prob_percent=prob_percent,
        situation=situation,
    )


if __name__ == "__main__":
    # Run the Flask dev server
    app.run(debug=True)
