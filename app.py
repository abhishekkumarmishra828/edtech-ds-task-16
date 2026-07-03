"""
Task 16: Basic Model Deployment App

Run:
    python train_model.py
    python app.py

Open:
    http://localhost:5000

The app uses Flask when available. If Flask is not installed, it falls back to
Python's built-in HTTP server while still loading the Pickle model.
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs
import html
import pickle

import numpy as np

from train_model import FEATURE_COLUMNS


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "loan_approval_model.pkl"


def load_model() -> dict:
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model pickle not found. Run python train_model.py first.")
    with MODEL_PATH.open("rb") as file:
        return pickle.load(file)


def sigmoid(value: np.ndarray) -> np.ndarray:
    value = np.clip(value, -40, 40)
    return 1 / (1 + np.exp(-value))


def predict_probability(model: dict, x: np.ndarray) -> np.ndarray:
    mean = np.array(model["mean"], dtype=float)
    std = np.array(model["std"], dtype=float)
    weights = np.array(model["weights"], dtype=float)
    bias = float(model["bias"])
    x_scaled = (x - mean) / std
    return sigmoid(x_scaled @ weights + bias)


def make_prediction(form_data: dict[str, str]) -> dict[str, str | float]:
    model = load_model()
    values = []
    for column in FEATURE_COLUMNS:
        raw_value = form_data.get(column, "0")
        values.append(float(raw_value))
    x = np.array([values], dtype=float)
    probability = float(predict_probability(model, x)[0])
    prediction = int(probability >= 0.5)
    return {
        "label": "Approved" if prediction == 1 else "Rejected",
        "probability": round(probability, 4),
        "confidence_percent": round(probability * 100 if prediction == 1 else (1 - probability) * 100, 2),
    }


def render_page(result: dict[str, str | float] | None = None, error: str | None = None) -> str:
    result_html = ""
    if result:
        result_html = f"""
        <section class="result">
          <h2>Prediction: {html.escape(str(result["label"]))}</h2>
          <p>Approval probability: {result["probability"]}</p>
          <p>Confidence: {result["confidence_percent"]}%</p>
        </section>
        """
    if error:
        result_html = f'<section class="result error"><h2>Error</h2><p>{html.escape(error)}</p></section>'

    fields = {
        "age": 32,
        "income": 72000,
        "credit_score": 710,
        "loan_amount": 180000,
        "existing_debt": 25000,
        "years_employed": 6,
        "missed_payments": 0,
    }
    inputs = "\n".join(
        f"""
        <label>{label.replace("_", " ").title()}
          <input type="number" step="0.01" name="{label}" value="{value}" required>
        </label>
        """
        for label, value in fields.items()
    )

    return f"""
    <!doctype html>
    <html lang="en">
    <head>
      <meta charset="utf-8">
      <meta name="viewport" content="width=device-width, initial-scale=1">
      <title>Loan Approval Predictor</title>
      <link rel="stylesheet" href="/static/style.css">
    </head>
    <body>
      <main class="shell">
        <section class="hero">
          <p class="eyebrow">Task 16 Model Deployment</p>
          <h1>Loan Approval Predictor</h1>
          <p>Enter applicant details and get a real-time prediction from a Pickle-loaded model.</p>
        </section>
        <form method="post" class="card">
          {inputs}
          <button type="submit">Predict</button>
        </form>
        {result_html}
      </main>
    </body>
    </html>
    """


try:
    from flask import Flask, request

    app = Flask(__name__)

    @app.route("/", methods=["GET", "POST"])
    def index():
        if request.method == "POST":
            try:
                result = make_prediction(request.form.to_dict())
                return render_page(result=result)
            except Exception as exc:
                return render_page(error=str(exc))
        return render_page()

    @app.route("/api/predict", methods=["POST"])
    def api_predict():
        try:
            data = request.get_json(silent=True) or request.form.to_dict()
            return make_prediction(data)
        except Exception as exc:
            return {"error": str(exc)}, 400

except Exception:
    app = None


class FallbackHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/static/style.css":
            css_path = BASE_DIR / "static" / "style.css"
            self.send_response(200)
            self.send_header("Content-Type", "text/css")
            self.end_headers()
            self.wfile.write(css_path.read_bytes())
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.end_headers()
        self.wfile.write(render_page().encode("utf-8"))

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length).decode("utf-8")
        form_data = {key: values[0] for key, values in parse_qs(body).items()}
        try:
            result = make_prediction(form_data)
            page = render_page(result=result)
        except Exception as exc:
            page = render_page(error=str(exc))
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.end_headers()
        self.wfile.write(page.encode("utf-8"))


if __name__ == "__main__":
    if app is not None:
        app.run(debug=False, port=5000, use_reloader=False)
    else:
        server = HTTPServer(("localhost", 5000), FallbackHandler)
        print("Flask not available. Fallback app running at http://localhost:5000")
        server.serve_forever()
