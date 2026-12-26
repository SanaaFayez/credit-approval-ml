"""Local demonstration using only fixed synthetic, anonymous example inputs."""
from pathlib import Path
import json

from flask import Flask, render_template, request
import joblib
import pandas as pd

from train_model import FEATURES

ROOT = Path(__file__).resolve().parent
app = Flask(__name__)
# Only load the artifact that train_model.py builds locally. Never load user uploads.
model = joblib.load(ROOT / "artifacts" / "model.joblib")
metrics = json.loads((ROOT / "artifacts" / "metrics.json").read_text(encoding="utf-8"))

# These manually authored combinations use anonymous domain values, not actual records.
# They cannot be interpreted as real applicant information.
EXAMPLES = {
    "alpha": ["a", 25.0, 2.1, "u", "g", "c", "v", 1.2, "t", "t", 2, "f", "g", 120, 500],
    "beta": ["b", 31.0, 8.4, "y", "p", "q", "h", .5, "f", "f", 0, "t", "s", 190, 25],
    "gamma": ["a", 42.0, 5.0, "u", "g", "k", "bb", 3.0, "t", "f", 1, "f", "p", 240, 1400],
}


@app.get("/")
def home():
    return render_template("index.html", metrics=metrics, examples=EXAMPLES, features=FEATURES)


@app.post("/predict")
def predict():
    key = request.form.get("example")
    if key not in EXAMPLES:
        return render_template("index.html", metrics=metrics, examples=EXAMPLES, features=FEATURES,
                               error="Select one of the fictional examples."), 400
    frame = pd.DataFrame([EXAMPLES[key]], columns=FEATURES)
    label = "+" if model.predict(frame)[0] == 1 else "-"
    return render_template("index.html", metrics=metrics, examples=EXAMPLES, features=FEATURES,
                           selected_example=key, result=label, values=EXAMPLES[key])


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000, debug=False)
