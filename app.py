import os
import pickle

import pandas as pd
from flask import Flask, render_template, request

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(BASE_DIR, "Decision_tree.pkl"), "rb") as f:
    model = pickle.load(f)

# Column order must match the training data exactly.
FEATURES = list(model.feature_names_in_)

# ---------------------------------------------------------------------------
# Category -> number encodings.
# These assume alphabetical LabelEncoder codes. If you encoded differently in
# your notebook, edit the numbers below to match (print `le.classes_`).
# ---------------------------------------------------------------------------
GENDER = {"Female": 0, "Male": 1}
EDUCATION = {"Associate": 0, "Bachelor": 1, "Doctorate": 2, "High School": 3, "Master": 4}
HOME = {"Mortgage": 0, "Other": 1, "Own": 2, "Rent": 3}
INTENT = {
    "Debt Consolidation": 0,
    "Education": 1,
    "Home Improvement": 2,
    "Medical": 3,
    "Personal": 4,
    "Venture": 5,
}
DEFAULTS = {"No": 0, "Yes": 1}

CHOICES = {
    "person_gender": GENDER,
    "person_education": EDUCATION,
    "person_home_ownership": HOME,
    "loan_intent": INTENT,
    "previous_loan_defaults_on_file": DEFAULTS,
}


def build_row(form):
    row = {}
    for name in FEATURES:
        value = form.get(name, "").strip()
        if name in CHOICES:
            row[name] = CHOICES[name][value]
        else:
            row[name] = float(value)
    return pd.DataFrame([row], columns=FEATURES)


@app.route("/", methods=["GET", "POST"])
def index():
    result, error = None, None
    values = request.form if request.method == "POST" else {}
    if request.method == "POST":
        try:
            X = build_row(request.form)
            pred = int(model.predict(X)[0])
            proba = float(model.predict_proba(X)[0][pred]) * 100
            result = {"approved": pred == 1, "confidence": round(proba, 1)}
        except (KeyError, ValueError):
            error = "Please fill in every field with valid values."
    return render_template(
        "index.html",
        result=result,
        error=error,
        values=values,
        choices={k: list(v) for k, v in CHOICES.items()},
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
