import os
import pickle
import numpy as np
import pandas as pd
from flask import Flask, render_template, request

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "Decision_tree.pkl")

# Keep this order identical to the order used while training the model.
FEATURES = [
    "person_age",
    "person_gender",
    "person_education",
    "person_income",
    "person_emp_exp",
    "person_home_ownership",
    "loan_amnt",
    "loan_intent",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length",
    "credit_score",
    "previous_loan_defaults_on_file",
]

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    probability = None
    error = None

    if request.method == "POST":
        try:
            values = {}
            for feature in FEATURES:
                raw = request.form.get(feature, "").strip()
                if raw == "":
                    raise ValueError(f"Please enter a value for {feature.replace('_', ' ')}.")
                values[feature] = float(raw)

            input_df = pd.DataFrame([[values[f] for f in FEATURES]], columns=FEATURES)

            # If the saved estimator was trained with feature names, this preserves them.
            result = int(model.predict(input_df)[0])
            prediction = "Loan Approved" if result == 1 else "Loan Not Approved"

            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(input_df)[0]
                probability = round(float(np.max(probs)) * 100, 2)

        except ValueError as exc:
            error = str(exc)
        except Exception as exc:
            error = (
                "The model could not process these values. Check that categorical "
                "fields use the same numeric encoding used during model training. "
                f"Technical detail: {exc}"
            )

    return render_template(
        "index.html",
        features=FEATURES,
        prediction=prediction,
        probability=probability,
        error=error,
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
