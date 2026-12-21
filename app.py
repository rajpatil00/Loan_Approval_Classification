
import os
import pickle
import numpy as np
import pandas as pd
from flask import Flask, render_template, request

app = Flask(__name__)

# Load trained model
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "Decision_tree.pkl")

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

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
    "previous_loan_defaults_on_file"
]

@app.route("/", methods=["GET", "POST"])
def index():

    prediction = None
    probability = None
    error = None

    if request.method == "POST":
        try:
            values = []

            for feature in FEATURES:
                value = request.form.get(feature, "").strip()

                if not value:
                    raise ValueError(f"Enter {feature.replace('_', ' ')}")

                values.append(float(value))

            input_data = pd.DataFrame(
                [values],
                columns=FEATURES
            )

            result = model.predict(input_data)[0]

            prediction = (
                "Loan Approved" if result == 1
                else "Loan Not Approved"
            )

            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(input_data)[0]
                probability = round(float(np.max(probs)) * 100, 2)

        except ValueError as e:
            error = str(e)

        except Exception as e:
            error = str(e)

    return render_template(
        "index.html",
        prediction=prediction,
        probability=probability,
        error=error
    )


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )
