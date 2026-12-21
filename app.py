"""Flask app serving Decision_tree.pkl (scikit-learn DecisionTreeClassifier).

Run locally:  python app.py
On Render:    gunicorn app:app
"""
import os
import warnings

import numpy as np
import pickle
from flask import Flask, jsonify, render_template_string, request

warnings.filterwarnings("ignore", message="X does not have valid feature names")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(BASE_DIR, "Decision_tree.pkl"), "rb") as f:
    model = pickle.load(f)

APP_TITLE = "Loan Approval Predictor"
POSITIVE_LABEL = "Approved"   # class 1
NEGATIVE_LABEL = "Rejected"   # class 0

# ---------------------------------------------------------------------------
# Categorical encodings. Assumed to be alphabetical label encoding
# (sklearn LabelEncoder). If your notebook used different codes, edit the
# numbers here: (label shown to user, numeric code sent to the model).
# ---------------------------------------------------------------------------
GENDER = [("Female", 0), ("Male", 1)]
EDUCATION = [("Associate", 0), ("Bachelor", 1), ("Doctorate", 2), ("High School", 3), ("Master", 4)]
HOME = [("Mortgage", 0), ("Other", 1), ("Own", 2), ("Rent", 3)]
INTENT = [("Debt consolidation", 0), ("Education", 1), ("Home improvement", 2),
          ("Medical", 3), ("Personal", 4), ("Venture", 5)]
DEFAULTS = [("No", 0), ("Yes", 1)]

# (name, label, hint, kind, group, spec)
#   kind "num":    spec = (min, max, step, default)
#   kind "select": spec = (options, default_code)
# Order MUST match the model's training columns.
FEATURES = [
    ("person_age", "Age", "Years", "num", "Applicant", (18, 100, 1, 30)),
    ("person_gender", "Gender", "", "select", "Applicant", (GENDER, 0)),
    ("person_education", "Education", "Highest qualification", "select", "Applicant", (EDUCATION, 1)),
    ("person_income", "Annual income", "Per year", "num", "Applicant", (0, 10000000, 100, 60000)),
    ("person_emp_exp", "Work experience", "Years", "num", "Applicant", (0, 60, 1, 5)),
    ("person_home_ownership", "Home ownership", "", "select", "Applicant", (HOME, 3)),
    ("loan_amnt", "Loan amount", "Requested amount", "num", "Loan", (0, 1000000, 100, 10000)),
    ("loan_intent", "Loan purpose", "", "select", "Loan", (INTENT, 4)),
    ("loan_int_rate", "Interest rate %", "Annual rate", "num", "Loan", (0, 40, 0.01, 11)),
    ("loan_percent_income", "Loan % of income", "Loan amount / income, e.g. 0.17", "num", "Loan", (0, 1, 0.01, 0.17)),
    ("cb_person_cred_hist_length", "Credit history length", "Years", "num", "Credit profile", (0, 60, 1, 6)),
    ("credit_score", "Credit score", "300 – 850", "num", "Credit profile", (300, 850, 1, 650)),
    ("previous_loan_defaults_on_file", "Previous loan defaults", "Any default on file?", "select", "Credit profile", (DEFAULTS, 0)),
]
FEATURE_ORDER = [f[0] for f in FEATURES]

# One-click sample inputs (values in the same order as FEATURES).
# Approved samples were verified against the model; the last one is a rejection.
SAMPLES = {
    "approved": [
        [29, 1, 4, 100000, 15, 3, 10000, 5, 14.75, 0.10, 6, 742, 0],
        [44, 1, 2, 57000, 13, 3, 11000, 4, 10.16, 0.19, 12, 684, 0],
        [43, 1, 2, 113000, 3, 0, 9500, 3, 14.69, 0.08, 10, 602, 0],
        [45, 0, 4, 91000, 15, 2, 4000, 1, 9.83, 0.04, 8, 678, 0],
        [25, 0, 0, 30000, 11, 3, 15000, 4, 12.85, 0.50, 11, 677, 0],
    ],
    "rejected": [
        [30, 0, 1, 60000, 5, 3, 10000, 4, 11.0, 0.17, 6, 650, 1],
    ],
}

PAGE = r"""
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{{ title }}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Space+Grotesk:wght@500;700&display=swap" rel="stylesheet">
<style>
  :root{
    --bg:#0b1020; --bg2:#121a33; --card:rgba(255,255,255,.06); --line:rgba(255,255,255,.12);
    --text:#eef1fb; --muted:#9aa5c7; --accent:#7c8cff; --accent2:#4fd1c5;
    --good:#3ddc97; --bad:#ff6b81; --radius:18px;
  }
  @media (prefers-color-scheme: light){
    :root{ --bg:#f3f5fb; --bg2:#e6ebf8; --card:#ffffff; --line:#dfe4f2; --text:#141a33; --muted:#5d6890; }
  }
  *{box-sizing:border-box}
  html{background:var(--bg)}
  body{
    margin:0; font-family:Inter,system-ui,sans-serif; color:var(--text); min-height:100vh;
    background:
      radial-gradient(900px 500px at 10% -10%, rgba(124,140,255,.28), transparent 60%),
      radial-gradient(800px 500px at 100% 0%, rgba(79,209,197,.18), transparent 55%),
      linear-gradient(180deg,var(--bg),var(--bg2));
    background-attachment:fixed;
  }
  .wrap{max-width:1080px; margin:0 auto; padding:40px 16px 56px}
  header{text-align:center; margin-bottom:34px}
  .badge{display:inline-block; font-size:12px; letter-spacing:.12em; text-transform:uppercase; color:var(--accent2);
    border:1px solid var(--line); padding:6px 12px; border-radius:999px; background:var(--card)}
  h1{font-family:"Space Grotesk",Inter,sans-serif; font-size:clamp(28px,5vw,46px); margin:16px 0 8px; letter-spacing:-.02em;
    background:linear-gradient(90deg,var(--text),var(--accent)); -webkit-background-clip:text; background-clip:text; color:transparent}
  header p{color:var(--muted); max-width:560px; margin:0 auto; line-height:1.6}
  .layout{display:grid; grid-template-columns:1.6fr 1fr; gap:22px; align-items:start}
  @media (max-width:880px){ .layout{grid-template-columns:1fr} }
  .card{background:var(--card); border:1px solid var(--line); border-radius:var(--radius); padding:24px;
    backdrop-filter:blur(10px); box-shadow:0 20px 50px -25px rgba(0,0,0,.45)}
  fieldset{border:0; padding:0; margin:0 0 22px}
  legend{font-family:"Space Grotesk",sans-serif; font-weight:700; font-size:15px; margin-bottom:14px; color:var(--accent);
    display:flex; align-items:center; gap:8px; width:100%}
  legend::after{content:""; flex:1; height:1px; background:var(--line)}
  .grid{display:grid; grid-template-columns:repeat(2,1fr); gap:14px}
  @media (max-width:560px){ .grid{grid-template-columns:1fr} }
  label{display:block; font-size:13px; font-weight:600; margin-bottom:6px}
  label small{display:block; font-weight:400; color:var(--muted); margin-top:2px; min-height:1em}
  input[type=number], select{
    width:100%; padding:11px 13px; font:inherit; color:var(--text); background:rgba(127,127,160,.1);
    border:1px solid var(--line); border-radius:12px; outline:none; transition:.15s;
  }
  select option{color:#141a33}
  input:focus, select:focus{border-color:var(--accent); box-shadow:0 0 0 3px rgba(124,140,255,.25)}
  .actions{display:flex; gap:10px; margin-top:6px; flex-wrap:wrap}
  button{font:inherit; font-weight:600; border:0; border-radius:12px; padding:13px 20px; cursor:pointer; transition:.15s}
  .primary{flex:1; min-width:120px; color:#fff; background:linear-gradient(90deg,var(--accent),#5a6cff); box-shadow:0 10px 24px -10px var(--accent)}
  .primary:hover{transform:translateY(-1px)}
  .primary:disabled{opacity:.6; cursor:wait; transform:none}
  .ghost{background:transparent; color:var(--muted); border:1px solid var(--line)}
  .ghost:hover{color:var(--text)}
  .result{position:sticky; top:20px; text-align:center}
  .result h2{font-family:"Space Grotesk",sans-serif; font-size:16px; margin:0 0 18px; color:var(--muted); font-weight:500}
  .icon{width:130px; height:130px; margin:0 auto 18px; border-radius:50%; display:grid; place-items:center;
    font-size:58px; font-weight:700; background:rgba(127,127,160,.15); color:var(--muted); transition:.4s}
  .icon.good{background:rgba(61,220,151,.15); color:var(--good); box-shadow:0 0 0 10px rgba(61,220,151,.07)}
  .icon.bad{background:rgba(255,107,129,.15); color:var(--bad); box-shadow:0 0 0 10px rgba(255,107,129,.07)}
  .verdict{font-family:"Space Grotesk",sans-serif; font-size:30px; font-weight:700; margin-bottom:4px}
  .verdict.good{color:var(--good)} .verdict.bad{color:var(--bad)}
  .note{color:var(--muted); font-size:12.5px; line-height:1.55; margin-top:16px}
  .err{color:var(--bad); font-size:13px; margin-top:12px; min-height:1em}
  footer{text-align:center; color:var(--muted); font-size:12px; margin-top:30px}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <span class="badge">Decision Tree · ML</span>
    <h1>{{ title }}</h1>
    <p>Fill in the applicant and loan details to get an instant approval prediction.</p>
  </header>

  <div class="layout">
    <form id="form" class="card" autocomplete="off">
      {% for group, items in groups %}
      <fieldset>
        <legend>{{ group }}</legend>
        <div class="grid">
          {% for f in items %}
          <div>
            <label for="{{ f[0] }}">{{ f[1] }}<small>{{ f[2] }}</small></label>
            {% if f[3] == 'select' %}
            <select id="{{ f[0] }}" name="{{ f[0] }}">
              {% for text, code in f[5][0] %}
              <option value="{{ code }}" {{ 'selected' if code == f[5][1] }}>{{ text }}</option>
              {% endfor %}
            </select>
            {% else %}
            <input type="number" id="{{ f[0] }}" name="{{ f[0] }}" min="{{ f[5][0] }}" max="{{ f[5][1] }}"
                   step="{{ f[5][2] }}" value="{{ f[5][3] }}" required>
            {% endif %}
          </div>
          {% endfor %}
        </div>
      </fieldset>
      {% endfor %}
      <div class="actions">
        <button type="submit" class="primary" id="go">Predict</button>
        <button type="button" class="ghost" id="fill-ok">Fill approved sample</button>
        <button type="button" class="ghost" id="fill-no">Fill rejected sample</button>
        <button type="button" class="ghost" id="reset">Reset</button>
      </div>
      <div class="err" id="err"></div>
    </form>

    <aside class="card result">
      <h2>Decision</h2>
      <div class="icon" id="icon">?</div>
      <div class="verdict" id="verdict">Awaiting input</div>
      <p class="note">A decision tree gives a yes/no outcome rather than a confidence score.
      This is a model estimate, not a final lending decision.</p>
    </aside>
  </div>
  <footer>Built with Flask &amp; scikit-learn</footer>
</div>

<script>
const form = document.getElementById('form'), icon = document.getElementById('icon'),
      verdict = document.getElementById('verdict'), err = document.getElementById('err'),
      go = document.getElementById('go');
const defaults = {};
form.querySelectorAll('input,select').forEach(i => defaults[i.name] = i.value);

form.addEventListener('submit', async e => {
  e.preventDefault(); err.textContent = ''; go.disabled = true; go.textContent = 'Predicting…';
  const body = {}; form.querySelectorAll('input,select').forEach(i => body[i.name] = parseFloat(i.value));
  try {
    const r = await fetch('/predict', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || 'Prediction failed');
    const ok = d.prediction === 1;
    icon.className = 'icon ' + (ok ? 'good' : 'bad'); icon.textContent = ok ? '✓' : '✕';
    verdict.className = 'verdict ' + (ok ? 'good' : 'bad'); verdict.textContent = d.label;
  } catch (ex) { err.textContent = ex.message; }
  go.disabled = false; go.textContent = 'Predict';
});

const SAMPLES = {{ samples|tojson }};
const fields = [...form.querySelectorAll('input,select')];
const counters = {approved: 0, rejected: 0};
function fillSample(kind) {
  const list = SAMPLES[kind], row = list[counters[kind] % list.length];
  counters[kind]++;
  fields.forEach((el, i) => el.value = row[i]);
  err.textContent = '';
  form.requestSubmit();
}
document.getElementById('fill-ok').addEventListener('click', () => fillSample('approved'));
document.getElementById('fill-no').addEventListener('click', () => fillSample('rejected'));

document.getElementById('reset').addEventListener('click', () => {
  form.querySelectorAll('input,select').forEach(i => i.value = defaults[i.name]);
  icon.className = 'icon'; icon.textContent = '?'; verdict.className = 'verdict';
  verdict.textContent = 'Awaiting input'; err.textContent = '';
});
</script>
</body>
</html>
"""


def grouped_features():
    groups = {}
    for f in FEATURES:
        groups.setdefault(f[4], []).append(f)
    return list(groups.items())


app = Flask(__name__)


@app.route("/")
def index():
    return render_template_string(PAGE, title=APP_TITLE, groups=grouped_features(), samples=SAMPLES)


@app.route("/health")
def health():
    return jsonify(status="ok")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or request.form.to_dict()
    try:
        row = [float(data[name]) for name in FEATURE_ORDER]
    except KeyError as e:
        return jsonify(error=f"Missing field: {e.args[0]}"), 400
    except (TypeError, ValueError):
        return jsonify(error="All fields must be valid numbers."), 400

    pred = int(model.predict(np.array([row]))[0])
    return jsonify(prediction=pred, label=POSITIVE_LABEL if pred == 1 else NEGATIVE_LABEL)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
