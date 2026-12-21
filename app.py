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
<link href="https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,800&family=Manrope:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
  :root{
    --paper:#f6f1e7; --paper2:#efe8d9; --ink:#17211b; --muted:#6a7268; --line:#ddd4c0;
    --card:#fffdf8; --green:#1f5d45; --green2:#2f7d5f; --gold:#c8963e; --red:#b3402f;
    --radius:16px;
  }
  @media (prefers-color-scheme: dark){
    :root{ --paper:#0f1713; --paper2:#14201a; --ink:#ece8dc; --muted:#98a396; --line:#27352d;
      --card:#17221c; --green:#59c597; --green2:#3ea67b; --gold:#e0b25f; --red:#ee7b69; }
  }
  *{box-sizing:border-box}
  html{background:var(--paper)}
  body{margin:0; color:var(--ink); font-family:Manrope,system-ui,sans-serif; min-height:100vh;
    background:
      radial-gradient(700px 380px at 85% -5%, rgba(200,150,62,.16), transparent 60%),
      radial-gradient(600px 400px at -5% 10%, rgba(47,125,95,.14), transparent 60%),
      var(--paper)}
  .wrap{max-width:1120px; margin:0 auto; padding:28px 16px 60px}
  nav{display:flex; align-items:center; justify-content:space-between; margin-bottom:38px}
  .brand{display:flex; align-items:center; gap:10px; font-family:Fraunces,serif; font-weight:800; font-size:21px}
  .logo{width:34px; height:34px; border-radius:10px; background:var(--green); color:var(--paper); display:grid; place-items:center; font-size:18px}
  .tag{font-size:12px; color:var(--muted); border:1px solid var(--line); padding:6px 12px; border-radius:999px; background:var(--card)}
  .hero{max-width:640px; margin-bottom:30px}
  .hero h1{font-family:Fraunces,serif; font-weight:800; font-size:clamp(34px,6vw,58px); line-height:1.04; margin:0 0 14px; letter-spacing:-.02em}
  .hero h1 em{font-style:normal; color:var(--green2)}
  .hero p{color:var(--muted); font-size:16px; line-height:1.65; margin:0}
  .layout{display:grid; grid-template-columns:1.55fr 1fr; gap:24px; align-items:start}
  @media (max-width:900px){ .layout{grid-template-columns:1fr} }
  .sec{background:var(--card); border:1px solid var(--line); border-radius:var(--radius); padding:22px; margin-bottom:16px}
  .sec-h{display:flex; align-items:center; gap:12px; margin-bottom:18px}
  .num{width:30px; height:30px; border-radius:50%; background:var(--green); color:var(--paper); font-weight:700; font-size:14px; display:grid; place-items:center}
  .sec-h h3{margin:0; font-family:Fraunces,serif; font-size:19px}
  .grid{display:grid; grid-template-columns:repeat(2,1fr); gap:16px}
  @media (max-width:560px){ .grid{grid-template-columns:1fr} }
  label.l{display:block; font-size:13px; font-weight:700; margin-bottom:6px}
  label.l small{font-weight:500; color:var(--muted); margin-left:6px}
  input[type=number], select{
    width:100%; padding:12px 14px; font:inherit; font-size:15px; color:var(--ink); background:var(--paper);
    border:1.5px solid var(--line); border-radius:12px; outline:none; transition:.15s; appearance:none}
  select{background-image:linear-gradient(45deg,transparent 50%,var(--muted) 50%),linear-gradient(135deg,var(--muted) 50%,transparent 50%);
    background-position:calc(100% - 18px) 50%,calc(100% - 13px) 50%; background-size:5px 5px; background-repeat:no-repeat; padding-right:34px}
  input:focus, select:focus{border-color:var(--green2); box-shadow:0 0 0 4px rgba(47,125,95,.16)}
  .seg{display:flex; background:var(--paper); border:1.5px solid var(--line); border-radius:12px; padding:3px; gap:3px}
  .seg input{position:absolute; opacity:0; pointer-events:none}
  .seg label{flex:1; text-align:center; padding:9px 6px; border-radius:9px; font-size:14px; font-weight:600; cursor:pointer; color:var(--muted); transition:.15s}
  .seg input:checked + label{background:var(--green); color:var(--paper)}
  .seg input:focus-visible + label{outline:2px solid var(--green2)}
  .bar{display:flex; flex-wrap:wrap; gap:10px; align-items:center}
  button{font:inherit; font-weight:700; border:0; border-radius:12px; padding:14px 22px; cursor:pointer; transition:.15s}
  .primary{flex:1; min-width:150px; background:var(--green); color:var(--paper); font-size:16px}
  .primary:hover{transform:translateY(-1px); box-shadow:0 12px 22px -12px var(--green)}
  .primary:disabled{opacity:.6; cursor:wait; transform:none}
  .soft{background:transparent; color:var(--ink); border:1.5px solid var(--line); font-size:14px; padding:12px 16px}
  .soft:hover{border-color:var(--green2)}
  .err{color:var(--red); font-size:13px; margin-top:10px; min-height:1em}
  .slip{position:sticky; top:20px; background:var(--card); border:1px solid var(--line); border-radius:var(--radius); overflow:hidden}
  .slip-top{padding:20px 22px; border-bottom:2px dashed var(--line); display:flex; justify-content:space-between; align-items:center}
  .slip-top b{font-family:Fraunces,serif; font-size:17px}
  .slip-top span{font-size:12px; color:var(--muted)}
  .stamp-area{height:190px; display:grid; place-items:center}
  .stamp{font-family:Fraunces,serif; font-weight:800; font-size:34px; letter-spacing:.08em; text-transform:uppercase;
    border:5px double currentColor; border-radius:12px; padding:10px 22px; color:var(--muted); opacity:.55; transform:rotate(-6deg); transition:.35s}
  .stamp.good{color:var(--green2); opacity:1; animation:pop .45s}
  .stamp.bad{color:var(--red); opacity:1; animation:pop .45s}
  @keyframes pop{0%{transform:rotate(-6deg) scale(1.6); opacity:0} 100%{transform:rotate(-6deg) scale(1)}}
  .rows{padding:6px 22px 18px; border-top:2px dashed var(--line)}
  .rows div{display:flex; justify-content:space-between; padding:9px 0; font-size:14px; border-bottom:1px solid var(--line)}
  .rows div:last-child{border:0}
  .rows span{color:var(--muted)} .rows b{font-weight:700}
  .fine{padding:0 22px 20px; font-size:12px; color:var(--muted); line-height:1.55}
  footer{text-align:center; color:var(--muted); font-size:12px; margin-top:34px}
</style>
</head>
<body>
<div class="wrap">
  <nav>
    <div class="brand"><div class="logo">◆</div>LoanLens</div>
    <span class="tag">Decision Tree model</span>
  </nav>

  <section class="hero">
    <h1>Will the loan be <em>approved?</em></h1>
    <p>Enter the applicant, loan and credit details. The model returns an instant approve or reject decision.</p>
  </section>

  <div class="layout">
    <form id="form" autocomplete="off">
      {% for group, items in groups %}
      <div class="sec">
        <div class="sec-h"><div class="num">{{ loop.index }}</div><h3>{{ group }}</h3></div>
        <div class="grid">
          {% for f in items %}
          <div>
            <label class="l" for="{{ f[0] }}">{{ f[1] }}{% if f[2] %}<small>{{ f[2] }}</small>{% endif %}</label>
            {% if f[3] == 'select' and f[5][0]|length == 2 %}
            <div class="seg" id="{{ f[0] }}">
              {% for text, code in f[5][0] %}
              <input type="radio" name="{{ f[0] }}" id="{{ f[0] }}_{{ code }}" value="{{ code }}" {{ 'checked' if code == f[5][1] }}>
              <label for="{{ f[0] }}_{{ code }}">{{ text }}</label>
              {% endfor %}
            </div>
            {% elif f[3] == 'select' %}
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
      </div>
      {% endfor %}
      <div class="bar">
        <button type="submit" class="primary" id="go">Check decision</button>
        <button type="button" class="soft" id="fill-ok">Try approved sample</button>
        <button type="button" class="soft" id="fill-no">Try rejected sample</button>
        <button type="button" class="soft" id="clearbtn">Reset</button>
      </div>
      <div class="err" id="err"></div>
    </form>

    <aside class="slip">
      <div class="slip-top"><b>Decision slip</b><span id="stamp-time">Not checked yet</span></div>
      <div class="stamp-area"><div class="stamp" id="stamp">Pending</div></div>
      <div class="rows">
        <div><span>Annual income</span><b id="s-inc">—</b></div>
        <div><span>Loan amount</span><b id="s-amt">—</b></div>
        <div><span>Interest rate</span><b id="s-rate">—</b></div>
        <div><span>Credit score</span><b id="s-score">—</b></div>
      </div>
      <p class="fine">A decision tree gives a yes/no outcome, not a confidence score. This is a model estimate, not a final lending decision.</p>
    </aside>
  </div>
  <footer>Built with Flask &amp; scikit-learn</footer>
</div>

<script>
const $ = id => document.getElementById(id);
const form = $('form'), stamp = $('stamp'), err = $('err'), go = $('go');
const SAMPLES = {{ samples|tojson }};
const ORDER = {{ order|tojson }};
const counters = {approved: 0, rejected: 0};
const fmt = n => Number(n).toLocaleString('en-IN');

function values() {
  const fd = new FormData(form), body = {};
  ORDER.forEach(k => body[k] = parseFloat(fd.get(k)));
  return body;
}
function setValue(name, v) {
  const els = form.querySelectorAll('[name="' + name + '"]');
  els.forEach(el => { if (el.type === 'radio') el.checked = (el.value == v); else el.value = v; });
}
function setStamp(cls, text) { stamp.className = 'stamp ' + cls; stamp.textContent = text; }

form.addEventListener('submit', async e => {
  e.preventDefault(); err.textContent = ''; go.disabled = true; go.textContent = 'Checking…';
  const body = values();
  try {
    const r = await fetch('/predict', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || 'Prediction failed');
    setStamp(d.prediction === 1 ? 'good' : 'bad', d.label);
    $('s-inc').textContent = fmt(body.person_income);
    $('s-amt').textContent = fmt(body.loan_amnt);
    $('s-rate').textContent = body.loan_int_rate + '%';
    $('s-score').textContent = body.credit_score;
    $('stamp-time').textContent = new Date().toLocaleTimeString([], {hour:'2-digit', minute:'2-digit'});
  } catch (ex) { err.textContent = ex.message; }
  go.disabled = false; go.textContent = 'Check decision';
});

function fillSample(kind) {
  const list = SAMPLES[kind], row = list[counters[kind]++ % list.length];
  ORDER.forEach((k, i) => setValue(k, row[i]));
  form.requestSubmit();
}
$('fill-ok').addEventListener('click', () => fillSample('approved'));
$('fill-no').addEventListener('click', () => fillSample('rejected'));
$('clearbtn').addEventListener('click', () => {
  form.reset(); err.textContent = ''; setStamp('', 'Pending');
  ['s-inc','s-amt','s-rate','s-score'].forEach(i => $(i).textContent = '—');
  $('stamp-time').textContent = 'Not checked yet';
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
    return render_template_string(PAGE, title=APP_TITLE, groups=grouped_features(), samples=SAMPLES, order=FEATURE_ORDER
    )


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
