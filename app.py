import os
import pickle
import numpy as np
from flask import Flask, request, jsonify, render_template_string

app = Flask(__name__)
BASE = os.path.dirname(os.path.abspath(__file__))

# ------------------------------------------------------------------
# 1. LOAD MODEL (+ optional scaler)
# ------------------------------------------------------------------
with open(os.path.join(BASE, "ANN.pkl"), "rb") as f:
    model = pickle.load(f)

scaler = None
for name in ("scaler.pkl", "sc.pkl", "scaler.joblib"):
    path = os.path.join(BASE, name)
    if os.path.exists(path):
        with open(path, "rb") as f:
            scaler = pickle.load(f)
        break

# ------------------------------------------------------------------
# 2. INPUT COLUMNS  (10 features, ORDER MUST MATCH TRAINING DATA)
#    Edit the labels / ranges / options here if your dataset differs.
# ------------------------------------------------------------------
FEATURES = [
    {"name": "CreditScore",     "label": "Credit Score",        "type": "number", "min": 300, "max": 900, "value": 650, "step": 1},
    {"name": "Geography",       "label": "Geography",           "type": "select", "options": {"France": 0, "Germany": 1, "Spain": 2}},
    {"name": "Gender",          "label": "Gender",              "type": "select", "options": {"Female": 0, "Male": 1}},
    {"name": "Age",             "label": "Age",                 "type": "number", "min": 18,  "max": 100, "value": 35,  "step": 1},
    {"name": "Tenure",          "label": "Tenure (years)",      "type": "number", "min": 0,   "max": 10,  "value": 5,   "step": 1},
    {"name": "Balance",         "label": "Account Balance",     "type": "number", "min": 0,   "max": 300000, "value": 50000, "step": 0.01},
    {"name": "NumOfProducts",   "label": "Number of Products",  "type": "number", "min": 1,   "max": 4,   "value": 1,   "step": 1},
    {"name": "HasCrCard",       "label": "Has Credit Card",     "type": "select", "options": {"No": 0, "Yes": 1}},
    {"name": "IsActiveMember",  "label": "Active Member",       "type": "select", "options": {"No": 0, "Yes": 1}},
    {"name": "EstimatedSalary", "label": "Estimated Salary",    "type": "number", "min": 0,   "max": 250000, "value": 60000, "step": 0.01},
]

# Text shown on the result card
POSITIVE_LABEL = "High Risk - Likely to Leave"
NEGATIVE_LABEL = "Low Risk - Likely to Stay"
APP_TITLE = "Customer Churn Predictor"
APP_SUBTITLE = "Artificial Neural Network powered prediction"

# ------------------------------------------------------------------
# 3. HTML
# ------------------------------------------------------------------
HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{{ title }}</title>
<link href="https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700&display=swap" rel="stylesheet">
<style>
  :root{
    --accent:#6c8cff; --accent2:#9b6bff; --good:#2ecc9a; --bad:#ff5d7a;
    --glass:rgba(255,255,255,.08); --border:rgba(255,255,255,.18);
  }
  *{box-sizing:border-box;margin:0;padding:0}
  body{
    font-family:'Poppins',sans-serif; color:#eef1ff; min-height:100vh;
    background:
      linear-gradient(135deg,rgba(10,14,40,.82),rgba(40,18,80,.72)),
      url('https://images.unsplash.com/photo-1451187580459-43490279c0fa?auto=format&fit=crop&w=1920&q=80') center/cover fixed,
      #0b1030;
    display:flex; justify-content:center; padding:40px 16px;
  }
  .wrap{width:100%; max-width:980px}
  header{text-align:center; margin-bottom:28px}
  header h1{font-size:2.3rem; font-weight:700; letter-spacing:.5px;
    background:linear-gradient(90deg,#fff,#b8c6ff,#d2b8ff); -webkit-background-clip:text; background-clip:text; color:transparent}
  header p{margin-top:8px; font-weight:300; opacity:.8}
  .card{
    background:var(--glass); border:1px solid var(--border); border-radius:22px;
    backdrop-filter:blur(18px); -webkit-backdrop-filter:blur(18px);
    box-shadow:0 20px 60px rgba(0,0,0,.45); padding:34px;
  }
  .grid{display:grid; grid-template-columns:repeat(auto-fit,minmax(250px,1fr)); gap:20px}
  .field label{display:block; font-size:.78rem; font-weight:500; text-transform:uppercase;
    letter-spacing:1px; margin-bottom:8px; color:#c5cdff}
  .field input,.field select{
    width:100%; padding:13px 15px; border-radius:12px; font:inherit; color:#fff;
    background:rgba(255,255,255,.07); border:1px solid var(--border); outline:none; transition:.25s;
  }
  .field select option{color:#111}
  .field input:focus,.field select:focus{border-color:var(--accent); box-shadow:0 0 0 3px rgba(108,140,255,.28); background:rgba(255,255,255,.12)}
  button{
    margin-top:30px; width:100%; padding:16px; border:0; border-radius:14px; cursor:pointer;
    font:600 1.05rem 'Poppins',sans-serif; color:#fff; letter-spacing:.5px;
    background:linear-gradient(90deg,var(--accent),var(--accent2)); transition:.25s;
    box-shadow:0 10px 30px rgba(108,140,255,.4);
  }
  button:hover{transform:translateY(-2px); box-shadow:0 14px 36px rgba(155,107,255,.5)}
  button:disabled{opacity:.6; cursor:wait}
  #result{display:none; margin-top:28px; padding:26px; border-radius:18px; text-align:center;
    border:1px solid var(--border); background:rgba(0,0,0,.25); animation:pop .4s ease}
  @keyframes pop{from{opacity:0; transform:scale(.96)}to{opacity:1; transform:none}}
  #result .label{font-size:1.4rem; font-weight:600}
  #result.good .label{color:var(--good)} #result.bad .label{color:var(--bad)}
  .bar{height:12px; border-radius:99px; background:rgba(255,255,255,.12); margin:18px auto 8px; max-width:420px; overflow:hidden}
  .bar>div{height:100%; width:0; border-radius:99px; transition:width .8s ease}
  .good .bar>div{background:linear-gradient(90deg,#2ecc9a,#6cf0c2)}
  .bad .bar>div{background:linear-gradient(90deg,#ff5d7a,#ff9a6c)}
  .prob{font-size:.95rem; opacity:.85}
  footer{text-align:center; margin-top:22px; font-size:.8rem; opacity:.6}
  @media(max-width:600px){header h1{font-size:1.7rem}.card{padding:22px}}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>{{ title }}</h1>
    <p>{{ subtitle }}</p>
  </header>

  <div class="card">
    <form id="form">
      <div class="grid">
      {% for f in features %}
        <div class="field">
          <label for="{{ f.name }}">{{ f.label }}</label>
          {% if f.type == 'select' %}
            <select id="{{ f.name }}" name="{{ f.name }}">
              {% for k, v in f.options.items() %}<option value="{{ v }}">{{ k }}</option>{% endfor %}
            </select>
          {% else %}
            <input type="number" id="{{ f.name }}" name="{{ f.name }}" min="{{ f.min }}" max="{{ f.max }}"
                   step="{{ f.step }}" value="{{ f.value }}" required>
          {% endif %}
        </div>
      {% endfor %}
      </div>
      <button type="submit" id="btn">Predict</button>
    </form>

    <div id="result">
      <div class="label" id="rlabel"></div>
      <div class="bar"><div id="rbar"></div></div>
      <div class="prob" id="rprob"></div>
    </div>
  </div>
  <footer>Built with Flask &amp; Keras</footer>
</div>

<script>
const form=document.getElementById('form'), btn=document.getElementById('btn'),
      res=document.getElementById('result');
form.addEventListener('submit', async e=>{
  e.preventDefault();
  btn.disabled=true; btn.textContent='Predicting...';
  const data={}; new FormData(form).forEach((v,k)=>data[k]=parseFloat(v));
  try{
    const r=await fetch('/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
    const j=await r.json();
    if(!r.ok) throw new Error(j.error||'Prediction failed');
    res.style.display='block';
    res.className=j.prediction===1?'bad':'good';
    document.getElementById('rlabel').textContent=j.label;
    document.getElementById('rprob').textContent='Probability: '+(j.probability*100).toFixed(2)+'%';
    requestAnimationFrame(()=>document.getElementById('rbar').style.width=(j.probability*100)+'%');
  }catch(err){
    res.style.display='block'; res.className='bad';
    document.getElementById('rlabel').textContent='Error: '+err.message;
    document.getElementById('rbar').style.width='0';
    document.getElementById('rprob').textContent='';
  }
  btn.disabled=false; btn.textContent='Predict';
});
</script>
</body>
</html>
"""

# ------------------------------------------------------------------
# 4. ROUTES
# ------------------------------------------------------------------
@app.route("/")
def home():
    return render_template_string(HTML, features=FEATURES, title=APP_TITLE, subtitle=APP_SUBTITLE)


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(force=True)
        x = np.array([[float(data[f["name"]]) for f in FEATURES]], dtype="float32")
        if scaler is not None:
            x = scaler.transform(x).astype("float32")
        prob = float(model.predict(x, verbose=0)[0][0])
        pred = int(prob > 0.5)
        return jsonify(prediction=pred, probability=prob,
                       label=POSITIVE_LABEL if pred else NEGATIVE_LABEL)
    except KeyError as e:
        return jsonify(error=f"Missing field: {e}"), 400
    except Exception as e:
        return jsonify(error=str(e)), 500


@app.route("/health")
def health():
    return "ok"


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
