import os

import numpy as np
from flask import Flask, jsonify, request, Response

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
N_FEATURES = 10  # model input shape is (None, 10)
THRESHOLD = 0.5

app = Flask(__name__)

# Weights extracted from ANN.pkl (Dense 10->8 ReLU, 8->10 ReLU, 10->1 sigmoid).
# Pure NumPy inference: no TensorFlow needed, tiny memory, instant startup.
_w = np.load(os.path.join(BASE_DIR, "weights.npz"))
W1, b1, W2, b2, W3, b3 = (_w[k] for k in ("W1", "b1", "W2", "b2", "W3", "b3"))


def predict_proba(x):
    a = np.maximum(x @ W1 + b1, 0.0)
    a = np.maximum(a @ W2 + b2, 0.0)
    z = a @ W3 + b3
    return 1.0 / (1.0 + np.exp(-z))

# ---------------------------------------------------------------------------
# HTML (served straight from this file)
# ---------------------------------------------------------------------------
HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Neural Predictor | ANN Classifier</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&family=Playfair+Display:wght@600;700&display=swap" rel="stylesheet">
<style>
  :root{
    --ink:#f4f1ea;
    --muted:rgba(244,241,234,.68);
    --gold:#d9b779;
    --teal:#4fd1c5;
    --glass:rgba(14,22,38,.58);
    --line:rgba(255,255,255,.14);
    --good:#5be3a4;
    --bad:#ff7a85;
  }
  *{box-sizing:border-box;margin:0;padding:0}
  body{
    font-family:'Inter',system-ui,sans-serif;
    color:var(--ink);
    min-height:100vh;
    background:#0b1220;
    background-image:
      linear-gradient(135deg,rgba(8,14,30,.82),rgba(20,30,60,.55) 55%,rgba(10,40,50,.7)),
      url('https://images.unsplash.com/photo-1451187580459-43490279c0fa?auto=format&fit=crop&w=2000&q=80');
    background-size:cover;
    background-position:center;
    background-attachment:fixed;
    display:flex;align-items:center;justify-content:center;
    padding:40px 18px;
  }
  .wrap{width:100%;max-width:980px}
  header{text-align:center;margin-bottom:28px}
  .badge{
    display:inline-block;font-size:12px;letter-spacing:.2em;text-transform:uppercase;
    color:var(--gold);border:1px solid rgba(217,183,121,.45);
    padding:6px 14px;border-radius:999px;margin-bottom:16px;
    background:rgba(217,183,121,.08);
  }
  h1{
    font-family:'Playfair Display',serif;font-size:clamp(32px,5vw,52px);
    line-height:1.1;font-weight:700;
    background:linear-gradient(90deg,#fff,var(--gold) 60%,var(--teal));
    -webkit-background-clip:text;background-clip:text;color:transparent;
  }
  header p{margin-top:12px;color:var(--muted);font-weight:300;font-size:16px}

  .card{
    background:var(--glass);
    backdrop-filter:blur(18px) saturate(140%);
    -webkit-backdrop-filter:blur(18px) saturate(140%);
    border:1px solid var(--line);
    border-radius:22px;
    padding:34px;
    box-shadow:0 30px 70px rgba(0,0,0,.45);
  }
  .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:16px}
  label{display:block;font-size:12px;letter-spacing:.08em;text-transform:uppercase;color:var(--muted);margin-bottom:7px}
  input[type=number]{
    width:100%;padding:12px 14px;border-radius:12px;
    border:1px solid var(--line);background:rgba(255,255,255,.07);
    color:var(--ink);font-size:15px;font-family:inherit;outline:none;
    transition:.2s;
  }
  input[type=number]:focus{
    border-color:var(--teal);background:rgba(79,209,197,.09);
    box-shadow:0 0 0 3px rgba(79,209,197,.18);
  }
  input::placeholder{color:rgba(255,255,255,.3)}
  .quick{margin-top:22px}
  .quick textarea{
    width:100%;min-height:54px;padding:12px 14px;border-radius:12px;resize:vertical;
    border:1px dashed rgba(255,255,255,.25);background:rgba(255,255,255,.04);
    color:var(--ink);font-family:inherit;font-size:14px;outline:none;
  }
  .quick textarea:focus{border-color:var(--gold)}
  .hint{font-size:12px;color:var(--muted);margin-top:6px}
  .actions{display:flex;gap:12px;margin-top:26px;flex-wrap:wrap}
  button{
    font-family:inherit;font-size:15px;font-weight:600;cursor:pointer;
    padding:14px 28px;border-radius:12px;border:none;transition:.2s;
  }
  .primary{
    flex:1;min-width:180px;color:#0b1220;
    background:linear-gradient(90deg,var(--gold),#f0d9a6);
    box-shadow:0 10px 28px rgba(217,183,121,.35);
  }
  .primary:hover{transform:translateY(-2px);box-shadow:0 14px 34px rgba(217,183,121,.5)}
  .primary:disabled{opacity:.6;cursor:wait;transform:none}
  .ghost{background:transparent;color:var(--ink);border:1px solid var(--line)}
  .ghost:hover{background:rgba(255,255,255,.08)}

  #result{display:none;margin-top:28px;padding:26px;border-radius:18px;border:1px solid var(--line);
    background:rgba(255,255,255,.05);animation:rise .5s ease}
  @keyframes rise{from{opacity:0;transform:translateY(12px)}to{opacity:1;transform:none}}
  .res-top{display:flex;align-items:center;justify-content:space-between;gap:16px;flex-wrap:wrap}
  .res-label{font-size:12px;letter-spacing:.14em;text-transform:uppercase;color:var(--muted)}
  .res-value{font-family:'Playfair Display',serif;font-size:34px;font-weight:700;margin-top:4px}
  .res-value.pos{color:var(--good)} .res-value.neg{color:var(--bad)}
  .prob{font-size:40px;font-weight:300}
  .bar{height:10px;border-radius:99px;background:rgba(255,255,255,.12);margin-top:20px;overflow:hidden}
  .bar>div{height:100%;width:0;border-radius:99px;transition:width .9s cubic-bezier(.2,.8,.2,1);
    background:linear-gradient(90deg,var(--teal),var(--gold))}
  .err{display:none;margin-top:20px;padding:14px 16px;border-radius:12px;
    background:rgba(255,122,133,.12);border:1px solid rgba(255,122,133,.4);color:#ffc2c8;font-size:14px}
  footer{text-align:center;margin-top:24px;font-size:12px;color:rgba(244,241,234,.45)}
  @media(max-width:560px){.card{padding:22px}}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <span class="badge">Deep Learning &middot; Binary Classifier</span>
    <h1>Neural Network Predictor</h1>
    <p>Enter the 10 input features below to get an instant prediction from the trained ANN.</p>
  </header>

  <div class="card">
    <form id="form" autocomplete="off">
      <div class="grid" id="grid"></div>

      <div class="quick">
        <label for="paste">Quick fill &mdash; paste 10 comma-separated values</label>
        <textarea id="paste" placeholder="0.5, 1.2, 3.4, 0.0, 2.2, 1.1, 0.9, 4.0, 2.5, 1.7"></textarea>
        <div class="hint">Values are copied into the fields above automatically.</div>
      </div>

      <div class="actions">
        <button type="submit" class="primary" id="btn">Run Prediction</button>
        <button type="button" class="ghost" id="reset">Reset</button>
      </div>
    </form>

    <div class="err" id="err"></div>

    <div id="result">
      <div class="res-top">
        <div>
          <div class="res-label">Predicted class</div>
          <div class="res-value" id="cls">-</div>
        </div>
        <div style="text-align:right">
          <div class="res-label">Probability</div>
          <div class="prob" id="prob">-</div>
        </div>
      </div>
      <div class="bar"><div id="fill"></div></div>
    </div>
  </div>
  <footer>Powered by Keras &amp; Flask</footer>
</div>

<script>
  const N = 10;
  const grid = document.getElementById('grid');
  for (let i = 1; i <= N; i++) {
    grid.insertAdjacentHTML('beforeend',
      `<div><label for="f${i}">Feature ${i}</label>
       <input type="number" step="any" id="f${i}" placeholder="0.00" required></div>`);
  }
  const inputs = [...Array(N).keys()].map(i => document.getElementById('f' + (i + 1)));
  const err = document.getElementById('err');
  const result = document.getElementById('result');

  document.getElementById('paste').addEventListener('input', e => {
    const vals = e.target.value.split(/[,\s;]+/).filter(Boolean);
    vals.slice(0, N).forEach((v, i) => inputs[i].value = v);
  });

  document.getElementById('reset').addEventListener('click', () => {
    document.getElementById('form').reset();
    result.style.display = 'none';
    err.style.display = 'none';
  });

  document.getElementById('form').addEventListener('submit', async e => {
    e.preventDefault();
    err.style.display = 'none';
    const btn = document.getElementById('btn');
    btn.disabled = true; btn.textContent = 'Predicting...';
    try {
      const res = await fetch('/predict', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({features: inputs.map(i => parseFloat(i.value))})
      });
      const txt = await res.text();
      let data = {};
      try { data = JSON.parse(txt); } catch (_) {}
      if (!txt) throw new Error('Server returned an empty response. Please try again in a moment.');
      if (!res.ok) throw new Error(data.error || 'Prediction failed');

      const pct = (data.probability * 100).toFixed(2);
      const cls = document.getElementById('cls');
      cls.textContent = data.label;
      cls.className = 'res-value ' + (data.prediction === 1 ? 'pos' : 'neg');
      document.getElementById('prob').textContent = pct + '%';
      result.style.display = 'block';
      document.getElementById('fill').style.width = '0';
      requestAnimationFrame(() => setTimeout(() =>
        document.getElementById('fill').style.width = pct + '%', 50));
    } catch (ex) {
      err.textContent = ex.message;
      err.style.display = 'block';
    } finally {
      btn.disabled = false; btn.textContent = 'Run Prediction';
    }
  });
</script>
</body>
</html>
"""


@app.route("/")
def home():
    return Response(HTML, mimetype="text/html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        payload = request.get_json(force=True)
        features = payload.get("features")
        if not isinstance(features, list) or len(features) != N_FEATURES:
            return jsonify(error=f"Please provide exactly {N_FEATURES} numeric values."), 400
        x = np.array(features, dtype="float32").reshape(1, N_FEATURES)
        if not np.isfinite(x).all():
            return jsonify(error="All inputs must be valid numbers."), 400

        prob = float(predict_proba(x)[0][0])
        pred = int(prob >= THRESHOLD)
        return jsonify(
            probability=prob,
            prediction=pred,
            label="Positive (1)" if pred == 1 else "Negative (0)",
        )
    except (TypeError, ValueError):
        return jsonify(error="Invalid input. Please enter numeric values only."), 400
    except Exception as exc:
        return jsonify(error=f"Server error: {exc}"), 500


@app.route("/health")
def health():
    return jsonify(status="ok")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
