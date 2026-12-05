"""
Credit Balance Predictor – Flask app (Vercel-ready)
Reads Keras weights directly from ANNReg.pkl and runs them with NumPy (no TensorFlow needed).
Files needed in repo root: app.py, requirements.txt, ANNReg.pkl
"""
import io, json, os, pickletools, re, zipfile
import numpy as np
from flask import Flask, jsonify, request, Response

# ═════════════════════════ CONFIG – EDIT THIS ═════════════════════════
APP_TITLE    = "Credit Balance Predictor"
TARGET_NAME  = "Credit card balance"
UNIT         = "$"
UNIT_PREFIX  = True                  # True -> "$ 1,200"   False -> "1,200 kg"
DECIMALS     = 2
TARGET_RANGE = (0, 2000)             # typical min/max of the training target (Balance)

# Same order as: X = df[['Income','Limit','Rating','Cards','Age','Education',
#                        'Gender','Student','Married','Ethnicity']]
# For dropdowns, "value" must be the number your model was trained with (label-encoding).
FEATURES = [
    {"key": "income", "label": "Income", "unit": "$ thousand", "hint": "Annual income in $1,000s",
     "min": 10, "max": 190, "default": 33, "step": 0.1},
    {"key": "limit", "label": "Credit Limit", "unit": "$", "hint": "Maximum credit limit",
     "min": 800, "max": 14000, "default": 4600, "step": 1},
    {"key": "rating", "label": "Credit Rating", "unit": "score", "hint": "Credit rating score",
     "min": 90, "max": 990, "default": 344, "step": 1},
    {"key": "cards", "label": "Number of Cards", "unit": "", "hint": "Credit cards held",
     "min": 1, "max": 9, "default": 3, "step": 1},
    {"key": "age", "label": "Age", "unit": "years", "hint": "Age in years",
     "min": 18, "max": 100, "default": 56, "step": 1},
    {"key": "education", "label": "Education", "unit": "years", "hint": "Years of education",
     "min": 5, "max": 20, "default": 14, "step": 1},
    {"key": "gender", "label": "Gender", "unit": "", "hint": "",
     "min": 0, "max": 1, "default": 1,
     "options": [{"label": "Male", "value": 0}, {"label": "Female", "value": 1}]},
    {"key": "student", "label": "Student", "unit": "", "hint": "",
     "min": 0, "max": 1, "default": 0,
     "options": [{"label": "No", "value": 0}, {"label": "Yes", "value": 1}]},
    {"key": "married", "label": "Married", "unit": "", "hint": "",
     "min": 0, "max": 1, "default": 1,
     "options": [{"label": "No", "value": 0}, {"label": "Yes", "value": 1}]},
    {"key": "ethnicity", "label": "Ethnicity", "unit": "", "hint": "",
     "min": 0, "max": 2, "default": 2,
     "options": [{"label": "African American", "value": 0}, {"label": "Asian", "value": 1},
                 {"label": "Caucasian", "value": 2}]},
]

INPUT_SCALER  = None   # e.g. {"mean": [10 numbers], "scale": [10 numbers]}  (StandardScaler)
TARGET_SCALER = None   # e.g. {"mean": 0.0, "scale": 1.0}
# ═══════════════════════════════════════════════════════════════════════

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE, "ANNReg.pkl")
app = Flask(__name__)

ACT = {
    "relu": lambda x: np.maximum(x, 0), "linear": lambda x: x, "tanh": np.tanh,
    "sigmoid": lambda x: 1 / (1 + np.exp(-x)), "softplus": lambda x: np.log1p(np.exp(x)),
    "elu": lambda x: np.where(x > 0, x, np.expm1(x)),
}


class ANN:
    """Minimal NumPy re-implementation of a Keras Sequential Dense network."""
    def __init__(self, path):
        raw = open(path, "rb").read()
        blob = None
        for _, arg, _ in pickletools.genops(raw):      # find the embedded .keras archive
            if isinstance(arg, (bytes, bytearray)) and bytes(arg[:2]) == b"PK":
                blob = bytes(arg)
        if blob is None:
            raise RuntimeError("Could not find a Keras archive inside ANNReg.pkl")
        z = zipfile.ZipFile(io.BytesIO(blob))
        cfg = json.loads(z.read("config.json"))["config"]["layers"]
        self.acts = [l["config"]["activation"] for l in cfg if l["class_name"] == "Dense"]
        import h5py
        self.W, self.b = [], []
        with h5py.File(io.BytesIO(z.read("model.weights.h5")), "r") as h:
            g = h["layers"]
            names = [n for n in g if "vars" in g[n] and len(g[n]["vars"]) >= 2]
            names.sort(key=lambda n: int(n.rsplit("_", 1)[1]) if re.search(r"_\d+$", n) else 0)
            for n in names:
                v = g[n]["vars"]
                self.W.append(np.array(v["0"], dtype=np.float64))
                self.b.append(np.array(v["1"], dtype=np.float64))
        self.n_in = self.W[0].shape[0]
        d = self.n_in
        for W in self.W:
            assert W.shape[0] == d, "Layer shapes do not chain – unexpected model layout"
            d = W.shape[1]
        assert len(self.acts) == len(self.W)

    def forward(self, X):
        a = np.asarray(X, dtype=np.float64)
        for W, b, act in zip(self.W, self.b, self.acts):
            a = ACT[act](a @ W + b)
        return a[:, 0]


MODEL = None
def get_model():
    global MODEL
    if MODEL is None:
        MODEL = ANN(MODEL_PATH)
        assert MODEL.n_in == len(FEATURES), \
            f"Model expects {MODEL.n_in} inputs but FEATURES has {len(FEATURES)}"
    return MODEL


def run(rows):
    X = np.asarray(rows, dtype=np.float64)
    if INPUT_SCALER:
        X = (X - np.array(INPUT_SCALER["mean"])) / np.array(INPUT_SCALER["scale"])
    y = get_model().forward(X)
    if TARGET_SCALER:
        y = y * TARGET_SCALER["scale"] + TARGET_SCALER["mean"]
    return y


def fmt(v):
    s = f"{v:,.{DECIMALS}f}"
    if not UNIT:
        return s
    return f"{UNIT} {s}" if UNIT_PREFIX else f"{s} {UNIT}"


def parse(data):
    x = np.array([float(data[f["key"]]) for f in FEATURES])
    if not np.all(np.isfinite(x)):
        raise ValueError
    return x


def explain(x, value):
    """Plain-language explanation + per-feature influence vs. a 'typical' (default) value."""
    base = np.array([f["default"] for f in FEATURES], dtype=float)
    variants = np.tile(x, (len(x), 1))
    for i in range(len(x)):
        variants[i, i] = base[i]
    deltas = value - run(variants)                       # + = pushed the estimate up
    order = np.argsort(-np.abs(deltas))
    drivers = [{"label": FEATURES[i]["label"], "delta": float(deltas[i]),
                "text": ("+" if deltas[i] >= 0 else "−") + f"{abs(deltas[i]):,.{DECIMALS}f}"}
               for i in order]
    peak = max(abs(d["delta"]) for d in drivers) or 1
    for d in drivers:
        d["share"] = abs(d["delta"]) / peak

    lines, pct = [], None
    if TARGET_RANGE:
        lo, hi = TARGET_RANGE
        if hi > lo:
            pct = float(np.clip((value - lo) / (hi - lo) * 100, 0, 100))
            band = ("very low" if pct < 20 else "on the lower side" if pct < 40 else
                    "around the middle" if pct < 60 else "on the higher side" if pct < 80
                    else "very high")
            lines.append(f"This result is {band} compared with the typical range "
                         f"({fmt(lo)} to {fmt(hi)}).")
    strong = [d for d in drivers if abs(d["delta"]) >= max(abs(value), 1e-9) * 0.01][:2]
    if strong:
        for d in strong:
            way = "raised" if d["delta"] > 0 else "lowered"
            lines.append(f"{d['label']} {way} the estimate by about {d['text'][1:]} "
                         f"compared with a typical value.")
    else:
        lines.append("No single input stood out – the estimate is close to what a typical profile gives.")

    warns = [f"{f['label']} ({v:g}) is outside the usual range {f['min']}–{f['max']}, "
             f"so the estimate may be less reliable."
             for f, v in zip(FEATURES, x) if v < f["min"] or v > f["max"]]
    return lines, drivers, pct, warns


@app.post("/api/predict")
def predict():
    try:
        x = parse((request.get_json(silent=True) or {}).get("values", {}))
    except (KeyError, TypeError, ValueError):
        return jsonify(error="Please fill every field with a valid value."), 400
    try:
        value = float(run(x.reshape(1, -1))[0])
        lines, drivers, pct, warns = explain(x, value)
    except Exception as e:
        return jsonify(error=f"Model error: {e}"), 500
    return jsonify(value=value, formatted=fmt(value),
                   headline=f"The model estimates {TARGET_NAME.lower()} at {fmt(value)}.",
                   summary=lines, drivers=drivers, position=pct, warnings=warns)


@app.post("/api/sweep")
def sweep():
    """What-if curve: vary ONE numeric feature across its range, keep the others fixed."""
    body = request.get_json(silent=True) or {}
    idx = next((i for i, f in enumerate(FEATURES)
                if f["key"] == body.get("key") and not f.get("options")), None)
    if idx is None:
        return jsonify(error="Unknown feature."), 400
    try:
        x = parse(body.get("values", {}))
        f = FEATURES[idx]
        xs = np.linspace(f["min"], f["max"], 40)
        rows = np.tile(x, (len(xs), 1))
        rows[:, idx] = xs
        ys = run(rows)
        cur = float(run(x.reshape(1, -1))[0])
    except (KeyError, TypeError, ValueError):
        return jsonify(error="Invalid input."), 400
    except Exception as e:
        return jsonify(error=f"Model error: {e}"), 500
    return jsonify(xs=xs.tolist(), ys=ys.tolist(), cx=float(x[idx]), cy=cur)


@app.get("/health")
def health():
    return jsonify(status="ok")


@app.get("/")
def index():
    cfg = {"title": APP_TITLE, "target": TARGET_NAME, "unit": UNIT, "prefix": UNIT_PREFIX,
           "decimals": DECIMALS, "range": TARGET_RANGE, "features": FEATURES}
    html = PAGE.replace("__CONFIG__", json.dumps(cfg)).replace("__TITLE__", APP_TITLE)
    return Response(html, mimetype="text/html")


PAGE = r"""<!doctype html>
<html lang="en" data-theme="light"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Manrope:wght@400;600;800&family=JetBrains+Mono:wght@500;700&display=swap" rel="stylesheet">
<style>
:root{--bg:#F6F3EC;--surface:#fff;--s2:#FBF9F4;--ink:#1D2B2F;--muted:#6B7A7D;--line:#E6E1D5;--jade:#0FA58A;--jade-s:#D8F3EC;--coral:#F2704F;--coral-s:#FFE4DC;--butter:#F5C451;--sh:0 12px 32px -14px rgba(29,43,47,.25)}
[data-theme=dark]{--bg:#0E1415;--surface:#162022;--s2:#1B282A;--ink:#EAF3F0;--muted:#8FA3A4;--line:#253538;--jade:#3DDCB7;--jade-s:#17382F;--coral:#FF8B6E;--coral-s:#3B2420;--butter:#FFD36B;--sh:0 12px 32px -14px rgba(0,0,0,.7)}
*{box-sizing:border-box}html{scroll-behavior:smooth}
body{margin:0;font-family:Manrope,system-ui,sans-serif;color:var(--ink);background:var(--bg);min-height:100vh;
background-image:radial-gradient(600px 400px at 8% -5%,color-mix(in srgb,var(--jade) 16%,transparent),transparent),radial-gradient(500px 380px at 100% 0,color-mix(in srgb,var(--butter) 18%,transparent),transparent);transition:background .3s,color .3s}
.wrap{max-width:1220px;margin:auto;padding:22px 18px 60px}
header{display:flex;align-items:center;justify-content:space-between;margin-bottom:26px}
.brand{display:flex;gap:12px;align-items:center;font-weight:800;font-size:1.15rem}
.logo{width:38px;height:38px;border-radius:12px;background:linear-gradient(135deg,var(--jade),var(--butter));display:grid;place-items:center;color:#10302A;font-weight:800}
.btn{border:1px solid var(--line);background:var(--surface);color:var(--ink);border-radius:12px;padding:9px 14px;font:600 .88rem Manrope;cursor:pointer;transition:.18s}
.btn:hover{transform:translateY(-1px);border-color:var(--jade)}.btn:disabled{opacity:.6;cursor:wait}
.btn.main{background:var(--jade);color:#06231D;border-color:transparent;font-weight:800;padding:13px 22px;font-size:1rem;box-shadow:0 8px 20px -8px var(--jade)}
h1{font-size:clamp(1.7rem,4vw,2.5rem);margin:0 0 6px;letter-spacing:-.02em}
h1 span{background:linear-gradient(90deg,var(--jade),var(--coral));-webkit-background-clip:text;background-clip:text;color:transparent}
.sub{color:var(--muted);margin:0 0 24px}
.grid{display:grid;grid-template-columns:1.2fr 1fr;gap:20px;align-items:start}
@media(max-width:920px){.grid{grid-template-columns:1fr}}
.col{display:grid;gap:20px}
.card{background:var(--surface);border:1px solid var(--line);border-radius:22px;padding:22px;box-shadow:var(--sh)}
.bar{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:16px;align-items:center}
.chip{font-size:.78rem;padding:6px 11px;border-radius:99px;background:var(--s2);border:1px solid var(--line);cursor:pointer;color:var(--ink);font-family:inherit;font-weight:600}
.chip:hover{border-color:var(--jade);background:var(--jade-s)}
.fields{display:grid;grid-template-columns:repeat(2,1fr);gap:14px}@media(max-width:560px){.fields{grid-template-columns:1fr}}
.f{background:var(--s2);border:1px solid var(--line);border-radius:16px;padding:12px 14px;transition:.2s}
.f label{display:flex;justify-content:space-between;font-weight:700;font-size:.85rem}.f label small{color:var(--muted);font-weight:500}
.row{margin-top:8px}
.f input[type=number],.f select{width:100%;padding:9px 11px;border-radius:10px;border:1px solid var(--line);background:var(--surface);color:var(--ink);font:600 .95rem 'JetBrains Mono',monospace}
.f select{font-family:Manrope,sans-serif;cursor:pointer}
.f input:focus,select:focus{outline:2px solid var(--jade);outline-offset:1px}
.f.warn{border-color:var(--coral);background:var(--coral-s)}
.hint{font-size:.74rem;color:var(--muted);margin-top:5px;min-height:1em}
.acts{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin-top:18px}
.switch{display:flex;gap:8px;align-items:center;font-size:.85rem;color:var(--muted);cursor:pointer}
.side{position:sticky;top:16px;display:grid;gap:20px}@media(max-width:920px){.side{position:static}}
.label{font-size:.78rem;text-transform:uppercase;letter-spacing:.1em;color:var(--muted);font-weight:700}
.big{font:700 clamp(2rem,5.5vw,2.9rem) 'JetBrains Mono',monospace;margin:4px 0 2px;letter-spacing:-.03em;word-break:break-word;text-align:center}
.empty{color:var(--muted);padding:26px 4px;text-align:center}
.head{font-weight:700;margin:6px 0 10px;text-align:center}
.story{background:var(--jade-s);border-radius:14px;padding:12px 14px;font-size:.92rem;line-height:1.55}.story p{margin:0 0 6px}.story p:last-child{margin:0}
.gauge{width:min(300px,100%);display:block;margin:6px auto 0}
.gauge .fg{transition:stroke-dasharray .9s cubic-bezier(.2,.9,.3,1)}
.ml{display:flex;justify-content:space-between;font-size:.72rem;color:var(--muted);width:min(280px,100%);margin:-4px auto 8px}
.warns div{background:var(--coral-s);border-left:4px solid var(--coral);padding:8px 12px;border-radius:10px;font-size:.82rem;margin-top:8px}
.drv{display:grid;grid-template-columns:110px 1fr 74px;gap:8px;align-items:center;font-size:.82rem;margin:7px 0}
.drv .t{height:9px;background:var(--s2);border-radius:9px;overflow:hidden;border:1px solid var(--line)}.drv .t b{display:block;height:100%;border-radius:9px;transition:width .7s}
.drv .n{font:600 .78rem 'JetBrains Mono',monospace;text-align:right}
.up{background:var(--jade);color:var(--jade)}.dn{background:var(--coral);color:var(--coral)}
.drv span:first-child{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
#sel{padding:7px 10px;border-radius:10px;border:1px solid var(--line);background:var(--s2);color:var(--ink);font:600 .85rem Manrope}
.chart svg{width:100%;height:auto;display:block}.chart text{fill:var(--muted);font:600 10px Manrope,sans-serif}
.read{font:600 .82rem 'JetBrains Mono',monospace;min-height:1.4em;text-align:center;color:var(--ink);margin-top:4px}
table{width:100%;border-collapse:collapse;font-size:.82rem}td,th{padding:7px 4px;text-align:left;border-bottom:1px solid var(--line)}th{color:var(--muted);font-weight:600}
td.v{font-family:'JetBrains Mono',monospace;font-weight:700}
.toast{position:fixed;bottom:22px;left:50%;transform:translate(-50%,30px);background:var(--ink);color:var(--bg);padding:10px 18px;border-radius:12px;opacity:0;transition:.3s;font-size:.88rem;pointer-events:none;z-index:9}.toast.on{opacity:1;transform:translate(-50%,0)}
.pulse{animation:p .5s}@keyframes p{50%{transform:scale(1.02)}}
</style></head><body>
<div class="wrap">
<header><div class="brand"><div class="logo">∑</div><span id="brand"></span></div>
<button class="btn" id="theme" aria-label="Toggle theme">🌙 Dark</button></header>
<h1><span id="h1"></span></h1><p class="sub">Enter the customer details, press <b>Predict</b> (or <kbd>Ctrl</kbd>+<kbd>Enter</kbd>) and get a plain-language answer with charts.</p>
<div class="grid">
 <div class="col">
  <section class="card">
   <div class="bar"><span class="label" style="margin-right:6px">Quick fill</span>
    <button class="chip" data-p="min">Minimum</button><button class="chip" data-p="def">Typical</button>
    <button class="chip" data-p="max">Maximum</button><button class="chip" data-p="rnd">🎲 Random</button></div>
   <div class="fields" id="fields"></div>
   <div class="acts"><button class="btn main" id="go">Predict →</button><button class="btn" id="reset">Reset</button>
    <label class="switch"><input type="checkbox" id="live"> Live update while I type</label></div>
  </section>
  <section class="card" id="whatif" hidden>
   <div class="bar" style="justify-content:space-between"><span class="label">What-if explorer</span>
    <span>Vary <select id="sel"></select></span></div>
   <div class="chart" id="curve"></div><div class="read" id="read">Hover the chart to explore ✨</div>
  </section>
 </div>
 <aside class="side">
  <section class="card" id="res"><div class="label" id="tl"></div>
   <div class="empty" id="empty">Your result will appear here ✨</div>
   <div id="out" hidden>
    <div id="gw" hidden>
     <svg class="gauge" viewBox="0 0 120 70"><defs><linearGradient id="gg" x1="0" x2="1"><stop offset="0" stop-color="var(--jade)"/><stop offset=".55" stop-color="var(--butter)"/><stop offset="1" stop-color="var(--coral)"/></linearGradient></defs>
      <path d="M10 62 A50 50 0 0 1 110 62" fill="none" stroke="var(--line)" stroke-width="10" stroke-linecap="round"/>
      <path class="fg" id="gfg" d="M10 62 A50 50 0 0 1 110 62" fill="none" stroke="url(#gg)" stroke-width="10" stroke-linecap="round" stroke-dasharray="0 158"/></svg>
     <div class="ml"><span id="lo"></span><span id="hi"></span></div></div>
    <div class="big" id="val">–</div><div class="head" id="hd"></div>
    <div class="story" id="story"></div><div class="warns" id="warns"></div>
    <div class="label" style="margin-top:18px">What moved the estimate</div><div id="drv"></div>
    <div class="acts"><button class="btn" id="copy">📋 Copy result</button></div>
   </div></section>
  <section class="card"><div class="label">Your input profile</div><div class="chart" id="radar"></div></section>
  <section class="card"><div class="bar" style="justify-content:space-between;margin:0 0 8px"><span class="label">Recent predictions</span>
   <span><button class="chip" id="csv">⬇ CSV</button> <button class="chip" id="clr">Clear</button></span></div>
   <div class="chart" id="spark"></div><div id="hist"></div></section>
 </aside></div></div>
<div class="toast" id="toast"></div>
<script>
const C=__CONFIG__,$=id=>document.getElementById(id);let last=null,lastVals=null,hist=[],timer;
try{hist=JSON.parse(localStorage.getItem('hist')||'[]')}catch(e){}
const esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const short=v=>Math.abs(v)>=10000?(v/1000).toFixed(0)+'k':Math.abs(v)>=1000?(v/1000).toFixed(1)+'k':String(+v.toFixed(2));
$('brand').textContent=C.title;$('h1').textContent=C.title;document.title=C.title;$('tl').textContent=C.target;
const fmt=v=>{let s=v.toLocaleString(undefined,{minimumFractionDigits:C.decimals,maximumFractionDigits:C.decimals});
 return !C.unit?s:C.prefix?C.unit+' '+s:s+' '+C.unit};
function toast(m){const t=$('toast');t.textContent=m;t.classList.add('on');setTimeout(()=>t.classList.remove('on'),1900)}
/* theme */
function setTheme(t){document.documentElement.dataset.theme=t;$('theme').textContent=t==='dark'?'☀️ Light':'🌙 Dark';try{localStorage.setItem('theme',t)}catch(e){}}
let st=null;try{st=localStorage.getItem('theme')}catch(e){}
setTheme(st||(matchMedia('(prefers-color-scheme:dark)').matches?'dark':'light'));
$('theme').onclick=()=>setTheme(document.documentElement.dataset.theme==='dark'?'light':'dark');
/* form: number boxes for numeric features, dropdowns for categories */
C.features.forEach(f=>{
 const d=document.createElement('div');d.className='f';
 d.innerHTML=`<label><span></span><small></small></label><div class="row"></div><div class="hint"></div>`;
 d.querySelector('span').textContent=f.label;d.querySelector('small').textContent=f.unit||'';
 d.querySelector('.hint').textContent=f.hint||(f.options?'':'Typical range: '+f.min+' – '+f.max);
 let n;
 if(f.options){n=document.createElement('select');f.options.forEach(o=>{const e=document.createElement('option');e.value=o.value;e.textContent=o.label;n.appendChild(e)})}
 else{n=document.createElement('input');n.type='number';n.step=f.step||'any'}
 n.value=f.default;d.querySelector('.row').appendChild(n);
 n.oninput=()=>chg(f);f.n=n;f.d=d;$('fields').appendChild(d);
 if(!f.options){const o=document.createElement('option');o.value=f.key;o.textContent=f.label;$('sel').appendChild(o)}});
function chg(f){const v=parseFloat(f.n.value);f.d.classList.toggle('warn',!isNaN(v)&&(v<f.min||v>f.max));drawRadar();
 if($('live').checked){clearTimeout(timer);timer=setTimeout(predict,350)}}
function fill(fn){C.features.forEach(f=>{const v=fn(f);f.n.value=v;f.d.classList.toggle('warn',v<f.min||v>f.max)});drawRadar();
 if($('live').checked)predict();else toast('Values updated – press Predict')}
const dec=f=>(String(f.step||1).split('.')[1]||'').length;
function pick(f,p){
 if(p==='def')return f.default;
 if(f.options){const o=f.options;return p==='min'?o[0].value:p==='max'?o[o.length-1].value:o[Math.floor(Math.random()*o.length)].value}
 return p==='min'?f.min:p==='max'?f.max:+(f.min+Math.random()*(f.max-f.min)).toFixed(dec(f))}
document.querySelectorAll('[data-p]').forEach(b=>b.onclick=()=>fill(f=>pick(f,b.dataset.p)));
$('reset').onclick=()=>fill(f=>f.default);
/* charts */
function drawRadar(){
 const n=C.features.length,W=320,H=270,cx=W/2,cy=H/2+4,R=84;
 const ang=i=>-Math.PI/2+i*2*Math.PI/n,P=(i,k)=>[cx+Math.cos(ang(i))*R*k,cy+Math.sin(ang(i))*R*k];
 let g='';[.33,.66,1].forEach(k=>g+=`<polygon points="${C.features.map((_,i)=>P(i,k).join(',')).join(' ')}" fill="none" stroke="var(--line)"/>`);
 C.features.forEach((f,i)=>{const [x,y]=P(i,1),[lx,ly]=P(i,1.2),c=Math.cos(ang(i));
  g+=`<line x1="${cx}" y1="${cy}" x2="${x}" y2="${y}" stroke="var(--line)"/><text x="${lx}" y="${ly+3}" text-anchor="${c>.3?'start':c<-.3?'end':'middle'}">${esc(f.label.length>12?f.label.slice(0,11)+'…':f.label)}</text>`});
 const pts=C.features.map((f,i)=>{const v=parseFloat(f.n.value),k=f.max>f.min?Math.min(1,Math.max(0,(v-f.min)/(f.max-f.min))):0;return P(i,Math.max(.03,k))});
 g+=`<polygon points="${pts.map(p=>p.join(',')).join(' ')}" fill="var(--jade)" fill-opacity=".25" stroke="var(--jade)" stroke-width="2" stroke-linejoin="round"/>`;
 pts.forEach(p=>g+=`<circle cx="${p[0]}" cy="${p[1]}" r="3" fill="var(--coral)"/>`);
 $('radar').innerHTML=`<svg viewBox="0 0 ${W} ${H}">${g}</svg>`}
function line(el,xs,ys,cx,cy,key){
 const W=480,H=210,l=48,r=14,t=14,b=30,x0=xs[0],x1=xs[xs.length-1];
 let y0=Math.min(...ys,cy),y1=Math.max(...ys,cy);if(y0===y1){y0-=1;y1+=1}
 const X=v=>l+(Math.min(x1,Math.max(x0,v))-x0)/((x1-x0)||1)*(W-l-r),Y=v=>t+(1-(v-y0)/(y1-y0))*(H-t-b);
 const d=xs.map((v,i)=>(i?'L':'M')+X(v).toFixed(1)+' '+Y(ys[i]).toFixed(1)).join(' ');
 let g='<defs><linearGradient id="ag" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="var(--jade)" stop-opacity=".35"/><stop offset="1" stop-color="var(--jade)" stop-opacity="0"/></linearGradient></defs>';
 [0,.5,1].forEach(k=>{const yv=y0+(y1-y0)*k,y=Y(yv);g+=`<line x1="${l}" x2="${W-r}" y1="${y}" y2="${y}" stroke="var(--line)" stroke-dasharray="3 4"/><text x="${l-6}" y="${y+3}" text-anchor="end">${short(yv)}</text>`});
 g+=`<text x="${l}" y="${H-8}">${short(x0)}</text><text x="${W-r}" y="${H-8}" text-anchor="end">${short(x1)}</text>`;
 g+=`<path d="${d} L${X(x1)} ${H-b} L${X(x0)} ${H-b}Z" fill="url(#ag)"/><path d="${d}" fill="none" stroke="var(--jade)" stroke-width="2.6" stroke-linejoin="round"/>`;
 g+=`<line x1="${X(cx)}" x2="${X(cx)}" y1="${t}" y2="${H-b}" stroke="var(--coral)" stroke-dasharray="4 4"/><circle cx="${X(cx)}" cy="${Y(cy)}" r="6" fill="var(--coral)" stroke="var(--surface)" stroke-width="2"/>`;
 g+=`<circle id="hv" r="5" fill="var(--butter)" stroke="var(--surface)" stroke-width="2" opacity="0"/><rect id="hit" x="${l}" y="${t}" width="${W-l-r}" height="${H-t-b}" fill="transparent"/>`;
 el.innerHTML=`<svg viewBox="0 0 ${W} ${H}">${g}</svg>`;
 const svg=el.firstChild,hit=svg.querySelector('#hit'),hv=svg.querySelector('#hv'),f=C.features.find(q=>q.key===key);
 const show=e=>{const bb=svg.getBoundingClientRect(),px=(e.clientX-bb.left)/bb.width*W;
  let i=Math.round((px-l)/(W-l-r)*(xs.length-1));i=Math.max(0,Math.min(xs.length-1,i));
  hv.setAttribute('cx',X(xs[i]));hv.setAttribute('cy',Y(ys[i]));hv.setAttribute('opacity',1);
  $('read').textContent=`${f.label} = ${+xs[i].toFixed(2)} → ${fmt(ys[i])}`};
 hit.onmousemove=show;hit.onmouseleave=()=>{hv.setAttribute('opacity',0);$('read').textContent='Orange dot = your current input'};
 hit.ontouchmove=e=>show(e.touches[0])}
function spark(){
 const v=hist.map(h=>h.raw).reverse();if(v.length<2){$('spark').innerHTML='';return}
 const W=300,H=60,mn=Math.min(...v),mx=Math.max(...v),X=i=>8+i/(v.length-1)*(W-16),Y=x=>8+(1-(x-mn)/((mx-mn)||1))*(H-16);
 $('spark').innerHTML=`<svg viewBox="0 0 ${W} ${H}"><polyline points="${v.map((x,i)=>X(i)+','+Y(x)).join(' ')}" fill="none" stroke="var(--jade)" stroke-width="2.4" stroke-linejoin="round" stroke-linecap="round"/><circle cx="${X(v.length-1)}" cy="${Y(v[v.length-1])}" r="4.5" fill="var(--coral)"/></svg>`}
async function loadCurve(){
 if(!lastVals||!$('sel').value)return;
 try{const r=await fetch('/api/sweep',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({values:lastVals,key:$('sel').value})});
  const j=await r.json();if(!r.ok)throw 0;$('whatif').hidden=false;line($('curve'),j.xs,j.ys,j.cx,j.cy,$('sel').value);$('read').textContent='Hover the chart to explore ✨'}catch(e){}}
$('sel').onchange=loadCurve;
/* predict */
async function predict(){
 const values={};for(const f of C.features){if(f.n.value===''||isNaN(+f.n.value)){toast('Please fill: '+f.label);f.n.focus();return}values[f.key]=+f.n.value}
 $('go').disabled=true;$('go').textContent='Thinking…';
 try{const r=await fetch('/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({values})});
  const j=await r.json();if(!r.ok)throw new Error(j.error||'Something went wrong');lastVals=values;show(j,values);loadCurve()}
 catch(e){toast(e.message)}finally{$('go').disabled=false;$('go').textContent='Predict →'}}
function show(j,values){
 last=j;$('empty').hidden=true;$('out').hidden=false;
 const el=$('val'),from=parseFloat(el.dataset.v||0),to=j.value,t0=performance.now();el.dataset.v=to;
 (function step(t){const k=Math.min(1,(t-t0)/700),e=1-Math.pow(1-k,3);el.textContent=fmt(from+(to-from)*e);if(k<1)requestAnimationFrame(step);else el.textContent=j.formatted})(t0);
 $('res').classList.remove('pulse');void $('res').offsetWidth;$('res').classList.add('pulse');
 $('hd').textContent=j.headline;$('story').innerHTML='';j.summary.forEach(s=>{const p=document.createElement('p');p.textContent=s;$('story').appendChild(p)});
 $('gw').hidden=j.position==null;
 if(j.position!=null){$('lo').textContent=fmt(C.range[0]);$('hi').textContent=fmt(C.range[1]);$('gfg').setAttribute('stroke-dasharray',`${(j.position/100*157.08).toFixed(1)} 158`)}
 $('warns').innerHTML='';j.warnings.forEach(w=>{const d=document.createElement('div');d.textContent='⚠ '+w;$('warns').appendChild(d)});
 $('drv').innerHTML='';j.drivers.slice(0,6).forEach(d=>{const r=document.createElement('div');r.className='drv';const c=d.delta>=0?'up':'dn';
  r.innerHTML=`<span></span><div class="t"><b class="${c}" style="width:0"></b></div><span class="n ${c}" style="background:none"></span>`;
  r.children[0].textContent=d.label;r.children[2].textContent=d.text;$('drv').appendChild(r);
  requestAnimationFrame(()=>r.querySelector('b').style.width=Math.max(3,d.share*100)+'%')});
 hist.unshift({t:new Date().toLocaleTimeString([],{hour:'2-digit',minute:'2-digit'}),v:j.formatted,raw:j.value,values});hist=hist.slice(0,8);
 try{localStorage.setItem('hist',JSON.stringify(hist))}catch(e){}drawHist()}
function drawHist(){const h=$('hist');spark();
 if(!hist.length){h.innerHTML='<div class="empty" style="padding:10px">Nothing yet.</div>';return}
 h.innerHTML='<table><tr><th>Time</th><th>Result</th><th></th></tr></table>';const tb=h.firstChild;
 hist.forEach(x=>{const r=tb.insertRow();r.innerHTML='<td></td><td class="v"></td><td><button class="chip">Load</button></td>';
  r.cells[0].textContent=x.t;r.cells[1].textContent=x.v;
  r.querySelector('button').onclick=()=>{fill(f=>x.values[f.key]);if(!$('live').checked)predict()}})}
$('go').onclick=predict;
document.addEventListener('keydown',e=>{if((e.ctrlKey||e.metaKey)&&e.key==='Enter')predict()});
$('copy').onclick=()=>{if(!last)return;navigator.clipboard.writeText(last.headline+' '+last.summary.join(' ')).then(()=>toast('Copied ✓'),()=>toast('Copy not allowed here'))};
$('clr').onclick=()=>{hist=[];try{localStorage.removeItem('hist')}catch(e){}drawHist()};
$('csv').onclick=()=>{if(!hist.length)return toast('No history yet');
 const k=C.features.map(f=>f.key),rows=[['time',...k,'prediction'],...hist.map(x=>[x.t,...k.map(q=>x.values[q]),x.raw])];
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([rows.map(r=>r.join(',')).join('\n')],{type:'text/csv'}));a.download='predictions.csv';a.click()};
drawRadar();drawHist();
</script></body></html>"""

if __name__ == "__main__":
    app.run(debug=True, port=5000)
