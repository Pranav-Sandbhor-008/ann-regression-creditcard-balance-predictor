"""
ANN Regression Predictor – Flask app (Vercel-ready)
Reads Keras weights directly from ANNReg.pkl and runs them with NumPy (no TensorFlow needed).
"""
import io, json, os, pickle, pickletools, re, zipfile
import numpy as np
from flask import Flask, jsonify, request, Response

# ───────────────────────── CONFIG – EDIT THIS ─────────────────────────
APP_TITLE   = "ANN Predictor"
TARGET_NAME = "Predicted value"          # e.g. "House price", "Fuel efficiency"
UNIT        = ""                         # e.g. "₹", "kg", "%"
UNIT_PREFIX = False                      # True -> "₹ 1,200"   False -> "1,200 kg"
DECIMALS    = 2
TARGET_RANGE = None                      # e.g. (0, 100) typical output range of training data, or None

# Exactly 10 features, in the SAME ORDER used during training.
FEATURES = [
    {"key": f"f{i}", "label": f"Feature {i}", "hint": "", "unit": "",
     "min": 0, "max": 100, "default": 50, "step": 1}
    for i in range(1, 11)
]
# Example of a real one:
# {"key":"age","label":"Age","hint":"Customer age in years","unit":"yrs","min":18,"max":80,"default":35,"step":1}

INPUT_SCALER  = None   # e.g. {"mean": [..10 numbers..], "scale": [..10 numbers..]}
TARGET_SCALER = None   # e.g. {"mean": 0.0, "scale": 1.0}
# ───────────────────────────────────────────────────────────────────────

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE, "ANNReg.pkl")
app = Flask(__name__)

ACT = {
    "relu": lambda x: np.maximum(x, 0), "linear": lambda x: x, "tanh": np.tanh,
    "sigmoid": lambda x: 1 / (1 + np.exp(-x)), "softplus": lambda x: np.log1p(np.exp(x)),
    "elu": lambda x: np.where(x > 0, x, np.expm1(x)),
}


class ANN:
    def __init__(self, path):
        raw = open(path, "rb").read()
        blob = None
        for _, arg, _ in pickletools.genops(raw):          # find embedded .keras archive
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
        for W in self.W:                                   # sanity check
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
        assert MODEL.n_in == len(FEATURES), f"Model expects {MODEL.n_in} inputs, FEATURES has {len(FEATURES)}"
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
    if not UNIT: return s
    return f"{UNIT} {s}" if UNIT_PREFIX else f"{s} {UNIT}"


def explain(x, value):
    """Human-readable explanation + 'what moved the estimate' (one-at-a-time vs typical value)."""
    base = np.array([f["default"] for f in FEATURES], dtype=float)
    variants = np.tile(x, (len(x), 1))
    for i in range(len(x)):
        variants[i, i] = base[i]
    deltas = value - run(variants)                         # + means this input pushed the estimate up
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
        pct = float(np.clip((value - lo) / (hi - lo) * 100, 0, 100)) if hi > lo else None
        if pct is not None:
            band = ("very low" if pct < 20 else "on the lower side" if pct < 40 else
                    "around the middle" if pct < 60 else "on the higher side" if pct < 80 else "very high")
            lines.append(f"This result is {band} compared with the typical range ({fmt(lo)} to {fmt(hi)}).")
    strong = [d for d in drivers if abs(d["delta"]) >= max(abs(value), 1e-9) * 0.01][:2]
    if strong:
        for d in strong:
            way = "raised" if d["delta"] > 0 else "lowered"
            lines.append(f"{d['label']} {way} the estimate by about {d['text'][1:]} compared with a typical value.")
    else:
        lines.append("No single input stood out – the estimate is close to what a typical profile would give.")

    warns = []
    for f, v in zip(FEATURES, x):
        if v < f["min"] or v > f["max"]:
            warns.append(f"{f['label']} ({v:g}) is outside the usual range {f['min']}–{f['max']}, so the estimate may be less reliable.")
    return lines, drivers, pct, warns


@app.post("/api/predict")
def predict():
    data = (request.get_json(silent=True) or {}).get("values", {})
    try:
        x = np.array([float(data[f["key"]]) for f in FEATURES])
        if not np.all(np.isfinite(x)):
            raise ValueError
    except (KeyError, TypeError, ValueError):
        return jsonify(error="Please fill every field with a valid number."), 400
    try:
        value = float(run(x.reshape(1, -1))[0])
        lines, drivers, pct, warns = explain(x, value)
    except Exception as e:                                  # surface model-loading problems clearly
        return jsonify(error=f"Model error: {e}"), 500
    return jsonify(value=value, formatted=fmt(value),
                   headline=f"The model estimates {TARGET_NAME.lower()} at {fmt(value)}.",
                   summary=lines, drivers=drivers, position=pct, warnings=warns)


@app.get("/health")
def health():
    return jsonify(status="ok")


@app.get("/")
def index():
    cfg = {"title": APP_TITLE, "target": TARGET_NAME, "unit": UNIT, "prefix": UNIT_PREFIX,
           "decimals": DECIMALS, "range": TARGET_RANGE, "features": FEATURES}
    return Response(PAGE.replace("__CONFIG__", json.dumps(cfg)).replace("__TITLE__", APP_TITLE),
                    mimetype="text/html")


PAGE = r"""<!doctype html>
<html lang="en" data-theme="light"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Manrope:wght@400;600;800&family=JetBrains+Mono:wght@500;700&display=swap" rel="stylesheet">
<style>
:root{--bg:#F6F3EC;--surface:#fff;--s2:#FBF9F4;--ink:#1D2B2F;--muted:#6B7A7D;--line:#E6E1D5;--jade:#0FA58A;--jade-s:#D8F3EC;--coral:#F2704F;--coral-s:#FFE4DC;--butter:#FFD36B;--sh:0 12px 32px -14px rgba(29,43,47,.25)}
[data-theme=dark]{--bg:#0E1415;--surface:#162022;--s2:#1B282A;--ink:#EAF3F0;--muted:#8FA3A4;--line:#253538;--jade:#3DDCB7;--jade-s:#17382F;--coral:#FF8B6E;--coral-s:#3B2420;--sh:0 12px 32px -14px rgba(0,0,0,.7)}
*{box-sizing:border-box}html{scroll-behavior:smooth}
body{margin:0;font-family:Manrope,system-ui,sans-serif;color:var(--ink);background:var(--bg);min-height:100vh;
background-image:radial-gradient(600px 400px at 8% -5%,color-mix(in srgb,var(--jade) 16%,transparent),transparent),radial-gradient(500px 380px at 100% 0,color-mix(in srgb,var(--butter) 18%,transparent),transparent);transition:background .3s,color .3s}
.wrap{max-width:1180px;margin:auto;padding:22px 18px 60px}
header{display:flex;align-items:center;justify-content:space-between;margin-bottom:26px}
.brand{display:flex;gap:12px;align-items:center;font-weight:800;font-size:1.15rem}
.logo{width:38px;height:38px;border-radius:12px;background:linear-gradient(135deg,var(--jade),var(--butter));display:grid;place-items:center;color:#10302A;font-weight:800}
.btn{border:1px solid var(--line);background:var(--surface);color:var(--ink);border-radius:12px;padding:9px 14px;font:600 .88rem Manrope;cursor:pointer;transition:.18s}
.btn:hover{transform:translateY(-1px);border-color:var(--jade)}
.btn.main{background:var(--jade);color:#06231D;border-color:transparent;font-weight:800;padding:13px 22px;font-size:1rem;box-shadow:0 8px 20px -8px var(--jade)}
h1{font-size:clamp(1.7rem,4vw,2.5rem);margin:0 0 6px;letter-spacing:-.02em}
h1 span{background:linear-gradient(90deg,var(--jade),var(--coral));-webkit-background-clip:text;background-clip:text;color:transparent}
.sub{color:var(--muted);margin:0 0 24px}
.grid{display:grid;grid-template-columns:1.25fr 1fr;gap:20px;align-items:start}
@media(max-width:900px){.grid{grid-template-columns:1fr}}
.card{background:var(--surface);border:1px solid var(--line);border-radius:22px;padding:22px;box-shadow:var(--sh)}
.bar{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:18px;align-items:center}
.chip{font-size:.78rem;padding:6px 11px;border-radius:99px;background:var(--s2);border:1px solid var(--line);cursor:pointer;color:var(--ink);font-family:inherit;font-weight:600}
.chip:hover{border-color:var(--jade);background:var(--jade-s)}
.fields{display:grid;grid-template-columns:repeat(2,1fr);gap:14px}@media(max-width:560px){.fields{grid-template-columns:1fr}}
.f{background:var(--s2);border:1px solid var(--line);border-radius:16px;padding:12px 14px}
.f label{display:flex;justify-content:space-between;font-weight:700;font-size:.85rem}.f label small{color:var(--muted);font-weight:500}
.row{display:flex;gap:10px;align-items:center;margin-top:8px}
.f input[type=number]{width:96px;padding:7px 9px;border-radius:10px;border:1px solid var(--line);background:var(--surface);color:var(--ink);font:600 .92rem 'JetBrains Mono',monospace}
.f input:focus{outline:2px solid var(--jade);outline-offset:1px}
.f.warn{border-color:var(--coral);background:var(--coral-s)}
input[type=range]{flex:1;accent-color:var(--jade)}
.hint{font-size:.74rem;color:var(--muted);margin-top:5px;min-height:1em}
.acts{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin-top:20px}
.switch{display:flex;gap:8px;align-items:center;font-size:.85rem;color:var(--muted);cursor:pointer}
.side{position:sticky;top:16px;display:grid;gap:16px}@media(max-width:900px){.side{position:static}}
.label{font-size:.78rem;text-transform:uppercase;letter-spacing:.1em;color:var(--muted);font-weight:700}
.big{font:700 clamp(2.1rem,6vw,3.1rem) 'JetBrains Mono',monospace;margin:6px 0 2px;letter-spacing:-.03em;word-break:break-word}
.empty{color:var(--muted);padding:26px 4px;text-align:center}
.head{font-weight:700;margin:6px 0 10px}
.story{background:var(--jade-s);border-radius:14px;padding:12px 14px;font-size:.92rem;line-height:1.55}.story p{margin:0 0 6px}.story p:last-child{margin:0}
.meter{height:10px;border-radius:99px;background:linear-gradient(90deg,var(--jade-s),var(--butter),var(--coral-s));position:relative;margin:16px 0 4px;border:1px solid var(--line)}
.meter i{position:absolute;top:-6px;width:4px;height:20px;border-radius:4px;background:var(--ink);transition:left .6s cubic-bezier(.2,.9,.3,1)}
.ml{display:flex;justify-content:space-between;font-size:.72rem;color:var(--muted)}
.warns div{background:var(--coral-s);color:var(--ink);border-left:4px solid var(--coral);padding:8px 12px;border-radius:10px;font-size:.82rem;margin-top:8px}
.drv{display:grid;grid-template-columns:110px 1fr 70px;gap:8px;align-items:center;font-size:.82rem;margin:7px 0}
.drv .t{height:9px;background:var(--s2);border-radius:9px;overflow:hidden;border:1px solid var(--line)}.drv .t b{display:block;height:100%;border-radius:9px;transition:width .6s}
.drv .n{font:600 .78rem 'JetBrains Mono',monospace;text-align:right}.up{background:var(--jade);color:var(--jade)}.dn{background:var(--coral);color:var(--coral)}
.drv span:first-child{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
table{width:100%;border-collapse:collapse;font-size:.82rem}td,th{padding:7px 4px;text-align:left;border-bottom:1px solid var(--line)}th{color:var(--muted);font-weight:600}
td.v{font-family:'JetBrains Mono',monospace;font-weight:700}
.toast{position:fixed;bottom:22px;left:50%;transform:translate(-50%,30px);background:var(--ink);color:var(--bg);padding:10px 18px;border-radius:12px;opacity:0;transition:.3s;font-size:.88rem;pointer-events:none}.toast.on{opacity:1;transform:translate(-50%,0)}
.pulse{animation:p .5s}@keyframes p{50%{transform:scale(1.03)}}
</style></head><body>
<div class="wrap">
<header><div class="brand"><div class="logo">∑</div><span id="brand"></span></div>
<button class="btn" id="theme" aria-label="Toggle theme">🌙 Dark</button></header>
<h1><span id="h1"></span></h1><p class="sub">Enter your values, press <b>Predict</b> (or <kbd>Ctrl</kbd>+<kbd>Enter</kbd>) and get a plain-language answer.</p>
<div class="grid">
 <section class="card">
  <div class="bar"><span class="label" style="margin-right:6px">Quick fill</span>
   <button class="chip" data-p="min">Minimum</button><button class="chip" data-p="def">Typical</button>
   <button class="chip" data-p="max">Maximum</button><button class="chip" data-p="rnd">🎲 Random</button></div>
  <div class="fields" id="fields"></div>
  <div class="acts"><button class="btn main" id="go">Predict →</button><button class="btn" id="reset">Reset</button>
   <label class="switch"><input type="checkbox" id="live"> Live update while I type</label></div>
 </section>
 <aside class="side">
  <section class="card" id="res"><div class="label" id="tl"></div>
   <div class="empty" id="empty">Your result will appear here ✨</div>
   <div id="out" hidden>
    <div class="big" id="val">–</div><div class="head" id="hd"></div>
    <div class="story" id="story"></div>
    <div id="mw" hidden><div class="meter"><i id="mk"></i></div><div class="ml"><span id="lo"></span><span>typical range</span><span id="hi"></span></div></div>
    <div class="warns" id="warns"></div>
    <div class="label" style="margin-top:18px">What moved the estimate</div><div id="drv"></div>
    <div class="acts"><button class="btn" id="copy">📋 Copy result</button></div>
   </div></section>
  <section class="card"><div class="bar" style="justify-content:space-between;margin:0 0 8px"><span class="label">Recent predictions</span>
   <span><button class="chip" id="csv">⬇ CSV</button> <button class="chip" id="clr">Clear</button></span></div>
   <div id="hist"><div class="empty" style="padding:10px">Nothing yet.</div></div></section>
 </aside></div></div>
<div class="toast" id="toast"></div>
<script>
const C=__CONFIG__,$=id=>document.getElementById(id);let last=null,hist=[],timer;
try{hist=JSON.parse(localStorage.getItem('hist')||'[]')}catch(e){}
$('brand').textContent=C.title;$('h1').textContent=C.title;document.title=C.title;$('tl').textContent=C.target;
const fmt=v=>{let s=v.toLocaleString(undefined,{minimumFractionDigits:C.decimals,maximumFractionDigits:C.decimals});
 return !C.unit?s:C.prefix?C.unit+' '+s:s+' '+C.unit};
function toast(m){const t=$('toast');t.textContent=m;t.classList.add('on');setTimeout(()=>t.classList.remove('on'),1800)}
// theme
const th=localStorage.getItem('theme')||(matchMedia('(prefers-color-scheme:dark)').matches?'dark':'light');
function setTheme(t){document.documentElement.dataset.theme=t;$('theme').textContent=t==='dark'?'☀️ Light':'🌙 Dark';try{localStorage.setItem('theme',t)}catch(e){}}
setTheme(th);$('theme').onclick=()=>setTheme(document.documentElement.dataset.theme==='dark'?'light':'dark');
// form
C.features.forEach(f=>{
 const d=document.createElement('div');d.className='f';d.id='w_'+f.key;
 d.innerHTML=`<label><span></span><small></small></label><div class="row"><input type="range"><input type="number"></div><div class="hint"></div>`;
 d.querySelector('span').textContent=f.label;d.querySelector('small').textContent=f.unit||'';d.querySelector('.hint').textContent=f.hint||'';
 const [r,n]=d.querySelectorAll('input');
 [r,n].forEach(e=>{e.min=f.min;e.max=f.max;e.step=f.step||'any';e.value=f.default});n.removeAttribute('max');n.removeAttribute('min');
 r.oninput=()=>{n.value=r.value;chg(f,d,n)};n.oninput=()=>{r.value=n.value;chg(f,d,n)};
 f.r=r;f.n=n;f.d=d;$('fields').appendChild(d)});
function chg(f,d,n){const v=parseFloat(n.value);d.classList.toggle('warn',!isNaN(v)&&(v<f.min||v>f.max));
 if($('live').checked){clearTimeout(timer);timer=setTimeout(predict,350)}}
function fill(fn){C.features.forEach(f=>{const v=fn(f);f.n.value=v;f.r.value=v;chg(f,f.d,f.n)});if(!$('live').checked)toast('Values updated – press Predict')}
const dec=f=>(String(f.step||1).split('.')[1]||'').length;
document.querySelectorAll('[data-p]').forEach(b=>b.onclick=()=>{const p=b.dataset.p;
 fill(f=>p==='min'?f.min:p==='max'?f.max:p==='def'?f.default:+(f.min+Math.random()*(f.max-f.min)).toFixed(dec(f)))});
$('reset').onclick=()=>fill(f=>f.default);
// predict
async function predict(){
 const values={};for(const f of C.features){if(f.n.value===''||isNaN(+f.n.value)){toast('Please fill: '+f.label);f.n.focus();return}values[f.key]=+f.n.value}
 $('go').disabled=true;$('go').textContent='Thinking…';
 try{const r=await fetch('/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({values})});
  const j=await r.json();if(!r.ok)throw new Error(j.error||'Something went wrong');show(j,values)}
 catch(e){toast(e.message)}finally{$('go').disabled=false;$('go').textContent='Predict →'}}
function show(j,values){
 last=j;$('empty').hidden=true;$('out').hidden=false;
 const el=$('val'),from=parseFloat(el.dataset.v||0),to=j.value,t0=performance.now();el.dataset.v=to;
 (function step(t){const k=Math.min(1,(t-t0)/700),e=1-Math.pow(1-k,3);el.textContent=fmt(from+(to-from)*e);if(k<1)requestAnimationFrame(step);else el.textContent=j.formatted})(t0);
 $('res').classList.remove('pulse');void $('res').offsetWidth;$('res').classList.add('pulse');
 $('hd').textContent=j.headline;$('story').innerHTML='';j.summary.forEach(s=>{const p=document.createElement('p');p.textContent=s;$('story').appendChild(p)});
 $('mw').hidden=j.position==null;if(j.position!=null){$('mk').style.left=`calc(${j.position}% - 2px)`;$('lo').textContent=fmt(C.range[0]);$('hi').textContent=fmt(C.range[1])}
 $('warns').innerHTML='';j.warnings.forEach(w=>{const d=document.createElement('div');d.textContent='⚠ '+w;$('warns').appendChild(d)});
 $('drv').innerHTML='';j.drivers.slice(0,6).forEach(d=>{const r=document.createElement('div');r.className='drv';const c=d.delta>=0?'up':'dn';
  r.innerHTML=`<span></span><div class="t"><b class="${c}" style="width:0"></b></div><span class="n ${c}" style="background:none"></span>`;
  r.children[0].textContent=d.label;r.children[2].textContent=d.text;$('drv').appendChild(r);
  requestAnimationFrame(()=>r.querySelector('b').style.width=Math.max(3,d.share*100)+'%')});
 hist.unshift({t:new Date().toLocaleTimeString([],{hour:'2-digit',minute:'2-digit'}),v:j.formatted,raw:j.value,values});hist=hist.slice(0,8);
 try{localStorage.setItem('hist',JSON.stringify(hist))}catch(e){}drawHist()}
function drawHist(){const h=$('hist');if(!hist.length){h.innerHTML='<div class="empty" style="padding:10px">Nothing yet.</div>';return}
 h.innerHTML='<table><tr><th>Time</th><th>Result</th><th></th></tr></table>';const tb=h.firstChild;
 hist.forEach((x,i)=>{const r=tb.insertRow();r.innerHTML='<td></td><td class="v"></td><td><button class="chip">Load</button></td>';
  r.cells[0].textContent=x.t;r.cells[1].textContent=x.v;
  r.querySelector('button').onclick=()=>{fill(f=>x.values[f.key]);predict()}})}
$('go').onclick=predict;
document.addEventListener('keydown',e=>{if((e.ctrlKey||e.metaKey)&&e.key==='Enter')predict()});
$('copy').onclick=()=>{if(!last)return;navigator.clipboard.writeText(last.headline+' '+last.summary.join(' ')).then(()=>toast('Copied ✓'))};
$('clr').onclick=()=>{hist=[];try{localStorage.removeItem('hist')}catch(e){}drawHist()};
$('csv').onclick=()=>{if(!hist.length)return toast('No history yet');
 const k=C.features.map(f=>f.key),rows=[['time',...k,'prediction'],...hist.map(x=>[x.t,...k.map(q=>x.values[q]),x.raw])];
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([rows.map(r=>r.join(',')).join('\n')],{type:'text/csv'}));a.download='predictions.csv';a.click()};
drawHist();
</script></body></html>"""

if __name__ == "__main__":
    app.run(debug=True, port=5000)
