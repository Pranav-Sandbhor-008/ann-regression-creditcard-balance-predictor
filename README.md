# 💳 Credit Balance Predictor

A modern Flask web app that serves a trained **Keras ANN regression model** to predict a customer's credit card balance. It has a clean light/dark interface, interactive charts, and results explained in plain language.

> The model runs on **NumPy** (weights are read directly from `ANNReg.pkl`), so TensorFlow is not needed. This keeps the app small enough to deploy on **Vercel**.

## ✨ Features

- 🌗 Light and dark themes (follows your system setting, with a manual toggle)
- 🧮 Clean input form with number boxes and dropdowns for categories
- ⚡ Quick-fill presets (Minimum, Typical, Maximum, Random) and optional live predictions
- 🗣️ Results in plain language, e.g. "This result is on the higher side compared with the typical range…"
- 📊 Interactive graphics, all drawn with inline SVG:
  - Radial gauge showing where the result sits in the typical range
  - What-if explorer: how the prediction changes as one feature varies
  - Radar chart of the input profile
  - Influence bars showing what pushed the estimate up or down
  - Trend sparkline of recent predictions
- ⚠️ Warnings when an input falls outside the usual range
- 🕘 Prediction history with CSV export
- 🔌 JSON API endpoint (`/api/predict`) and health check (`/health`)

## 🧠 Model

| Item | Details |
|---|---|
| Type | Feed-forward ANN (regression) |
| Architecture | 10 inputs → Dense(8, ReLU) → Dense(10, ReLU) → Dense(1, linear) |
| Framework | Keras 3 (saved inside `ANNReg.pkl`) |
| Inference | NumPy (no TensorFlow at runtime) |

**Input features (in order):** `Income`, `Limit`, `Rating`, `Cards`, `Age`, `Education`, `Gender`, `Student`, `Married`, `Ethnicity`

**Categorical encoding used by the app** (change in `FEATURES` inside `app.py` if your training used different codes):

| Feature | Encoding |
|---|---|
| Gender | Male = 0, Female = 1 |
| Student | No = 0, Yes = 1 |
| Married | No = 0, Yes = 1 |
| Ethnicity | African American = 0, Asian = 1, Caucasian = 2 |

## 📁 Project structure

```
.
├── app.py             # Flask app + embedded UI
├── ANNReg.pkl         # Trained
# 💳 Credit Balance Predictor

A modern Flask web app that serves a trained **Keras ANN regression model** to predict a customer's credit card balance. It has a clean light/dark interface, interactive charts, and results explained in plain language.

> The model runs on **NumPy** (weights are read directly from `ANNReg.pkl`), so TensorFlow is not needed. This keeps the app small enough to deploy on **Vercel**.

## ✨ Features

- 🌗 Light and dark themes (follows your system setting, with a manual toggle)
- 🧮 Clean input form with number boxes and dropdowns for categories
- ⚡ Quick-fill presets (Minimum, Typical, Maximum, Random) and optional live predictions
- 🗣️ Results in plain language, e.g. "This result is on the higher side compared with the typical range…"
- 📊 Interactive graphics, all drawn with inline SVG:
  - Radial gauge showing where the result sits in the typical range
  - What-if explorer: how the prediction changes as one feature varies
  - Radar chart of the input profile
  - Influence bars showing what pushed the estimate up or down
  - Trend sparkline of recent predictions
- ⚠️ Warnings when an input falls outside the usual range
- 🕘 Prediction history with CSV export
- 🔌 JSON API endpoint (`/api/predict`) and health check (`/health`)

## 🧠 Model

| Item | Details |
|---|---|
| Type | Feed-forward ANN (regression) |
| Architecture | 10 inputs → Dense(8, ReLU) → Dense(10, ReLU) → Dense(1, linear) |
| Framework | Keras 3 (saved inside `ANNReg.pkl`) |
| Inference | NumPy (no TensorFlow at runtime) |

**Input features (in order):** `Income`, `Limit`, `Rating`, `Cards`, `Age`, `Education`, `Gender`, `Student`, `Married`, `Ethnicity`

**Categorical encoding used by the app** (change in `FEATURES` inside `app.py` if your training used different codes):

| Feature | Encoding |
|---|---|
| Gender | Male = 0, Female = 1 |
| Student | No = 0, Yes = 1 |
| Married | No = 0, Yes = 1 |
| Ethnicity | African American = 0, Asian = 1, Caucasian = 2 |

## 📁 Project structure

```
.
├── app.py             # Flask app + embedded UI
├── ANNReg.pkl         # Trained model
├── requirements.txt   # Python dependencies
└── README.md
```

## 🚀 Run locally

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
python app.py
```

Open **http://127.0.0.1:5000** in your browser.

## ☁️ Deploy on Vercel

1. Push this repo to GitHub (make sure `ANNReg.pkl` is committed and not git-ignored).
2. Go to [vercel.com](https://vercel.com) → **Add New → Project** → import the repo.
3. Click **Deploy**. Vercel detects the Flask `app` object in `app.py` automatically.

Or from the terminal:

```bash
npm i -g vercel
vercel --prod
```

## 🔌 API

**POST** `/api/predict`

```json
{
  "values": {
    "income": 45.5, "limit": 5000, "rating": 400, "cards": 3, "age": 40,
    "education": 14, "gender": 1, "student": 0, "married": 1, "ethnicity": 2
  }
}
```

Example response:

```json
{
  "value": 523.4,
  "formatted": "$ 523.40",
  "headline": "The model estimates credit card balance at $ 523.40.",
  "summary": ["…plain-language explanation…"],
  "drivers": [{ "label": "Limit", "delta": 120.5, "text": "+120.50", "share": 1.0 }],
  "position": 26.2,
  "warnings": []
}
```

Other endpoints: `POST /api/sweep` (what-if curve) and `GET /health`.

## ⚙️ Customising

All settings are at the top of `app.py`:

- `APP_TITLE`, `TARGET_NAME`, `UNIT`, `DECIMALS`: labels and formatting
- `TARGET_RANGE`: typical output range, used by the gauge and the plain-language summary
- `FEATURES`: names, units, ranges and defaults for each input
- `INPUT_SCALER` / `TARGET_SCALER`: fill these in if you scaled data during training


## 🛠️ Tech stack

Python · Flask · NumPy · h5py · Vanilla JS + inline SVG · Vercel

## 📄 License

MIT. Replace this with your preferred license.
