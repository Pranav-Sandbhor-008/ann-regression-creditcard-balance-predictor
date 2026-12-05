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
