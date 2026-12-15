# Multi-Horizon Soil Moisture Forecasting at Five Depths in Western North Carolina

A web app that forecasts daily soil moisture **1 day, 3 days, 1 week, 1 month and 3 months ahead** with three pre-trained models (**SARIMA**, **Prophet** and an **LSTM** neural network), and compares them with the **persistence** baseline (*the future equals today*).

The models were built for the Presidential SI Challenge using data from the NOAA U.S. Climate Reference Network station **53878, Asheville 13 S, North Carolina** (Nov 2009 – Jun 2026), at depths of 5, 10, 20, 50 and 100 cm.

## What the app does

**Forecast.** Pick a model and a depth, then forecast a continuous daily path from 1 day to 3 months ahead either from any day in the station record or from your own CSV of daily soil moisture (m³/m³) and soil temperature (°C). The app shows the forecasts next to persistence and, for past station dates, what actually happened.

**Model Performance.** Test-period results (Jan 2023 – Jun 2026, years the models never saw during tuning): MAE and MAPE for every model, horizon and depth, bar charts, and forecast-vs-observation plots.

**Methods and Data.** The data, how each model works, the settings used, and limitations.

## How the models were made

| Set | Years | Used for |
|---|---|---|
| Train | Nov 2009 – 2019 | learning model parameters |
| Validation | 2020 – 2022 | choosing each model's settings |
| Test | 2023 – Jun 2026 | final, untouched scores (shown in the app) |

Only soil moisture and soil temperature at the same depth (plus time of year) are used. Forecasts are walk-forward: each one uses only data available on the day it is made. For the live app, the chosen settings were retrained on the full record so forecasts use the newest data.

## Run it on your computer

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app.py
```

## Repository layout

| Path | Contents |
|---|---|
| `app.py` | the Streamlit app |
| `forecast_core.py` | loads the models and forecasts every day from 1 to 90 days ahead (Prophet and the LSTM run in NumPy) |
| `models/` | saved SARIMA parameters, Prophet coefficients (one model per day ahead) and LSTM weights (`config.json` lists the settings) |
| `data/station_daily.csv` | daily station data used by the app |
| `assets/` | figures and result tables from the research notebooks |
| `tools/export_models.py`, `tools/lstm_train.py` | retrain the chosen settings on all data and rebuild `models/` (need PyTorch and Prophet) |

Data: NOAA NCEI, U.S. Climate Reference Network (public domain).
