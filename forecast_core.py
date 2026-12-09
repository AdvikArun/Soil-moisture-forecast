"""
Forecasting engine for the soil moisture app.

Loads the pre-trained SARIMA, Prophet and LSTM models from models/ and forecasts
soil moisture for every day from 1 to 90 days ahead (a continuous path) from any
issue date, using only the soil moisture and soil temperature history up to that
day. The five evaluation horizons (1 day, 3 days, 1 week, 1 month, 3 months)
are points on this path.

The LSTM and Prophet models run in plain NumPy (neither PyTorch nor the Prophet
library is needed at run time).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
MODEL_DIR = ROOT / "models"
DATA_PATH = ROOT / "data" / "station_daily.csv"

DEPTHS = [5, 10, 20, 50, 100]  # cm
HORIZONS = {"1 day": 1, "3 days": 3, "1 week": 7, "1 month": 30, "3 months": 90}
H_DAYS = np.array(list(HORIZONS.values()))
MAX_H = int(H_DAYS.max())
H_ALL = np.arange(1, MAX_H + 1)          # every day of the forecast path
MODELS = ["SARIMA", "Prophet", "LSTM"]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_station_data():
    """Daily soil moisture (SMVWC_{d}_CM) and soil temperature (ST_{d}_CM)."""
    return pd.read_csv(DATA_PATH, index_col=0, parse_dates=True)


def load_config():
    return json.loads((MODEL_DIR / "config.json").read_text())


def clean_history(moisture, temperature):
    """Put a user's history on a complete daily calendar (small gaps filled)."""
    df = pd.DataFrame({"moisture": moisture, "temperature": temperature}).sort_index()
    df = df[~df.index.duplicated()]
    full = pd.date_range(df.index.min(), df.index.max(), freq="D")
    df = df.reindex(full).interpolate(method="time", limit=7)
    return df["moisture"], df["temperature"]


# ---------------------------------------------------------------------------
# SARIMA (yearly sine/cosine waves + ARIMA errors)
# ---------------------------------------------------------------------------

def fourier_terms(index, k):
    t = (index - pd.Timestamp("2000-01-01")).days.values
    cols = {}
    for i in range(1, k + 1):
        cols[f"sin{i}"] = np.sin(2 * np.pi * i * t / 365.25)
        cols[f"cos{i}"] = np.cos(2 * np.pi * i * t / 365.25)
    return pd.DataFrame(cols, index=index)


def _sarima_inputs(index, k, temp=None):
    parts = [fourier_terms(index, k)]
    if temp is not None:
        parts.append(temp.reindex(index).rename("temp").to_frame())
    return pd.concat(parts, axis=1)


def _sarima_run(spec, y, temp_hist=None, temp_future=None, steps=MAX_H):
    """Apply the saved parameters to the history `y` and forecast `steps` days."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    order = tuple(spec["order"])
    trend = "c" if order[1] == 0 else "n"
    future_idx = pd.date_range(y.index[-1] + pd.Timedelta(days=1), periods=steps)
    use_temp = spec.get("use_temp", False)
    exog = _sarima_inputs(y.index, spec["k"], temp_hist if use_temp else None)
    exog_f = _sarima_inputs(future_idx, spec["k"], temp_future if use_temp else None)
    model = SARIMAX(y.values, exog=exog.values, order=order, trend=trend)
    res = model.filter(np.asarray(spec["params"]))
    return pd.Series(np.asarray(res.forecast(steps, exog=exog_f.values)), index=future_idx)


def sarima_forecast(cfg, moisture, temperature):
    spec = cfg["sarima"]
    temp_future = None
    if spec["use_temp"]:
        # future soil temperature comes from its own seasonal model, not measurements
        temp_future = _sarima_run(cfg["temp_model"], temperature)
    return _sarima_run(spec, moisture, temperature, temp_future).values


# ---------------------------------------------------------------------------
# Prophet (one model per day ahead; inputs measured on the issue date).
# Each model is stored as its fitted coefficients and evaluated with NumPy.
# ---------------------------------------------------------------------------

_prophet_params = None


def prophet_params():
    global _prophet_params
    if _prophet_params is None:
        _prophet_params = json.loads((MODEL_DIR / "prophet_params.json").read_text())
    return _prophet_params


def prophet_predict(p, ds, moisture_then, temp_then):
    """Prophet's additive prediction (trend + yearly seasonality + regressors)."""
    ds = pd.DatetimeIndex(ds)
    t = ((ds - pd.Timestamp(p["start"])).total_seconds().values / p["t_scale"])
    if p["growth"] == "flat":
        trend = np.full(len(t), p["m"])
    else:
        cps, delta = np.asarray(p["changepoints_t"]), np.asarray(p["delta"])
        k_t = p["k"] + (t[:, None] >= cps[None, :]) @ delta
        m_t = p["m"] + (t[:, None] >= cps[None, :]) @ (-cps * delta)
        trend = k_t * t + m_t
    days = (ds - pd.Timestamp("1970-01-01")).total_seconds().values / 86400.0
    feats = np.column_stack([f(2.0 * (i + 1) * np.pi * days / 365.25)
                             for i in range(p["yearly_order"]) for f in (np.sin, np.cos)])
    seasonal = feats @ np.asarray(p["beta_yearly"])
    reg = 0.0
    if "beta_moisture" in p:
        reg = reg + p["beta_moisture"] * (np.asarray(moisture_then) - p["mu_moisture"]) / p["std_moisture"]
    if "beta_temp" in p:
        reg = reg + p["beta_temp"] * (np.asarray(temp_then) - p["mu_temp"]) / p["std_temp"]
    return (trend + seasonal + reg) * p["y_scale"]


def prophet_forecast(cfg, moisture, temperature, depth):
    origin = moisture.index[-1]
    params = prophet_params()[str(depth)]
    out = np.empty(len(H_ALL))
    for j, h in enumerate(H_ALL):
        out[j] = prophet_predict(params[str(h)], [origin + pd.Timedelta(days=int(h))],
                                 [moisture.iloc[-1]], [temperature.iloc[-1]])[0]
    return out


# ---------------------------------------------------------------------------
# LSTM (NumPy forward pass of the trained PyTorch networks)
# ---------------------------------------------------------------------------

def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def lstm_forward(weights, x, n_layers):
    """x: (batch, time, inputs). PyTorch gate order: input, forget, cell, output."""
    h_seq = x
    for layer in range(n_layers):
        W_ih = weights[f"lstm.weight_ih_l{layer}"]
        W_hh = weights[f"lstm.weight_hh_l{layer}"]
        b = weights[f"lstm.bias_ih_l{layer}"] + weights[f"lstm.bias_hh_l{layer}"]
        hidden = W_hh.shape[1]
        h = np.zeros((x.shape[0], hidden), dtype=np.float32)
        c = np.zeros_like(h)
        outs = []
        for t in range(h_seq.shape[1]):
            g = h_seq[:, t] @ W_ih.T + h @ W_hh.T + b
            i, f, gg, o = np.split(g, 4, axis=1)
            c = _sigmoid(f) * c + _sigmoid(i) * np.tanh(gg)
            h = _sigmoid(o) * np.tanh(c)
            outs.append(h)
        h_seq = np.stack(outs, axis=1)
    return h_seq[:, -1] @ weights["head.weight"].T + weights["head.bias"]


def lstm_inputs(moisture, temperature, scales):
    doy = 2 * np.pi * moisture.index.day_of_year.values / 365.25
    return np.column_stack([
        (moisture.values - scales["y_mean"]) / scales["y_std"],
        (temperature.values - scales["t_mean"]) / scales["t_std"],
        np.sin(doy), np.cos(doy),
    ]).astype(np.float32)


_lstm_cache = {}


def lstm_weights(depth, n_seeds):
    if depth not in _lstm_cache:
        data = np.load(MODEL_DIR / "lstm" / f"{depth}cm.npz")
        _lstm_cache[depth] = [{k.split("/", 1)[1]: data[k] for k in data.files if k.startswith(f"seed{s}/")}
                              for s in range(n_seeds)]
    return _lstm_cache[depth]


def lstm_forecast(cfg, moisture, temperature, depth):
    spec = cfg["lstm"]
    L = spec["lookback"]
    x = lstm_inputs(moisture.iloc[-L:], temperature.iloc[-L:], spec["scales"])[None]
    change = np.mean([lstm_forward(w, x, spec["layers"])[0]
                      for w in lstm_weights(depth, spec["n_seeds"])], axis=0)
    return moisture.iloc[-1] + change * np.asarray(spec["scales"]["change_std"])


# ---------------------------------------------------------------------------
# One entry point for the app
# ---------------------------------------------------------------------------

def min_history_days(config, depth, model):
    if model == "LSTM":
        return config[str(depth)]["lstm"]["lookback"]
    if model == "SARIMA":
        return 90
    return 1


def forecast(model, depth, moisture, temperature, config):
    """Forecast every day from 1 to 90 days after the last date of `moisture`.
    Returns a DataFrame: Days ahead, Date, Forecast, Persistence, Horizon
    (the Horizon column names the five evaluation horizons, blank otherwise)."""
    cfg = config[str(depth)]
    if model == "SARIMA":
        path = sarima_forecast(cfg, moisture, temperature)
    elif model == "Prophet":
        path = prophet_forecast(cfg, moisture, temperature, depth)
    elif model == "LSTM":
        path = lstm_forecast(cfg, moisture, temperature, depth)
    else:
        raise ValueError(model)
    origin = moisture.index[-1]
    names = {h: n for n, h in HORIZONS.items()}
    return pd.DataFrame({
        "Days ahead": H_ALL,
        "Date": [(origin + pd.Timedelta(days=int(h))).date() for h in H_ALL],
        "Forecast": np.asarray(path, dtype=float)[: len(H_ALL)],
        "Persistence": float(moisture.iloc[-1]),
        "Horizon": [names.get(int(h), "") for h in H_ALL],
    })
