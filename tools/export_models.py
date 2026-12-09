"""
Retrain the tuned SARIMA, Prophet and LSTM settings on ALL station data
(Nov 2009 - Jun 2026) and save them for the app (models/ and data/).

The settings (orders, Prophet options, LSTM size, epochs) are the ones chosen on
the 2020-2022 validation years in the research notebooks; this script only
retrains them on the full record so live forecasts use the newest data.

Run from the repository folder with the research environment (needs torch):
    ../.venv/bin/python tools/export_models.py
"""
import json
import logging
import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

warnings.filterwarnings("ignore")

REPO = Path(__file__).resolve().parents[1]
RESEARCH = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO.parent  # folder with noaa_soil.csv + results/
sys.path.insert(0, str(REPO))
import forecast_core as fc  # noqa: E402

DEPTHS, H_DAYS, MAX_H = fc.DEPTHS, fc.H_DAYS, fc.MAX_H
SEEDS = [0, 1, 2]
TEMP_MODEL = {"order": [2, 0, 0], "k": 2}

(REPO / "models" / "lstm").mkdir(parents=True, exist_ok=True)
(REPO / "data").mkdir(exist_ok=True)

# ---------------------------------------------------------------- data
raw = pd.read_csv(RESEARCH / "noaa_soil.csv").dropna().reset_index(drop=True)
raw["DATE_TIME"] = pd.to_datetime(raw["DATE_TIME"].astype(str), format="%Y%m%d%H")
daily = raw.set_index("DATE_TIME").resample("D").mean(numeric_only=True).dropna()
daily = daily.reindex(pd.date_range(daily.index.min(), daily.index.max(), freq="D")).interpolate(method="time")
daily.index.name = "date"
cols = [f"SMVWC_{d}_CM" for d in DEPTHS] + [f"ST_{d}_CM" for d in DEPTHS]
daily = daily[cols]
daily.round(5).to_csv(fc.DATA_PATH)
daily = fc.load_station_data()   # use exactly what the app will see
LAST = daily.index.max()
print(f"Station data: {daily.index.min().date()} to {LAST.date()} ({len(daily)} days)")


# ---------------------------------------------------------------- chosen settings
def best_rows(name):
    t = pd.read_csv(RESEARCH / "results" / f"{name}_tuning_validation.csv")
    return {d: t[t["Depth (cm)"] == d].sort_values("Mean val MAPE (%)").iloc[0] for d in DEPTHS}


def parse_sarima(label):
    m = re.match(r"\((\d),(\d),(\d)\) \+ yearly waves \((\d)\)( \+ soil temp)?$", label)
    assert m, f"unsupported SARIMA setting: {label}"
    return {"order": [int(m[1]), int(m[2]), int(m[3])], "k": int(m[4]), "use_temp": bool(m[5]), "label": label}


def parse_prophet(label):
    return {
        "use_moisture": label.startswith("moisture input"),
        "use_temp": "soil temp" in label,
        "yearly_order": int(re.search(r"yearly order (\d+)", label)[1]),
        "growth": "linear" if "linear trend" in label else "flat",
        "changepoint_prior_scale": float(re.search(r"cps ([\d.]+)", label)[1]) if "cps" in label else 0.05,
        "seasonality_prior_scale": float(re.search(r"sps ([\d.]+)", label)[1]),
        "label": label,
    }


def parse_lstm(label, epochs):
    m = re.match(r"lookback (\d+) days, (\d) layers? × (\d+) units, dropout ([\d.]+)", label)
    assert m, label
    return {"lookback": int(m[1]), "layers": int(m[2]), "hidden": int(m[3]), "dropout": float(m[4]),
            "epochs": max(1, int(round(epochs))), "label": label}


sar, pro, lst = best_rows("sarima"), best_rows("prophet"), best_rows("lstm")
config = {str(d): {"sarima": parse_sarima(sar[d]["Model"]),
                   "prophet": parse_prophet(pro[d]["Model"]),
                   "lstm": parse_lstm(lst[d]["Model"], lst[d]["epochs"])} for d in DEPTHS}


# ---------------------------------------------------------------- SARIMA
def fit_sarima(y, spec, temp=None):
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    order = tuple(spec["order"])
    exog = fc._sarima_inputs(y.index, spec["k"], temp if spec.get("use_temp") else None)
    res = SARIMAX(y.values, exog=exog.values, order=order, trend="c" if order[1] == 0 else "n").fit(disp=False)
    return [float(p) for p in res.params]


t0 = time.time()
for d in DEPTHS:
    y, temp = daily[f"SMVWC_{d}_CM"], daily[f"ST_{d}_CM"]
    spec = config[str(d)]["sarima"]
    spec["params"] = fit_sarima(y, spec, temp)
    tm = dict(TEMP_MODEL)
    tm["params"] = fit_sarima(temp, tm)
    config[str(d)]["temp_model"] = tm
print(f"SARIMA refit on all data ({time.time() - t0:.0f}s)")


# ---------------------------------------------------------------- Prophet
def fit_prophet(d, h, p):
    """Fit the direct Prophet model for `h` days ahead and keep only its
    coefficients (checked against Prophet's own predict)."""
    import logging as lg
    lg.getLogger("cmdstanpy").disabled = True
    lg.getLogger("prophet").setLevel(lg.WARNING)
    from prophet import Prophet
    y, temp = daily[f"SMVWC_{d}_CM"], daily[f"ST_{d}_CM"]
    table = pd.DataFrame({"ds": y.index, "y": y.values, "moisture_then": y.shift(h).values,
                          "temp_then": temp.shift(h).values}).dropna()
    m = Prophet(growth=p["growth"], yearly_seasonality=p["yearly_order"], weekly_seasonality=False,
                daily_seasonality=False, changepoint_prior_scale=p["changepoint_prior_scale"],
                seasonality_prior_scale=p["seasonality_prior_scale"], uncertainty_samples=0)
    if p["use_moisture"]:
        m.add_regressor("moisture_then")
    if p["use_temp"]:
        m.add_regressor("temp_then")
    m.fit(table)

    cols = list(m.make_all_seasonality_features(m.history)[0].columns)
    beta = m.params["beta"][0]
    out = {"growth": p["growth"], "start": str(m.start), "t_scale": m.t_scale.total_seconds(),
           "y_scale": float(m.y_scale), "k": float(m.params["k"][0, 0]), "m": float(m.params["m"][0, 0]),
           "delta": [float(v) for v in m.params["delta"][0]],
           "changepoints_t": [float(v) for v in np.atleast_1d(m.changepoints_t)],
           "yearly_order": p["yearly_order"],
           "beta_yearly": [float(beta[cols.index(f"yearly_delim_{i}")]) for i in range(1, 2 * p["yearly_order"] + 1)]}
    for name, short in [("moisture_then", "moisture"), ("temp_then", "temp")]:
        if name in m.extra_regressors:
            out[f"beta_{short}"] = float(beta[cols.index(name)])
            out[f"mu_{short}"] = float(m.extra_regressors[name]["mu"])
            out[f"std_{short}"] = float(m.extra_regressors[name]["std"])
    check = table.iloc[np.linspace(0, len(table) - 1, 25).astype(int)]
    ref = m.predict(check.drop(columns="y"))["yhat"].values
    mine = fc.prophet_predict(out, check["ds"], check["moisture_then"], check["temp_then"])
    assert np.allclose(mine, ref, atol=1e-9), f"Prophet {d} cm h={h}: NumPy != Prophet"
    return d, h, out


t0 = time.time()
fitted = Parallel(n_jobs=-1)(delayed(fit_prophet)(d, int(h), config[str(d)]["prophet"])
                             for d in DEPTHS for h in fc.H_ALL)
prophet_params = {str(d): {} for d in DEPTHS}
for d, h, out in fitted:
    prophet_params[str(d)][str(h)] = out
(REPO / "models" / "prophet_params.json").write_text(json.dumps(prophet_params))
print(f"Prophet refit on all data: {len(fitted)} models, one per depth and day ahead "
      f"({time.time() - t0:.0f}s); NumPy check passed")


# ---------------------------------------------------------------- LSTM
sys.path.insert(0, str(REPO / "tools"))
from lstm_train import train_lstm  # noqa: E402


def lstm_job(d, s):
    return (d, s) + train_lstm(daily, d, config[str(d)]["lstm"], s, LAST)


t0 = time.time()
results = Parallel(n_jobs=-1)(delayed(lstm_job)(d, s) for d in DEPTHS for s in SEEDS)
for d in DEPTHS:
    mine = [r for r in results if r[0] == d]
    arrays = {f"seed{s}/{k}": v for _, s, w, _, _, _ in mine for k, v in w.items()}
    np.savez_compressed(REPO / "models" / "lstm" / f"{d}cm.npz", **arrays)
    config[str(d)]["lstm"]["scales"] = mine[0][3]
    config[str(d)]["lstm"]["n_seeds"] = len(SEEDS)
    config[str(d)]["lstm"]["outputs"] = "days 1-90"
    for _, s, w, _, x, ref in mine:   # NumPy forward pass must match PyTorch
        out = fc.lstm_forward(w, x, config[str(d)]["lstm"]["layers"])
        assert np.allclose(out, ref, atol=1e-4), f"LSTM {d} cm seed {s}: NumPy != PyTorch"
print(f"LSTM retrained on all data: {len(results)} networks with 90 daily outputs "
      f"({time.time() - t0:.0f}s); NumPy check passed")

config_out = {"trained_through": str(LAST.date()), "trained_from": str(daily.index.min().date()), **config}
(REPO / "models" / "config.json").write_text(json.dumps(config_out, indent=1))
print("Saved models/ and data/station_daily.csv")
for d in DEPTHS:
    c = config[str(d)]
    print(f"  {d:>3} cm | SARIMA {c['sarima']['label']} | Prophet {c['prophet']['label']} | LSTM {c['lstm']['label']}")
