"""
Soil Moisture Forecasting - Streamlit app.

Forecast tab: choose a model (SARIMA, Prophet or LSTM) and a depth, supply a
soil moisture and soil temperature history (NOAA station record or a CSV
upload), and obtain forecasts 1 day to 3 months ahead next to the persistence
baseline.
Model Performance tab: results on the untouched 2023 - Jun 2026 test period.
Methods and Data tab: the data, the models and their limitations.

Run locally:  streamlit run app.py
"""
import logging
import warnings

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import forecast_core as fc

warnings.filterwarnings("ignore")

ASSETS = fc.ROOT / "assets"
COLORS = {"Observed": "#555555", "Persistence": "#eb6834", "SARIMA": "#2a78d6",
          "Prophet": "#c43c8f", "LSTM": "#e3b505"}
Y_MIN, Y_MAX = 0.0, 0.5   # fixed y-axis of the forecast chart (m³/m³)

st.set_page_config(page_title="Multi-Horizon Soil Moisture Forecasting", layout="wide")

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 13,
    "axes.titlesize": 15, "axes.labelsize": 14, "legend.fontsize": 12.5,
    "xtick.labelsize": 12.5, "ytick.labelsize": 12.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#555555", "xtick.color": "#333333", "ytick.color": "#333333",
})

# ---------------------------------------------------------------------------
# Page style: larger, formal typography and clean cards
# ---------------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, .stText, p, li, label, input, textarea, button {
    font-family: 'Inter', 'Helvetica Neue', Arial, sans-serif;
}
.block-container { padding-top: 2.5rem; padding-bottom: 3rem; max-width: 1400px; }
.stMarkdown p, .stMarkdown li { font-size: 1.12rem; line-height: 1.65; color: #1f2933; }
h1, h2, h3, h4 { font-family: 'Inter', 'Helvetica Neue', Arial, sans-serif; color: #102a43; letter-spacing: -0.01em; }
h3 { font-size: 1.55rem !important; font-weight: 650 !important; margin-top: 0.6rem; }
h4 { font-size: 1.25rem !important; font-weight: 600 !important; }
label, .stRadio label p, .stSelectbox label p, .stDateInput label p, .stFileUploader label p {
    font-size: 1.08rem !important; font-weight: 600 !important; color: #243b53 !important;
}
.stRadio div[role="radiogroup"] label p { font-weight: 500 !important; }
.stTabs [data-baseweb="tab-list"] { gap: 0.5rem; border-bottom: 2px solid #d9e2ec; }
[data-testid="stTab"], .stTabs [role="tab"] { padding: 0.75rem 1.4rem; }
[data-testid="stTab"] p, .stTabs [role="tab"] p {
    font-size: 1.3rem !important; font-weight: 600 !important; }
.stButton button, .stDownloadButton button { font-size: 1.05rem; font-weight: 600; padding: 0.55rem 1.1rem; }
[data-testid="stDataFrame"] { font-size: 1.02rem; }
[data-testid="stExpander"] summary p { font-size: 1.15rem !important; font-weight: 600 !important; color: #102a43; }
#MainMenu, footer, [data-testid="stDecoration"], [data-testid="stToolbar"] { visibility: hidden; }
header[data-testid="stHeader"] { display: none; }

.app-header { border-bottom: 3px solid #102a43; padding-bottom: 1.1rem; margin-bottom: 1.2rem; }
.app-overline { font-size: 0.95rem; font-weight: 600; letter-spacing: 0.12em; text-transform: uppercase; color: #2a78d6; }
.app-title { font-size: 2.6rem; font-weight: 700; color: #102a43; margin: 0.2rem 0 0.3rem 0; line-height: 1.15; }
.app-subtitle { font-size: 1.2rem; color: #486581; }

.card-row { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 0.9rem; margin: 0.6rem 0 1.2rem 0; }
.fc-card { border: 1px solid #d9e2ec; border-radius: 8px; padding: 0.9rem 1rem; background: #f8fafc; }
.fc-card .h { font-size: 0.98rem; font-weight: 600; color: #486581; text-transform: uppercase; letter-spacing: 0.05em; }
.fc-card .v { font-size: 2rem; font-weight: 700; color: #102a43; margin-top: 0.2rem; }
.fc-card .u { font-size: 0.95rem; color: #627d98; }
.fc-card .d { font-size: 0.98rem; color: #334e68; margin-top: 0.25rem; }

.finding { margin-bottom: 1.6rem; border-left: 4px solid #2a78d6; background: #f8fafc; padding: 0.9rem 1.1rem; border-radius: 4px; height: 100%; }
.finding .t { font-size: 1.1rem; font-weight: 700; color: #102a43; margin-bottom: 0.35rem; }
.finding .b { font-size: 1.05rem; color: #334e68; line-height: 1.55; }
.note { font-size: 1rem; color: #486581; border-top: 1px solid #d9e2ec; padding-top: 0.7rem; margin-top: 0.8rem; }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def station_data():
    return fc.load_station_data()


@st.cache_resource
def model_config():
    return fc.load_config()


@st.cache_data
def results_table(metric):
    return pd.read_csv(ASSETS / "results" / f"comparison_test_{metric}.csv")


daily = station_data()
config = model_config()
FIRST, LAST = daily.index.min(), daily.index.max()

st.markdown(f"""
<div class="app-header">
  <div class="app-overline">Presidential SI Challenge</div>
  <div class="app-title">Multi-Horizon Soil Moisture Forecasting at Five Depths in Western North Carolina</div>
  <div class="app-subtitle">Forecasts from 1 day to 3 months ahead using SARIMA, Prophet and LSTM models,
  compared with a persistence baseline. Data: NOAA U.S. Climate Reference Network station 53878
  (Asheville 13 S), {FIRST:%B %Y} to {LAST:%B %Y}.</div>
</div>
""", unsafe_allow_html=True)

tab_forecast, tab_perf, tab_about = st.tabs(["Forecast", "Model Performance", "Methods and Data"])


# ===========================================================================
# FORECAST TAB
# ===========================================================================

def template_csv():
    sample = daily.loc[LAST - pd.Timedelta(days=119):, ["SMVWC_20_CM", "ST_20_CM"]].reset_index()
    sample.columns = ["date", "soil_moisture", "soil_temperature"]
    sample["date"] = sample["date"].dt.date
    return sample.round(4).to_csv(index=False).encode()


def read_upload(file):
    """Return (moisture, temperature) series from an uploaded CSV, or raise ValueError."""
    df = pd.read_csv(file)
    df.columns = [c.strip().lower() for c in df.columns]
    missing = {"date", "soil_moisture", "soil_temperature"} - set(df.columns)
    if missing:
        raise ValueError(f"The file is missing these columns: {', '.join(sorted(missing))}.")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for c in ["soil_moisture", "soil_temperature"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["date"]).set_index("date")
    if df.empty:
        raise ValueError("No rows with a readable date were found.")
    moisture, temperature = fc.clean_history(df["soil_moisture"], df["soil_temperature"])
    if moisture.isna().any() or temperature.isna().any():
        raise ValueError("The record has gaps longer than 7 days or missing values at the start or end. "
                         "Please provide a continuous daily record.")
    if moisture.max() > 1 or moisture.min() < 0:
        raise ValueError("Soil moisture must be volumetric water content in m³/m³ (between 0 and 1), "
                         "for example 0.25, not a percentage.")
    return moisture, temperature


with tab_forecast:
    left, right = st.columns([1, 2.7], gap="large")

    with left:
        with st.container(border=True):
            st.markdown("### Forecast Settings")
            model = st.radio("Model", fc.MODELS,
                             help="All three models were tuned on 2020–2022 and evaluated on "
                                  "January 2023 – June 2026. See the Model Performance tab.")
            depth = st.selectbox("Sensor depth", fc.DEPTHS, index=0, format_func=lambda d: f"{d} cm")
            source = st.radio("Input data", ["NOAA station record", "Upload a CSV file"])

            moisture = temperature = None
            if source == "NOAA station record":
                first_ok = FIRST + pd.Timedelta(days=365)
                origin = st.date_input("Forecast issue date (last day of known data)", value=LAST.date(),
                                       min_value=first_ok.date(), max_value=LAST.date())
                origin = pd.Timestamp(origin)
                moisture = daily.loc[:origin, f"SMVWC_{depth}_CM"]
                temperature = daily.loc[:origin, f"ST_{depth}_CM"]
            else:
                need = fc.min_history_days(config, depth, model)
                st.markdown(
                    "Provide a CSV file with one row per day and three columns: `date`, "
                    "`soil_moisture` (m³/m³) and `soil_temperature` (°C), measured at the selected depth. "
                    f"The {model} model requires at least **{need} days**; one year or more is recommended. "
                    "The forecast is issued from the last date in the file.")
                st.download_button("Download template CSV", template_csv(), "soil_template.csv", "text/csv")
                file = st.file_uploader("CSV file", type="csv")
                if file is not None:
                    try:
                        moisture, temperature = read_upload(file)
                        if len(moisture) < need:
                            st.error(f"The file contains {len(moisture)} days; the {model} model requires "
                                     f"at least {need}.")
                            moisture = None
                        else:
                            st.success(f"Loaded {len(moisture)} days: {moisture.index[0]:%d %B %Y} to "
                                       f"{moisture.index[-1]:%d %B %Y}.")
                    except Exception as e:  # report the problem instead of failing
                        st.error(f"The file could not be read. {e}")
                        moisture = None

            run = st.button("Generate Forecast", type="primary", width="stretch",
                            disabled=moisture is None)

    with right:
        if moisture is None:
            st.markdown("### Forecast Results")
            st.info("Select the forecast settings and press **Generate Forecast**.")
        elif run or st.session_state.get("auto_run"):
            st.session_state["auto_run"] = True
            with st.spinner(f"Running the {model} model..."):
                try:
                    result = fc.forecast(model, depth, moisture, temperature, config)
                except Exception as e:
                    st.error(f"The forecast could not be completed: {e}")
                    st.stop()

            origin = moisture.index[-1]
            today = moisture.iloc[-1]
            from_station = source == "NOAA station record"
            if from_station:
                observed = daily[f"SMVWC_{depth}_CM"].reindex(pd.to_datetime(result["Date"])).astype(float)
                if observed.notna().any():   # only when the forecast dates are in the record
                    result["Observed"] = observed.values

            length = fc.MAX_H   # every forecast covers 1 day to 3 months ahead
            path = result.copy()
            key = path[path["Horizon"] != ""]

            st.markdown(f"### {model} Forecast at {depth} cm: 1 Day to 3 Months Ahead")
            st.markdown(f"Issued on **{origin:%d %B %Y}**, when the measured soil moisture was "
                        f"**{today:.3f} m³/m³**. The forecast is a continuous daily path from "
                        f"{(origin + pd.Timedelta(days=1)):%d %B %Y} to "
                        f"{(origin + pd.Timedelta(days=length)):%d %B %Y}.")

            cards = "".join(
                f'<div class="fc-card"><div class="h">{r["Horizon"]}</div>'
                f'<div class="v">{r["Forecast"]:.3f}</div><div class="u">m³/m³</div>'
                f'<div class="d">Change: {r["Forecast"] - today:+.3f}</div></div>'
                for _, r in key.iterrows())
            st.markdown(f'<div class="card-row">{cards}</div>', unsafe_allow_html=True)

            # ---- chart: recent history and the daily forecast path on a fixed 0 - 0.5 axis
            fig, ax = plt.subplots(figsize=(12, 5.2), dpi=150)
            history_days = 150
            hist = moisture.loc[origin - pd.Timedelta(days=history_days):]
            ax.scatter(hist.index, hist.values, s=16, color=COLORS["Observed"], alpha=0.65, linewidths=0,
                       label="Observed (before issue date)", zorder=2)
            dates = pd.to_datetime(path["Date"])
            ax.plot([origin, *dates], [today, *path["Forecast"]], "-", color=COLORS[model], lw=1.8,
                    alpha=0.8, zorder=4)
            daily_ms = 3.5
            ax.plot(dates, path["Forecast"], "o", color=COLORS[model], ms=daily_ms, zorder=5,
                    label=f"{model} forecast (one point per day)")
            ax.scatter(pd.to_datetime(key["Date"]), key["Forecast"], s=110, color=COLORS[model],
                       edgecolor="#102a43", linewidths=1.4, zorder=6,
                       label="Forecast horizons (labelled)")
            # label every horizon; the first three are close together, so stack their labels
            offsets = {"1 day": 34, "3 days": 62, "1 week": 90, "1 month": 34, "3 months": 62}
            for _, r in key.iterrows():
                up = r["Forecast"] < 0.33          # put labels below the line when it is high
                dy = offsets[r["Horizon"]] * (1 if up else -1)
                ax.annotate(f'{r["Horizon"]}: {r["Forecast"]:.3f}', (pd.Timestamp(r["Date"]), r["Forecast"]),
                            xytext=(-8 if r["Days ahead"] == 90 else 6, dy), textcoords="offset points",
                            fontsize=11.5, color="#102a43", ha="right" if r["Days ahead"] == 90 else "left",
                            va="center",
                            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#bcccdc", lw=0.8),
                            arrowprops=dict(arrowstyle="-", color="#829ab1", lw=0.9), zorder=7)
            ax.plot([origin, dates.iloc[-1]], [today, today], "--", color=COLORS["Persistence"], lw=2,
                    label="Persistence forecast", zorder=3)
            if from_station:
                after = daily.loc[origin + pd.Timedelta(days=1): origin + pd.Timedelta(days=length),
                                  f"SMVWC_{depth}_CM"]
                if len(after):
                    ax.scatter(after.index, after.values, s=16, color="#9aa5b1", alpha=0.8, linewidths=0,
                               marker="s", label="Observed (after issue date)", zorder=2)
            ax.axvline(origin, color="#9aa5b1", lw=1.2, ls=":")
            top = max(Y_MAX, float(hist.max()) + 0.02) if len(hist) else Y_MAX
            ax.set_ylim(Y_MIN, top)
            ax.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
            ax.set_ylabel("Volumetric water content (m³/m³)")
            ax.set_title(f"Soil moisture at {depth} cm: recent observations and {model} forecast (1 day to 3 months)",
                         loc="left", fontweight="bold", color="#102a43", pad=12)
            ax.grid(True, color="#e4e7eb", lw=0.9)
            ax.set_axisbelow(True)
            ax.xaxis.set_major_locator(mdates.MonthLocator())
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
            ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)
            fig.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)

            # ---- tables: key horizons, and the full daily path on request
            def tidy(df):
                df = df.drop(columns="Horizon").rename(columns={
                    "Forecast": f"{model} forecast (m³/m³)", "Persistence": "Persistence (m³/m³)",
                    "Observed": "Observed (m³/m³)"})
                return df

            key_table = key[["Horizon"] + [c for c in key.columns if c != "Horizon"]]
            key_table = key_table.rename(columns={"Forecast": f"{model} forecast (m³/m³)",
                                                  "Persistence": "Persistence (m³/m³)",
                                                  "Observed": "Observed (m³/m³)"})
            fmt = {c: "{:.4f}" for c in key_table.columns if "m³" in c}
            st.dataframe(key_table.style.format(fmt, na_rep="–"), hide_index=True, width="stretch")
            daily_table = tidy(path)
            with st.expander("Show the full daily forecast (90 days)"):
                st.dataframe(daily_table.style.format({c: "{:.4f}" for c in daily_table.columns if "m³" in c},
                                                      na_rep="–"), hide_index=True, width="stretch")
            st.download_button("Download daily forecast as CSV", daily_table.to_csv(index=False).encode(),
                               f"forecast_{model}_{depth}cm_{origin:%Y%m%d}.csv", "text/csv")

            if from_station:
                note = (f"The models in this application were trained on the complete station record "
                        f"({config['trained_from']} to {config['trained_through']}). For past issue dates, the "
                        "observed values after the issue date are therefore not an independent test of "
                        "accuracy. Independent test results are reported in the Model Performance tab.")
            else:
                note = ("The models were trained on a single station in Asheville, North Carolina. "
                        "Forecasts for other locations, depths or sensors may be less accurate.")
            st.markdown(f'<div class="note">{note}</div>', unsafe_allow_html=True)


# ===========================================================================
# MODEL PERFORMANCE TAB
# ===========================================================================

with tab_perf:
    st.markdown("### Evaluation on Independent Test Data")
    st.markdown(
        "Each model was trained on **November 2009 – December 2019**, tuned on **2020 – 2022**, then "
        "retrained on 2009 – 2022 and evaluated on **January 2023 – June 2026**, a period it had not seen. "
        "Forecasts were issued from every day of the test period using only the data available on that day "
        "and were compared with the **persistence** baseline, which assumes that future soil moisture equals "
        "today's value. Lower error indicates a better forecast.")

    f1, f2, f3 = st.columns(3)
    f1.markdown('<div class="finding"><div class="t">Short range: 1 day to 1 week</div><div class="b">'
                "All models perform about as well as persistence, because soil moisture changes slowly "
                "from day to day.</div></div>", unsafe_allow_html=True)
    f2.markdown('<div class="finding"><div class="t">Long range: 1 to 3 months</div><div class="b">'
                "All three models outperform persistence (except Prophet at 50 cm), reducing the "
                "3-month error at 5 cm by about 30%.</div></div>", unsafe_allow_html=True)
    f3.markdown('<div class="finding"><div class="t">Best model</div><div class="b">'
                "No single model is best everywhere: the LSTM leads at 1 month near the surface, SARIMA at "
                "50 cm, and Prophet at 3 months for 10 and 100 cm.</div></div>", unsafe_allow_html=True)

    st.markdown("### Forecasts Compared with Observations")
    c1, c2 = st.columns([1, 3])
    d_sel = c1.selectbox("Sensor depth", fc.DEPTHS, format_func=lambda d: f"{d} cm", key="perf_depth")
    view = c2.radio("Models shown", ["All models", "SARIMA and persistence", "Prophet and persistence",
                                     "LSTM and persistence"], horizontal=True)
    name = "model_comparison" if view == "All models" else f"{view.split()[0].lower()}_vs_persistence"
    st.image(str(ASSETS / "figures" / f"{name}_{d_sel}cm.png"), width="stretch")

    st.markdown("### Forecast Error by Model, Horizon and Depth")
    metric = st.radio("Error measure", ["Mean absolute error (MAE, m³/m³)",
                                        "Mean absolute percentage error (MAPE, %)"], horizontal=True)
    key = "mae" if "MAE" in metric else "mape"
    st.image(str(ASSETS / "figures" / f"bar_comparison_{key}.png"), width="stretch")

    num_cols = ["Persistence", "SARIMA", "Prophet", "LSTM"]

    def highlight_best(row):
        best = row[num_cols].astype(float).idxmin()
        return ["font-weight: bold; background-color: rgba(42,120,214,0.15)" if c == best else ""
                for c in row.index]

    with st.expander("Show the full tables of test scores"):
        for k, title, fmt in [("mae", "Mean absolute error (m³/m³)", "{:.4f}"),
                              ("mape", "Mean absolute percentage error (%)", "{:.2f}")]:
            st.markdown(f"#### {title}")
            table = results_table(k)
            st.dataframe(table.style.apply(highlight_best, axis=1).format({c: fmt for c in num_cols}),
                         hide_index=True, width="stretch", height=760)
        st.markdown("The lowest error in each row is highlighted.")


# ===========================================================================
# METHODS AND DATA TAB
# ===========================================================================

with tab_about:
    st.markdown("### Data")
    st.markdown(
        f"Hourly soil moisture (volumetric water content, m³/m³) and soil temperature (°C) at 5, 10, 20, 50 "
        f"and 100 cm were obtained from NOAA U.S. Climate Reference Network station **53878, Asheville 13 S, "
        f"North Carolina**, and averaged to daily values ({FIRST:%B %Y} – {LAST:%B %Y}). The models use only "
        "soil moisture and soil temperature at the same depth, together with the time of year.")

    st.markdown("### Soil Moisture and Soil Temperature by Depth")
    st.markdown("Daily averages over the full record. Shallow soil (5 cm) responds quickly to rain and "
                "air temperature, while deep soil (100 cm) changes slowly and smoothly.")
    st.image(str(ASSETS / "figures" / "soil_moisture_by_depth.png"), width="stretch")
    st.image(str(ASSETS / "figures" / "soil_temperature_by_depth.png"), width="stretch")

    st.markdown("### Data Split")
    st.dataframe(pd.DataFrame({
        "Set": ["Training", "Validation", "Test"],
        "Period": ["November 2009 – December 2019", "January 2020 – December 2022", "January 2023 – June 2026"],
        "Purpose": ["Learning model parameters", "Selecting model settings", "Final, independent evaluation"],
    }), hide_index=True, width="stretch")

    st.markdown("### Models")
    st.markdown(
        "**Persistence (baseline).** The forecast for every horizon equals the soil moisture measured on the "
        "day the forecast is issued. It requires no training and serves as the reference a useful model must "
        "outperform.\n\n"
        "**SARIMA.** Predicts soil moisture from its own recent values and recent forecast errors, together with "
        "a yearly wet–dry cycle represented by sine and cosine terms with a one-year period. At some depths soil "
        "temperature is an additional input; its future values come from a separate temperature forecast, so no "
        "future measurements are used.\n\n"
        "**Prophet.** A forecasting model developed by Meta that combines a long-term trend, a yearly seasonal "
        "pattern and additional inputs. A separate model is trained for each day ahead (1 to 90 days), each using the soil "
        "moisture (and, at 5 cm, soil temperature) measured on the day the forecast is issued.\n\n"
        "**LSTM.** A long short-term memory neural network that reads the previous 30 to 90 days of soil "
        "moisture, soil temperature and time of year, and predicts the change in soil moisture for every day "
        "from 1 to 90 days ahead at once. The forecasts of three networks trained from different random starting points are "
        "averaged.")

    st.markdown("### Model Settings Used in This Application")
    rows = []
    for d in fc.DEPTHS:
        c = config[str(d)]
        rows.append({"Depth": f"{d} cm", "SARIMA": c["sarima"]["label"],
                     "Prophet": c["prophet"]["label"], "LSTM": c["lstm"]["label"]})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.markdown(f"The settings were selected on the 2020–2022 validation years. For this application, the "
                f"selected settings were retrained on the full record ({config['trained_from']} to "
                f"{config['trained_through']}) so that forecasts use the most recent data.")

    st.markdown("### Evaluation Measures")
    st.markdown(
        "**Mean absolute error (MAE)** is the average size of the forecast error, in m³/m³. "
        "**Mean absolute percentage error (MAPE)** is the average error as a percentage of the observed "
        "value, which gives more weight to errors during dry periods.")

    st.markdown("### Limitations")
    st.markdown(
        "- The models were trained on a single station in the mountains of western North Carolina.\n"
        "- The models do not receive rainfall forecasts, so sudden wetting from storms cannot be predicted; "
        "long-range forecasts follow the typical seasonal pattern.\n"
        "- Data source: NOAA National Centers for Environmental Information, U.S. Climate Reference Network.")
