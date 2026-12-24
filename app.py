import joblib
import pandas as pd
import streamlit as st

from src.config import DATA_PATH, MODELS_DIR, TARGET_COL
from src.features import MODEL_FEATURE_COLS, build_features
from src.predict import detect_spikes, monthly_bill_summary
from src.simulate import simulate_conservation

st.set_page_config(page_title="Electricity Bill & Usage Forecaster", layout="wide")
st.title("Electricity Bill & Appliance Usage Forecaster")
st.caption("Forecasts daily/monthly kWh, flags abnormal power spikes, and simulates energy conservation.")

if not DATA_PATH.exists() or not (MODELS_DIR / "decision_tree.joblib").exists():
    st.error("Missing dataset or trained models. Run `python src\\generate_data.py` and `python src\\train.py` first.")
    st.stop()

raw_df = pd.read_csv(DATA_PATH)
featured_df = build_features(raw_df)
spike_stats = joblib.load(MODELS_DIR / "spike_stats.joblib")

model_choice = st.sidebar.selectbox(
    "Select Regression Model",
    ["Decision Tree Regressor", "Linear Regression"],
)
model_file = "decision_tree.joblib" if model_choice == "Decision Tree Regressor" else "linear_regression.joblib"
model = joblib.load(MODELS_DIR / model_file)

preds = model.predict(featured_df[MODEL_FEATURE_COLS])
scored = detect_spikes(featured_df, preds, spike_stats)
bills = monthly_bill_summary(scored)

latest_month = bills.iloc[-1]
col1, col2, col3, col4 = st.columns(4)
col1.metric("Latest Month Actual kWh", f"{latest_month['actual_kwh']:.1f}")
col2.metric("Latest Month Predicted kWh", f"{latest_month['predicted_kwh']:.1f}")
col3.metric("Estimated Monthly Bill", f"₹{latest_month['predicted_bill']:.2f}")
col4.metric("Total Spikes Flagged", int(scored["detected_spike"].sum()))

st.subheader("Daily Actual vs. Predicted Consumption (kWh)")
chart_df = scored.set_index("date")[[TARGET_COL, "predicted_kwh"]].tail(180)
st.line_chart(chart_df)

st.subheader("Monthly Bill Summary")
st.dataframe(bills.tail(12), use_container_width=True)

st.subheader("Detected Abnormal Power Spikes")
spikes_df = scored[scored["detected_spike"] == 1][
    ["date", TARGET_COL, "predicted_kwh", "residual_kwh", "ac_hours", "heater_hours", "spike_reason"]
]
st.dataframe(spikes_df.tail(20), use_container_width=True)

st.divider()
st.subheader("What-If Energy Conservation Simulator (30-Day Normalized)")

c1, c2, c3 = st.columns(3)
ac_delta = c1.slider("Daily AC Hours Change", min_value=-6.0, max_value=4.0, value=-2.0, step=0.5)
light_delta = c2.slider("Daily Lighting Hours Change", min_value=-4.0, max_value=2.0, value=-1.0, step=0.5)
tv_delta = c3.slider("Daily TV/PC Hours Change", min_value=-4.0, max_value=2.0, value=-1.0, step=0.5)

sim_res = simulate_conservation(
    raw_df,
    model,
    ac_hour_delta=ac_delta,
    lighting_hour_delta=light_delta,
    tv_pc_hour_delta=tv_delta,
    days_window=30,
)

s1, s2, s3 = st.columns(3)
s1.metric("30-Day kWh Saved", f"{sim_res['kwh_saved_30d']:.2f} kWh")
s2.metric("30-Day Bill Savings", f"₹{sim_res['bill_saved_30d']:.2f}")
s3.metric("Estimated CO₂ Avoided", f"{sim_res['co2_avoided_kg_30d']:.2f} kg")