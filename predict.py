import joblib
import numpy as np
import pandas as pd

from src.config import (
    DATA_PATH,
    FIXED_MONTHLY_CHARGE,
    MODELS_DIR,
    SPIKE_MIN_EXCESS_KWH,
    SPIKE_RATIO_THRESHOLD,
    SPIKE_Z_THRESHOLD,
    TARIFF_SLABS,
    TARGET_COL,
)
from src.features import MODEL_FEATURE_COLS, build_features


def calculate_slab_bill(total_kwh: float) -> float:
    remaining = max(0.0, float(total_kwh))
    bill = FIXED_MONTHLY_CHARGE
    prev_cap = 0.0

    for upper_cap, rate in TARIFF_SLABS:
        if remaining <= 0:
            break
        if upper_cap is None:
            bill += remaining * rate
            remaining = 0.0
        else:
            slab_width = upper_cap - prev_cap
            units_in_slab = min(remaining, slab_width)
            bill += units_in_slab * rate
            remaining -= units_in_slab
            prev_cap = upper_cap

    return round(bill, 2)


def detect_spikes(df: pd.DataFrame, predicted_kwh: np.ndarray, stats: dict) -> pd.DataFrame:
    out = df.copy()
    out["predicted_kwh"] = np.round(predicted_kwh, 2)
    out["residual_kwh"] = np.round(out[TARGET_COL] - out["predicted_kwh"], 2)

    z_cutoff = stats["residual_mean"] + stats.get("z_threshold", SPIKE_Z_THRESHOLD) * stats["residual_std"]
    ratio_cutoff = stats.get("ratio_threshold", SPIKE_RATIO_THRESHOLD)
    min_excess = stats.get("min_excess_kwh", SPIKE_MIN_EXCESS_KWH)

    cond_z = out["residual_kwh"] > z_cutoff
    cond_ratio = (out[TARGET_COL] > ratio_cutoff * out["predicted_kwh"]) & (
        out["residual_kwh"] >= min_excess
    )
    out["detected_spike"] = (cond_z & cond_ratio).astype(int)

    def _hint(row):
        if row["detected_spike"] == 0:
            return ""
        if row["ac_hours"] > row["roll7_ac_hours_mean"] + 3.0:
            return "High AC hours vs 7-day average"
        if row["heater_hours"] >= 4.0:
            return "Elevated room heater usage"
        return "Unexplained surge above expected usage"

    out["spike_reason"] = out.apply(_hint, axis=1)
    return out


def monthly_bill_summary(scored_df: pd.DataFrame) -> pd.DataFrame:
    temp = scored_df.copy()
    temp["year_month"] = pd.to_datetime(temp["date"]).dt.to_period("M").astype(str)

    summary = (
        temp.groupby("year_month", as_index=False)
        .agg(
            days=("date", "count"),
            actual_kwh=(TARGET_COL, "sum"),
            predicted_kwh=("predicted_kwh", "sum"),
            spikes_detected=("detected_spike", "sum"),
        )
    )
    summary["actual_kwh"] = summary["actual_kwh"].round(2)
    summary["predicted_kwh"] = summary["predicted_kwh"].round(2)
    summary["actual_bill"] = summary["actual_kwh"].apply(calculate_slab_bill)
    summary["predicted_bill"] = summary["predicted_kwh"].apply(calculate_slab_bill)
    return summary


def main():
    model = joblib.load(MODELS_DIR / "decision_tree.joblib")
    spike_stats = joblib.load(MODELS_DIR / "spike_stats.joblib")

    raw_df = pd.read_csv(DATA_PATH)
    featured_df = build_features(raw_df)
    preds = model.predict(featured_df[MODEL_FEATURE_COLS])

    scored = detect_spikes(featured_df, preds, spike_stats)
    bills = monthly_bill_summary(scored)

    print("\n--- Recent Monthly Bill Summary ---")
    print(bills.tail(6).to_string(index=False))

    spikes = scored[scored["detected_spike"] == 1][
        ["date", TARGET_COL, "predicted_kwh", "residual_kwh", "spike_reason"]
    ]
    print(f"\n--- Detected Spikes ({len(spikes)} total) ---")
    print(spikes.head(10).to_string(index=False))


if __name__ == "__main__":
    main()