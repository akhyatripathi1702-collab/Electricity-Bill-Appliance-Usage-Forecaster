import joblib
import numpy as np
import pandas as pd

from src.config import DATA_PATH, MODELS_DIR, TARGET_COL
from src.features import MODEL_FEATURE_COLS, build_features
from src.predict import calculate_slab_bill

# Default grid emission factor (kg CO2 per kWh); adjust to your regional grid factor
GRID_KG_CO2_PER_KWH = 0.82


def simulate_conservation(
    df: pd.DataFrame,
    model,
    ac_hour_delta: float = -2.0,
    heater_hour_delta: float = 0.0,
    lighting_hour_delta: float = -1.0,
    tv_pc_hour_delta: float = -1.0,
    days_window: int = 30,
    kg_co2_per_kwh: float = GRID_KG_CO2_PER_KWH,
) -> dict:
    recent = df.tail(days_window).copy().reset_index(drop=True)
    baseline_featured = build_features(recent)
    baseline_daily_kwh = model.predict(baseline_featured[MODEL_FEATURE_COLS])

    modified = recent.copy()
    modified["ac_hours"] = np.clip(modified["ac_hours"] + ac_hour_delta, 0.0, 24.0).round(1)
    modified["heater_hours"] = np.clip(modified["heater_hours"] + heater_hour_delta, 0.0, 24.0).round(1)
    modified["lighting_hours"] = np.clip(modified["lighting_hours"] + lighting_hour_delta, 0.0, 24.0).round(1)
    modified["tv_pc_hours"] = np.clip(modified["tv_pc_hours"] + tv_pc_hour_delta, 0.0, 24.0).round(1)

    # Recompute actual_kwh only if present so rolling features reflect adjusted usage cleanly
    if TARGET_COL in modified.columns:
        from src.config import APPLIANCE_WATTS, BASE_STANDBY_KWH
        recomputed_kwh = (
            sum(modified[col] * watts for col, watts in APPLIANCE_WATTS.items()) / 1000.0
            + BASE_STANDBY_KWH
        )
        modified[TARGET_COL] = np.round(recomputed_kwh, 2)

    sim_featured = build_features(modified)
    sim_daily_kwh = model.predict(sim_featured[MODEL_FEATURE_COLS])

    # Scale window totals to a standard 30-day billing cycle for clear bill comparison
    scale_to_30 = 30.0 / max(1, len(recent))
    base_30d_kwh = float(np.sum(baseline_daily_kwh)) * scale_to_30
    sim_30d_kwh = float(np.sum(sim_daily_kwh)) * scale_to_30

    base_30d_bill = calculate_slab_bill(base_30d_kwh)
    sim_30d_bill = calculate_slab_bill(sim_30d_kwh)

    kwh_saved = round(base_30d_kwh - sim_30d_kwh, 2)
    bill_saved = round(base_30d_bill - sim_30d_bill, 2)
    co2_avoided_kg = round(max(0.0, kwh_saved) * kg_co2_per_kwh, 2)

    return {
        "window_days": len(recent),
        "baseline_30d_kwh": round(base_30d_kwh, 2),
        "simulated_30d_kwh": round(sim_30d_kwh, 2),
        "kwh_saved_30d": kwh_saved,
        "baseline_30d_bill": base_30d_bill,
        "simulated_30d_bill": sim_30d_bill,
        "bill_saved_30d": bill_saved,
        "co2_avoided_kg_30d": co2_avoided_kg,
    }


def main():
    model = joblib.load(MODELS_DIR / "decision_tree.joblib")
    raw_df = pd.read_csv(DATA_PATH)

    result = simulate_conservation(
        raw_df,
        model,
        ac_hour_delta=-2.0,
        lighting_hour_delta=-1.0,
        tv_pc_hour_delta=-1.0,
        days_window=30,
    )
    print("\n--- 30-Day Conservation Simulation (AC -2h, Lighting -1h, TV/PC -1h) ---")
    for k, v in result.items():
        print(f"{k:24s}: {v}")


if __name__ == "__main__":
    main()