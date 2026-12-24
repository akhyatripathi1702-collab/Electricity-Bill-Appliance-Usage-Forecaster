import numpy as np
import pandas as pd

from src.config import APPLIANCE_WATTS, RAW_FEATURE_COLS, TARGET_COL

ENGINEERED_FEATURE_COLS = [
    "est_appliance_kwh",
    "cooling_deg_above_24",
    "heating_deg_below_18",
    "temp_humidity_index",
    "roll7_kwh_mean",
    "roll7_ac_hours_mean",
]

MODEL_FEATURE_COLS = RAW_FEATURE_COLS + ENGINEERED_FEATURE_COLS


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    out = out.sort_values("date").reset_index(drop=True)

    out["est_appliance_kwh"] = (
        sum(out[col] * watts for col, watts in APPLIANCE_WATTS.items()) / 1000.0
    )
    out["cooling_deg_above_24"] = np.maximum(0.0, out["avg_temp_c"] - 24.0)
    out["heating_deg_below_18"] = np.maximum(0.0, 18.0 - out["avg_temp_c"])
    out["temp_humidity_index"] = out["avg_temp_c"] * (out["humidity_pct"] / 100.0)

    shifted_kwh = out[TARGET_COL].shift(1).bfill()
    shifted_ac = out["ac_hours"].shift(1).bfill()

    out["roll7_kwh_mean"] = shifted_kwh.rolling(window=7, min_periods=1).mean()
    out["roll7_ac_hours_mean"] = shifted_ac.rolling(window=7, min_periods=1).mean()

    return out


def chronological_split(df: pd.DataFrame, train_ratio: float = 0.8):
    split_idx = int(len(df) * train_ratio)
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()

    X_train = train_df[MODEL_FEATURE_COLS]
    y_train = train_df[TARGET_COL]
    X_test = test_df[MODEL_FEATURE_COLS]
    y_test = test_df[TARGET_COL]

    return train_df, test_df, X_train, y_train, X_test, y_test