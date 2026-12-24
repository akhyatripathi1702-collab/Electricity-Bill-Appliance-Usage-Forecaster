import numpy as np
import pandas as pd

from src.config import (
    APPLIANCE_WATTS,
    BASE_STANDBY_KWH,
    DATA_DIR,
    DATA_PATH,
    TARGET_COL,
)


def generate_dataset(days: int = 730, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start="2024-01-01", periods=days, freq="D")
    day_of_year = dates.dayofyear.to_numpy()

    seasonal_wave = -np.cos(2 * np.pi * (day_of_year - 25) / 365.25)
    avg_temp_c = np.round(
        26.5 + 11.5 * seasonal_wave + rng.normal(0, 2.2, size=days), 1
    )
    max_temp_c = np.round(
        avg_temp_c + rng.uniform(3.5, 7.0, size=days), 1
    )
    humidity_pct = np.round(
        np.clip(
            62.0 + 16.0 * np.sin(2 * np.pi * (day_of_year - 135) / 365.25) + rng.normal(0, 7.0, size=days),
            25.0,
            95.0,
        ),
        1,
    )

    month = dates.month.to_numpy()
    day_of_week = dates.dayofweek.to_numpy()
    is_weekend = (day_of_week >= 5).astype(int)

    ac_demand = np.clip((avg_temp_c - 25.0) / 13.0, 0.0, 1.0)
    ac_hours = np.round(
        np.clip(
            ac_demand * rng.uniform(4.0, 11.5, size=days) + is_weekend * 1.2 + rng.normal(0, 0.8, size=days),
            0.0,
            18.0,
        ),
        1,
    )

    heater_demand = np.clip((17.0 - avg_temp_c) / 11.0, 0.0, 1.0)
    heater_hours = np.round(
        np.clip(
            heater_demand * rng.uniform(2.5, 8.0, size=days) + is_weekend * 0.8 + rng.normal(0, 0.6, size=days),
            0.0,
            14.0,
        ),
        1,
    )

    fridge_hours = np.full(days, 24.0)
    washing_machine_hours = np.round(
        np.clip(
            rng.choice([0.0, 0.8, 1.2, 1.8], size=days, p=[0.45, 0.25, 0.20, 0.10]) + is_weekend * 0.5,
            0.0,
            3.0,
        ),
        1,
    )
    tv_pc_hours = np.round(
        np.clip(3.5 + is_weekend * 2.2 + rng.normal(0, 1.1, size=days), 0.5, 14.0),
        1,
    )
    lighting_hours = np.round(
        np.clip(5.5 + (1.0 - ac_demand) * 1.0 + is_weekend * 0.7 + rng.normal(0, 0.7, size=days), 2.0, 12.0),
        1,
    )

    appliance_kwh = (
        ac_hours * APPLIANCE_WATTS["ac_hours"]
        + heater_hours * APPLIANCE_WATTS["heater_hours"]
        + fridge_hours * APPLIANCE_WATTS["fridge_hours"]
        + washing_machine_hours * APPLIANCE_WATTS["washing_machine_hours"]
        + tv_pc_hours * APPLIANCE_WATTS["tv_pc_hours"]
        + lighting_hours * APPLIANCE_WATTS["lighting_hours"]
    ) / 1000.0

    thermal_extra_kwh = (
        np.maximum(0.0, avg_temp_c - 28.0) * 0.14
        + np.maximum(0.0, humidity_pct - 75.0) * 0.03
    )
    noise_kwh = rng.normal(0.0, 0.45, size=days)
    actual_kwh = np.maximum(1.0, appliance_kwh + BASE_STANDBY_KWH + thermal_extra_kwh + noise_kwh)

    is_spike = np.zeros(days, dtype=int)
    spike_indices = rng.choice(np.arange(15, days - 5), size=22, replace=False)
    for idx in spike_indices:
        spike_type = rng.choice(["ac_runaway", "heater_left_on", "faulty_draw"])
        if spike_type == "ac_runaway":
            ac_hours[idx] = np.clip(ac_hours[idx] + 6.5, 0.0, 22.0)
            actual_kwh[idx] += rng.uniform(7.5, 12.0)
        elif spike_type == "heater_left_on":
            heater_hours[idx] = np.clip(heater_hours[idx] + 6.0, 0.0, 18.0)
            actual_kwh[idx] += rng.uniform(7.0, 11.5)
        else:
            actual_kwh[idx] += rng.uniform(6.5, 11.0)
        is_spike[idx] = 1

    df = pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "month": month,
        "day_of_week": day_of_week,
        "is_weekend": is_weekend,
        "avg_temp_c": avg_temp_c,
        "max_temp_c": max_temp_c,
        "humidity_pct": humidity_pct,
        "ac_hours": ac_hours,
        "heater_hours": heater_hours,
        "fridge_hours": fridge_hours,
        "washing_machine_hours": washing_machine_hours,
        "tv_pc_hours": tv_pc_hours,
        "lighting_hours": lighting_hours,
        TARGET_COL: np.round(actual_kwh, 2),
        "is_spike": is_spike,
    })

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_PATH, index=False)
    return df


if __name__ == "__main__":
    out = generate_dataset()
    print(f"Saved {len(out)} rows to {DATA_PATH} (injected spikes: {out['is_spike'].sum()})")