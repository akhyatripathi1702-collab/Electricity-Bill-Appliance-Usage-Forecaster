from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
DATA_PATH = DATA_DIR / "household_usage.csv"

APPLIANCE_WATTS = {
    "ac_hours": 1350.0,
    "heater_hours": 1750.0,
    "fridge_hours": 180.0,
    "washing_machine_hours": 500.0,
    "tv_pc_hours": 200.0,
    "lighting_hours": 220.0,
}

BASE_STANDBY_KWH = 0.75

# Progressive slab brackets: (units_in_slab_or_None_for_remainder, rate_per_kwh)
TARIFF_SLABS = [
    (100.0, 4.50),
    (200.0, 6.00),
    (None, 7.50),
]
FIXED_MONTHLY_CHARGE = 120.0

RAW_FEATURE_COLS = [
    "month",
    "day_of_week",
    "is_weekend",
    "avg_temp_c",
    "max_temp_c",
    "humidity_pct",
    "ac_hours",
    "heater_hours",
    "fridge_hours",
    "washing_machine_hours",
    "tv_pc_hours",
    "lighting_hours",
]

TARGET_COL = "actual_kwh"
SPIKE_FLAG_COL = "is_spike"

SPIKE_Z_THRESHOLD = 2.5
SPIKE_RATIO_THRESHOLD = 1.35
SPIKE_MIN_EXCESS_KWH = 3.0