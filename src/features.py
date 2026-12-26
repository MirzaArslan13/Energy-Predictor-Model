"""Shared feature logic. Used by train.py, the API and the tests.

Single source of truth: if you change a feature here, training and prediction change together.
"""
import pandas as pd

FEATURES = [
    "month",
    "day_of_week",
    "previous_day_units",
    "average_last_7_days_units",
    "sub_metering_1_kwh",
    "sub_metering_2_kwh",
    "sub_metering_3_kwh",
    "other_kwh",
]
TARGET = "target_next_day_units"

# Typical appliance power (kW). Assumptions, documented in MODEL_CARD.md
KW = {
    "ac": 1.5,
    "geyser": 2.0,
    "kitchen": 1.2,
    "fan": 0.075,
    "light": 0.015,
    "tv": 0.10,
    "fridge_per_day": 1.2,  # kWh/day per fridge
    "washer_per_load": 0.5,  # kWh per wash
}


def appliance_features(p: dict) -> dict:
    """Convert form inputs (hours, quantities) into the kWh/day features the model knows."""
    ac_kwh = p["ac_hours"] * KW["ac"]
    sub1 = p["kitchen_hours"] * KW["kitchen"]  # kitchen
    sub2 = p["fridges"] * KW["fridge_per_day"] + p["washer_loads"] / 7 * KW["washer_per_load"]
    sub3 = ac_kwh + p["geyser_hours"] * KW["geyser"]  # AC + water heater
    other = (
        p["fans"] * p["fan_hours"] * KW["fan"]
        + p["lights"] * p["light_hours"] * KW["light"]
        + p["tv_hours"] * KW["tv"]
    )
    daily_now = sub1 + sub2 + sub3 + other
    prev_month = p["prev_month_units"]
    avg7 = prev_month / 30 if prev_month > 0 else daily_now
    return {
        "previous_day_units": daily_now,
        "average_last_7_days_units": avg7,
        "sub_metering_1_kwh": sub1,
        "sub_metering_2_kwh": sub2,
        "sub_metering_3_kwh": sub3,
        "other_kwh": other,
        "ac_kwh": ac_kwh,
    }


def week_rows(feats: dict, month: int) -> pd.DataFrame:
    """One row per weekday (the model predicts a single day; we average over the week)."""
    rows = [{"month": month, "day_of_week": d, **{k: feats[k] for k in FEATURES[2:]}} for d in range(7)]
    return pd.DataFrame(rows)[FEATURES]
