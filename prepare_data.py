"""Step 1: UCI raw data  ->  cleaned_energy_data.csv

Usage:
    python prepare_data.py                       # reads raw/household_power_consumption.txt
    python prepare_data.py --input some/file.txt

Raw file: UCI "Individual Household Electric Power Consumption" (minute data, ';' separated).
"""
import argparse
from pathlib import Path

import pandas as pd

MIN_MINUTES_PER_DAY = 1300  # a day needs >=1300 valid minutes (of 1440) to be trusted


def main(input_path: Path, output_path: Path) -> None:
    print(f"Reading {input_path} ...")
    raw = pd.read_csv(
        input_path,
        sep=";",
        na_values=["?", ""],
        low_memory=False,
    )
    raw["datetime"] = pd.to_datetime(
        raw["Date"] + " " + raw["Time"], format="%d/%m/%Y %H:%M:%S"
    )
    raw = raw.set_index("datetime").drop(columns=["Date", "Time"]).astype(float)
    print(f"Rows: {len(raw):,} | missing rows: {raw['Global_active_power'].isna().sum():,}")

    # --- minute -> energy (kWh per minute) ---
    # Global_active_power is in kW (per-minute average) -> kWh = kW / 60
    # Sub_metering_x are in Wh per minute -> kWh = Wh / 1000
    minute = pd.DataFrame(index=raw.index)
    minute["total_kwh"] = raw["Global_active_power"] / 60.0
    minute["sub1_kwh"] = raw["Sub_metering_1"] / 1000.0  # kitchen
    minute["sub2_kwh"] = raw["Sub_metering_2"] / 1000.0  # laundry room
    minute["sub3_kwh"] = raw["Sub_metering_3"] / 1000.0  # water heater + air conditioner
    minute["other_kwh"] = (
        minute["total_kwh"] - minute["sub1_kwh"] - minute["sub2_kwh"] - minute["sub3_kwh"]
    ).clip(lower=0)  # everything not sub-metered: fans, lights, TV, fridge...

    # --- minute -> daily ---
    valid_minutes = raw["Global_active_power"].notna().resample("D").sum()
    daily = minute.resample("D").sum(min_count=1)
    daily = daily[valid_minutes >= MIN_MINUTES_PER_DAY]
    print(f"Days kept after cleaning: {len(daily)} (dropped {int((valid_minutes < MIN_MINUTES_PER_DAY).sum())})")

    # full calendar so that "previous day" really means the previous day
    daily = daily.reindex(pd.date_range(daily.index.min(), daily.index.max(), freq="D"))

    out = pd.DataFrame(index=daily.index)
    out["previous_day_units"] = daily["total_kwh"]
    out["average_last_7_days_units"] = daily["total_kwh"].rolling(7, min_periods=7).mean()
    out["sub_metering_1_kwh"] = daily["sub1_kwh"]
    out["sub_metering_2_kwh"] = daily["sub2_kwh"]
    out["sub_metering_3_kwh"] = daily["sub3_kwh"]
    out["other_kwh"] = daily["other_kwh"]
    out["target_next_day_units"] = daily["total_kwh"].shift(-1)

    # calendar features belong to the day we are PREDICTING (day t+1)
    target_day = out.index + pd.Timedelta(days=1)
    out["month"] = target_day.month
    out["day_of_week"] = target_day.dayofweek  # 0 = Monday

    out = out.dropna().round(4)
    out.index.name = "date"
    cols = [
        "month",
        "day_of_week",
        "previous_day_units",
        "average_last_7_days_units",
        "sub_metering_1_kwh",
        "sub_metering_2_kwh",
        "sub_metering_3_kwh",
        "other_kwh",
        "target_next_day_units",
    ]
    out[cols].to_csv(output_path)
    print(f"Saved {output_path}  shape={out[cols].shape}")


if __name__ == "__main__":
    here = Path(__file__).parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=here / "raw" / "household_power_consumption.txt")
    ap.add_argument("--output", type=Path, default=here / "cleaned_energy_data.csv")
    a = ap.parse_args()
    if not a.input.exists():
        raise SystemExit(
            f"File not found: {a.input}\n"
            "Download the zip from the UCI page, extract household_power_consumption.txt into the raw/ folder."
        )
    main(a.input, a.output)
