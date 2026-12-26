"""Very small monitoring helper: compares logged live inputs with training-data statistics."""
from pathlib import Path

import pandas as pd

MONITORED = [
    "previous_day_units",
    "sub_metering_1_kwh",
    "sub_metering_2_kwh",
    "sub_metering_3_kwh",
    "other_kwh",
]
MIN_ROWS = 10  # below this a drift verdict would be noise


def drift_report(log_path: Path, info: dict) -> dict:
    log_path = Path(log_path)
    if not log_path.exists():
        return {"n_predictions": 0, "status": "no data yet", "features": []}
    df = pd.read_csv(log_path)
    n = len(df)
    out = {"n_predictions": n, "features": []}
    if n < MIN_ROWS:
        out["status"] = f"need at least {MIN_ROWS} predictions (have {n})"
        return out

    drifted = 0
    for f in MONITORED:
        ref = info["feature_stats"][f]
        shift = (df[f].mean() - ref["mean"]) / (ref["std"] or 1.0)  # shift in training std units
        flag = abs(shift) > 1.0
        drifted += int(flag)
        out["features"].append({
            "feature": f,
            "train_mean": round(ref["mean"], 3),
            "live_mean": round(float(df[f].mean()), 3),
            "shift_in_std": round(float(shift), 2),
            "drift": bool(flag),
        })
    out["mean_predicted_daily_units"] = round(float(df["predicted_daily_units"].mean()), 2)
    out["status"] = "DRIFT DETECTED" if drifted >= 2 else "ok"
    return out
