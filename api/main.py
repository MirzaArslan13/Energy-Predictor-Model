"""FastAPI service.  Run locally:  uvicorn api.main:app --reload
Docs (auto-generated):  http://localhost:8000/docs
"""
import calendar
import csv
import datetime as dt
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.features import KW, appliance_features, week_rows
from src.monitoring import drift_report

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT / "best_model.joblib"))
INFO_PATH = Path(os.getenv("MODEL_INFO_PATH", ROOT / "model_info.json"))
LOG_PATH = Path(os.getenv("LOG_PATH", ROOT / "logs" / "predictions.csv"))

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["model"] = joblib.load(MODEL_PATH)
    state["info"] = json.loads(INFO_PATH.read_text())
    yield


app = FastAPI(title="Smart Electricity Bill Predictor API", version="1.0.0", lifespan=lifespan)


class PredictRequest(BaseModel):
    ac_hours: float = Field(6, ge=0, le=24)
    geyser_hours: float = Field(0.5, ge=0, le=24)
    fans: int = Field(4, ge=0, le=50)
    fan_hours: float = Field(10, ge=0, le=24)
    lights: int = Field(8, ge=0, le=100)
    light_hours: float = Field(6, ge=0, le=24)
    tv_hours: float = Field(4, ge=0, le=24)
    fridges: int = Field(1, ge=0, le=10)
    washer_loads: int = Field(4, ge=0, le=50, description="loads per week")
    kitchen_hours: float = Field(1, ge=0, le=24)
    family: int = Field(5, ge=1, le=50)
    prev_month_units: float = Field(350, ge=0, le=10000)
    month: int = Field(1, ge=1, le=12, description="month to predict (1-12)")
    rate: float = Field(40, gt=0, le=500, description="demo Rs per unit")


def _tip(ac_share: float, ac_hours: float, units: float, prev: float, ac_saving_units: float, rate: float):
    if ac_share > 0.45 or ac_hours >= 10:
        return "high", (
            f"High usage detected — AC hours reduce karein. AC aapki daily usage ka ~{ac_share*100:.0f}% hai. "
            f"Sirf 1 ghanta/day kam karne se ~{ac_saving_units:.0f} units (~Rs. {ac_saving_units*rate:,.0f}) "
            "har mahine bach sakte hain."
        )
    if ac_share > 0.25 or (prev > 0 and units > prev * 1.15):
        return "medium", (
            "Usage kaafi hai. AC 26°C par chalayein aur use ke baad fans/lights band karein. "
            f"AC ka 1 ghanta/day kam karne se ~{ac_saving_units:.0f} units bachte hain."
        )
    return "ok", "Usage control mein hai. LED lights aur inverter AC aur bachat karenge."


def _log(req: PredictRequest, feats: dict, daily_pred: float, units: float) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    new = not LOG_PATH.exists()
    row = {
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        **req.model_dump(),
        **{k: round(v, 4) for k, v in feats.items()},
        "predicted_daily_units": round(daily_pred, 4),
        "predicted_units": round(units, 2),
        "model_version": state["info"].get("trained_at", "unknown"),
    }
    with open(LOG_PATH, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


@app.get("/health")
def health():
    return {"status": "ok", "model": state["info"]["best_model"]}


@app.get("/model")
def model_info():
    i = state["info"]
    return {"best_model": i["best_model"], "metrics": i["metrics"], "trained_at": i.get("trained_at")}


@app.post("/predict")
def predict(req: PredictRequest):
    feats = appliance_features(req.model_dump())
    daily_pred = max(float(state["model"].predict(week_rows(feats, req.month)).mean()), 0.0)
    days = calendar.monthrange(dt.date.today().year, req.month)[1]
    units = daily_pred * days
    ac_share = feats["ac_kwh"] / feats["previous_day_units"] if feats["previous_day_units"] else 0.0
    ac_saving = KW["ac"] * days
    level, tip = _tip(ac_share, req.ac_hours, units, req.prev_month_units, ac_saving, req.rate)
    _log(req, feats, daily_pred, units)
    return {
        "estimated_units": round(units, 1),
        "daily_units": round(daily_pred, 2),
        "days_in_month": days,
        "estimated_bill": round(units * req.rate, 0),
        "rate": req.rate,
        "change_vs_prev_pct": round((units - req.prev_month_units) / req.prev_month_units * 100, 1)
        if req.prev_month_units
        else None,
        "units_per_person": round(units / req.family, 1),
        "ac_share": round(ac_share, 3),
        "tip_level": level,
        "tip": tip,
        "features_used": {k: round(v, 3) for k, v in feats.items() if k != "ac_kwh"},
    }


@app.get("/stats")
def stats():
    """Monitoring: live inputs vs training data."""
    return drift_report(LOG_PATH, state["info"])
