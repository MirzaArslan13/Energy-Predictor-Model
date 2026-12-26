import os

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.features import FEATURES, TARGET, appliance_features
from src.monitoring import drift_report


@pytest.fixture(scope="session")
def client(tmp_path_factory):
    """Trains a tiny model on synthetic rows so tests never need the real dataset."""
    d = tmp_path_factory.mktemp("work")
    rng = np.random.default_rng(0)
    n = 300
    df = pd.DataFrame({
        "date": pd.date_range("2008-01-01", periods=n),
        "month": rng.integers(1, 13, n),
        "day_of_week": rng.integers(0, 7, n),
        "previous_day_units": rng.uniform(8, 35, n),
        "average_last_7_days_units": rng.uniform(8, 35, n),
        "sub_metering_1_kwh": rng.uniform(0, 3, n),
        "sub_metering_2_kwh": rng.uniform(0, 3, n),
        "sub_metering_3_kwh": rng.uniform(0, 10, n),
        "other_kwh": rng.uniform(5, 25, n),
    })
    df[TARGET] = 0.5 * df["previous_day_units"] + 0.5 * df["average_last_7_days_units"] + rng.normal(0, 0.5, n)
    df.to_csv(d / "data.csv", index=False)

    os.environ["DATA_PATH"] = str(d / "data.csv")
    import train

    train.HERE = d
    train.main()
    os.environ["MODEL_PATH"] = str(d / "best_model.joblib")
    os.environ["MODEL_INFO_PATH"] = str(d / "model_info.json")
    os.environ["LOG_PATH"] = str(d / "predictions.csv")
    from api.main import app

    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_predict_returns_units_and_bill(client):
    r = client.post("/predict", json={"month": 7, "rate": 40})
    assert r.status_code == 200
    j = r.json()
    assert j["estimated_units"] > 0
    assert j["estimated_bill"] == pytest.approx(j["estimated_units"] * 40, rel=0.01)
    assert j["tip_level"] in {"ok", "medium", "high"}


def test_high_ac_gives_high_usage_tip(client):
    j = client.post("/predict", json={"ac_hours": 14, "month": 7}).json()
    assert j["tip_level"] == "high" and "AC hours reduce karein" in j["tip"]


def test_invalid_input_rejected(client):
    assert client.post("/predict", json={"ac_hours": -3}).status_code == 422
    assert client.post("/predict", json={"month": 13}).status_code == 422


def test_stats_counts_logged_predictions(client):
    assert client.get("/stats").json()["n_predictions"] >= 1


def test_appliance_math():
    p = dict(ac_hours=2, geyser_hours=0, fans=0, fan_hours=0, lights=0, light_hours=0, tv_hours=0,
             fridges=0, washer_loads=0, kitchen_hours=0, prev_month_units=300)
    f = appliance_features(p)
    assert f["sub_metering_3_kwh"] == pytest.approx(3.0)  # 2h x 1.5 kW
    assert f["average_last_7_days_units"] == pytest.approx(10.0)  # 300 / 30


def test_drift_detects_shift(tmp_path):
    info = {"feature_stats": {f: {"mean": 10.0, "std": 1.0} for f in FEATURES}}
    log = tmp_path / "p.csv"
    rows = {f: [30.0] * 12 for f in FEATURES}
    rows["predicted_daily_units"] = [20.0] * 12
    pd.DataFrame(rows).to_csv(log, index=False)
    assert drift_report(log, info)["status"] == "DRIFT DETECTED"
