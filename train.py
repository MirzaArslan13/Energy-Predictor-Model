"""Train + compare models, log to MLflow (if installed), save the best one.

Usage:  python train.py
Env:    DATA_PATH (default cleaned_energy_data.csv)
"""
import datetime as dt
import json
import os
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.tree import DecisionTreeRegressor

from src.features import FEATURES, TARGET

try:  # optional: experiment tracking (stage 6)
    import mlflow
    import mlflow.sklearn
except ImportError:
    mlflow = None
try:  # optional: graphs (not needed inside the Docker image)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

HERE = Path(__file__).parent


def main() -> dict:
    data_path = Path(os.getenv("DATA_PATH", HERE / "cleaned_energy_data.csv"))
    df = pd.read_csv(data_path, parse_dates=["date"]).sort_values("date")

    # Time-ordered 80/20 split: train on the past, test on the future.
    cut = int(len(df) * 0.8)
    train, test = df.iloc[:cut], df.iloc[cut:]
    X_tr, y_tr, X_te, y_te = train[FEATURES], train[TARGET], test[FEATURES], test[TARGET]
    print(f"Train: {len(train)} days | Test: {len(test)} days")

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=6, min_samples_leaf=10, random_state=42),
    }
    base = X_te["previous_day_units"]  # baseline: tomorrow = today
    results = {
        "Baseline (tomorrow = today)": {
            "MAE": float(mean_absolute_error(y_te, base)),
            "R2": float(r2_score(y_te, base)),
        }
    }
    preds, fitted = {"Baseline (tomorrow = today)": base}, {}

    if mlflow:
        mlflow.set_tracking_uri(f"sqlite:///{(HERE / 'mlflow.db').as_posix()}")
        mlflow.set_experiment("electricity-bill-predictor")

    for name, model in models.items():
        model.fit(X_tr, y_tr)
        p = model.predict(X_te)
        fitted[name], preds[name] = model, p
        results[name] = {"MAE": float(mean_absolute_error(y_te, p)), "R2": float(r2_score(y_te, p))}
        if mlflow:
            with mlflow.start_run(run_name=name):
                mlflow.log_params({"model": name, **model.get_params(), "train_days": len(train)})
                mlflow.log_metrics({"MAE": results[name]["MAE"], "R2": results[name]["R2"]})
                try:  # model artifact is a bonus; never let MLflow break training
                    mlflow.sklearn.log_model(model, name="model", serialization_format="cloudpickle")
                except Exception as e:
                    print(f"(MLflow could not store the model artifact: {e.__class__.__name__})")

    print("\n{:<30}{:>10}{:>10}".format("Model", "MAE", "R2"))
    for n, r in results.items():
        print("{:<30}{:>10.3f}{:>10.3f}".format(n, r["MAE"], r["R2"]))
    best = min(models, key=lambda n: results[n]["MAE"])
    print(f"\nBest model (lowest MAE): {best}")

    final = type(fitted[best])(**fitted[best].get_params()).fit(df[FEATURES], df[TARGET])
    joblib.dump(final, HERE / "best_model.joblib")
    stats = {f: {"mean": float(df[f].mean()), "std": float(df[f].std())} for f in FEATURES}
    meta = {
        "best_model": best,
        "trained_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "features": FEATURES,
        "metrics": results,
        "feature_stats": stats,
        "train_days": len(train),
        "test_days": len(test),
    }
    (HERE / "model_info.json").write_text(json.dumps(meta, indent=2))

    if plt:
        fig, ax = plt.subplots(figsize=(10, 4))
        n_show = min(60, len(test))
        ax.plot(y_te.values[:n_show], label="Actual", linewidth=2, color="#111")
        for name in models:
            ax.plot(preds[name][:n_show], label=name, alpha=0.85)
        ax.set_title("Actual vs predicted daily units (first 60 test days)")
        ax.set_xlabel("Test day")
        ax.set_ylabel("kWh / day")
        ax.legend()
        fig.tight_layout()
        fig.savefig(HERE / "actual_vs_predicted.png", dpi=150)
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        ax2.bar(list(results), [r["MAE"] for r in results.values()], color=["#999", "#2f6fed", "#e07a1f"])
        ax2.set_ylabel("MAE (kWh/day, lower is better)")
        ax2.set_title("Model comparison")
        plt.setp(ax2.get_xticklabels(), rotation=15, ha="right")
        fig2.tight_layout()
        fig2.savefig(HERE / "model_comparison.png", dpi=150)
    print("Saved best_model.joblib, model_info.json")
    return meta


if __name__ == "__main__":
    main()
