# Smart Electricity Usage & Bill Predictor — with MLOps

Predicts next-month electricity units and an estimated bill. ML model (Linear Regression / Decision Tree)
is served by a FastAPI backend; a Streamlit UI calls the API. Everything runs on free services.

```
GitHub repo ──push──> GitHub Actions (pytest + docker build + smoke test)
                         │
          ┌──────────────┴──────────────┐
          ▼                             ▼
  FastAPI + model (Docker)         Streamlit UI (ui/app.py)
  Render (free)                    Streamlit Community Cloud (free)
```

## Folder map
| Path | What it is |
|---|---|
| `prepare_data.py` | UCI raw file -> `cleaned_energy_data.csv` |
| `train.py` | trains 2 models, logs to MLflow, saves `best_model.joblib` + `model_info.json` |
| `src/features.py` | feature list + appliance-hours -> kWh logic (shared by training and API) |
| `src/monitoring.py` | drift check: live inputs vs training data |
| `api/main.py` | FastAPI: `/health`, `/model`, `/predict`, `/stats` (docs at `/docs`) |
| `ui/app.py` | Streamlit UI (Predict tab + Monitoring tab) |
| `tests/` | pytest tests (run without the real dataset) |
| `Dockerfile` | API image; trains the model inside the image |
| `.github/workflows/ci.yml` | CI: tests + docker build + container smoke test |
| `.github/workflows/retrain.yml` | CT: monthly / manual retraining |
| `MODEL_CARD.md` | governance: data, limits, versions, rollback |

## Run locally (Windows PowerShell, use `py`)
```powershell
py -m pip install -r requirements.txt
py prepare_data.py                 # needs raw\household_power_consumption.txt
py train.py
py -m pytest -q
py -m uvicorn api.main:app --reload            # terminal 1  -> http://localhost:8000/docs
py -m streamlit run ui/app.py                  # terminal 2
py -m mlflow ui --backend-store-uri sqlite:///mlflow.db     # optional: experiment dashboard
```

## Deploy (all free)
1. **Commit these files**: `cleaned_energy_data.csv` (small) must be in the repo, because the Docker build trains from it.
   Do NOT commit `raw/` (126 MB).
2. **API on Render**: New > Web Service > connect GitHub repo > Runtime = **Docker** > Instance type = **Free**.
   Render builds the `Dockerfile` and redeploys on every push. Test: `https://<name>.onrender.com/health`.
3. **UI on Streamlit Community Cloud**: New app > repo > main file path `ui/app.py`.
   In Advanced settings > Secrets paste: `API_URL = "https://<name>.onrender.com"`.

## How to change things later
| I want to... | Edit | Then |
|---|---|---|
| change a tip message / rate logic | `api/main.py` | `git push` — CI runs, Render redeploys |
| change UI look | `ui/app.py` | `git push` — Streamlit Cloud redeploys |
| add a feature | `src/features.py` + `train.py` | retrain, update tests, push |
| retrain | Actions tab > "Retrain" > Run workflow | download artifact or run `train.py` locally and push |

## MLOps stages -> where they live
| # | Stage | In this repo |
|---|---|---|
| 1 | Problem & planning | this README, GitHub Issues/Projects board, success metric in MODEL_CARD |
| 2 | Dev environment | `requirements*.txt`, venv, `.gitignore`, folder structure |
| 3 | Data engineering | `prepare_data.py` (cleaning, daily aggregation, missing-day removal) |
| 4 | Data & features | `src/features.py`, tests on feature math |
| 5 | Model development | `train.py` (2 models + baseline, time-ordered split, MAE/R²) |
| 6 | Model management | MLflow runs in `mlflow.db`, `model_info.json` (version = `trained_at`) |
| 7 | Packaging | `Dockerfile` |
| 8 | API & app | `api/main.py` (FastAPI) + `ui/app.py` (Streamlit) |
| 9 | Cloud infrastructure | Render (API) + Streamlit Cloud (UI) + GitHub (code, CI) |
| 10 | CI/CD/CT | `ci.yml` (CI), Render/Streamlit auto-deploy (CD), `retrain.yml` (CT) |
| 11 | Production deployment | live URLs, `/health` endpoint |
| 12 | Monitoring | prediction log, `/stats` drift check, Monitoring tab; optional UptimeRobot on `/health` |
| 13 | Maintenance & governance | `MODEL_CARD.md`: data source/licence, limits, versioning, rollback |

## Known limitations (state these yourself in the viva)
- Training data is one French household (2006-2010), not Pakistani homes. Estimates are indicative; drift vs real users is expected and visible in the Monitoring tab.
- Bill = units x demo rate. Real bills include slabs, taxes and fixed charges.
- No new real data arrives, so "continuous training" is demonstrated by the scheduled workflow, not by genuinely new data.
- Free Render service sleeps when idle (first request can take 30-60 s) and its disk is not permanent, so `logs/predictions.csv` resets on redeploy.
