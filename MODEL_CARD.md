# Model Card — Electricity Next-Day Usage Predictor

## Purpose
Predict a household's next-day electricity units (kWh); the API averages it over a week pattern and multiplies by the days in the month to give a monthly estimate and an indicative bill.
Intended use: course demonstration. **Not** for billing or financial decisions.

## Data
- Source: UCI Machine Learning Repository, *Individual Household Electric Power Consumption* (2,075,259 one-minute records, Dec 2006 - Nov 2010, one house near Paris).
- Processing (`prepare_data.py`): minutes -> daily kWh, days with < 1300 valid minutes removed, features built from previous day and 7-day average.
- Licence/attribution: follow the UCI dataset page (cite the dataset in the report).

## Model
- Candidates: Linear Regression, Decision Tree Regressor (`max_depth=6`, `min_samples_leaf=10`). Baseline: "tomorrow = today".
- Selection: lowest MAE on a time-ordered 20% test split. Final model is refit on all data.
- Metrics: see `model_info.json` / MLflow (fill in the real numbers after training: MAE = ___ kWh/day, R² = ___).

## Assumptions and limits
- UI hours are converted to kWh with typical appliance power (AC 1.5 kW, geyser 2 kW, fan 75 W, light 15 W, TV 100 W, kitchen 1.2 kW, fridge 1.2 kWh/day, wash 0.5 kWh/load). Real appliances differ.
- Trained on a French household: climate, appliances and tariffs differ from Pakistan.
- Bill uses a flat demo rate; real tariffs have slabs/taxes.

## Monitoring
Every prediction is logged. `/stats` compares live input means with training means; |shift| > 1 training-std on 2+ features flags drift. Needs >= 10 predictions.

## Versioning and rollback
- Model version = `trained_at` timestamp in `model_info.json`; every run is recorded in MLflow.
- Code is versioned in Git. Rollback = `git revert` the bad commit and push; Render redeploys the previous image.
- The retrain workflow produces an artifact only; a human reviews metrics before committing a new model.

## Ownership
Student project, single maintainer. Update this card whenever data, features or the model change.
