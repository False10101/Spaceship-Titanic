# Spaceship Titanic Project

This repo tracks our full Spaceship Titanic journey from early exploration to later modeling passes and the final tuned ensemble attempt.

## Project Structure

- `main.py`: early exploratory analysis and storytelling visuals.
- `Phase 2/`: baseline classification experiments, evaluation plots, and a first submission.
- `final/`: the final tuned modeling pass with feature engineering, Optuna tuning, and a soft-voting ensemble.

## Final Model

The current final pipeline lives in [final/main.py](/Users/minpainghein/Documents/Personal Projects/Spaceship/final/main.py). It combines:

- interaction features from cabin and spending behavior
- spatial cabin features and distance-based signals
- booking-time and local energy-density features
- Optuna-tuned `XGBClassifier`
- a soft-voting ensemble of XGBoost, LightGBM, and CatBoost

Running the script writes `final/submission_tuned_retry.csv` after a simple sanity check on the prediction balance.

## Data Files

The repo currently keeps CSV copies in both the root and phase folders so each stage can run independently:

- `train.csv`
- `test.csv`
- `sample_submission.csv`
- `final/train.csv`
- `final/test.csv`
- `Phase 2/train.csv`
- `Phase 2/test.csv`

## How To Run

From the repo root:

```bash
python3 final/main.py
```

You will need these Python packages installed:

- `pandas`
- `numpy`
- `scikit-learn`
- `optuna`
- `xgboost`
- `lightgbm`
- `catboost`

## Notes

This repository is part codebase, part project scrapbook. The earlier files show how the analysis evolved, and the `final/` folder captures the strongest end-to-end model version we saved.

For a cleaner progression on GitHub, [Phase 2/README.md](/Users/minpainghein/Documents/Personal Projects/Spaceship/Phase%202/README.md) explains how the baseline models led into the final tuned ensemble.
