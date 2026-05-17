# Phase 2 Notes

This folder captures the midpoint of the project: after the initial EDA, but before the final tuned ensemble.

## What Phase 2 Does

The code in [main.py](/Users/minpainghein/Documents/Personal Projects/Spaceship/Phase%202/main.py) focuses on:

- basic preprocessing guided by Phase 1 observations
- simple feature engineering such as total spend, no-spending flag, cabin split, and age groups
- baseline classifiers: 1R, Naive Bayes, Decision Tree, and KNN
- evaluation through confusion matrices, ROC curves, and a submission file

## How It Connects To The Final Model

Phase 2 established the core signals that kept showing up:

- spending behavior matters a lot
- cabin structure matters
- passenger grouping and ship layout likely carry extra signal

The final folder takes those same ideas further by adding:

- interaction features such as `Deck_Side`, spending ratios, and luxury ratios
- spatial cabin features like `Cab_X`, `Cab_Y`, `Cab_Z`, region clustering, and distance to an estimated epicenter
- time and density features such as booking-time proxy and local energy density
- stronger learners and Optuna tuning
- a soft-voting ensemble of XGBoost, LightGBM, and CatBoost

So Phase 2 is the baseline checkpoint, and `final/` is the more advanced continuation rather than a separate unrelated approach.
