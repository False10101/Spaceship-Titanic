"""
SPACESHIP TITANIC: THE "LOST" TUNED MODEL (RETRY)
Feature Set: Space + Time + Energy + Interactions
Logic: Optuna tuning with safety bounds to avoid the low-learning-rate crash.
"""

from pathlib import Path
import warnings

import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.cluster import KMeans
from sklearn.ensemble import VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
TRAIN_PATH = BASE_DIR / "train.csv"
TEST_PATH = BASE_DIR / "test.csv"
SUBMISSION_PATH = BASE_DIR / "submission_tuned_retry.csv"

SPEND_FEATS = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]
CAT_FEATS = ["HomePlanet", "CryoSleep", "Destination", "VIP"]
LABEL_COLS = [
    "HomePlanet",
    "CryoSleep",
    "Destination",
    "VIP",
    "Deck",
    "Side",
    "Deck_Side",
    "Cabin_Region",
]


def load_data():
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    test["Transported"] = np.nan
    return train, test, pd.concat([train, test], axis=0).reset_index(drop=True)


def build_features(all_data: pd.DataFrame) -> pd.DataFrame:
    all_data = all_data.copy()

    all_data.loc[all_data["CryoSleep"] == True, SPEND_FEATS] = 0

    num_imputer = SimpleImputer(strategy="median")
    all_data[SPEND_FEATS + ["Age"]] = num_imputer.fit_transform(
        all_data[SPEND_FEATS + ["Age"]]
    )

    for col in CAT_FEATS:
        all_data[col] = all_data[col].fillna(all_data[col].mode()[0])

    all_data["TotalSpend"] = all_data[SPEND_FEATS].sum(axis=1)
    all_data["NoSpending"] = (all_data["TotalSpend"] == 0).astype(int)

    all_data["Cabin"] = all_data["Cabin"].fillna("F/9999/P")
    all_data[["Deck", "Num", "Side"]] = all_data["Cabin"].str.split("/", expand=True)
    all_data["Deck_Side"] = all_data["Deck"] + all_data["Side"]
    all_data["RoomService_Ratio"] = all_data["RoomService"] / (all_data["TotalSpend"] + 1)
    all_data["Luxury_Ratio"] = (
        all_data["Spa"] + all_data["VRDeck"]
    ) / (all_data["TotalSpend"] + 1)

    all_data["Num"] = all_data["Num"].astype(int)
    deck_map = {"A": 7, "B": 6, "C": 5, "D": 4, "E": 3, "F": 2, "G": 1, "T": 1}
    all_data["Cab_Z"] = all_data["Deck"].map(deck_map)
    all_data["Cab_Y"] = all_data["Side"].map({"P": -1, "S": 1})
    all_data["Cab_X"] = all_data["Num"] / 2000.0

    transported_mask = all_data["Transported"] == True
    train_subset = all_data.loc[transported_mask]
    cx = train_subset["Cab_X"].mean()
    cy = train_subset["Cab_Y"].mean()
    cz = train_subset["Cab_Z"].mean()

    all_data["Distance_to_Epicenter"] = np.sqrt(
        (all_data["Cab_X"] - cx) ** 2
        + (all_data["Cab_Y"] - cy) ** 2
        + (all_data["Cab_Z"] - cz) ** 2
    )

    kmeans = KMeans(n_clusters=40, random_state=42, n_init=10)
    all_data["Cabin_Region"] = kmeans.fit_transform(
        all_data[["Cab_X", "Cab_Y", "Cab_Z"]]
    ).argmin(axis=1)

    all_data["Group_ID"] = all_data["PassengerId"].apply(lambda x: int(x.split("_")[0]))
    all_data["Booking_Time"] = (
        (all_data["Group_ID"] - all_data["Group_ID"].min())
        / (all_data["Group_ID"].max() - all_data["Group_ID"].min())
    )
    all_data["Cabin_Block"] = (all_data["Num"] // 50).astype(str) + all_data["Deck"]

    block_energy = all_data.groupby("Cabin_Block")["TotalSpend"].transform("sum")
    block_pop = all_data.groupby("Cabin_Block")["TotalSpend"].transform("count")
    all_data["Local_Energy_Density"] = block_energy / block_pop

    return all_data


def prepare_matrices(all_data: pd.DataFrame):
    drop_cols = ["PassengerId", "Cabin", "Name", "Cabin_Block", "Num"]
    all_data = all_data.drop(columns=drop_cols)

    for col in LABEL_COLS:
        encoder = LabelEncoder()
        all_data[col] = encoder.fit_transform(all_data[col].astype(str))

    train_mask = all_data["Transported"].notnull()
    test_mask = all_data["Transported"].isnull()

    X = all_data.loc[train_mask].drop("Transported", axis=1)
    y = all_data.loc[train_mask, "Transported"].astype(int)
    X_test = all_data.loc[test_mask].drop("Transported", axis=1)

    return X, y, X_test


def objective(trial, X, y):
    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    params = {
        "n_estimators": trial.suggest_int("n_estimators", 800, 2000),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.05),
        "max_depth": trial.suggest_int("max_depth", 5, 8),
        "subsample": trial.suggest_float("subsample", 0.7, 0.9),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 0.9),
        "random_state": 42,
        "eval_metric": "logloss",
        "n_jobs": -1,
    }

    model = XGBClassifier(**params)
    model.fit(X_train, y_train)
    preds = model.predict(X_valid)
    return accuracy_score(y_valid, preds)


def main():
    print("--- RETRYING THE TUNED MODEL ---")
    train, test, all_data = load_data()

    print("Building features...")
    all_data = build_features(all_data)
    X, y, X_test = prepare_matrices(all_data)

    print("Running Optuna (scanning for best parameters)...")
    study = optuna.create_study(direction="maximize")
    study.optimize(lambda trial: objective(trial, X, y), n_trials=25)

    print("Best Params Found:", study.best_trial.params)
    print("Training final ensemble with best params...")

    best_params = study.best_trial.params.copy()
    best_params["random_state"] = 42
    best_params["eval_metric"] = "logloss"
    best_params["n_jobs"] = -1

    xgb_opt = XGBClassifier(**best_params)
    lgbm = LGBMClassifier(
        n_estimators=1000,
        learning_rate=0.03,
        num_leaves=31,
        random_state=42,
        verbose=-1,
    )
    cat = CatBoostClassifier(
        iterations=1000,
        learning_rate=0.03,
        depth=6,
        verbose=0,
        random_state=42,
    )

    ensemble = VotingClassifier(
        estimators=[("xgb", xgb_opt), ("lgbm", lgbm), ("cat", cat)],
        voting="soft",
    )
    ensemble.fit(X, y)

    predictions_bool = ensemble.predict(X_test).astype(bool)
    n_true = int(predictions_bool.sum())
    n_false = int(len(predictions_bool) - n_true)

    print("\n" + "=" * 30)
    print(f"SANITY CHECK: True={n_true}, False={n_false}")
    print("=" * 30)

    if n_true < 500:
        print("WARNING: MODEL BROKEN (Too many False). DO NOT SUBMIT.")
        return

    submission = pd.DataFrame(
        {"PassengerId": test["PassengerId"], "Transported": predictions_bool}
    )
    submission.to_csv(SUBMISSION_PATH, index=False)
    print(f"Model looks GOOD! Saved to '{SUBMISSION_PATH.name}'.")


if __name__ == "__main__":
    main()
