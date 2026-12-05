"""Reproducible command-line training script.

Retrains the final pipeline chosen in the notebook and saves it for the app. The model,
imbalance strategy, tuned hyperparameters, whether the start month is used, and the
calibration method are read from model/model_metadata.json. Data is loaded straight from
this repository's GitHub raw URLs, split with the same group-aware 80/20 split as the
notebook (identical policies kept together), and the result is saved to model/.

Usage (from the repository root):
    python -m src.train
"""

import json
from pathlib import Path

import joblib
import pandas as pd

from src.cleaning import build_location_lookup, profile_key
from src.config import RANDOM_STATE, STATES_URL, TARGET, TEST_SIZE, TRAIN_URL
from src.evaluation import (cost_threshold, crossfit_calibrated, f1_threshold, fit_calibrated_model,
                            group_cv, group_holdout_split, probability_report)
from src.pipeline import build_pipeline

ROOT = Path(__file__).resolve().parents[1]


def main():
    meta_path = ROOT / "model" / "model_metadata.json"
    meta = json.loads(meta_path.read_text())

    train_raw = pd.read_csv(TRAIN_URL)
    lookup = build_location_lookup(pd.read_csv(STATES_URL))
    X, y = train_raw.drop(columns=TARGET), train_raw[TARGET]
    X_train, X_test, y_train, y_test, groups_train = group_holdout_split(
        X, y, profile_key(X), TEST_SIZE, RANDOM_STATE)

    pipeline = build_pipeline(meta["model"], meta["imbalance_strategy"], lookup,
                              include_month=meta.get("include_month", True))
    pipeline.set_params(**{f"model__{k}": v for k, v in meta["best_params"].items()})

    cv = group_cv()
    model, raw_oof = fit_calibrated_model(pipeline, X_train, y_train, groups_train, meta["calibration"], cv)

    # Cut-offs chosen on cross-fitted, calibrated out-of-fold training predictions only.
    oof = crossfit_calibrated(raw_oof, y_train, groups_train, meta["calibration"], cv)
    thresholds = {
        "Balanced (F1-optimal)": f1_threshold(y_train, oof),
        "High coverage (cost 10:1)": cost_threshold(y_train, oof, fn_cost=10, fp_cost=1),
        "Default 0.5": 0.5,
    }

    report = probability_report(y_test, model.predict_proba(X_test)[:, 1])
    print("Holdout: " + " | ".join(f"{k} {v:.4f}" for k, v in report.items()))
    print("Cut-offs: " + ", ".join(f"{k} {v:.3f}" for k, v in thresholds.items()))

    joblib.dump(model, ROOT / "model" / "claim_model.joblib", compress=3)
    meta["thresholds"] = {k: round(float(v), 4) for k, v in thresholds.items()}
    meta["threshold"] = meta["thresholds"]["Balanced (F1-optimal)"]
    meta_path.write_text(json.dumps(meta, indent=2))
    print("Saved model/claim_model.joblib")


if __name__ == "__main__":
    main()
