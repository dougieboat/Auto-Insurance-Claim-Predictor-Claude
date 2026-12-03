"""Reproducible command-line training script.

Re-trains the final pipeline chosen in the notebook (model, imbalance strategy and
tuned hyperparameters are read from model/model_metadata.json), using data loaded
straight from this repository's GitHub raw URLs, and saves it to model/.

Usage (from the repository root):
    python -m src.train
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from src.cleaning import build_location_lookup
from src.config import RANDOM_STATE, STATES_URL, TARGET, TEST_SIZE, TRAIN_URL
from src.pipeline import build_pipeline

ROOT = Path(__file__).resolve().parents[1]


def main():
    meta_path = ROOT / "model" / "model_metadata.json"
    meta = json.loads(meta_path.read_text())

    train_raw = pd.read_csv(TRAIN_URL)
    lookup = build_location_lookup(pd.read_csv(STATES_URL))
    X, y = train_raw.drop(columns=TARGET), train_raw[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)

    pipeline = build_pipeline(meta["model"], meta["imbalance_strategy"], lookup)
    pipeline.set_params(**{f"model__{k}": v for k, v in meta["best_params"].items()})
    calibrated = CalibratedClassifierCV(pipeline, method="isotonic", cv=5)

    # Threshold chosen on out-of-fold training predictions only.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    oof = cross_val_predict(calibrated, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    precision, recall, thresholds = precision_recall_curve(y_train, oof)
    f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-9, None)
    threshold = float(thresholds[int(np.nanargmax(f1))])

    calibrated.fit(X_train, y_train)
    proba = calibrated.predict_proba(X_test)[:, 1]
    print(f"Holdout ROC-AUC {roc_auc_score(y_test, proba):.4f} | PR-AUC {average_precision_score(y_test, proba):.4f} "
          f"| F1 {f1_score(y_test, proba >= threshold):.4f} at threshold {threshold:.3f}")

    joblib.dump(calibrated, ROOT / "model" / "claim_model.joblib", compress=3)
    meta["threshold"] = round(threshold, 4)
    meta_path.write_text(json.dumps(meta, indent=2))
    print("Saved model/claim_model.joblib")


if __name__ == "__main__":
    main()
