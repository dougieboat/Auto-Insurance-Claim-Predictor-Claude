"""Group-aware validation, calibration, operating points and business metrics."""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix, log_loss,
                             precision_recall_curve, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold

from src.config import N_FOLDS, RANDOM_STATE
from src.features import CalibratedClaimModel, ProbabilityCalibrator


# ---------------------------------------------------------------------------
# Splitting
# ---------------------------------------------------------------------------
def group_cv(n_splits=N_FOLDS, seed=RANDOM_STATE):
    """Stratified folds that never split a group of identical policies."""
    return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)


def group_holdout_split(X, y, groups, test_size=0.2, seed=RANDOM_STATE):
    """80/20 split, stratified on the target, keeping identical policies together.

    Returns X_train, X_test, y_train, y_test, groups_train.
    """
    n_splits = int(round(1 / test_size))
    train_idx, test_idx = next(group_cv(n_splits, seed).split(X, y, groups))
    return (X.iloc[train_idx], X.iloc[test_idx], y.iloc[train_idx], y.iloc[test_idx],
            np.asarray(groups)[train_idx])


# ---------------------------------------------------------------------------
# Out-of-fold scores and calibration
# ---------------------------------------------------------------------------
def oof_scores(pipeline, X, y, groups, cv=None):
    """Out-of-fold raw scores: each row is scored by a model that never saw its group."""
    cv = cv or group_cv()
    scores = np.zeros(len(y))
    for tr, va in cv.split(X, y, groups):
        model = clone(pipeline).fit(X.iloc[tr], y.iloc[tr])
        scores[va] = model.predict_proba(X.iloc[va])[:, 1]
    return scores


def crossfit_calibrated(scores, y, groups, method, cv=None):
    """Calibrated out-of-fold probabilities: each fold's calibrator is fitted on the other folds."""
    cv = cv or group_cv()
    y = np.asarray(y)
    out = np.zeros(len(y))
    for tr, va in cv.split(scores.reshape(-1, 1), y, groups):
        out[va] = ProbabilityCalibrator(method).fit(scores[tr], y[tr]).transform(scores[va])
    return out


def expected_calibration_error(y, p, bins=10):
    """Average gap between predicted and observed claim rates across equal-width bins."""
    y, p = np.asarray(y), np.asarray(p)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    return float(sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))


def probability_report(y, p):
    """Ranking and probability-quality metrics for one set of predictions."""
    return {
        "PR-AUC": average_precision_score(y, p),
        "ROC-AUC": roc_auc_score(y, p),
        "Brier score": brier_score_loss(y, p),
        "Log-loss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)),
        "ECE": expected_calibration_error(y, p),
        "Mean predicted": float(np.mean(p)),
        "Actual rate": float(np.mean(y)),
    }


def fit_calibrated_model(pipeline, X, y, groups, method, cv=None):
    """Fit the calibrator on out-of-fold scores, then refit the pipeline on all rows."""
    scores = oof_scores(pipeline, X, y, groups, cv)
    calibrator = ProbabilityCalibrator(method).fit(scores, y)
    fitted = clone(pipeline).fit(X, y)
    return CalibratedClaimModel(pipeline=fitted, calibrator=calibrator), scores


# ---------------------------------------------------------------------------
# Thresholds and operating points
# ---------------------------------------------------------------------------
def f1_threshold(y, p):
    precision, recall, thresholds = precision_recall_curve(y, p)
    f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-9, None)
    return float(thresholds[int(np.nanargmax(f1))])


def cost_threshold(y, p, fn_cost=10.0, fp_cost=1.0):
    """Cut-off that minimises total cost when a missed claim costs fn_cost false alarms."""
    y, p = np.asarray(y), np.asarray(p)
    candidates = np.unique(np.round(p, 4))
    costs = [fn_cost * ((p < t) & (y == 1)).sum() + fp_cost * ((p >= t) & (y == 0)).sum()
             for t in candidates]
    return float(candidates[int(np.argmin(costs))])


def operating_point(y, p, threshold):
    """Business view of one cut-off."""
    y, flag = np.asarray(y), np.asarray(p) >= threshold
    tn, fp, fn, tp = confusion_matrix(y, flag, labels=[0, 1]).ravel()
    return {
        "Threshold": threshold,
        "Share flagged": flag.mean(),
        "Recall": tp / max(tp + fn, 1),
        "Precision": tp / max(tp + fp, 1),
        "False positive rate": fp / max(fp + tn, 1),
        "F1-score": 2 * tp / max(2 * tp + fp + fn, 1),
        "Claims caught": int(tp),
        "Claims missed": int(fn),
        "False alarms": int(fp),
    }


def operating_table(y, p, thresholds):
    """thresholds: {name: cut-off}. Returns one row per operating point."""
    return pd.DataFrame({name: operating_point(y, p, t) for name, t in thresholds.items()}).T


# ---------------------------------------------------------------------------
# Lift and claims volume
# ---------------------------------------------------------------------------
def decile_lift(y, p):
    """Policies ranked by risk and cut into ten equal groups (decile 1 = riskiest)."""
    frame = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    frame["decile"] = pd.qcut(frame["p"].rank(method="first", ascending=False), 10, labels=range(1, 11))
    table = frame.groupby("decile", observed=True).agg(
        policies=("y", "size"), claims=("y", "sum"), actual_rate=("y", "mean"), predicted_rate=("p", "mean"))
    base = frame["y"].mean()
    table["lift"] = table["actual_rate"] / base
    table["cumulative_share_of_claims"] = table["claims"].cumsum() / frame["y"].sum()
    table["cumulative_share_of_policies"] = table["policies"].cumsum() / len(frame)
    return table


def expected_claims(p):
    """Expected number of claims and a 95% range, treating policies as independent."""
    p = np.asarray(p)
    mean, sd = p.sum(), np.sqrt((p * (1 - p)).sum())
    return {"expected": float(mean), "low_95": float(max(mean - 1.96 * sd, 0)), "high_95": float(mean + 1.96 * sd)}
