"""Custom scikit-learn transformers used inside the training pipeline."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin


class SegmentAgeImputer(TransformerMixin, BaseEstimator):
    """Impute missing/invalid Age with a training-fold median per segment.

    Company accounts ('Entity') record the age of the business, which follows a
    very different distribution from a person's age, so one global median would
    be wrong for both groups. Medians are learned in fit(), i.e. only from the
    training rows of each fold, which keeps the holdout set untouched.

    Input columns: Age, Gender. Output columns: Age, Age_Was_Missing.
    """

    def fit(self, X, y=None):
        X = pd.DataFrame(X, columns=["Age", "Gender"])
        age = pd.to_numeric(X["Age"], errors="coerce")
        is_entity = X["Gender"].eq("Entity")
        overall = float(age.median())
        entity_median = age[is_entity].median()
        person_median = age[~is_entity].median()
        self.entity_median_ = float(entity_median) if pd.notna(entity_median) else overall
        self.person_median_ = float(person_median) if pd.notna(person_median) else overall
        return self

    def transform(self, X):
        X = pd.DataFrame(X, columns=["Age", "Gender"])
        age = pd.to_numeric(X["Age"], errors="coerce")
        missing = age.isna()
        fill = np.where(X["Gender"].eq("Entity"), self.entity_median_, self.person_median_)
        return pd.DataFrame(
            {"Age": age.fillna(pd.Series(fill, index=age.index)), "Age_Was_Missing": missing.astype(int)},
            index=X.index,
        )

    def get_feature_names_out(self, input_features=None):
        return np.array(["Age", "Age_Was_Missing"])


class CatBoostCategoricalClassifier(ClassifierMixin, BaseEstimator):
    """Thin scikit-learn wrapper around CatBoostClassifier.

    CatBoost's own estimator alters its `cat_features` argument, which breaks
    scikit-learn cloning (needed for cross-validation and calibration). This
    wrapper detects text columns at fit time and passes them to CatBoost.
    """

    def __init__(self, iterations=400, learning_rate=0.05, depth=6, l2_leaf_reg=3.0,
                 auto_class_weights=None, random_seed=42, thread_count=-1):
        self.iterations = iterations
        self.learning_rate = learning_rate
        self.depth = depth
        self.l2_leaf_reg = l2_leaf_reg
        self.auto_class_weights = auto_class_weights
        self.random_seed = random_seed
        self.thread_count = thread_count

    def fit(self, X, y):
        from catboost import CatBoostClassifier

        X = pd.DataFrame(X).copy()
        cat_cols = [c for c in X.columns if X[c].dtype == object or str(X[c].dtype) in ("category", "string", "str")]
        X[cat_cols] = X[cat_cols].astype(str)
        self.model_ = CatBoostClassifier(
            iterations=self.iterations, learning_rate=self.learning_rate, depth=self.depth,
            l2_leaf_reg=self.l2_leaf_reg, auto_class_weights=self.auto_class_weights,
            random_seed=self.random_seed, thread_count=self.thread_count, verbose=0,
            allow_writing_files=False,
            cat_features=cat_cols,
        )
        self.model_.fit(X, y)
        self.cat_cols_ = cat_cols
        self.classes_ = np.asarray(self.model_.classes_)
        return self

    def _prepare(self, X):
        X = pd.DataFrame(X).copy()
        X[self.cat_cols_] = X[self.cat_cols_].astype(str)
        return X

    def predict_proba(self, X):
        return self.model_.predict_proba(self._prepare(X))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class ProbabilityCalibrator(BaseEstimator):
    """Maps raw model scores to calibrated probabilities.

    method: 'none' (identity), 'sigmoid' (Platt scaling: a logistic curve on the
    log-odds of the score) or 'isotonic' (a monotone step function). It is fitted on
    out-of-fold scores, so it never sees a score the model produced for its own
    training rows.
    """

    def __init__(self, method="isotonic"):
        self.method = method

    @staticmethod
    def _logit(p):
        p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p)).reshape(-1, 1)

    def fit(self, scores, y):
        from sklearn.isotonic import IsotonicRegression
        from sklearn.linear_model import LogisticRegression

        if self.method == "isotonic":
            self.model_ = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(scores, y)
        elif self.method == "sigmoid":
            self.model_ = LogisticRegression(C=1e6).fit(self._logit(scores), y)
        elif self.method != "none":
            raise ValueError(f"Unknown calibration method: {self.method}")
        return self

    def transform(self, scores):
        scores = np.asarray(scores, dtype=float)
        if self.method == "isotonic":
            return self.model_.predict(scores)
        if self.method == "sigmoid":
            return self.model_.predict_proba(self._logit(scores))[:, 1]
        return scores


class CalibratedClaimModel(ClassifierMixin, BaseEstimator):
    """A fitted pipeline plus a calibrator, saved and served as one object.

    Built with `fit_calibrated_model` in src/evaluation.py: the calibrator is fitted
    on group-aware out-of-fold scores, the pipeline is then refitted on all training
    rows. predict_proba returns calibrated claim probabilities.
    """

    def __init__(self, pipeline=None, calibrator=None):
        self.pipeline = pipeline
        self.calibrator = calibrator

    @property
    def classes_(self):
        return np.array([0, 1])

    def fit(self, X, y):  # present for the scikit-learn API; use fit_calibrated_model
        self.pipeline.fit(X, y)
        return self

    def predict_proba(self, X):
        raw = self.pipeline.predict_proba(X)[:, 1]
        p = np.clip(self.calibrator.transform(raw), 0.0, 1.0)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
