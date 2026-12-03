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
