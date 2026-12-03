"""Builders for the leakage-free preprocessing and modelling pipelines."""

from imblearn.combine import SMOTEENN
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.cleaning import PolicyCleaner
from src.config import (AGE_FEATURES, BASE_NUMERIC_FEATURES, CATEGORICAL_FEATURES, MONTH_FEATURE,
                        RANDOM_STATE)
from src.features import CatBoostCategoricalClassifier, SegmentAgeImputer

# Ratio of non-claims to claims in Train.csv (~7.3 : 1), used for cost-sensitive weighting.
NEGATIVE_TO_POSITIVE = 7.3


def numeric_features(include_month=True):
    """Numeric model inputs; the start month is optional (see the out-of-time check)."""
    return BASE_NUMERIC_FEATURES + ([MONTH_FEATURE] if include_month else [])


def build_preprocessor(native_categories=False, min_frequency=20, include_month=True):
    """ColumnTransformer that imputes, scales and encodes cleaned policy columns.

    native_categories=True keeps categories as text (for CatBoost, which encodes
    them internally); otherwise categories are one-hot encoded, with levels seen
    fewer than `min_frequency` times grouped into one 'infrequent' column.
    """
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    age = Pipeline([
        ("impute", SegmentAgeImputer()),
        ("scale", StandardScaler()),
    ])
    if native_categories:
        categorical = SimpleImputer(strategy="constant", fill_value="Missing")
    else:
        categorical = Pipeline([
            # Missing locations/colours stay an explicit 'Missing' level instead of
            # being filled with the most common value (which would invent dominance).
            ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
            ("encode", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                     min_frequency=min_frequency, sparse_output=False)),
        ])
    return ColumnTransformer(
        [
            ("age", age, AGE_FEATURES),
            ("num", numeric, numeric_features(include_month)),
            ("cat", categorical, CATEGORICAL_FEATURES),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")


def build_model(name, weighted=False):
    """Return an untrained classifier. weighted=True applies cost-sensitive weighting."""
    if name == "Logistic Regression":
        return LogisticRegression(max_iter=2000, class_weight="balanced" if weighted else None,
                                  random_state=RANDOM_STATE)
    if name == "Random Forest":
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=5, n_jobs=-1,
                                      class_weight="balanced" if weighted else None,
                                      random_state=RANDOM_STATE)
    if name == "HistGradientBoosting":
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                              l2_regularization=1.0,
                                              class_weight="balanced" if weighted else None,
                                              random_state=RANDOM_STATE)
    if name == "XGBoost":
        return XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.9,
                             colsample_bytree=0.8, eval_metric="logloss", n_jobs=-1,
                             scale_pos_weight=NEGATIVE_TO_POSITIVE if weighted else 1.0,
                             random_state=RANDOM_STATE)
    if name == "LightGBM":
        return LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31,
                              min_child_samples=20, subsample=0.9, subsample_freq=1,
                              colsample_bytree=0.8, verbose=-1,
                              class_weight="balanced" if weighted else None,
                              random_state=RANDOM_STATE)
    if name == "CatBoost":
        return CatBoostCategoricalClassifier(iterations=300, learning_rate=0.05, depth=6,
                                             auto_class_weights="Balanced" if weighted else None,
                                             random_seed=RANDOM_STATE)
    raise ValueError(f"Unknown model: {name}")


def build_pipeline(model_name, strategy, lookup, model=None, include_month=True):
    """Full pipeline: raw policy rows -> cleaning -> preprocessing -> (resampling) -> model.

    strategy is one of 'none', 'weighted', 'smote', 'smoteenn'. Resampling sits
    after scaling inside an imblearn Pipeline, so synthetic rows are created only
    from the training rows of each fold and never touch validation data.
    """
    native = model_name == "CatBoost"
    if model is None:
        model = build_model(model_name, weighted=(strategy == "weighted"))
    steps = [
        ("clean", PolicyCleaner(lookup=lookup)),
        ("prep", build_preprocessor(native_categories=native, include_month=include_month)),
    ]
    if strategy == "smote":
        steps.append(("resample", SMOTE(random_state=RANDOM_STATE)))
    elif strategy == "smoteenn":
        steps.append(("resample", SMOTEENN(random_state=RANDOM_STATE)))
    steps.append(("model", model))
    return ImbPipeline(steps)
