"""Unit tests for the stateless cleaning rules and the saved model."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.cleaning import PLACEHOLDER, build_location_lookup, clean_make, clean_policies, profile_key
from src.evaluation import (decile_lift, expected_claims, fit_calibrated_model, group_cv,
                            group_holdout_split, operating_point)
from src.features import ProbabilityCalibrator, SegmentAgeImputer
from src.pipeline import build_pipeline

ROOT = Path(__file__).resolve().parents[1]
LOOKUP = build_location_lookup(pd.read_csv(ROOT / "data" / "NigerianStateNames.csv"))


def make_row(**overrides):
    row = {
        "ID": "ID_TEST",
        "Policy Start Date": "2010-05-14",
        "Policy End Date": "2011-05-13",
        "Gender": "Male",
        "Age": 30,
        "First Transaction Date": "2010-05-14",
        "No_Pol": 1,
        "Car_Category": "Saloon",
        "Subject_Car_Colour": "Black",
        "Subject_Car_Make": "TOYOTA",
        "LGA_Name": np.nan,
        "State": np.nan,
        "ProductName": "Car Classic",
    }
    row.update(overrides)
    return pd.DataFrame([row])


@pytest.mark.parametrize("raw", ["NOT STATED", "NO GENDER", "SEX", np.nan])
def test_placeholder_genders_become_unknown(raw):
    assert clean_policies(make_row(Gender=raw), LOOKUP)["Gender"].iloc[0] == "Unknown"


@pytest.mark.parametrize("gender,age,expected_valid", [
    ("Male", 120, False), ("Male", 17, False), ("Male", 18, True), ("Male", 90, True),
    ("Female", -5, False), ("Unknown", 320, False),
    ("Entity", 1, True), ("Entity", 100, True), ("Entity", 120, False), ("Entity", 320, False),
])
def test_segment_aware_age_bounds(gender, age, expected_valid):
    cleaned = clean_policies(make_row(Gender=gender, Age=age), LOOKUP)["Age"].iloc[0]
    assert pd.notna(cleaned) == expected_valid


@pytest.mark.parametrize("raw,expected", [
    ("TOYOTA", "Toyota"), ("JEEP", "Jeep"), ("Man", "MAN"), ("BMW", "BMW"),
    ("Buik", "Buick"), ("Caddillac", "Cadillac"), (np.nan, None),
    (".", PLACEHOLDER), ("As Attached", PLACEHOLDER), ("Black", PLACEHOLDER), ("Motorcycle", PLACEHOLDER),
])
def test_car_make_standardisation(raw, expected):
    result = clean_make(raw)
    assert (pd.isna(result) and expected is None) or result == expected


@pytest.mark.parametrize("lga,state,exp_lga,exp_state", [
    (" IFAKO", np.nan, "Ifako Ijaiye", "Lagos State"),
    ("Ajegunle,Lagos  State", "Ajegunle-State", "Ajeromi Ifelodun", "Lagos State"),
    ("IBADAN NORTH EAST", np.nan, "Ibadan North East", "Oyo State"),
    ("Kosofe", "Benue", "Kosofe", "Lagos State"),           # LGA overrides a wrong State
    (np.nan, "ABULE-EGBA", None, "Lagos State"),            # neighbourhood in State column
    (np.nan, "Abuja-Municipal", None, "Federal Capital Territory"),
    (np.nan, "Calabar-Municipality", None, "Cross River State"),
    (np.nan, "ENUGU-EAST", None, "Enugu State"),
])
def test_location_standardisation(lga, state, exp_lga, exp_state):
    out = clean_policies(make_row(LGA_Name=lga, State=state), LOOKUP).iloc[0]
    assert (pd.isna(out["LGA_Name"]) and exp_lga is None) or out["LGA_Name"] == exp_lga
    assert out["State"] == exp_state


def test_colour_and_category_fixes():
    out = clean_policies(make_row(Subject_Car_Colour="Dark Gray", Car_Category="JEEP"), LOOKUP).iloc[0]
    assert out["Subject_Car_Colour"] == "Dark Grey"
    assert out["Car_Category"] == "Jeep"
    out = clean_policies(make_row(Subject_Car_Colour="As Attached", Car_Category="Sedan"), LOOKUP).iloc[0]
    assert out["Subject_Car_Colour"] == "Schedule Attached"   # informative: kept as its own level
    assert out["Car_Category"] == "Saloon"
    out = clean_policies(make_row(Car_Category="Shape Of Vehicle Chasis"), LOOKUP).iloc[0]
    assert out["Car_Category"] == PLACEHOLDER


def test_cleaning_is_idempotent_on_new_labels():
    """The app sends already-clean labels; cleaning them again must not change them."""
    row = make_row(Subject_Car_Colour="Schedule Attached", Subject_Car_Make=PLACEHOLDER, Car_Category=PLACEHOLDER)
    out = clean_policies(row, LOOKUP).iloc[0]
    assert (out["Subject_Car_Colour"], out["Subject_Car_Make"], out["Car_Category"]) == (
        "Schedule Attached", PLACEHOLDER, PLACEHOLDER)


@pytest.mark.parametrize("gender,age,expected", [
    ("Male", 35, "Valid"), (np.nan, 120, "Default 120"), ("Male", 120, "Default 120"),
    ("Female", -5, "Other Invalid"), ("Male", 320, "Other Invalid"), ("Male", np.nan, "Not Recorded"),
    ("Entity", 50, "Valid"),
])
def test_age_status_keeps_the_reason_an_age_is_unusable(gender, age, expected):
    assert clean_policies(make_row(Gender=gender, Age=age), LOOKUP)["Age_Status"].iloc[0] == expected


def test_date_features_and_dropped_columns():
    out = clean_policies(make_row(), LOOKUP)
    assert out["Policy_Duration_Days"].iloc[0] == 364
    assert out["Policy_Start_Month"].iloc[0] == 5
    assert out["Policy_Start_Quarter"].iloc[0] == 2
    for col in ["ID", "Policy Start Date", "Policy End Date", "First Transaction Date"]:
        assert col not in out.columns


def test_cleaning_is_stateless():
    """Cleaning one row alone must equal cleaning it inside a batch."""
    batch = pd.concat([make_row(Age=25), make_row(Age=120, Gender=np.nan)], ignore_index=True)
    alone = clean_policies(batch.iloc[[1]], LOOKUP).reset_index(drop=True)
    together = clean_policies(batch, LOOKUP).iloc[[1]].reset_index(drop=True)
    pd.testing.assert_frame_equal(alone, together)


def test_segment_age_imputer_uses_training_medians_per_segment():
    train = pd.DataFrame({"Age": [30, 40, np.nan, 5, 15], "Gender": ["Male", "Female", "Male", "Entity", "Entity"]})
    imputer = SegmentAgeImputer().fit(train)
    test = pd.DataFrame({"Age": [np.nan, np.nan], "Gender": ["Male", "Entity"]})
    out = imputer.transform(test)
    assert out["Age"].tolist() == [35.0, 10.0]
    assert out["Age_Was_Missing"].tolist() == [1, 1]


MODEL = ROOT / "model" / "claim_model.joblib"


@pytest.mark.skipif(not MODEL.exists(), reason="model not trained yet")
def test_saved_model_scores_raw_test_rows():
    import joblib

    model = joblib.load(MODEL)
    meta = json.loads((ROOT / "model" / "model_metadata.json").read_text())
    test = pd.read_csv(ROOT / "data" / "Test.csv").head(50)
    proba = model.predict_proba(test)[:, 1]
    assert proba.shape == (50,)
    assert np.all((proba >= 0) & (proba <= 1))
    assert 0 < meta["threshold"] < 1
    assert meta["thresholds"]["High coverage (cost 10:1)"] < meta["threshold"] < 0.5


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------
def test_profile_key_ignores_id_and_target():
    a = make_row(ID="A").assign(target=0)
    b = make_row(ID="B").assign(target=1)
    c = make_row(ID="C", Age=31)
    assert profile_key(a)[0] == profile_key(b)[0]
    assert profile_key(a)[0] != profile_key(c)[0]


def test_group_holdout_split_never_separates_identical_policies():
    train = pd.read_csv(ROOT / "data" / "Train.csv")
    X, y = train.drop(columns="target"), train["target"]
    X_tr, X_te, y_tr, y_te, g_tr = group_holdout_split(X, y, profile_key(X), 0.2, 42)
    assert len(X_tr) + len(X_te) == len(X)
    assert not set(profile_key(X_te)) & set(g_tr)
    assert abs(y_te.mean() - y.mean()) < 0.01   # stratified


def test_calibrators_return_valid_probabilities():
    rng = np.random.default_rng(0)
    scores = rng.uniform(0, 1, 500)
    y = (rng.uniform(0, 1, 500) < scores * 0.4).astype(int)
    for method in ["none", "sigmoid", "isotonic"]:
        p = ProbabilityCalibrator(method).fit(scores, y).transform(scores)
        assert np.all((p >= 0) & (p <= 1))
    iso = ProbabilityCalibrator("isotonic").fit(scores, y).transform(scores)
    assert abs(iso.mean() - y.mean()) < 0.01   # isotonic preserves the average


def test_calibrated_model_fits_and_predicts():
    train = pd.read_csv(ROOT / "data" / "Train.csv").sample(1500, random_state=0)
    X, y = train.drop(columns="target"), train["target"]
    pipe = build_pipeline("Logistic Regression", "none", LOOKUP)
    model, oof = fit_calibrated_model(pipe, X, y, profile_key(X), "isotonic", group_cv(3))
    proba = model.predict_proba(X.head(20))
    assert proba.shape == (20, 2) and np.allclose(proba.sum(axis=1), 1)
    assert len(oof) == len(y)


def test_business_metrics():
    y = np.array([1, 0, 0, 1, 0, 0, 0, 0, 0, 1] * 10)
    p = np.linspace(0.9, 0.0, 100)
    op = operating_point(y, p, 0.5)
    assert op["Claims caught"] + op["Claims missed"] == y.sum()
    lift = decile_lift(y, p)
    assert len(lift) == 10 and lift["cumulative_share_of_claims"].iloc[-1] == pytest.approx(1.0)
    volume = expected_claims(np.full(100, 0.1))
    assert volume["expected"] == pytest.approx(10) and volume["low_95"] < 10 < volume["high_95"]


def test_policy_ending_before_it_starts_has_unknown_duration():
    out = clean_policies(make_row(**{"Policy End Date": "2010-01-01"}), LOOKUP)
    assert pd.isna(out["Policy_Duration_Days"].iloc[0])


# ---------------------------------------------------------------------------
# Batch upload checks (deliberately bad inputs)
# ---------------------------------------------------------------------------
def test_batch_missing_required_column_is_rejected():
    from src.batch_checks import check_batch

    problems, _ = check_batch(make_row().drop(columns="ProductName"))
    assert problems and "ProductName" in problems[0]


def test_batch_empty_or_too_large_is_rejected():
    from src.batch_checks import MAX_ROWS, check_batch

    assert check_batch(make_row().iloc[0:0])[0]
    assert check_batch(pd.concat([make_row()] * (MAX_ROWS + 1), ignore_index=True))[0]


def test_batch_warnings_for_target_bad_dates_and_absent_columns():
    from src.batch_checks import check_batch

    frame = pd.concat([make_row(), make_row(**{"Policy Start Date": "not a date"}),
                       make_row(**{"Policy End Date": "2009-01-01"})], ignore_index=True)
    frame = frame.assign(target=0).drop(columns=["State"])
    problems, warnings = check_batch(frame)
    assert not problems
    text = " ".join(warnings)
    assert "target" in text and "unreadable date" in text and "end before" in text and "State" in text
