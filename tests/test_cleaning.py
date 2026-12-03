"""Unit tests for the stateless cleaning rules and the saved model."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.cleaning import build_location_lookup, clean_make, clean_policies
from src.features import SegmentAgeImputer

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
    ("Buik", "Buick"), ("Caddillac", "Cadillac"), (".", None), ("As Attached", None), ("Black", None),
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
    assert pd.isna(out["Subject_Car_Colour"])
    assert out["Car_Category"] == "Saloon"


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
