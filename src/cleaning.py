"""Stateless, deterministic cleaning rules for AutoInland policy records.

Every rule here is a fixed mapping or a fixed validity bound. Nothing is learned
from the data (no means, medians or modes), so the same rules can be applied to
Train.csv before splitting, to Test.csv, and to a single policy typed into the
app, without any risk of data leakage.
"""

import re

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# ---------------------------------------------------------------------------
# Gender
# ---------------------------------------------------------------------------
VALID_GENDERS = {"Male", "Female", "Entity", "Joint Gender"}

# ---------------------------------------------------------------------------
# Age validity bounds per segment (inclusive). Values outside become NaN and
# are imputed later inside the training pipeline.
# ---------------------------------------------------------------------------
PERSON_AGE_BOUNDS = (18, 90)   # Nigerian adult (voting) age up to 90
ENTITY_AGE_BOUNDS = (1, 100)   # company age in years; excludes sentinels 120 and 320
DEFAULT_AGE = 120              # 2010 minus a default birth year of 1890

# ---------------------------------------------------------------------------
# Car make
# ---------------------------------------------------------------------------
MAKE_ACRONYMS = {"ABG", "BMW", "DAF", "GAC", "GMC", "MAN", "MG", "KA"}
MAKE_FIXES = {
    "Buik": "Buick",
    "Caddillac": "Cadillac",
    "Land Rover.": "Land Rover",
    "Range Rover": "Land Rover",       # Range Rover is a Land Rover model line
    "Rols Royce": "Rolls Royce",
    "Mini Cooper": "Mini",
    "Grand Cherokee": "Jeep",          # Jeep model names entered as makes
    "Wrangler Jeep": "Jeep",
    "Commander": "Jeep",
    "Liberty": "Jeep",
    "Astra": "Opel",                   # Opel model name entered as make
    "Rexton": "SsangYong",             # SsangYong model name entered as make
    "Zoyte": "Zotye",
    "Innson": "Innoson",               # Nigerian manufacturer
    "Mercedes": "Mercedes-Benz",
}
# Placeholder text typed into the make field. These are not manufacturers, but they
# are not random noise either: "." and "As Attached" policies claim at about 32-46%
# (see the vehicle section of the notebook), so they are kept together as one labelled level instead
# of being blanked.
PLACEHOLDER = "Placeholder Entry"
MAKE_PLACEHOLDERS = {".", "As Attached", "Black", "Motorcycle"}

# ---------------------------------------------------------------------------
# Car category
# ---------------------------------------------------------------------------
CATEGORY_FIXES = {
    "Sedan": "Saloon",                 # same body type; Saloon is the local term
    "Shape Of Vehicle Chasis": PLACEHOLDER,  # a form-field label, not a category
}

# ---------------------------------------------------------------------------
# Car colour
# ---------------------------------------------------------------------------
COLOUR_FIXES = {
    "Dark Gray": "Dark Grey",
    "Light Gray": "Light Grey",
    "Gray & Gray": "Grey",
    "Gray & Silver": "Grey & Silver",
    "Ash": "Grey",                     # 'Ash' is the common Nigerian word for grey
    "Beige Mitalic": "Beige Metallic",
    "D. Gold": "Dark Gold",
    "D. Red": "Dark Red",
    "B.Silver": "Silver",
    "Red Maroon": "Maroon",
    "Blue&White&Red": "Blue & White & Red",
    # "As Attached" means the vehicle details sit on an attached schedule (typically a
    # fleet or broker list). It claims at 23.5% against 6.3% for a blank colour, so it
    # is kept as its own level.
    "As Attached": "Schedule Attached",
}

# ---------------------------------------------------------------------------
# Location
# ---------------------------------------------------------------------------
STATE_ALIASES = {
    "abuja": "Federal Capital Territory",
    "fct": "Federal Capital Territory",
    "central-abuja": "Federal Capital Territory",
    "akwa-ibom": "Akwa Ibom State",
    "cross-river": "Cross River State",
    "niger-state": "Niger State",
    "ajegunle-state": "Lagos State",   # Ajegunle is a Lagos neighbourhood
    "ajegunle": "Lagos State",
}

# Typos and spellings that do not match the official LGA list, mapped to the
# official LGA key (verified against Nigerian administrative geography).
LGA_KEY_FIXES = {
    "obia-akpor": "obio-akpor",
    "ogbmosho-south": "ogbomosho-south",
    "ovia-southwest": "ovia-south-west",
    "calabar-municipality": "calabar-municipal",
    "ifako-ijaye": "ifako-ijaiye",
    "somolu": "shomolu",
    "ilesha-east": "ilesa-east",
    "ilesha-west": "ilesa-west",
    "bekwara": "bekwarra",
    "ogba": "ikeja",                   # Ogba is in Ikeja LGA, Lagos
    "ejigbo": "oshodi-isolo",          # Ejigbo LCDA is part of Oshodi-Isolo
    "ibadan-east": "ibadan-south-east",
    "ibadan-west": "ibadan-south-west",
    "lagelu-north": "lagelu",
    "ado-ota": "ado-odo-ota",
    "ekiti-west": "ekiti-west",
}

# Place names that appear in the official list under more than one State, or
# that the list assigns to the wrong State for this insurer's footprint.
STATE_OVERRIDES = {
    "surulere": "Lagos State",         # Aguda and Orile-Iganmu (Surulere) are in Lagos
    "garki": "Federal Capital Territory",  # Garki district, Abuja (not Garki, Jigawa)
    "iba": "Lagos State",              # Iba LCDA in Ojo, Lagos
    "nasarawa": "Nasarawa State",
    "ekiti": "Ekiti State",            # used here as the State name
    "central": np.nan,                 # too vague to place
    "lga": np.nan,                     # placeholder text
    "n-a": np.nan,
    "abuja-municipal-area-council": "Federal Capital Territory",
}

CAPITAL_TO_STATE = {
    "FCT": "Federal Capital Territory",
    "Oyo-Central": "Oyo State",
}


def _key(value):
    """Normalise a place name to a matching key: lower case, words joined by '-'."""
    return re.sub(r"[^a-z0-9]+", "-", str(value).lower()).strip("-")


def _title(value):
    """Clean title casing that keeps separators tidy (' IFAKO' -> 'Ifako')."""
    return re.sub(r"\s+", " ", str(value)).strip().title()


def build_location_lookup(states_df):
    """Turn NigerianStateNames.csv into {place_key: (official_lga, state)}.

    The file mixes three kinds of rows: official LGAs mapped to a State, aliases
    mapped to an LGA (e.g. Ojota -> Kosofe), and cities mapped to a capital tag
    (e.g. Ikeja-G-R-A -> Capital-Lagos). Chains are followed until a State is
    reached.
    """
    raw = {}
    for lga, state in zip(states_df.iloc[:, 0], states_df.iloc[:, 1]):
        if pd.isna(lga) or pd.isna(state):
            continue
        raw.setdefault(_key(lga), []).append(str(state).strip())

    state_names = {s for values in raw.values() for s in values
                   if s.endswith(" State") or s == "Federal Capital Territory"}
    state_keys = {_key(s.replace(" State", "")): s for s in state_names}

    def resolve(key, depth=0):
        if key in STATE_OVERRIDES:
            return STATE_OVERRIDES[key]
        targets = raw.get(key)
        if not targets or depth > 5:
            return np.nan
        if len(targets) > 1:          # ambiguous LGA name (e.g. Irepodun)
            return np.nan
        target = targets[0]
        if target in state_names:
            return target
        if target.startswith(("Capital-", "State-")):
            tag = target.split("-", 1)[1]
            return CAPITAL_TO_STATE.get(tag, state_keys.get(_key(tag), np.nan))
        if target == "Abuja-Municipal-Area-Council":
            return "Federal Capital Territory"
        if target == "Unknown":
            return np.nan
        return resolve(_key(target), depth + 1)

    def official_lga(key, depth=0):
        targets = raw.get(key)
        if not targets or len(targets) > 1 or depth > 5:
            return None
        target = targets[0]
        if target in state_names or target.startswith(("Capital-", "State-", "Central-")) or target == "Unknown":
            return key
        if target == "Abuja-Municipal-Area-Council":
            return _key(target)
        return official_lga(_key(target), depth + 1) or key

    lookup = {}
    for key in raw:
        lga_key = official_lga(key)
        lga_name = None if lga_key is None else lga_key.replace("-", " ").title()
        lookup[key] = (lga_name, resolve(key))
    return {"places": lookup, "states": state_keys}


def clean_location(lga, state, lookup):
    """Return a cleaned (LGA_Name, State) pair for one policy.

    LGA is treated as the authoritative field because the State column often
    holds LGA or neighbourhood names, and is sometimes plainly wrong (for example
    Kosofe, a Lagos LGA, recorded as Benue).
    """
    places, state_keys = lookup["places"], lookup["states"]

    clean_lga, clean_state = np.nan, np.nan
    if pd.notna(lga) and str(lga).strip():
        # Try the full text first (the reference file lists 'Ajegunle-Lagos--State'),
        # then the part before a comma ('Okpe, Delta State' -> 'Okpe').
        text = str(lga) if _key(lga) in places else str(lga).split(",")[0]
        key = LGA_KEY_FIXES.get(_key(text), _key(text))
        if key in STATE_OVERRIDES:
            clean_state = STATE_OVERRIDES[key]
            clean_lga = np.nan if key in {"lga", "n-a", "central"} else _title(text)
        elif key in state_keys or key in STATE_ALIASES:   # a State name typed as LGA
            clean_state = STATE_ALIASES.get(key, state_keys.get(key))
            clean_lga = _title(text)
        elif key in places:
            official, clean_state = places[key]
            clean_lga = official or _title(text)
        else:
            clean_lga = _title(text)

    if pd.isna(clean_state) and pd.notna(state) and str(state).strip():
        key = re.sub(r"-state$", "", _key(state))      # 'Lagos State' -> 'lagos'
        key = LGA_KEY_FIXES.get(key, key)
        if key in STATE_OVERRIDES:
            clean_state = STATE_OVERRIDES[key]
        elif key in STATE_ALIASES:
            clean_state = STATE_ALIASES[key]
        elif key in state_keys:
            clean_state = state_keys[key]
        elif key in places:
            clean_state = places[key][1]

    return clean_lga, clean_state


def clean_make(value):
    """Standardise one vehicle make (casing, acronyms, typos, model names entered as makes)."""
    if pd.isna(value):
        return np.nan
    text = re.sub(r"\s+", " ", str(value)).strip()
    if text in MAKE_PLACEHOLDERS:
        return PLACEHOLDER
    if text.upper() in MAKE_ACRONYMS:
        return text.upper()
    text = text.title()
    return MAKE_FIXES.get(text, text)


def clean_policies(df, lookup):
    """Apply every stateless cleaning rule and engineer date features.

    Works on a raw DataFrame in the Train.csv / Test.csv layout and returns a new
    DataFrame. The target column, if present, is passed through untouched.
    """
    out = df.copy()

    # Gender: fold placeholder labels into one explicit 'Unknown' group.
    out["Gender"] = out["Gender"].where(out["Gender"].isin(VALID_GENDERS), "Unknown")

    # Age: record WHY an age is unusable before blanking it, then blank out sentinel /
    # impossible values with segment-aware bounds. The two kinds of bad age behave
    # very differently (the 1890 default birth year, Age = 120, claims at about 21%;
    # other impossible ages at about 5%), so the status is kept as a feature.
    age = pd.to_numeric(out["Age"], errors="coerce")
    is_entity = out["Gender"].eq("Entity")
    valid = np.where(
        is_entity,
        age.between(*ENTITY_AGE_BOUNDS),
        age.between(*PERSON_AGE_BOUNDS),
    )
    out["Age_Status"] = np.select(
        [age.isna(), valid, age.eq(DEFAULT_AGE)],
        ["Not Recorded", "Valid", "Default 120"],
        default="Other Invalid",
    )
    out["Age"] = age.where(valid)

    # Location: standardise with the official LGA-to-State reference file.
    locations = [clean_location(l, s, lookup) for l, s in zip(out["LGA_Name"], out["State"])]
    out["LGA_Name"] = [l for l, _ in locations]
    out["State"] = [s for _, s in locations]

    # Vehicle descriptors.
    out["Subject_Car_Make"] = out["Subject_Car_Make"].map(clean_make)
    category = out["Car_Category"].map(lambda v: v if pd.isna(v) else _title(v))
    out["Car_Category"] = category.replace(CATEGORY_FIXES)
    colour = out["Subject_Car_Colour"].map(lambda v: v if pd.isna(v) else re.sub(r"\s+", " ", str(v)).strip())
    out["Subject_Car_Colour"] = colour.replace(COLOUR_FIXES)

    # Dates: engineer duration and seasonality, then drop the raw dates.
    start = pd.to_datetime(out["Policy Start Date"], errors="coerce")
    end = pd.to_datetime(out["Policy End Date"], errors="coerce")
    duration = (end - start).dt.days
    # A policy cannot end on or before the day it starts: treat as unknown (filled inside the model).
    out["Policy_Duration_Days"] = duration.where(duration > 0)
    out["Policy_Start_Month"] = start.dt.month
    out["Policy_Start_Quarter"] = start.dt.quarter

    # First Transaction Date equals Policy Start Date on every row; ID is an identifier.
    drop = ["ID", "Policy Start Date", "Policy End Date", "First Transaction Date"]
    out = out.drop(columns=[c for c in drop if c in out.columns])

    out["No_Pol"] = pd.to_numeric(out["No_Pol"], errors="coerce")
    return out


class PolicyCleaner(TransformerMixin, BaseEstimator):
    """Pipeline step wrapping clean_policies.

    fit() learns nothing from the training rows. The location lookup comes from
    the official reference file and is stored on the object, so the saved
    pipeline can clean raw policies on its own at scoring time.
    """

    def __init__(self, lookup=None):
        self.lookup = lookup

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return clean_policies(pd.DataFrame(X), self.lookup)


def profile_key(df):
    """Hash of every raw input column except the ID (and target), one value per row.

    Rows with the same key describe identical policies. They are used as groups so
    that identical twins never sit on both sides of a train/holdout split or a
    cross-validation fold, which would flatter the scores.
    """
    cols = [c for c in df.columns if c not in ("ID", "target")]
    return pd.util.hash_pandas_object(df[cols], index=False).to_numpy()
