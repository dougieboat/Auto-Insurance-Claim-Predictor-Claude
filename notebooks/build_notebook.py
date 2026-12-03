"""Generates notebooks/auto_insurance_claim_prediction.ipynb from the cell list below.

Keeping the notebook source in a script makes the narrative easy to review and
re-generate. Run:  python notebooks/build_notebook.py
"""

from pathlib import Path

import nbformat as nbf

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


# =============================================================================
md("""
# AutoInland Vehicle Insurance: Predicting Claims in the First 3 Months

## 1. Business Context

AutoInland is a Nigerian motor insurer. When a customer buys (or renews) a vehicle policy, the
company accepts the risk that it may have to pay out for an accident, theft or damage. Claims that
arrive **within the first three months of policy inception** are especially costly: the insurer has
collected only a small part of the yearly premium, yet must pay the full claim. Some of these early
claims also point to risky or fraudulent applications.

**The question this project answers:** using only the information available when a policy is
written, how likely is this policyholder to file a claim within the first three months
(`target = 1`) or not (`target = 0`)?

A reliable risk score lets underwriters prioritise reviews, ask for extra documents or vehicle
inspections on high-risk applications, and price policies more accurately.

### Plain-English Glossary

| Term | Meaning |
|---|---|
| **Policy inception** | The date the insurance cover starts. |
| **Underwriter** | The insurance professional who decides whether to accept a risk and on what terms. |
| **Claim** | A request by the policyholder for the insurer to pay for a covered loss. |
| **Deductible / excess** | The part of each claim the policyholder pays themselves before the insurer pays. |
| **Loss ratio** | Claims paid divided by premiums earned. Above 100% means the book loses money. |
| **Holdout test set** | A slice of data hidden from the model during building, used once at the end to measure real-world performance honestly. |
| **Data leakage** | When information from the holdout set (or from the future) sneaks into model training, making results look better than they will be in practice. |
| **Class imbalance** | One outcome is much rarer than the other. Here only about 12 in 100 policies claim. |
| **Precision** | Of the policies the model flags as risky, the share that really claim. |
| **Recall** | Of the policies that really claim, the share the model manages to flag. |
| **False Positive Rate (FPR)** | Of the policies that do not claim, the share wrongly flagged as risky. |
| **F1-score** | One number that balances precision and recall (their harmonic mean). |
| **ROC-AUC** | Probability that the model ranks a random claimant above a random non-claimant (0.5 = coin toss, 1.0 = perfect). |
| **PR-AUC (Average Precision)** | Summarises precision across all recall levels. More informative than ROC-AUC when the positive class is rare. |
| **VIF (Variance Inflation Factor)** | Measures how much a numeric feature is explained by the other features. High VIF means the features repeat each other. |
| **SMOTE** | Synthetic Minority Over-sampling Technique: creates artificial examples of the rare class to balance training data. |
| **Calibration** | Adjusting model scores so that "30% risk" really means about 30 in 100 such policies claim. |

### Project Objectives

1. Clean and standardise messy real-world policy data with transparent, repeatable rules.
2. Understand which customer and vehicle characteristics drive early claims.
3. Build a leakage-free model that ranks policies by claim risk, handling the 7.3 : 1 class imbalance.
4. Choose a decision threshold that balances catching claims against false alarms.
5. Package the whole process as one saved pipeline, deployed in a Streamlit app for underwriters.
""")

# =============================================================================
md("""
## 2. Library Imports and Setup

All libraries are loaded once, grouped by purpose. Warnings are silenced to keep the report readable;
**when debugging, comment out the `warnings.filterwarnings('ignore')` line** so that genuine
problems (for example a model failing to converge) are visible.
""")
code("""
# --- Housekeeping ---
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings('ignore')   # comment out while debugging

# --- Data handling ---
import numpy as np
import pandas as pd
from IPython.display import display

# --- Visualisation ---
import matplotlib.pyplot as plt
import seaborn as sns

# --- Statistics ---
from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant

# --- Machine learning ---
import joblib
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.inspection import permutation_importance
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             ConfusionMatrixDisplay, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold, cross_val_predict,
                                     cross_validate, train_test_split)

# --- Project source code (stateless cleaning rules and pipeline builders) ---
PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
sys.path.insert(0, str(PROJECT_ROOT))
from src.cleaning import build_location_lookup, clean_policies
from src.config import (DEFINITIONS_URL, RANDOM_STATE, STATES_URL, TARGET, TEST_SIZE,
                        TEST_URL, TRAIN_URL)
from src.pipeline import build_pipeline

# --- Display and chart style ---
pd.set_option('display.max_columns', 50)
pd.set_option('display.width', 200)
BLUE, ORANGE, GREY = '#257de0', '#f47230', '#9c9c9c'
sns.set_theme(style='whitegrid', font_scale=1.05)
plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#666666', 'grid.color': '#e6e6e6'})
FIG_DIR = PROJECT_ROOT / 'presentation' / 'figures'
FIG_DIR.mkdir(parents=True, exist_ok=True)
save_fig = lambda name: plt.savefig(FIG_DIR / f'{name}.png', dpi=200, bbox_inches='tight')

print(f'pandas {pd.__version__} | scikit-learn {sklearn.__version__} | Python {sys.version.split()[0]}')
""")

# =============================================================================
md("""
## 3. Data Loading (Directly from this Project's GitHub Repository) and Initial Inspection

All files are read from this repository's own GitHub raw URLs, so anyone can re-run the notebook
without copying files onto their computer.

**Why `Test.csv` is kept separate.** `Test.csv` holds 1,202 policies **without** a `target` column:
they are the "live" policies we want to score. Merging them with `Train.csv` before splitting would
let information about the scoring population (for example its category frequencies) leak into
training, and the rows cannot be evaluated anyway. All learning and evaluation therefore uses
`Train.csv` only. `Test.csv` is loaded at the very end (Section 13) and scored with the saved pipeline.
""")
code("""
train_raw = pd.read_csv(TRAIN_URL)
states_ref = pd.read_csv(STATES_URL)
definitions = pd.read_csv(DEFINITIONS_URL, header=None, names=['Column', 'Definition'])

display(definitions)
print(f'Train.csv: {train_raw.shape[0]:,} rows x {train_raw.shape[1]} columns')
print(f'NigerianStateNames.csv: {states_ref.shape[0]:,} LGA reference rows')
display(train_raw.sample(5, random_state=RANDOM_STATE))
""")
md("""
Instead of printing `info()`, `isna().sum()` and `describe()` separately, the cell below builds **one
consolidated inspection table**: data type, missing share, number of distinct values and example
values for every column, side by side.
""")
code("""
inspection = pd.DataFrame({
    'dtype': train_raw.dtypes.astype(str),
    'non_null': train_raw.notna().sum(),
    'missing_%': (train_raw.isna().mean() * 100).round(1),
    'unique': train_raw.nunique(),
    'examples': train_raw.apply(lambda s: ', '.join(map(str, s.dropna().unique()[:4]))),
})
display(inspection)
display(train_raw.describe().T.round(2))
print(f"Overall claim rate: {train_raw[TARGET].mean():.2%}  |  "
      f"non-claims per claim: {(1 - train_raw[TARGET].mean()) / train_raw[TARGET].mean():.1f} : 1")
print('First Transaction Date identical to Policy Start Date on',
      f"{(train_raw['First Transaction Date'] == train_raw['Policy Start Date']).mean():.0%} of rows")
print('Duplicate IDs:', train_raw['ID'].duplicated().sum(),
      '| rows identical apart from ID:', train_raw.drop(columns='ID').duplicated().sum())
""")
md("""
**Business takeaways**

- About **12 in every 100** policies produce an early claim: the classes are imbalanced roughly 7.3 : 1,
  so plain accuracy would be misleading (a model that always says "no claim" is 88% accurate and useless).
- `Age` contains impossible values (negative numbers and ages up to 320), which must be cleaned.
- Location and vehicle-colour fields are missing for more than half the policies.
- `First Transaction Date` is identical to `Policy Start Date` on every row, so it adds nothing and is dropped.
- 567 rows are identical apart from `ID`. Because each has a distinct customer ID, they are treated as
  separate policies (for example fleet vehicles bought on the same day) and kept.
""")

# =============================================================================
md("""
## 4. Real-World Data Cleaning and Standardisation

Every rule below is **stateless**: it is a fixed mapping or a fixed validity bound, and nothing is
calculated from the data (no averages or most-common values). That is why it is safe to apply these
rules to the whole of `Train.csv` before splitting: the same row is cleaned identically whether it
ends up in training, in the holdout set, in `Test.csv`, or typed into the app.

The rules live in `src/cleaning.py` so that the notebook, the saved pipeline and the Streamlit app all
use exactly the same code. The cells below apply them and verify the effect column by column.
""")
code("""
lookup = build_location_lookup(states_ref)   # official LGA -> State reference, built once
train = clean_policies(train_raw, lookup)
display(train.head())
""")

md("""
### 4.1 Gender

**Rule:** keep `Male`, `Female`, `Entity` (company accounts) and `Joint Gender`; fold the placeholder
labels `NOT STATED`, `NO GENDER`, `SEX` and blanks into one explicit `Unknown` group.
**Why:** these labels all mean "not recorded". Keeping four spellings splits one group into small
noisy pieces; mode-filling them as `Male` would invent information.
""")
code("""
gender_check = pd.concat([train_raw['Gender'].fillna('(blank)').value_counts().rename('before'),
                          train['Gender'].value_counts().rename('after')], axis=1).fillna(0).astype(int)
display(gender_check)
""")

md("""
### 4.2 Age: Sentinel Values and Segment-Aware Validity Rules

Databases often store a **default value** when a field is not filled in. Below, the most frequent
impossible ages are listed by recorded gender.
""")
code("""
age_flags = train_raw.assign(Gender=train_raw['Gender'].fillna('(blank)'),
                             age_band=pd.cut(train_raw['Age'], [-np.inf, 0, 17, 90, 100, 119, 120, np.inf],
                                             labels=['<=0', '1-17', '18-90', '91-100', '101-119', '120', '>120']))
display(pd.crosstab(age_flags['Gender'], age_flags['age_band']))
print('Most common invalid ages:', train_raw.loc[~train_raw['Age'].between(18, 90), 'Age'].value_counts().head(6).to_dict())
""")
md("""
**Diagnosis.** `Age = 120` is concentrated in policies with a blank gender. The data is from 2010, and
120 years before 2010 is **1890**, a classic default birth year in insurance systems. `320` and the
negative ages are clear data-entry errors. They are not real customers and must not be treated as
extreme-but-genuine values.

**Rule (segment-aware, stateless):**

| Segment | Valid age range | Reason |
|---|---|---|
| Male, Female, Joint Gender, Unknown | 18 to 90 | 18 is the Nigerian adult (voting and licensing) age. 90 keeps genuine senior policyholders (76 to 90) instead of cutting off at 75. |
| Entity (company) | 1 to 100 | For a company, "age" is years in business. 100 keeps old firms while removing the sentinels 120 and 320. |

Invalid ages become **missing (NaN)**. They are **not** replaced by a hard-coded number here.
Imputation happens later **inside the training pipeline**, using the median learned from the training
rows only, separately for companies and people, together with an `Age_Was_Missing` flag so the model
can learn whether "age not recorded" is itself a risk signal.
""")
code("""
age_check = pd.DataFrame({
    'invalid_or_sentinel_ages': train['Age'].isna().groupby(train['Gender']).sum(),
    'policies': train['Gender'].value_counts(),
})
age_check['invalid_%'] = (age_check['invalid_or_sentinel_ages'] / age_check['policies'] * 100).round(1)
display(age_check)
display(train['Age'].describe().round(1).to_frame('Age after cleaning (valid values only)').T)
""")

md("""
### 4.3 Location: `LGA_Name` and `State`

Problems found: stray spaces (`' IFAKO'`), suffixes (`'Ajegunle,Lagos  State'`), upper-case entries
(`'IBADAN NORTH EAST'`), Local Government Areas and neighbourhoods typed into the **State** column
(`'ABULE-EGBA'`, `'AJAO-ESTATE'`, `'Aba-North'`, `'Abuja-Municipal'`, `'ENUGU-EAST'`), and
contradictions such as `Kosofe` (a Lagos LGA) recorded with State `Benue`.

**Rules:**
1. Normalise spelling (trim, drop suffixes after a comma, consistent casing) and fix known typos.
2. Map the LGA to its official LGA and State using `NigerianStateNames.csv` (which also maps
   neighbourhoods such as Ojota to their LGA, Kosofe).
3. **The LGA is treated as the authoritative field.** The State column is used only when the LGA is
   missing or unrecognised, and is itself resolved through the same reference list.
4. A few place names appear in more than one State in the reference file (for example Surulere,
   which exists in both Lagos and Oyo). These are resolved with verified Nigerian geography for this
   insurer's footprint (Surulere, Aguda and Orile-Iganmu are in Lagos; Garki here is the Abuja district).
5. **Missing locations stay missing.** More than 50% of policies have no location, so filling them
   with the most common State (Lagos) would falsely make Lagos look even more dominant. They become an
   explicit `Missing` category inside the pipeline.
""")
code("""
loc_summary = pd.DataFrame({
    'distinct_values_before': [train_raw['LGA_Name'].nunique(), train_raw['State'].nunique()],
    'distinct_values_after': [train['LGA_Name'].nunique(), train['State'].nunique()],
    'missing_%_before': [train_raw['LGA_Name'].isna().mean() * 100, train_raw['State'].isna().mean() * 100],
    'missing_%_after': [train['LGA_Name'].isna().mean() * 100, train['State'].isna().mean() * 100],
}, index=['LGA_Name', 'State']).round(1)
display(loc_summary)

examples = ['ABULE-EGBA', 'AJAO-ESTATE', 'Aba-North', 'Ajegunle-State', 'Abuja-Municipal',
            'ENUGU-EAST', 'Calabar-Municipality']
state_examples = (pd.DataFrame({'State_before': train_raw['State'], 'State_after': train['State']})
                  .query('State_before in @examples').drop_duplicates())
display(state_examples)
lga_examples = (pd.DataFrame({'LGA_before': train_raw['LGA_Name'], 'State_before': train_raw['State'],
                              'LGA_after': train['LGA_Name'], 'State_after': train['State']})
                .query("LGA_before in [' IFAKO', 'Ajegunle,Lagos  State', 'IBADAN NORTH EAST', 'Kosofe']")
                .drop_duplicates(subset='LGA_before'))
display(lga_examples)
print('States after cleaning (official 36 States + FCT only):')
display(train['State'].value_counts().to_frame('policies').T)
""")
md("""
**Takeaway:** the State column now contains only official Nigerian States and the FCT. Lagos dominates
the book, followed by the FCT (Abuja), Ogun, Rivers and Oyo.
""")

md("""
### 4.4 Vehicle Make, Category and Colour

| Column | Rule | Why |
|---|---|---|
| `Subject_Car_Make` | Title case (`TOYOTA` to `Toyota`), keep true acronyms (`BMW`, `DAF`, `GAC`, `GMC`, `ABG`, `MAN`, `MG`), fix typos (`Buik` to `Buick`, `Caddillac` to `Cadillac`), map model names entered as makes to their manufacturer (`Grand Cherokee` to `Jeep`, `Range Rover` to `Land Rover`), and blank out non-makes (`.`, `As Attached`, `Black`, `Motorcycle`). | The same manufacturer spelled three ways looks like three brands to a model. |
| `Car_Category` | Title case (`JEEP` to `Jeep`, `CAMRY CAR HIRE` to `Camry Car Hire`); `Sedan` merged into `Saloon` (same body type; Saloon is the local term); `Shape Of Vehicle Chasis` blanked (a form label, not a category). | Synonyms split one risk group into two. |
| `Subject_Car_Colour` | British spelling and expanded abbreviations (`Dark Gray` to `Dark Grey`, `Beige Mitalic` to `Beige Metallic`, `D. Gold` to `Dark Gold`, `D. Red` to `Dark Red`, `Ash` to `Grey`), `As Attached` blanked. | Consistent labels; "As Attached" refers to a document, not a colour. |
""")
code("""
vehicle_check = pd.DataFrame({
    'distinct_before': train_raw[['Subject_Car_Make', 'Car_Category', 'Subject_Car_Colour']].nunique(),
    'distinct_after': train[['Subject_Car_Make', 'Car_Category', 'Subject_Car_Colour']].nunique(),
})
display(vehicle_check)
display(train['Subject_Car_Make'].value_counts().head(10).to_frame('policies').T)
display(train['Car_Category'].value_counts().to_frame('policies').T)
""")

md("""
### 4.5 Dates and Identifier Columns

New features are engineered from the dates before the raw dates are dropped:

- `Policy_Duration_Days`: end date minus start date. Most policies run a full year (364 days), but
  short-term covers (for example 6 months) behave differently.
- `Policy_Start_Month` and `Policy_Start_Quarter`: seasonality, and (as shown in the EDA) a proxy for
  how much of the 3-month claim window had been observed when the data was extracted.

`First Transaction Date` (a duplicate of the start date) and `ID` (a customer identifier with no
predictive meaning) are removed.
""")
code("""
display(train[['Policy_Duration_Days', 'Policy_Start_Month', 'Policy_Start_Quarter']].describe().T.round(1))
display(train['Policy_Duration_Days'].value_counts().head(5).to_frame('policies').T)
print('Columns after cleaning:', list(train.columns))
""")

# =============================================================================
md("""
## 5. Missing Values: Analysis and Handling Strategy

How we treat missing data depends on **why** it is missing:

- **MCAR (Missing Completely At Random):** missingness has nothing to do with the policy. Dropping
  rows is safe but wasteful.
- **MAR (Missing At Random):** missingness depends on other recorded fields (for example, one product
  type never records colour). Imputation using other fields is appropriate.
- **MNAR (Missing Not At Random):** missingness is related to the outcome itself. The fact that a
  value is missing is information, so it should be kept as a signal.

A practical test: compare the claim rate for policies where a field is missing against those where it
is present, with a chi-square test of independence. A large gap (small p-value) rules out MCAR.
""")
code("""
miss_cols = ['Age', 'Gender', 'Car_Category', 'Subject_Car_Colour', 'Subject_Car_Make', 'LGA_Name', 'State']
is_missing = train[miss_cols].isna().assign(Gender=train['Gender'].eq('Unknown'))
rows = []
for col in miss_cols:
    flag = is_missing[col]
    rows.append({
        'column': col,
        'missing_%': flag.mean() * 100,
        'claim_rate_if_missing_%': train.loc[flag, TARGET].mean() * 100,
        'claim_rate_if_present_%': train.loc[~flag, TARGET].mean() * 100,
        'chi2_p_value': stats.chi2_contingency(pd.crosstab(flag, train[TARGET]))[1],
    })
missing_report = pd.DataFrame(rows).set_index('column').round(3)
display(missing_report)

fig, ax = plt.subplots(figsize=(9, 4.5))
order = missing_report.sort_values('missing_%').index
ax.barh(order, missing_report.loc[order, 'missing_%'], color=BLUE, height=0.6)
for y, v in enumerate(missing_report.loc[order, 'missing_%']):
    ax.text(v + 1, y, f'{v:.1f}%', va='center', color='#191919')
ax.axvline(50, color=GREY, ls='--', lw=1)
ax.set_xlabel('Share of policies with the value missing (%) after cleaning')
ax.set_title('Missing data profile (Train.csv)')
ax.set_xlim(0, 75)
save_fig('missing_profile'); plt.show()
""")
code("""
# Does missingness co-occur? (Location fields are usually missing together.)
fig, ax = plt.subplots(figsize=(8, 5))
sns.heatmap(is_missing.astype(int).corr(), annot=True, fmt='.2f', cmap='Blues', vmin=0, vmax=1, ax=ax)
ax.set_title('Correlation between missingness indicators')
plt.show()
display(pd.crosstab(train['ProductName'], train['Subject_Car_Colour'].isna(), normalize='index')
        .rename(columns={False: 'colour_present', True: 'colour_missing'}).round(2))
""")
md("""
**Diagnosis and strategy**

- **Age (7.1% missing/invalid) and Gender (5.3% Unknown):** the claim rate is the same whether the
  value is present or not (12.0% vs 12.0% for Age, p = 1.0; 12.4% vs 12.0% for Gender, p = 0.80).
  This is consistent with **MCAR**, so a simple median fill is safe here. It is still done inside the
  pipeline, per segment, so no holdout information is used.
- **Vehicle and location fields (21% to 62% missing):** missingness is strongly linked to the outcome.
  Policies without a recorded colour claim at 7.4% against 19.5% when colour is present, and policies
  without a location claim at 7.8% against 17.0% (p < 0.001). Missingness also depends on the product
  sold: `CarSafe` and `Muuve` policies almost never record colour (**MAR**). Location fields are missing
  together, which points to sales channels that never capture location.
- Because missingness itself carries risk information, **no rows are dropped** and **no
  high-missingness column is mode-imputed**. Instead:

| Column type | Treatment (inside the pipeline, learned from training folds only) | Why |
|---|---|---|
| Categorical (location, colour, make, category) | Explicit `Missing` category | Keeps the signal that "not recorded" is riskier or safer; avoids inventing dominance of the most common value. |
| Age | Training-fold median per segment (company vs person) plus an `Age_Was_Missing` flag | Ages are skewed and segment-specific; the flag preserves the missingness signal. |
| Numeric fields with no gaps (`No_Pol`, duration, month) | Median imputer kept as a safety net for live data | The app may receive incomplete inputs. |

Rule of thumb applied: dropping rows is only defensible for a small share of values (around 5% or
less) that are missing completely at random. None of the columns here meets both conditions.
""")

# =============================================================================
md("""
## 6. Distributions, Skewness Classification and Outlier Analysis

Skewness measures asymmetry. The usual rule of thumb:

| Skewness | Shape |
|---|---|
| between -0.5 and 0.5 | Approximately normal (bell-shaped) / close to normal |
| above 0.5 | Right-skewed (long tail of large values) |
| below -0.5 | Left-skewed (long tail of small values) |

Outliers are checked with the IQR rule (below Q1 - 1.5 x IQR or above Q3 + 1.5 x IQR), but every
flagged value is then judged with **domain knowledge**: a data-entry error is removed or set to
missing; a genuine extreme (for example a customer with 10 policies) is kept, because it is real
business information and tree-based models are not distorted by it.
""")
code("""
num_cols = ['Age', 'No_Pol', 'Policy_Duration_Days', 'Policy_Start_Month']
dist = pd.DataFrame({'skewness': train[num_cols].skew(), 'kurtosis': train[num_cols].kurt()})
dist['shape'] = np.select([dist['skewness'].abs() <= 0.5, dist['skewness'] > 0.5],
                          ['Approximately normal / close to normal', 'Right-skewed'], 'Left-skewed')
q1, q3 = train[num_cols].quantile(0.25), train[num_cols].quantile(0.75)
iqr = q3 - q1
dist['iqr_outliers'] = ((train[num_cols] < q1 - 1.5 * iqr) | (train[num_cols] > q3 + 1.5 * iqr)).sum()
dist['iqr_outlier_%'] = (dist['iqr_outliers'] / train[num_cols].notna().sum() * 100).round(1)
display(dist.round(2))

fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))
for ax, col in zip(axes, num_cols):
    sns.histplot(train[col].dropna(), bins=30, color=BLUE, ax=ax, edgecolor='white')
    ax.set_title(f"{col}\\nskew = {dist.loc[col, 'skewness']:.2f} ({dist.loc[col, 'shape'].split(' /')[0]})", fontsize=10)
    ax.set_ylabel('')
plt.tight_layout(); save_fig('distributions'); plt.show()

fig, axes = plt.subplots(1, 3, figsize=(15, 3))
for ax, col in zip(axes, ['Age', 'No_Pol', 'Policy_Duration_Days']):
    sns.boxplot(x=train[col], color=BLUE, ax=ax, flierprops={'markerfacecolor': ORANGE, 'markersize': 4})
    ax.set_title(col)
plt.tight_layout(); plt.show()
""")
code("""
# Domain check of the IQR-flagged values
display(train['No_Pol'].value_counts().sort_index().to_frame('policies').T)
display(train.loc[train['Policy_Duration_Days'] > 400, ['Policy_Duration_Days', 'ProductName', TARGET]]
        .sort_values('Policy_Duration_Days').tail(8))
""")
md("""
**Interpretation**

- **Age (valid values only)** is **moderately right-skewed** (skew 0.69): most policyholders are 35
  to 50, with a tail of older customers. The impossible values were already set to missing in Section 4.2, so the remaining
  IQR "outliers" (older but valid adults, and young company ages) are genuine and kept.
- **No_Pol** is **strongly right-skewed** (skew 3.8): most customers hold one policy, a few hold up
  to 10. Because over three-quarters of customers hold exactly one policy, Q1 = Q3 = 1 and the IQR is
  zero, so the IQR rule flags *every* customer with two or more policies (20.7%). This shows why the
  IQR rule must be checked with domain sense: these are real multi-policy (often fleet) customers, and
  Section 7 shows they are genuinely riskier, so they are kept, not capped.
- The same zero-IQR effect applies to **Policy_Duration_Days** (skew 42.9): almost every policy runs
  364 days, so any other term is "flagged".
  The flagged values are genuine short-term covers (about 6 months) and a handful of multi-year
  `Car Vintage` / `CarFlex` legacy contracts started before 2010. These are real contract terms, not
  errors, so they are kept.
- **Policy_Start_Month** is roughly uniform, so its skewness is close to zero.

**Should we transform skewed features (log / Yeo-Johnson)?** Only linear models are sensitive to skew.
The models compared below include Logistic Regression (where standard scaling is applied) and tree
ensembles, which split on rank order and are unaffected by skew or extreme values. Since the
winning family is tree-based (Section 9), no power transform is needed.
""")

# =============================================================================
md("""
## 7. Exploratory Data Analysis: Key Business Risk Drivers

Each chart shows the **claim rate** (bars) for a group. The dashed line is the portfolio average
(12.1%). Groups well above the line are where underwriting attention pays off most.
""")
code("""
overall_rate = train[TARGET].mean() * 100

def claim_rate_table(column, min_count=30):
    t = train.groupby(column, dropna=False)[TARGET].agg(['mean', 'size'])
    t = t[t['size'] >= min_count].sort_values('mean')
    t['mean'] *= 100
    return t

fig, axes = plt.subplots(1, 2, figsize=(15, 5))
for ax, col in zip(axes, ['ProductName', 'Car_Category']):
    t = claim_rate_table(col)
    labels = t.index.fillna('Missing').astype(str)
    ax.barh(labels, t['mean'], color=[ORANGE if v > overall_rate else BLUE for v in t['mean']], height=0.6)
    for y, (v, n) in enumerate(zip(t['mean'], t['size'])):
        ax.text(v + 0.5, y, f'{v:.1f}%  (n={n:,})', va='center', fontsize=9, color='#191919')
    ax.axvline(overall_rate, color=GREY, ls='--', lw=1)
    ax.set_title(f'Claim rate by {col}')
    ax.set_xlabel('Claim rate within 3 months (%)')
    ax.set_xlim(0, t['mean'].max() * 1.35)
plt.tight_layout(); save_fig('claim_rate_product_category'); plt.show()
""")
md("""
**Takeaways**

- The **product sold is the single strongest risk signal**. `Muuve` policies claim at **69.9%**
  (almost six times the 12.1% average), `CVTP` at 25.6% and `Car Plus` at 21.2%, while `CarSafe`
  almost never claims early (0.4%). Pricing and underwriting rules should differ by product.
- **Commercial vehicles** (Mini Bus 27.8%, Pick Up 26.7%, Truck 24.7%) claim about twice as often as
  saloons (13.6%) and jeeps (12.3%). Policies with no recorded category claim least (8.8%), echoing
  the missing-data pattern in Section 5.
""")
code("""
fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
t = claim_rate_table('Gender')
axes[0].bar(t.index.astype(str), t['mean'], color=[ORANGE if v > overall_rate else BLUE for v in t['mean']], width=0.6)
for x, (v, n) in enumerate(zip(t['mean'], t['size'])):
    axes[0].text(x, v + 0.3, f'{v:.1f}%\\n(n={n:,})', ha='center', fontsize=9)
axes[0].axhline(overall_rate, color=GREY, ls='--', lw=1)
axes[0].set_title('Claim rate by Gender'); axes[0].set_ylabel('Claim rate (%)')

age_band = pd.cut(train['Age'], [0, 25, 35, 45, 55, 65, 100], labels=['<25', '25-34', '35-44', '45-54', '55-64', '65+'])
t = (train.assign(age_band=age_band.cat.add_categories('Invalid / missing').fillna('Invalid / missing'))
     .groupby('age_band', observed=True)[TARGET].agg(['mean', 'size']))
t['mean'] *= 100
axes[1].bar(t.index.astype(str), t['mean'], color=[ORANGE if v > overall_rate else BLUE for v in t['mean']], width=0.6)
for x, (v, n) in enumerate(zip(t['mean'], t['size'])):
    axes[1].text(x, v + 0.3, f'{v:.1f}%\\n(n={n:,})', ha='center', fontsize=9)
axes[1].axhline(overall_rate, color=GREY, ls='--', lw=1)
axes[1].set_title('Claim rate by Age band'); axes[1].set_ylabel('Claim rate (%)')
plt.tight_layout(); save_fig('claim_rate_gender_age'); plt.show()
""")
md("""
**Takeaways**

- **Company accounts (`Entity`) claim at 33.9%**, nearly three times the rate of individuals (Male
  11.8%, Female 10.8%, Joint 9.9%). Corporate and fleet policies need their own underwriting rules.
- **Younger policyholders are much riskier:** the claim rate falls steadily from 19.8% for under-25s
  to 6.1% for those aged 65 and above. Age is a genuine, monotonic risk driver.
- Policies whose age was invalid or missing claim at the portfolio average (12.0%), confirming the
  MCAR finding in Section 5. The `Age_Was_Missing` flag is kept anyway as a safeguard for live data.
""")
code("""
fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
t = train.groupby('Policy_Start_Month')[TARGET].agg(['mean', 'size']); t['mean'] *= 100
axes[0].plot(t.index, t['mean'], color=BLUE, lw=2, marker='o', markersize=8)
axes[0].axhline(overall_rate, color=GREY, ls='--', lw=1)
axes[0].set_xticks(range(1, 13))
axes[0].set_title('Claim rate by policy start month (mostly 2010)')
axes[0].set_xlabel('Start month'); axes[0].set_ylabel('Claim rate (%)')

t = train.groupby(train['No_Pol'].clip(upper=4))[TARGET].agg(['mean', 'size']); t['mean'] *= 100
labels = ['1', '2', '3', '4+']
axes[1].bar(labels, t['mean'], color=[ORANGE if v > overall_rate else BLUE for v in t['mean']], width=0.6)
for x, (v, n) in enumerate(zip(t['mean'], t['size'])):
    axes[1].text(x, v + 0.3, f'{v:.1f}%\\n(n={n:,})', ha='center', fontsize=9)
axes[1].axhline(overall_rate, color=GREY, ls='--', lw=1)
axes[1].set_title('Claim rate by number of policies held'); axes[1].set_xlabel('Policies held')
plt.tight_layout(); save_fig('claim_rate_month_policies'); plt.show()
""")
md("""
**Takeaways**

- The claim rate **falls steadily through 2010**, from about 16% for January starts to under 7% for
  December starts. Part of this is likely **under-recording**: a policy that started in December 2010
  had less time for its 3-month claim to be recorded before the data was extracted. Because `Test.csv`
  covers the same January to December 2010 window, a random stratified split (rather than a time-based
  split) mirrors how the model will be used, and start month is kept as a feature.
- Customers holding **more policies claim more often**: 10.9% with one policy, 13.7% with two,
  20.2% with three and 26.1% with four or more. Multi-policy (often fleet) customers have more
  vehicles on the road, so more chances to claim.
""")
code("""
t = claim_rate_table('State', min_count=40)
fig, ax = plt.subplots(figsize=(10, 5.5))
labels = t.index.fillna('Missing').astype(str)
ax.barh(labels, t['mean'], color=[ORANGE if v > overall_rate else BLUE for v in t['mean']], height=0.6)
for y, (v, n) in enumerate(zip(t['mean'], t['size'])):
    ax.text(v + 0.3, y, f'{v:.1f}%  (n={n:,})', va='center', fontsize=9)
ax.axvline(overall_rate, color=GREY, ls='--', lw=1)
ax.set_xlim(0, t['mean'].max() * 1.35)
ax.set_title('Claim rate by State (States with at least 40 policies)')
ax.set_xlabel('Claim rate within 3 months (%)')
plt.tight_layout(); save_fig('claim_rate_state'); plt.show()
""")
md("""
**Takeaway:** policies **with a recorded location** claim noticeably more often (17.0%) than those
without one (7.8%). Among States with enough policies, Edo, Ogun, Delta, Benue and the FCT are above
20%, while Anambra and Imo are near 2% (small samples, so treat with caution). The "missing location"
group behaves like a separate sales channel, which supports keeping `Missing` as its own category
rather than filling it in.
""")

# =============================================================================
md("""
## 8. Stratified Train/Test Split and Multicollinearity Check

### 8.1 The split comes first

`Train.csv` is split **80% training / 20% holdout**, stratified on the target so both parts keep the
12% claim rate. The split is done on the **raw** rows: every step that learns from data (imputation,
scaling, encoding, resampling, tuning, threshold choice) happens later inside the pipeline, using the
training part only. The holdout set is touched exactly once, in Section 11.
""")
code("""
X = train_raw.drop(columns=TARGET)
y = train_raw[TARGET]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, stratify=y,
                                                    random_state=RANDOM_STATE)
display(pd.DataFrame({'rows': [len(X_train), len(X_test)],
                      'claim_rate_%': [y_train.mean() * 100, y_test.mean() * 100]},
                     index=['training set', 'holdout test set']).round(2))
""")
md("""
### 8.2 Multicollinearity

**What it is:** two or more input features carry almost the same information.

**When it matters:** for **linear models** (Logistic Regression), correlated inputs make the
coefficients unstable and hard to interpret. **Tree ensembles** (Random Forest, XGBoost, LightGBM,
CatBoost) choose one feature at each split, so their *predictions* are essentially unaffected,
although importance can be shared between duplicate features. Because Logistic Regression is one of
the candidate models, and because importance charts must be readable, we check it.

The check uses only the **training rows**, with a simple training-median fill for Age purely for
this calculation. VIF above 5 is a warning; above 10 is serious.
""")
code("""
train_clean = clean_policies(X_train, lookup)
vif_cols = ['Age', 'No_Pol', 'Policy_Duration_Days', 'Policy_Start_Month', 'Policy_Start_Quarter']
vif_data = train_clean[vif_cols].fillna(train_clean[vif_cols].median())

fig, ax = plt.subplots(figsize=(7, 5.5))
sns.heatmap(vif_data.corr(), annot=True, fmt='.2f', cmap='RdBu_r', vmin=-1, vmax=1, center=0, square=True, ax=ax)
ax.set_title('Correlation between numeric features (training set)')
save_fig('correlation_heatmap'); plt.show()

vif_matrix = add_constant(vif_data)
vif = pd.DataFrame({'VIF': [variance_inflation_factor(vif_matrix.values, i)
                            for i in range(1, vif_matrix.shape[1])]}, index=vif_cols).round(2)
display(vif.assign(verdict=np.where(vif['VIF'] > 10, 'Serious', np.where(vif['VIF'] > 5, 'Warning', 'OK'))))

vif_after = add_constant(vif_data.drop(columns='Policy_Start_Quarter'))
display(pd.DataFrame({'VIF after dropping Quarter': [variance_inflation_factor(vif_after.values, i)
                                                     for i in range(1, vif_after.shape[1])]},
                     index=vif_after.columns[1:]).round(2))
""")
md("""
**Result and decision:** `Policy_Start_Month` and `Policy_Start_Quarter` are almost perfectly
correlated and both show serious VIF. Quarter adds nothing that month does not already say, so
**`Policy_Start_Quarter` is excluded from the model**. After removing it, every VIF is close to 1,
meaning the remaining numeric features each carry distinct information.

For the one-hot encoded categories, the classic "dummy variable trap" (perfect collinearity when all
categories of a feature are included together with an intercept) is handled by the regularisation
built into scikit-learn's Logistic Regression and is irrelevant for the tree models.
""")

# =============================================================================
md("""
## 9. Leakage-Free Preprocessing Pipeline and Model Comparison

### 9.1 Design choices

| Choice | Instead of | Why |
|---|---|---|
| One `Pipeline` from raw row to prediction (cleaning, imputing, scaling, encoding, model) | Manual steps on the whole DataFrame | Every learned statistic is re-fitted inside each training fold, so no holdout information leaks. The same object is saved and used by the app. |
| `OneHotEncoder(handle_unknown='infrequent_if_exist', min_frequency=20)` | `LabelEncoder` | `LabelEncoder` turns names into numbers like Lagos = 1, Ogun = 2, Oyo = 3, implying an order that does not exist. One-hot encoding creates one yes/no column per category. Categories seen fewer than 20 times (many rare LGAs) are grouped into one "infrequent" column to prevent overfitting, and unseen categories in live data are handled safely. |
| `imblearn` `Pipeline` with SMOTE / SMOTEENN after scaling | Resampling the whole training set up front | Synthetic claim examples are generated only from the training rows of each fold, never from validation rows. |
| CatBoost on raw text categories | One-hot encoding for CatBoost | CatBoost has its own leakage-safe category encoding. |

### 9.2 Benchmark: models x imbalance strategies

Each combination is scored with **5-fold stratified cross-validation on the training set only**.
The main selection metric is **PR-AUC (Average Precision)** because it focuses on how well the rare
claim class is ranked. ROC-AUC and the F1-score at the default 0.5 cut-off are shown for reference.

Imbalance strategies compared:
- **none**: train on the data as it is.
- **weighted** (cost-sensitive learning): tell the model that missing a claim costs about 7.3 times
  more than a false alarm, without changing the data.
- **SMOTE**: create synthetic claim examples until classes are balanced.
- **SMOTEENN**: SMOTE followed by removing ambiguous examples near the class boundary.
""")
code("""
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
scoring = {'pr_auc': 'average_precision', 'roc_auc': 'roc_auc', 'f1': 'f1', 'recall': 'recall', 'precision': 'precision'}
candidates = [(m, s) for m in ['Logistic Regression', 'Random Forest', 'XGBoost', 'LightGBM']
              for s in ['none', 'weighted', 'smote', 'smoteenn']]
candidates += [('CatBoost', 'none'), ('CatBoost', 'weighted')]   # SMOTE cannot interpolate text categories

results = []
for model_name, strategy in candidates:
    scores = cross_validate(build_pipeline(model_name, strategy, lookup), X_train, y_train,
                            cv=cv, scoring=scoring,
                            n_jobs=1 if model_name == 'CatBoost' else -1)   # CatBoost already uses all cores
    results.append({'model': model_name, 'strategy': strategy,
                    **{k: scores[f'test_{k}'].mean() for k in scoring},
                    'pr_auc_std': scores['test_pr_auc'].std()})
benchmark = pd.DataFrame(results).sort_values('pr_auc', ascending=False).reset_index(drop=True)
display(benchmark.round(3))
""")
code("""
best_by_model = benchmark.loc[benchmark.groupby('model')['pr_auc'].idxmax()].sort_values('pr_auc')
fig, ax = plt.subplots(figsize=(10, 4.5))
ax.barh(best_by_model['model'] + '  (' + best_by_model['strategy'] + ')', best_by_model['pr_auc'],
        xerr=best_by_model['pr_auc_std'], color=BLUE, height=0.6, error_kw={'ecolor': GREY})
for y, v in enumerate(best_by_model['pr_auc']):
    ax.text(v + 0.012, y, f'{v:.3f}', va='center')
ax.axvline(y_train.mean(), color=GREY, ls='--', lw=1)
ax.text(y_train.mean() + 0.005, -0.6, 'random guessing', color='#666666', fontsize=9)
ax.set_xlabel('Cross-validated PR-AUC (higher is better)')
ax.set_title('Best imbalance strategy per model (5-fold CV, training set)')
plt.tight_layout(); save_fig('model_comparison'); plt.show()

strategy_view = benchmark.pivot_table(index='model', columns='strategy', values='pr_auc').round(3)
display(strategy_view)
""")
code("""
best_model_name, best_strategy = benchmark.loc[0, ['model', 'strategy']]
print(f'Selected for tuning: {best_model_name} with strategy = {best_strategy}')
""")
md("""
**What the benchmark tells us**

- Gradient-boosted tree ensembles rank claims best; all models are far above random guessing
  (a PR-AUC equal to the 12% claim rate).
- **SMOTE and SMOTEENN do not beat simpler options.** Generating synthetic policies from one-hot
  encoded data creates unrealistic in-between records, and SMOTEENN discards real data. They also
  distort predicted probabilities, which matters because the app shows a risk percentage.
- Cost-sensitive weighting changes the default 0.5 cut-off behaviour (higher recall, lower
  precision) but barely changes the *ranking* quality (PR-AUC). Since the decision threshold is
  optimised separately in Section 10, the ranking quality is what matters for model choice.
""")

# =============================================================================
md("""
## 10. Hyperparameter Tuning, Calibration and Out-of-Fold Threshold Optimisation

### 10.1 Tuning

A randomised search tries 30 hyperparameter combinations (12 for the slower CatBoost) for the selected model, each scored by
5-fold cross-validated PR-AUC on the **training set only**.
""")
code("""
search_spaces = {
    'Logistic Regression': {'model__C': np.logspace(-3, 1, 30)},
    'Random Forest': {'model__n_estimators': [200, 300, 500], 'model__max_depth': [None, 6, 10, 16],
                      'model__min_samples_leaf': [1, 3, 5, 10, 20], 'model__max_features': ['sqrt', 0.3, 0.5]},
    'XGBoost': {'model__n_estimators': [200, 300, 500, 800], 'model__learning_rate': [0.01, 0.03, 0.05, 0.1],
                'model__max_depth': [3, 4, 5, 6], 'model__min_child_weight': [1, 3, 5, 10],
                'model__subsample': [0.7, 0.8, 0.9, 1.0], 'model__colsample_bytree': [0.6, 0.8, 1.0],
                'model__reg_lambda': [0.5, 1, 3, 10]},
    'LightGBM': {'model__n_estimators': [200, 300, 500, 800], 'model__learning_rate': [0.01, 0.03, 0.05, 0.1],
                 'model__num_leaves': [7, 15, 31, 63], 'model__min_child_samples': [10, 20, 40, 80],
                 'model__subsample': [0.7, 0.8, 0.9, 1.0], 'model__colsample_bytree': [0.6, 0.8, 1.0],
                 'model__reg_lambda': [0, 1, 5, 10]},
    'CatBoost': {'model__iterations': [200, 300, 500], 'model__learning_rate': [0.03, 0.05, 0.1],
                 'model__depth': [4, 5, 6], 'model__l2_leaf_reg': [1, 3, 5, 10]},
}
search = RandomizedSearchCV(build_pipeline(best_model_name, best_strategy, lookup),
                            search_spaces[best_model_name],
                            n_iter=12 if best_model_name == 'CatBoost' else 30,  # CatBoost is slow to train
                            scoring='average_precision',
                            cv=cv, random_state=RANDOM_STATE, refit=True,
                            n_jobs=1 if best_model_name == 'CatBoost' else -1)
search.fit(X_train, y_train)
best_params = {k.replace('model__', ''): v for k, v in search.best_params_.items()}
default_score = benchmark.loc[0, 'pr_auc']
print(f'CV PR-AUC before tuning: {default_score:.4f}  |  after tuning: {search.best_score_:.4f}')
display(pd.Series(best_params, name='best value').to_frame())
""")
md("""
### 10.2 Probability calibration

Tree ensembles, especially when trained with class weights, produce scores that rank well but are not
true probabilities. **Isotonic calibration** (fitted with internal cross-validation on the training
set) re-maps the scores so that a predicted 30% means roughly 30 in 100 such policies claim. This is
measured with the **Brier score** (the mean squared gap between predicted probability and the actual
0/1 outcome; lower is better).

### 10.3 Choosing the decision threshold out-of-fold

The model outputs a probability; the business needs a yes/no flag. The cut-off is chosen to
**maximise the F1-score** using **out-of-fold** predictions: every training policy is scored by a
model that did not see it during fitting. The holdout set is never used for this choice.
""")
code("""
tuned_pipeline = search.best_estimator_
calibrated = CalibratedClassifierCV(tuned_pipeline, method='isotonic', cv=5)

oof_raw = cross_val_predict(tuned_pipeline, X_train, y_train, cv=cv, method='predict_proba')[:, 1]
oof_cal = cross_val_predict(calibrated, X_train, y_train, cv=cv, method='predict_proba')[:, 1]
display(pd.DataFrame({
    'PR-AUC': [average_precision_score(y_train, oof_raw), average_precision_score(y_train, oof_cal)],
    'ROC-AUC': [roc_auc_score(y_train, oof_raw), roc_auc_score(y_train, oof_cal)],
    'Brier score': [brier_score_loss(y_train, oof_raw), brier_score_loss(y_train, oof_cal)],
    'mean predicted risk': [oof_raw.mean(), oof_cal.mean()],
    'actual claim rate': [y_train.mean()] * 2,
}, index=['uncalibrated (out-of-fold)', 'isotonic-calibrated (out-of-fold)']).round(4))

precision, recall, thresholds = precision_recall_curve(y_train, oof_cal)
f1_values = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-9, None)
best_idx = int(np.nanargmax(f1_values))
threshold = float(thresholds[best_idx])
print(f'Chosen threshold = {threshold:.3f}  (out-of-fold F1 = {f1_values[best_idx]:.3f}, '
      f'precision = {precision[best_idx]:.3f}, recall = {recall[best_idx]:.3f})')

fig, ax = plt.subplots(figsize=(9, 4.5))
ax.plot(thresholds, precision[:-1], color=BLUE, lw=2, label='Precision')
ax.plot(thresholds, recall[:-1], color=ORANGE, lw=2, label='Recall')
ax.plot(thresholds, f1_values, color='#00b894', lw=2, label='F1-score')
ax.axvline(threshold, color=GREY, ls='--', lw=1)
ax.text(threshold + 0.01, 0.95, f'chosen cut-off = {threshold:.2f}', color='#666666')
ax.set_xlabel('Decision threshold (predicted claim probability)'); ax.set_ylabel('Score')
ax.set_title('Out-of-fold precision, recall and F1 by threshold (training set)')
ax.set_xlim(0, 1); ax.legend(loc='center right')
plt.tight_layout(); save_fig('threshold_selection'); plt.show()
""")
md("""
**Calibration result:** class weighting made the raw scores far too high (average predicted risk
30.9% against a real claim rate of 12.1%). Isotonic calibration brings the average back to 12.1% and
cuts the Brier score from 0.154 to 0.090, at the cost of a negligible change in ranking (PR-AUC 0.362
to 0.356). The app's risk percentages can therefore be read at face value.

**Why F1?** No cost figures for a missed claim versus an unnecessary review were available, so F1 is
the balanced choice. If management later supplies costs (for example "a missed early claim costs ten
times a document review"), the threshold can be re-derived from the same out-of-fold predictions
without retraining.
""")

# =============================================================================
md("""
## 11. Final Evaluation on the Untouched Holdout Test Set

The calibrated model is fitted on the full training set, then scored **once** on the 20% holdout.

**How to read the metrics**

- **ROC-AUC / PR-AUC:** ranking quality across all thresholds.
- **Recall:** share of real early claims that the flag catches.
- **Precision:** share of flagged policies that really claim.
- **False Positive Rate:** share of good policies that would be sent for extra review unnecessarily.
- **Brier score:** accuracy of the predicted probabilities (lower is better).
""")
code("""
calibrated.fit(X_train, y_train)
test_proba = calibrated.predict_proba(X_test)[:, 1]
test_pred = (test_proba >= threshold).astype(int)
tn, fp, fn, tp = confusion_matrix(y_test, test_pred).ravel()

holdout_metrics = {
    'ROC-AUC': roc_auc_score(y_test, test_proba),
    'PR-AUC': average_precision_score(y_test, test_proba),
    'F1-score': f1_score(y_test, test_pred),
    'Recall': recall_score(y_test, test_pred),
    'Precision': precision_score(y_test, test_pred),
    'False Positive Rate': fp / (fp + tn),
    'Brier score': brier_score_loss(y_test, test_proba),
}
display(pd.Series(holdout_metrics, name='holdout value').round(4).to_frame())
print(f'Baseline PR-AUC (random ranking) = claim rate = {y_test.mean():.3f}')
""")
code("""
fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
fpr, tpr, _ = roc_curve(y_test, test_proba)
axes[0].plot(fpr, tpr, color=BLUE, lw=2, label=f"Model (AUC = {holdout_metrics['ROC-AUC']:.3f})")
axes[0].plot([0, 1], [0, 1], color=GREY, ls='--', lw=1, label='Random')
axes[0].set_xlabel('False Positive Rate'); axes[0].set_ylabel('True Positive Rate (Recall)')
axes[0].set_title('ROC curve (holdout)'); axes[0].legend(loc='lower right')

p, r, _ = precision_recall_curve(y_test, test_proba)
axes[1].plot(r, p, color=BLUE, lw=2, label=f"Model (PR-AUC = {holdout_metrics['PR-AUC']:.3f})")
axes[1].axhline(y_test.mean(), color=GREY, ls='--', lw=1, label=f'Random ({y_test.mean():.3f})')
axes[1].set_xlabel('Recall'); axes[1].set_ylabel('Precision')
axes[1].set_title('Precision-Recall curve (holdout)'); axes[1].legend(loc='upper right')

ConfusionMatrixDisplay(confusion_matrix(y_test, test_pred), display_labels=['No claim', 'Claim']).plot(
    ax=axes[2], cmap='Blues', colorbar=False, values_format=',d')
axes[2].set_title(f'Confusion matrix at threshold {threshold:.2f}')
axes[2].grid(False)
plt.tight_layout(); save_fig('holdout_evaluation'); plt.show()
""")
md("""
**Reading the holdout results**

- The holdout scores match the cross-validated scores closely (PR-AUC 0.352 vs 0.356 out-of-fold;
  ROC-AUC 0.824 vs 0.813), so the model is **not overfitting**.
- At the chosen threshold the model catches about **63% of early claims** (recall). Roughly **31% of
  flagged policies go on to claim**, two and a half times the 12% base rate, so underwriter reviews are
  far better targeted than random checks.
- The price is that about **19% of non-claiming policies are flagged** (False Positive Rate). For a
  document or inspection check, that is a reasonable trade-off; if reviews are expensive, the threshold
  can be raised to flag fewer policies at the cost of lower recall.

### 11.1 Top risk drivers

**Permutation importance** measures how much holdout PR-AUC drops when one raw input column is
randomly shuffled. It works on the original business columns (not the many one-hot columns), so
it is easy to explain to non-technical stakeholders.
""")
code("""
perm = permutation_importance(calibrated, X_test, y_test, scoring='average_precision',
                              n_repeats=10, random_state=RANDOM_STATE, n_jobs=1)
importance = (pd.DataFrame({'importance': perm.importances_mean, 'std': perm.importances_std}, index=X_test.columns)
              .drop(index=['ID', 'First Transaction Date']).sort_values('importance'))
fig, ax = plt.subplots(figsize=(10, 5))
ax.barh(importance.index, importance['importance'], xerr=importance['std'], color=BLUE, height=0.6,
        error_kw={'ecolor': GREY})
ax.set_xlabel('Drop in holdout PR-AUC when the column is shuffled')
ax.set_title('Top drivers of early-claim risk (permutation importance)')
plt.tight_layout(); save_fig('feature_importance'); plt.show()
display(importance.sort_values('importance', ascending=False).round(4))
""")
md("""
**Takeaway:** `ProductName` dominates, followed by `Age` and vehicle make. The policy dates matter
through the engineered duration and start month. Location and colour add little once product is
known, because their missingness largely mirrors the product and sales channel. A bar close to zero
(or slightly negative) means the model would perform just as well without that column.
""")

# =============================================================================
md("""
## 12. Model Persistence and Verification

The whole calibrated pipeline (cleaning, preprocessing and model) is saved as **one** `.joblib` file,
together with a small metadata file holding the decision threshold and the holdout metrics. The app
needs only these two files: no training CSV is required at scoring time.
""")
code("""
model_dir = PROJECT_ROOT / 'model'
model_dir.mkdir(exist_ok=True)
joblib.dump(calibrated, model_dir / 'claim_model.joblib', compress=3)

metadata = {
    'model': best_model_name,
    'imbalance_strategy': best_strategy,
    'best_params': {k: (v.item() if hasattr(v, 'item') else v) for k, v in best_params.items()},
    'calibration': 'isotonic, 5-fold',
    'threshold': round(threshold, 4),
    'threshold_rule': 'maximise out-of-fold F1 on the training set',
    'cv_pr_auc_tuned': round(float(search.best_score_), 4),
    'holdout_metrics': {k: round(float(v), 4) for k, v in holdout_metrics.items()},
    'training_rows': int(len(X_train)),
    'holdout_rows': int(len(X_test)),
    'claim_rate_train': round(float(y_train.mean()), 4),
    'scikit_learn_version': sklearn.__version__,
    # Cleaned category labels, used only to populate the app's drop-down lists.
    'input_options': {c: sorted(train[c].dropna().unique().tolist())
                      for c in ['Gender', 'ProductName', 'Car_Category', 'Subject_Car_Make',
                                'Subject_Car_Colour', 'LGA_Name', 'State']},
}
(model_dir / 'model_metadata.json').write_text(json.dumps(metadata, indent=2))
print(f"Saved model: {(model_dir / 'claim_model.joblib').stat().st_size / 1e6:.1f} MB")
display(pd.Series(metadata['holdout_metrics']).to_frame('holdout'))
""")
code("""
# Reload from disk and confirm the reloaded pipeline gives identical predictions.
reloaded = joblib.load(model_dir / 'claim_model.joblib')
saved_threshold = json.loads((model_dir / 'model_metadata.json').read_text())['threshold']
sample = X_test.iloc[[0]]
sample_proba = reloaded.predict_proba(sample)[0, 1]
display(sample)
print(f'Predicted claim probability: {sample_proba:.1%}  ->  '
      f"{'HIGH RISK: refer to underwriter' if sample_proba >= saved_threshold else 'Standard risk'}"
      f'  (actual outcome: {y_test.iloc[0]})')
assert np.allclose(reloaded.predict_proba(X_test)[:, 1], test_proba), 'Reloaded model differs!'
print('Reloaded pipeline reproduces the holdout predictions exactly.')
""")

# =============================================================================
md("""
## 13. Live Batch Scoring Demo on `Test.csv`

`Test.csv` is loaded now, for the first time, straight from GitHub. The raw rows go directly into the
saved pipeline, which applies the same stateless cleaning rules and the preprocessing learned from
the training set. This mirrors how new policies would be scored in production.
""")
code("""
test_raw = pd.read_csv(TEST_URL)
print(f'Test.csv: {test_raw.shape[0]:,} unlabelled policies; target column present: {TARGET in test_raw.columns}')

scored = test_raw[['ID', 'ProductName', 'Gender', 'Age', 'State']].copy()
scored['claim_probability'] = reloaded.predict_proba(test_raw)[:, 1].round(4)
scored['predicted_claim'] = (scored['claim_probability'] >= saved_threshold).astype(int)
scored['risk_band'] = pd.cut(scored['claim_probability'], [-0.01, 0.05, saved_threshold, 1.0],
                             labels=['Low', 'Medium', 'High'])
scored.to_csv(PROJECT_ROOT / 'data' / 'test_predictions.csv', index=False)

display(scored.sort_values('claim_probability', ascending=False).head(10))
display(scored['risk_band'].value_counts().to_frame('policies').T)
print(f"Flagged for underwriter review: {scored['predicted_claim'].sum():,} of {len(scored):,} "
      f"({scored['predicted_claim'].mean():.1%}); mean predicted risk {scored['claim_probability'].mean():.1%}")
""")
md("""
**Takeaway:** the saved pipeline scores raw, unseen policies end to end, including messy values such as
`Age = 120` and `NO GENDER`. The average predicted risk on `Test.csv` (10.9%) is close to the
training claim rate (12.1%), and about one in five policies (20.5%) would be referred for review. The
highest-risk policies are dominated by `Muuve`, the product highlighted in the EDA. The scored file is
saved as `data/test_predictions.csv`.
""")

# =============================================================================
md("""
## 14. Actionable Business Recommendations

1. **Make product type the first underwriting checkpoint.** `Muuve` (69.9%), `CVTP` (25.6%) and
   `Car Plus` (21.2%) carry early-claim rates far above the 12% average. Review their pricing, deductibles (excess) and
   acceptance criteria; consider a waiting period or higher excess in the first 90 days.
2. **Refer high-risk applications automatically.** Use the model's risk flag (threshold about 20%,
   chosen by F1) to route policies to an underwriter for extra checks: vehicle inspection, proof of
   ownership, photos and prior-claims history. On the holdout set this catches about 63% of early
   claims, while about 19% of good policies are referred.
3. **Fix data capture at the point of sale.** Over half of policies have no location or colour, and
   many ages are system defaults (for example 120, meaning a default birth year of 1890). Make these
   fields mandatory with drop-down lists of official States, LGAs and vehicle makes. Better data will
   directly improve risk scoring and fraud detection.
4. **Treat companies, young drivers and multi-policy customers as separate segments.** Company
   accounts claim at 33.9%, customers with four or more policies at 26.1%, and under-25s at 19.8%.
   They deserve their own pricing, excess and claims rules.
5. **Monitor and refresh the model.** Track the claim rate of flagged and unflagged policies every
   month, watch for drift (for example new products or channels), and retrain at least yearly. Use
   policies with a fully observed 3-month window when retraining, so late-year policies are not
   under-counted.
6. **Use probabilities, not only yes/no flags.** Because the scores are calibrated, the predicted
   probability can feed pricing (risk loading) and loss-ratio forecasting, not just referral decisions.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
}
out = Path(__file__).resolve().parent / "auto_insurance_claim_prediction.ipynb"
nbf.write(nb, out)
print(f"Wrote {out} with {len(cells)} cells")
