"""Generates notebooks/auto_insurance_claim_prediction.ipynb from the cell list below.

Keeping the notebook source in a script makes the narrative easy to review and
re-generate. Run:  python notebooks/build_notebook.py
Then execute it:   jupyter nbconvert --to notebook --execute --inplace notebooks/auto_insurance_claim_prediction.ipynb
"""

from pathlib import Path

import nbformat as nbf

APP_URL_TEXT = "https://moto-insurance-claim-predictor.streamlit.app"

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


# =============================================================================
md("""
# AutoInland Vehicle Insurance: Predicting Claims in the Next Three Months

## 1. Business Context

### 1.1 Introduction

AutoInland is a West African insurer focused on motor (vehicle) insurance, with most of its book in
Nigeria. An insurer has very few points of contact with its customers, and one of the most valuable
is the **filing and settlement of a claim**. When a claim arrives and the claims team is not ready,
customers wait, service levels fall and satisfaction suffers.

AutoInland wants to **anticipate claims demand**: to know, for each customer, how likely they are to
submit a claim in the next three months, and, across the book, **how many claims to expect**. That
lets the company plan staff and money ahead of time, contact likely claimants early, and keep the
customer experience positive. Claims in the first three months of a policy also matter financially:
the insurer has earned only a small part of the premium when it pays out.

**The question this project answers:** using only the information available when a policy starts,
how likely is this customer to file a claim within the first three months (`target = 1`) or not
(`target = 0`)?

**The data:** 12,079 historical policies (almost all starting in 2010) with the known outcome
(`Train.csv`), 1,202 new policies without the outcome (`Test.csv`), an official list of Nigerian Local
Government Areas (LGAs) and their States, and a data dictionary.

### 1.2 Objectives

Each objective below is traced through the analysis to an insight and a recommendation (Section 14).

| No. | Objective | Where it is answered |
|---|---|---|
| **O1** | Make the policy data trustworthy: clean and standardise messy real-world records with transparent rules that are applied identically to new policies. | Sections 3 to 6 |
| **O2** | Identify which customer, vehicle and policy characteristics drive claims in the first three months. | Section 7 |
| **O3** | Build a leakage-free model that ranks customers by claim likelihood, and measure it honestly on policies it has never seen (including identical copies). | Sections 8 to 11 |
| **O4** | Turn individual probabilities into a reliable **forecast of claims volume** for planning staff and money. | Sections 10, 11 and 13 |
| **O5** | Package the model as one saved pipeline and a web app that the claims and customer-service teams can use, with clear risk tiers and actions. | Sections 12 and 13 |

### 1.3 Plain-English Glossary

| Term | Meaning |
|---|---|
| **Policy inception** | The date the insurance cover starts. |
| **Claim** | A request by the policyholder for the insurer to pay for a covered loss. |
| **Claims volume** | The number of claims the company receives in a period. |
| **Underwriter** | The insurance professional who decides whether to accept a risk and on what terms. |
| **Holdout test set** | A slice of data hidden from the model during building, used once at the end to measure real-world performance honestly. |
| **Data leakage** | When information from the holdout set (or from the future) sneaks into model training, making results look better than they will be in practice. |
| **Identical profiles** | Policies with exactly the same recorded details (only the ID differs). If one copy is in training and the other in the holdout set, the holdout score is flattered. |
| **Class imbalance** | One outcome is much rarer than the other. Here only about 12 in 100 policies claim. |
| **Precision** | Of the customers the model flags as likely claimants, the share who really claim. |
| **Recall** | Of the customers who really claim, the share the model flags. |
| **False positive rate** | Of the customers who do not claim, the share flagged anyway. |
| **F1-score** | One number that balances precision and recall (their harmonic mean). |
| **ROC-AUC** | The probability that the model scores a random claimant above a random non-claimant (0.5 = coin toss, 1.0 = perfect). |
| **PR-AUC (average precision)** | Summarises precision across all recall levels. More informative than ROC-AUC when claims are rare. |
| **Calibration** | Making sure a predicted "30%" really means about 30 in 100 such customers claim. Essential for forecasting claims volume. |
| **Brier score** | The average squared gap between predicted probability and the actual 0/1 outcome (lower is better). |
| **Lift** | How many times more claims a group contains than a random group of the same size. |
| **VIF (Variance Inflation Factor)** | How much a numeric feature is explained by the other features. High VIF means features repeat each other. |
| **SMOTE** | Synthetic Minority Over-sampling Technique: creates artificial examples of the rare class to balance training data. |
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
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import (average_precision_score, confusion_matrix, ConfusionMatrixDisplay,
                             precision_recall_curve, roc_auc_score, roc_curve)
from sklearn.model_selection import RandomizedSearchCV, cross_validate, train_test_split

# --- Project source code (cleaning rules, pipeline builders, validation helpers) ---
PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
sys.path.insert(0, str(PROJECT_ROOT))
from src.cleaning import build_location_lookup, clean_policies, profile_key
from src.config import (APP_URL, DEFINITIONS_URL, MONTH_FEATURE, RANDOM_STATE, STATES_URL, TARGET,
                        TEST_SIZE, TEST_URL, TRAIN_URL)
from src.evaluation import (cost_threshold, crossfit_calibrated, decile_lift, expected_claims,
                            f1_threshold, fit_calibrated_model, group_cv, group_holdout_split,
                            oof_scores, operating_table, probability_report)
from src.pipeline import build_pipeline

# --- Display and chart style ---
pd.set_option('display.max_columns', 50)
pd.set_option('display.width', 200)
BLUE, ORANGE, GREY, NAVY = '#257de0', '#f47230', '#9c9c9c', '#14213d'
sns.set_theme(style='whitegrid', font_scale=1.05)
plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#666666', 'grid.color': '#e6e6e6'})
FIG_DIR = PROJECT_ROOT / 'presentation' / 'figures'
FIG_DIR.mkdir(parents=True, exist_ok=True)
save_fig = lambda name: plt.savefig(FIG_DIR / f'{name}.png', dpi=200, bbox_inches='tight')
results = {}   # key numbers collected for the slide deck and the PDF report (saved in Section 13)

print(f'pandas {pd.__version__} | scikit-learn {sklearn.__version__} | Python {sys.version.split()[0]}')
""")

# =============================================================================
md("""
## 3. Data Loading (Directly from this Project's GitHub Repository) and Initial Inspection

All files are read from this repository's own GitHub raw URLs, so anyone can re-run the notebook
without copying files onto their computer.

**Why `Test.csv` is kept separate.** `Test.csv` holds 1,202 policies **without** a `target` column:
they are the "live" customers we want to score. Merging them with `Train.csv` before splitting would
let information about the scoring population leak into training, and the rows cannot be evaluated
anyway. All learning and evaluation therefore uses `Train.csv` only. `Test.csv` is loaded at the very
end (Section 13) and scored with the saved pipeline.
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
claim_rate = train_raw[TARGET].mean()
print(f'Overall claim rate: {claim_rate:.2%}  |  non-claims per claim: {(1 - claim_rate) / claim_rate:.1f} : 1')
print('First Transaction Date identical to Policy Start Date on',
      f"{(train_raw['First Transaction Date'] == train_raw['Policy Start Date']).mean():.0%} of rows")
print('Policy start years:', pd.to_datetime(train_raw['Policy Start Date']).dt.year.value_counts().to_dict())
results['rows'] = len(train_raw); results['claim_rate'] = claim_rate
""")
md("""
### 3.1 Duplicate audit: identical policies

Every row has a unique `ID`, but many rows are **identical in every other column**. Before deciding what
to do with them, we measure them: how many groups of identical profiles exist, how many of those groups
contain both a claim and a non-claim, and what share of all claims sits inside such groups.
""")
code("""
X_all = train_raw.drop(columns=TARGET)
profile = profile_key(X_all)                       # one hash per row of every column except ID and target
group_size = pd.Series(profile).map(pd.Series(profile).value_counts())
dup_groups = train_raw.assign(profile=profile).groupby('profile')[TARGET].agg(['size', 'nunique', 'sum'])
dup_groups = dup_groups[dup_groups['size'] > 1]

dup_stats = {
    'duplicate groups (2+ identical policies)': len(dup_groups),
    'policies inside those groups': int(dup_groups['size'].sum()),
    'groups with conflicting outcomes (claim and no claim)': int((dup_groups['nunique'] > 1).sum()),
    'share of all claims inside duplicate groups': dup_groups['sum'].sum() / train_raw[TARGET].sum(),
    'largest group size': int(dup_groups['size'].max()),
}
display(pd.Series(dup_stats, name='value').to_frame())
results['duplicates'] = {k: float(v) for k, v in dup_stats.items()}
""")
md("""
**Business takeaways**

- About **12 in every 100** policies produce a claim within three months: the classes are imbalanced
  roughly 7.3 : 1, so plain accuracy would be misleading (a model that always says "no claim" is 88%
  accurate and useless).
- `First Transaction Date` is identical to `Policy Start Date` on every row, so it adds nothing and is dropped.
- **Identical profiles are common.** Over a thousand groups of policies share every recorded detail
  (likely fleet vehicles or bulk renewals bought together), and more than half of all claims sit inside
  such groups. They are real policies, so they are **kept**, but a plain random split would put twins
  on both sides of the train/holdout line and flatter the scores. Section 8 therefore keeps each group
  together.
""")

# =============================================================================
md("""
## 4. Real-World Data Cleaning and Standardisation

### 4.1 First look: distributions before any cleaning

Before fixing anything, we look at the shape of every numeric field **as it arrived**. These histograms
use fixed bins and fixed axes, and the **same** histograms are drawn again after cleaning (Section 6),
so the effect of every rule can be seen directly.

Extreme values far outside the axis (for example an age of -6,099) are drawn in the first or last bar
so that nothing is hidden; the table underneath counts them.
""")
code("""
def date_features(frame):
    start = pd.to_datetime(frame['Policy Start Date'], errors='coerce')
    end = pd.to_datetime(frame['Policy End Date'], errors='coerce')
    return pd.DataFrame({'Age': pd.to_numeric(frame['Age'], errors='coerce'),
                         'No_Pol': pd.to_numeric(frame['No_Pol'], errors='coerce'),
                         'Policy_Duration_Days': (end - start).dt.days,
                         'Policy_Start_Month': start.dt.month})

# Fixed display windows and bins, reused for the "after" histograms in Section 6.
HIST_SPEC = {
    'Age': {'bins': np.arange(-50, 341, 10), 'label': 'Age (years)'},
    'No_Pol': {'bins': np.arange(0.5, 10.6, 1), 'label': 'Number of policies held'},
    'Policy_Duration_Days': {'bins': np.arange(0, 1201, 30), 'label': 'Policy duration (days)'},
    'Policy_Start_Month': {'bins': np.arange(0.5, 12.6, 1), 'label': 'Policy start month'},
}

def draw_histograms(frame, axes, colour, title_prefix):
    for ax, (col, spec) in zip(axes, HIST_SPEC.items()):
        lo, hi = spec['bins'][0], spec['bins'][-1]
        values = frame[col].dropna().clip(lo + 1e-9, hi - 1e-9)   # out-of-window values land in the edge bars
        sns.histplot(values, bins=spec['bins'], color=colour, edgecolor='white', kde=col == 'Age', ax=ax)
        ax.set_xlim(lo, hi)
        ax.set_title(f"{title_prefix}: {col}\\nskew = {frame[col].skew():.2f}", fontsize=10)
        ax.set_xlabel(spec['label']); ax.set_ylabel('Policies')

raw_numeric = date_features(train_raw)
fig, axes = plt.subplots(1, 4, figsize=(18, 3.8))
draw_histograms(raw_numeric, axes, GREY, 'Before')
plt.tight_layout(); save_fig('histograms_before'); plt.show()

outside = {col: int(((raw_numeric[col] < spec['bins'][0]) | (raw_numeric[col] > spec['bins'][-1])).sum())
           for col, spec in HIST_SPEC.items()}
before_stats = pd.DataFrame({'min': raw_numeric.min(), 'max': raw_numeric.max(),
                             'skewness': raw_numeric.skew(), 'values outside the plotted window': pd.Series(outside)})
display(before_stats.round(2))
""")
md("""
**What the raw histograms show**

- **Age** has impossible values: negative ages (down to -6,099), a spike at exactly **120**, and a few
  at 320. A genuine customer cannot be any of these. The skewness of the raw column is meaningless
  because of them.
- **No_Pol** (number of policies held) is strongly right-skewed: most customers hold one policy.
- **Policy duration** is almost always 364 days, with a thin spread of shorter and much longer contracts.
- **Start month** is spread across the year.

The rest of this section fixes the problems with fixed rules. Every rule is **stateless**: a fixed
mapping or validity bound, with nothing calculated from the data (no averages or most-common values).
That is why it is safe to apply these rules before splitting: the same row is cleaned identically
whether it ends up in training, in the holdout set, in `Test.csv`, or typed into the app. The rules live
in `src/cleaning.py` so that the notebook, the saved pipeline and the Streamlit app share one copy.
""")
code("""
lookup = build_location_lookup(states_ref)   # official LGA -> State reference, built once
train = clean_policies(train_raw, lookup)
display(train.head())
""")

md("""
### 4.2 Gender

**Rule:** keep `Male`, `Female`, `Entity` (company accounts) and `Joint Gender`; fold the placeholder
labels `NOT STATED`, `NO GENDER`, `SEX` and blanks into one explicit `Unknown` group.
**Why:** these labels all mean "not recorded". Keeping four spellings splits one group into small
noisy pieces; filling them with the most common value (`Male`) would invent information.
""")
code("""
gender_check = pd.concat([train_raw['Gender'].fillna('(blank)').value_counts().rename('before'),
                          train['Gender'].value_counts().rename('after')], axis=1).fillna(0).astype(int)
display(gender_check)
""")

md("""
### 4.3 Age: Sentinel Values and Segment-Aware Validity Rules

Databases often store a **default value** when a field is not filled in. Below, impossible ages are
counted by recorded gender, together with the claim rate of each kind.
""")
code("""
age_flags = train_raw.assign(Gender=train_raw['Gender'].fillna('(blank)'),
                             age_band=pd.cut(train_raw['Age'], [-np.inf, 0, 17, 90, 100, 119, 120, np.inf],
                                             labels=['<=0', '1-17', '18-90', '91-100', '101-119', '120', '>120']))
display(pd.crosstab(age_flags['Gender'], age_flags['age_band']))
age_status = train.groupby('Age_Status')[TARGET].agg(policies='size', claim_rate='mean')
display(age_status.assign(claim_rate=lambda t: (t['claim_rate'] * 100).round(1)))
results['age_status'] = age_status['claim_rate'].round(4).to_dict()
""")
md("""
**Diagnosis.** `Age = 120` is concentrated in policies with a blank gender. The data is from 2010, and
120 years before 2010 is **1890**, a classic default birth year in insurance systems. `320` and the
negative ages are data-entry errors.

**Rule (segment-aware, stateless):**

| Segment | Valid age range | Reason |
|---|---|---|
| Male, Female, Joint Gender, Unknown | 18 to 90 | 18 is the Nigerian adult (voting and licensing) age. 90 keeps genuine senior policyholders. |
| Entity (company) | 1 to 100 | For a company, "age" is years in business. 100 keeps old firms while removing the sentinels 120 and 320. |

Invalid ages become **missing (NaN)** and are imputed later **inside the training pipeline** (median of
the training rows only, separately for companies and people).

**Test before you blank.** The two kinds of unusable age behave in opposite ways: the 1890 default
(`Default 120`) claims at about **21%**, while other impossible ages claim at about **5%**, against 12%
overall. Treating them as one "missing" group would average the two signals away, so the reason is kept
as a feature, `Age_Status` (`Valid`, `Default 120`, `Other Invalid`, `Not Recorded`).
""")

md("""
### 4.4 Location: `LGA_Name` and `State`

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
4. Place names that appear in more than one State in the reference file (for example Surulere) are
   resolved with verified Nigerian geography for this insurer's footprint.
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

benue_before = (train_raw['State'] == 'Benue').sum()
benue_after = (train['State'] == 'Benue State').sum()
print(f"Policies recorded as 'Benue': {benue_before:,} before cleaning, {benue_after:,} after "
      f"(the rest were Lagos and other LGAs typed against the wrong State)")
lga_examples = (pd.DataFrame({'LGA_before': train_raw['LGA_Name'], 'State_before': train_raw['State'],
                              'LGA_after': train['LGA_Name'], 'State_after': train['State']})
                .query("LGA_before in [' IFAKO', 'Ajegunle,Lagos  State', 'IBADAN NORTH EAST', 'Kosofe']")
                .drop_duplicates(subset='LGA_before'))
display(lga_examples)
display(train['State'].value_counts().head(10).to_frame('policies').T)
results['location'] = {'states_before': int(train_raw['State'].nunique()), 'states_after': int(train['State'].nunique()),
                       'lga_before': int(train_raw['LGA_Name'].nunique()), 'lga_after': int(train['LGA_Name'].nunique()),
                       'benue_before': int(benue_before), 'benue_after': int(benue_after)}
""")

md("""
### 4.5 Vehicle Make, Category and Colour

| Column | Rule | Why |
|---|---|---|
| `Subject_Car_Make` | Title case (`TOYOTA` to `Toyota`), keep true acronyms (`BMW`, `DAF`, `GMC`, `MAN`), fix typos (`Buik` to `Buick`, `Caddillac` to `Cadillac`), map model names entered as makes to their manufacturer (`Grand Cherokee` to `Jeep`, `Range Rover` to `Land Rover`). Placeholder text (`.`, `As Attached`, `Black`, `Motorcycle`) becomes one level, `Placeholder Entry`. | The same manufacturer spelled three ways looks like three brands to a model. |
| `Car_Category` | Title case; `Sedan` merged into `Saloon` (same body type; Saloon is the local term); the form label `Shape Of Vehicle Chasis` becomes `Placeholder Entry`. | Synonyms split one risk group into two. |
| `Subject_Car_Colour` | British spelling and expanded abbreviations (`Dark Gray` to `Dark Grey`, `Beige Mitalic` to `Beige Metallic`, `Ash` to `Grey`); `As Attached` becomes `Schedule Attached`. | Consistent labels. |

**Test before you blank.** "As Attached" is not a colour: it means the vehicle details sit on an attached
schedule, typically a fleet or broker list. Before deciding what to do with such entries, their claim
rate is checked (below). They turn out to be strongly informative, so they are kept as labelled levels
instead of being deleted.
""")
code("""
placeholder_check = pd.DataFrame({
    'policies': [(train_raw['Subject_Car_Colour'] == 'As Attached').sum(),
                 train_raw['Subject_Car_Colour'].isna().sum(),
                 train['Subject_Car_Make'].eq('Placeholder Entry').sum()],
    'claim_rate_%': [train_raw.loc[train_raw['Subject_Car_Colour'] == 'As Attached', TARGET].mean() * 100,
                     train_raw.loc[train_raw['Subject_Car_Colour'].isna(), TARGET].mean() * 100,
                     train.loc[train['Subject_Car_Make'].eq('Placeholder Entry'), TARGET].mean() * 100],
}, index=["Colour = 'As Attached'", 'Colour blank', "Make = placeholder ('.', 'As Attached', ...)"]).round(1)
display(placeholder_check)
vehicle_check = pd.DataFrame({
    'distinct_before': train_raw[['Subject_Car_Make', 'Car_Category', 'Subject_Car_Colour']].nunique(),
    'distinct_after': train[['Subject_Car_Make', 'Car_Category', 'Subject_Car_Colour']].nunique(),
})
display(vehicle_check)
results['schedule_attached'] = {'policies': int(placeholder_check.iloc[0, 0]), 'rate': float(placeholder_check.iloc[0, 1]),
                                'blank_rate': float(placeholder_check.iloc[1, 1])}
""")

md("""
### 4.6 Dates and Identifier Columns

New features are engineered from the dates before the raw dates are dropped:

- `Policy_Duration_Days`: end date minus start date. Most policies run a full year (364 days), but
  short-term covers behave differently.
- `Policy_Start_Month` and `Policy_Start_Quarter`: seasonality, and (as Section 7 shows) possibly a
  proxy for how much of the three-month claim window had been observed when the data was extracted.

`First Transaction Date` (a duplicate of the start date) and `ID` (an identifier with no predictive
meaning) are removed.
""")
code("""
display(train[['Policy_Duration_Days', 'Policy_Start_Month', 'Policy_Start_Quarter']].describe().T.round(1))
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
results['missing'] = missing_report[['missing_%', 'claim_rate_if_missing_%', 'claim_rate_if_present_%']].round(1).to_dict('index')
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

- **Age (missing or unusable after cleaning) and Gender (`Unknown`):** taken as a whole, the claim rate
  is about the same whether the value is present or not, which looks like MCAR. Section 4.3 showed why
  that is misleading for Age: the 1890 default claims far more and other invalid ages far less, and the
  two cancel out. The `Age_Status` feature keeps that difference; the age itself is filled with a
  training-fold median per segment (company versus person) inside the pipeline.
- **Vehicle and location fields (about 20% to 60% missing):** missingness is strongly linked to the
  outcome (p < 0.001). Policies without a recorded colour or location claim far less often than those
  with one. Missingness also depends on the product sold: `CarSafe` policies almost never record colour
  or location (**MAR**), and location fields are missing together, which points to sales channels
  that never capture them.
- Because missingness itself carries information, **no rows are dropped** and **no high-missingness
  column is filled with its most common value**. Instead:

| Column type | Treatment (inside the pipeline, learned from training folds only) | Why |
|---|---|---|
| Categorical (location, colour, make, category) | Explicit `Missing` category | Keeps the signal that "not recorded" behaves differently; avoids inventing dominance of the most common value. |
| Age | Training-fold median per segment plus `Age_Status` and a missing flag | Ages are skewed and segment-specific; the status keeps the default-age signal. |
| Numeric fields with no gaps (`No_Pol`, duration, month) | Median imputer kept as a safety net for live data | The app may receive incomplete inputs. |

Rule of thumb applied: dropping rows is only defensible for a small share of values (around 5% or
less) that are missing completely at random. None of the columns here meets both conditions.
""")

# =============================================================================
md("""
## 6. Distributions After Cleaning, Skewness Classification and Outlier Analysis

### 6.1 The same histograms, before and after

The top row repeats the raw histograms from Section 4.1; the bottom row draws the **cleaned** data with
**the same bins and axes**. Differences between the rows are the effect of the cleaning rules.
""")
code("""
clean_numeric = train[list(HIST_SPEC)]
fig, axes = plt.subplots(2, 4, figsize=(18, 7.4), sharex='col')
draw_histograms(raw_numeric, axes[0], GREY, 'Before')
draw_histograms(clean_numeric, axes[1], BLUE, 'After')
plt.tight_layout(); save_fig('histograms_before_after'); plt.show()

skew_compare = pd.DataFrame({'skew_before': raw_numeric.skew(), 'skew_after': clean_numeric.skew(),
                             'min_before': raw_numeric.min(), 'min_after': clean_numeric.min(),
                             'max_before': raw_numeric.max(), 'max_after': clean_numeric.max()}).round(2)
display(skew_compare)
results['age_skew'] = {'before': float(raw_numeric['Age'].skew()), 'after': float(clean_numeric['Age'].skew())}
""")
md("""
**Reading the before/after pairs**

- **Age:** the negative ages, the spike at 120 and the 320s are gone; what remains is a smooth,
  moderately right-skewed curve of real adult ages (and company ages). The skewness moves from a
  meaningless value driven by errors to a sensible moderate figure.
- **No_Pol, duration and start month** are unchanged: no rule touches them, because their unusual
  values are genuine (see 6.2).
""")
md("""
### 6.2 Skewness and outliers on the cleaned data

Skewness measures asymmetry. The usual rule of thumb:

| Skewness | Shape |
|---|---|
| between -0.5 and 0.5 | Approximately normal (bell-shaped) / close to normal |
| above 0.5 | Right-skewed (long tail of large values) |
| below -0.5 | Left-skewed (long tail of small values) |

Outliers are checked with the IQR rule (below Q1 - 1.5 x IQR or above Q3 + 1.5 x IQR), but every
flagged value is then judged with **domain knowledge**: a data-entry error is removed or set to missing;
a genuine extreme (for example a customer with 10 policies) is kept, because it is real business
information and tree-based models are not distorted by it.
""")
code("""
num_cols = list(HIST_SPEC)
dist = pd.DataFrame({'skewness': train[num_cols].skew(), 'kurtosis': train[num_cols].kurt()})
dist['shape'] = np.select([dist['skewness'].abs() <= 0.5, dist['skewness'] > 0.5],
                          ['Approximately normal / close to normal', 'Right-skewed'], 'Left-skewed')
q1, q3 = train[num_cols].quantile(0.25), train[num_cols].quantile(0.75)
iqr = q3 - q1
dist['iqr_outliers'] = ((train[num_cols] < q1 - 1.5 * iqr) | (train[num_cols] > q3 + 1.5 * iqr)).sum()
dist['iqr_outlier_%'] = (dist['iqr_outliers'] / train[num_cols].notna().sum() * 100).round(1)
display(dist.round(2))

fig, axes = plt.subplots(1, 3, figsize=(15, 3))
for ax, col in zip(axes, ['Age', 'No_Pol', 'Policy_Duration_Days']):
    sns.boxplot(x=train[col], color=BLUE, ax=ax, flierprops={'markerfacecolor': ORANGE, 'markersize': 4})
    ax.set_title(col)
plt.tight_layout(); plt.show()
display(train['No_Pol'].value_counts().sort_index().to_frame('policies').T)
display(train.loc[train['Policy_Duration_Days'] > 400, ['Policy_Duration_Days', 'ProductName', TARGET]]
        .sort_values('Policy_Duration_Days').tail(6))
""")
md("""
**Interpretation**

- **Age (valid values only)** is **moderately right-skewed**: most policyholders are 35 to 50, with a
  tail of older customers. The impossible values were already removed in Section 4.3, so the remaining
  IQR "outliers" (older but valid adults, and young company ages) are genuine and kept.
- **No_Pol** is **strongly right-skewed**: most customers hold one policy, a few hold up to 10. Because
  over three-quarters of customers hold exactly one policy, Q1 = Q3 = 1 and the IQR is zero, so the IQR
  rule flags *every* customer with two or more policies. This shows why the IQR rule must be checked with
  domain sense: these are real multi-policy (often fleet) customers, and Section 7 shows they are
  genuinely riskier, so they are kept, not capped.
- The same zero-IQR effect applies to **Policy_Duration_Days**: almost every policy runs 364 days, so any
  other term is "flagged". The flagged values are genuine short-term covers and a handful of multi-year
  legacy contracts. These are real contract terms, not errors, so they are kept.
- **Policy_Start_Month** is roughly uniform, so its skewness is close to zero.

**Should we transform skewed features (log / Yeo-Johnson)?** Only linear models are sensitive to skew.
The models compared below include Logistic Regression (where standard scaling is applied) and tree
ensembles, which split on rank order and are unaffected by skew or extreme values. Since the winning
family is tree-based (Section 9), no power transform is needed.
""")

# =============================================================================
md("""
## 7. Exploratory Data Analysis: Key Drivers of Claims (Objective O2)

Each chart shows the **claim rate** (bars) for a group, with the number of policies (n). The dashed line
is the portfolio average (about 12%). Orange bars are above average, blue bars below.
""")
code("""
overall_rate = train[TARGET].mean() * 100

def claim_rate_table(column, min_count=30, frame=None):
    frame = train if frame is None else frame
    t = frame.groupby(column, dropna=False)[TARGET].agg(['mean', 'size'])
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
results['product_rates'] = claim_rate_table('ProductName')['mean'].round(1).to_dict()
results['product_counts'] = claim_rate_table('ProductName')['size'].to_dict()
results['category_rates'] = claim_rate_table('Car_Category').rename(index={np.nan: 'Missing'})['mean'].round(1).to_dict()
""")
md("""
**Takeaways**

- The **product sold is the single strongest signal**. `Muuve` policies claim at about **70%** (almost
  six times the average), `CVTP` at about 26% and `Car Plus` at about 21%, while `CarSafe` almost never
  claims early (0.4%). Claims demand is concentrated in a few products.
- **Commercial vehicles** (mini buses, pick-ups, trucks) claim about twice as often as saloons and jeeps.
  Policies with no recorded category claim least, echoing the missing-data pattern in Section 5.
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
results['gender_rates'] = claim_rate_table('Gender')['mean'].round(1).to_dict()
results['age_band_rates'] = t['mean'].round(1).to_dict()
""")
md("""
**Takeaways**

- **Company accounts (`Entity`) claim at about 34%**, nearly three times the rate of individuals.
  Corporate and fleet customers are a distinct, high-demand segment.
- **Younger policyholders claim more:** the claim rate falls steadily from about 20% for under-25s to
  about 6% for those aged 65 and above.
""")
code("""
fig, axes = plt.subplots(1, 3, figsize=(19, 4.8))
t = train.groupby('Policy_Start_Month')[TARGET].agg(['mean', 'size']); t['mean'] *= 100
axes[0].plot(t.index, t['mean'], color=BLUE, lw=2, marker='o', markersize=8)
axes[0].axhline(overall_rate, color=GREY, ls='--', lw=1)
axes[0].set_xticks(range(1, 13))
axes[0].set_title('Claim rate by policy start month (2010)')
axes[0].set_xlabel('Start month'); axes[0].set_ylabel('Claim rate (%)')
results['month_rates'] = t['mean'].round(1).to_dict()

t = train.groupby(train['No_Pol'].clip(upper=4))[TARGET].agg(['mean', 'size']); t['mean'] *= 100
axes[1].bar(['1', '2', '3', '4+'], t['mean'], color=[ORANGE if v > overall_rate else BLUE for v in t['mean']], width=0.6)
for x, (v, n) in enumerate(zip(t['mean'], t['size'])):
    axes[1].text(x, v + 0.3, f'{v:.1f}%\\n(n={n:,})', ha='center', fontsize=9)
axes[1].axhline(overall_rate, color=GREY, ls='--', lw=1)
axes[1].set_title('Claim rate by number of policies held'); axes[1].set_xlabel('Policies held')
results['no_pol_rates'] = dict(zip(['1', '2', '3', '4+'], t['mean'].round(1)))

duration_band = pd.cut(train['Policy_Duration_Days'], [0, 90, 360, 366, np.inf],
                       labels=['Up to 90 days', '91-360 days', 'Annual (361-366)', 'Over a year'])
t = train.groupby(duration_band, observed=True)[TARGET].agg(['mean', 'size']); t['mean'] *= 100
axes[2].bar(t.index.astype(str), t['mean'], color=[ORANGE if v > overall_rate else BLUE for v in t['mean']], width=0.6)
for x, (v, n) in enumerate(zip(t['mean'], t['size'])):
    axes[2].text(x, v + 0.3, f'{v:.1f}%\\n(n={n:,})', ha='center', fontsize=9)
axes[2].axhline(overall_rate, color=GREY, ls='--', lw=1)
axes[2].set_title('Claim rate by policy duration'); axes[2].set_xlabel('Policy term')
plt.tight_layout(); save_fig('claim_rate_month_policies'); plt.show()
results['duration_rates'] = t['mean'].round(1).to_dict()
""")
md("""
**Takeaways**

- The claim rate **falls steadily through 2010**, from about 16% for January starts to about 7% for
  December starts. This is **consistent with a reporting lag** (a policy that started in December had less
  time for a claim to be recorded before the data was extracted), although it could also reflect genuine
  seasonality. The difference matters: if it is a recording artefact, a model that leans on the start
  month will under-forecast claims for late-year policies. Section 10 tests this with an out-of-time check.
- Customers holding **more policies claim more often** (about 11% with one policy against about 26%
  with four or more): more vehicles on the road, more chances to claim.
- **Sub-annual policies** (91 to 360 days) claim noticeably more than standard annual covers.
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
**Takeaway:** policies **with a recorded location** claim noticeably more often than those without
one. The "missing location" group behaves like a separate sales channel (dominated by `CarSafe`),
which supports keeping `Missing` as its own category rather than filling it in. Among States with
enough policies, several south-western and south-southern States sit well above average; small States
should be read with caution.
""")

# =============================================================================
md("""
## 8. Group-Aware Train/Test Split and Multicollinearity Check

### 8.1 The split comes first, and keeps identical policies together

`Train.csv` is split **80% training / 20% holdout**, stratified on the target so both parts keep the
12% claim rate. Section 3.1 showed that many policies have identical twins. With a plain random split,
twins land on both sides: the model then "recognises" holdout rows it has effectively already seen,
and the holdout score is too optimistic. The split below is **group-aware**: every group of identical
profiles goes entirely to training or entirely to the holdout set. The same rule is used for every
cross-validation fold later on.

The split is done on the **raw** rows: every step that learns from data (imputation, scaling, encoding,
resampling, tuning, calibration, threshold choice) happens later inside the pipeline, using the training
part only. The holdout set is touched exactly once, in Section 11.
""")
code("""
X = train_raw.drop(columns=TARGET)
y = train_raw[TARGET]
groups = profile_key(X)

# For comparison only: how many holdout claims would have an identical twin in training with a random split?
Xr_train, Xr_test, yr_train, yr_test = train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
random_overlap = pd.Series(profile_key(Xr_test)).isin(set(profile_key(Xr_train))).to_numpy()

X_train, X_test, y_train, y_test, groups_train = group_holdout_split(X, y, groups, TEST_SIZE, RANDOM_STATE)
group_overlap = pd.Series(profile_key(X_test)).isin(set(groups_train)).to_numpy()

split_check = pd.DataFrame({
    'training rows': [len(Xr_train), len(X_train)],
    'holdout rows': [len(Xr_test), len(X_test)],
    'holdout claim rate %': [yr_test.mean() * 100, y_test.mean() * 100],
    'holdout rows with a twin in training': [random_overlap.sum(), group_overlap.sum()],
    'holdout claims with a twin in training': [yr_test[random_overlap].sum(), y_test[group_overlap].sum()],
}, index=['plain random split (not used)', 'group-aware split (used)']).round(2)
display(split_check)
results['split'] = {'train_rows': len(X_train), 'holdout_rows': len(X_test),
                    'random_twin_claims': int(yr_test[random_overlap].sum()), 'random_claims': int(yr_test.sum()),
                    'group_twin_claims': int(y_test[group_overlap].sum())}
""")
md("""
**Result:** with a plain random split, a large share of the holdout claims would have an exact twin in
training. The group-aware split removes this completely, so every holdout score in Section 11 is measured
on policies whose profile the model has genuinely never seen.
""")
md("""
### 8.2 Multicollinearity

**What it is:** two or more input features carry almost the same information.

**When it matters:** for **linear models** (Logistic Regression), correlated inputs make the
coefficients unstable and hard to interpret. **Tree ensembles** choose one feature at each split, so
their *predictions* are essentially unaffected, although importance can be shared between duplicate
features. Because Logistic Regression is a candidate model, and because importance charts must be
readable, we check it.

The check uses only the **training rows**, with a simple training-median fill for Age purely for this
calculation. VIF above 5 is a warning; above 10 is serious.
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
**`Policy_Start_Quarter` is excluded from the model**. After removing it, every VIF is close to 1.

For the one-hot encoded categories, the classic "dummy variable trap" is handled by the regularisation
built into scikit-learn's Logistic Regression and is irrelevant for the tree models.
""")

# =============================================================================
md("""
## 9. Leakage-Free Preprocessing Pipeline and Model Comparison (Objective O3)

### 9.1 Design choices

| Choice | Instead of | Why |
|---|---|---|
| One `Pipeline` from raw row to prediction (cleaning, imputing, scaling, encoding, model) | Manual steps on the whole DataFrame | Every learned statistic is re-fitted inside each training fold, so no holdout information leaks. The same object is saved and used by the app. |
| `OneHotEncoder(handle_unknown='infrequent_if_exist', min_frequency=20)` | `LabelEncoder` | `LabelEncoder` turns names into numbers like Lagos = 1, Ogun = 2, implying an order that does not exist. One-hot encoding creates one yes/no column per category; categories seen fewer than 20 times (many rare LGAs) are grouped into one "infrequent" column, and unseen categories in live data are handled safely. |
| `imblearn` `Pipeline` with SMOTE / SMOTEENN after scaling | Resampling the whole training set up front | Synthetic claim examples are generated only from the training rows of each fold. |
| Group-aware 5-fold cross-validation | Plain stratified folds | Identical twins never sit in both the fitting and the scoring part of a fold. |
| CatBoost on raw text categories | One-hot encoding for CatBoost | CatBoost has its own leakage-safe category encoding. |

### 9.2 Benchmark: models x imbalance strategies

Each combination is scored with **group-aware 5-fold cross-validation on the training set only**. The
main selection metric is **PR-AUC** because it focuses on how well the rare claim class is ranked.

Imbalance strategies compared:
- **none**: train on the data as it is.
- **weighted** (cost-sensitive learning): tell the model that missing a claim costs about 7.3 times
  more than a false alarm, without changing the data.
- **SMOTE**: create synthetic claim examples until classes are balanced.
- **SMOTEENN**: SMOTE followed by removing ambiguous examples near the class boundary.
""")
code("""
cv = group_cv()
scoring = {'pr_auc': 'average_precision', 'roc_auc': 'roc_auc', 'f1': 'f1', 'recall': 'recall', 'precision': 'precision'}
candidates = [(m, s) for m in ['Logistic Regression', 'Random Forest', 'HistGradientBoosting', 'XGBoost', 'LightGBM']
              for s in ['none', 'weighted', 'smote', 'smoteenn']]
candidates += [('CatBoost', 'none'), ('CatBoost', 'weighted')]   # SMOTE cannot interpolate text categories

rows = []
for model_name, strategy in candidates:
    scores = cross_validate(build_pipeline(model_name, strategy, lookup), X_train, y_train, groups=groups_train,
                            cv=cv, scoring=scoring,
                            n_jobs=1 if model_name == 'CatBoost' else -1)   # CatBoost already uses all cores
    rows.append({'model': model_name, 'strategy': strategy,
                 **{k: scores[f'test_{k}'].mean() for k in scoring},
                 'pr_auc_std': scores['test_pr_auc'].std()})
benchmark = pd.DataFrame(rows).sort_values('pr_auc', ascending=False).reset_index(drop=True)
display(benchmark.round(3))
""")
code("""
best_by_model = benchmark.loc[benchmark.groupby('model')['pr_auc'].idxmax()].sort_values('pr_auc')
fig, ax = plt.subplots(figsize=(10, 4.8))
ax.barh(best_by_model['model'] + '  (' + best_by_model['strategy'] + ')', best_by_model['pr_auc'],
        xerr=best_by_model['pr_auc_std'], color=BLUE, height=0.6, error_kw={'ecolor': GREY, 'capsize': 3})
for y_pos, (v, sd) in enumerate(zip(best_by_model['pr_auc'], best_by_model['pr_auc_std'])):
    ax.text(v + sd + 0.006, y_pos, f'{v:.3f}', va='center')
ax.axvline(y_train.mean(), color=GREY, ls='--', lw=1)
ax.text(y_train.mean() + 0.004, -0.42, 'random guessing', color='#666666', fontsize=9, va='bottom')
ax.set_xlim(0, (best_by_model['pr_auc'] + best_by_model['pr_auc_std']).max() * 1.15)
ax.set_xlabel('Cross-validated PR-AUC (higher is better); bars show one standard deviation across folds')
ax.set_title('Best imbalance strategy per model (group-aware 5-fold CV, training set)')
plt.tight_layout(); save_fig('model_comparison'); plt.show()

display(benchmark.pivot_table(index='model', columns='strategy', values='pr_auc').round(3))
top_models = best_by_model.sort_values('pr_auc', ascending=False).head(2)[['model', 'strategy']].values.tolist()
print('Shortlisted for tuning:', top_models)
results['benchmark'] = best_by_model.set_index('model')[['strategy', 'pr_auc', 'pr_auc_std', 'roc_auc']].round(4).to_dict('index')
""")
md("""
**What the benchmark tells us**

- Gradient-boosted tree ensembles rank claims best; all models are far above random guessing (a PR-AUC
  equal to the 12% claim rate). Differences between the leading models are within about one standard
  deviation across folds, so they are effectively tied; both are tuned below.
- **SMOTE and SMOTEENN do not beat simpler options.** Generating synthetic policies from one-hot encoded
  data creates unrealistic in-between records, and SMOTEENN discards real data. They also distort
  predicted probabilities, which matters because this project must forecast claims volume.
- Cost-sensitive weighting changes the default 0.5 cut-off behaviour but barely changes ranking quality.
  Since thresholds are chosen separately in Section 10, ranking quality is what matters for model choice.
""")

# =============================================================================
md("""
## 10. Tuning, Out-of-Time Check, Calibration Audit and Operating Points

### 10.1 Tuning the shortlisted models

A randomised search tries 25 hyperparameter combinations (10 for the slower CatBoost) for each of the two
shortlisted models, each scored by group-aware 5-fold cross-validated PR-AUC on the **training set only**.
""")
code("""
search_spaces = {
    'Logistic Regression': {'model__C': np.logspace(-3, 1, 30)},
    'Random Forest': {'model__n_estimators': [200, 300, 500], 'model__max_depth': [None, 6, 10, 16],
                      'model__min_samples_leaf': [1, 3, 5, 10, 20], 'model__max_features': ['sqrt', 0.3, 0.5]},
    'HistGradientBoosting': {'model__max_iter': [200, 300, 500], 'model__learning_rate': [0.02, 0.05, 0.1],
                             'model__max_leaf_nodes': [15, 31, 63], 'model__min_samples_leaf': [10, 20, 40, 80],
                             'model__l2_regularization': [0, 0.5, 1, 5]},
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
tuning = []
for model_name, strategy in top_models:
    search = RandomizedSearchCV(build_pipeline(model_name, strategy, lookup), search_spaces[model_name],
                                n_iter=10 if model_name == 'CatBoost' else 25, scoring='average_precision',
                                cv=cv, random_state=RANDOM_STATE, refit=False,
                                n_jobs=1 if model_name == 'CatBoost' else -1)
    search.fit(X_train, y_train, groups=groups_train)
    tuning.append({'model': model_name, 'strategy': strategy,
                   'cv_pr_auc_default': benchmark.query('model == @model_name and strategy == @strategy')['pr_auc'].iloc[0],
                   'cv_pr_auc_tuned': search.best_score_,
                   'best_params': {k.replace('model__', ''): v for k, v in search.best_params_.items()}})
tuning = pd.DataFrame(tuning).sort_values('cv_pr_auc_tuned', ascending=False).reset_index(drop=True)
display(tuning)
best_model_name, best_strategy, best_params = tuning.loc[0, ['model', 'strategy', 'best_params']]
print(f'Selected: {best_model_name} ({best_strategy}) with', best_params)
""")
md("""
### 10.2 Out-of-time check: should the start month be used?

Section 7 showed the claim rate falling through 2010. If that is partly a recording lag, a model that uses
the start month will learn "late-year policies rarely claim" and **under-forecast** claims for them.

Two tests, both on the training set only:

1. **Group-aware cross-validation** with and without the start month.
2. **Out-of-time stress test:** train on policies starting January to September and score policies starting
   October to December, the way a model is used on the next period.

The month is kept only if it helps in both tests.
""")
code("""
def tuned_pipeline(include_month):
    pipe = build_pipeline(best_model_name, best_strategy, lookup, include_month=include_month)
    return pipe.set_params(**{f'model__{k}': v for k, v in best_params.items()})

start_month = pd.to_datetime(X_train['Policy Start Date'], errors='coerce').dt.month
early, late = start_month <= 9, start_month >= 10
oot_rows = []
for include_month in [True, False]:
    cv_scores = oof_scores(tuned_pipeline(include_month), X_train, y_train, groups_train, cv)
    fitted = tuned_pipeline(include_month).fit(X_train[early], y_train[early])
    late_scores = fitted.predict_proba(X_train[late])[:, 1]
    oot_rows.append({'start month used': include_month,
                     'CV PR-AUC': average_precision_score(y_train, cv_scores),
                     'CV ROC-AUC': roc_auc_score(y_train, cv_scores),
                     'Oct-Dec PR-AUC': average_precision_score(y_train[late], late_scores),
                     'Oct-Dec ROC-AUC': roc_auc_score(y_train[late], late_scores),
                     'Oct-Dec mean predicted %': late_scores.mean() * 100,
                     'Oct-Dec actual claim rate %': y_train[late].mean() * 100})
oot = pd.DataFrame(oot_rows).set_index('start month used')
display(oot.round(4))
include_month = bool(oot.loc[True, 'CV PR-AUC'] > oot.loc[False, 'CV PR-AUC']
                     and oot.loc[True, 'Oct-Dec PR-AUC'] > oot.loc[False, 'Oct-Dec PR-AUC'])
print('Use the start month as a feature:', include_month)
final_pipeline = tuned_pipeline(include_month)
results['out_of_time'] = oot.round(4).reset_index().to_dict('records')
results['include_month'] = include_month
""")
md("""
**Result.** The start month improves ranking in both tests, so it is kept. The stress test also gives an
important warning for planning: trained on January to September starts, the model predicted an average
likelihood of 7.0% (with the month) and 7.5% (without) for October to December starts, when 9.4% actually
claimed: **with or without
the month**. Claim patterns drift through the year, so forecasts for a new period should be checked against
actual claims as they arrive and the model refreshed regularly (Recommendation R6).
""")
md("""
### 10.3 Calibration audit

The business needs **probabilities it can add up** (expected claims = sum of the probabilities). Tree
ensembles rank well but their raw scores are not always true probabilities, especially with class
weights. Three options are compared on group-aware out-of-fold predictions (every training policy scored
by a model that never saw its group, and each calibrator fitted on the other folds):

- **None:** the model's raw score.
- **Sigmoid (Platt scaling):** a smooth S-shaped correction.
- **Isotonic:** a flexible step-shaped correction.

They are judged on the Brier score, log-loss and the expected calibration error (ECE: the average gap
between predicted and actual claim rates), and on how close the mean predicted rate is to the real one.

**Selection rule.** Calibration should fix the probabilities *without damaging the ranking*. Among the
methods whose Brier score is within 1% of the best, the one with the highest PR-AUC is chosen. This matters
because isotonic calibration is a step function: it puts many customers on exactly the same probability
(losing ranking detail) and can output likelihoods of exactly 0% or 100%, which no claims manager should
see for a real customer.
""")
code("""
raw_oof = oof_scores(final_pipeline, X_train, y_train, groups_train, cv)
calibrated_oof = {method: crossfit_calibrated(raw_oof, y_train, groups_train, method, cv)
                  for method in ['none', 'sigmoid', 'isotonic']}
calibration_audit = pd.DataFrame({m: probability_report(y_train, p) for m, p in calibrated_oof.items()}).T
display(calibration_audit.round(4))
near_best = calibration_audit[calibration_audit['Brier score'] <= calibration_audit['Brier score'].min() * 1.01]
calibration_method = near_best['PR-AUC'].idxmax()
oof_proba = calibrated_oof[calibration_method]
print(f'Chosen calibration: {calibration_method}')

fig, ax = plt.subplots(figsize=(6.5, 5.5))
for (method, p), colour in zip(calibrated_oof.items(), [GREY, ORANGE, BLUE]):
    frac, mean_pred = calibration_curve(y_train, p, n_bins=10, strategy='quantile')
    ax.plot(mean_pred, frac, marker='o', color=colour, lw=2, label=method)
ax.plot([0, 0.6], [0, 0.6], ls='--', color='#666666', lw=1, label='perfect calibration')
ax.set_xlabel('Predicted claim probability'); ax.set_ylabel('Actual claim rate')
ax.set_title('Reliability curves (out-of-fold, training set)'); ax.legend()
plt.tight_layout(); save_fig('calibration_audit'); plt.show()
results['calibration_audit'] = calibration_audit.round(4).to_dict('index')
results['calibration_method'] = calibration_method
""")
md("""
### 10.4 Operating points: from probabilities to actions

A probability becomes an action through a **cut-off**. Different teams need different cut-offs, so three
are prepared, all chosen on the **out-of-fold training predictions** (never on the holdout set):

| Operating point | Rule | Use |
|---|---|---|
| **Balanced (F1-optimal)** | Maximises the F1-score | Default flag: a sensible balance of catching claimants and avoiding false alarms. |
| **High coverage (cost 10:1)** | Minimises cost if missing a claimant is assumed 10 times worse than an unnecessary contact | Proactive outreach and claims-desk preparation, where a courtesy contact is cheap. The 10:1 ratio is an assumption that management should replace with real figures. |
| **Default 0.5** | Flag only when a claim is more likely than not | Shown for comparison; it flags very few customers. |
""")
code("""
thresholds = {
    'Balanced (F1-optimal)': f1_threshold(y_train, oof_proba),
    'High coverage (cost 10:1)': cost_threshold(y_train, oof_proba, fn_cost=10, fp_cost=1),
    'Default 0.5': 0.5,
}
display(operating_table(y_train, oof_proba, thresholds).round(3))

precision, recall, cut = precision_recall_curve(y_train, oof_proba)
f1_values = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-9, None)
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.plot(cut, precision[:-1], color=BLUE, lw=2, label='Precision')
ax.plot(cut, recall[:-1], color=ORANGE, lw=2, label='Recall')
ax.plot(cut, f1_values, color='#00b894', lw=2, label='F1-score')
for name, t in list(thresholds.items())[:2]:
    ax.axvline(t, color=GREY, ls='--', lw=1)
    ax.text(t + 0.01, 0.92 if 'F1' in name else 0.82, name.split(' (')[0], color='#444444', fontsize=9)
ax.set_xlabel('Cut-off (predicted claim probability)'); ax.set_ylabel('Score')
ax.set_title('Out-of-fold precision, recall and F1 by cut-off (training set)')
ax.set_xlim(0, 0.8); ax.legend(loc='center right')
plt.tight_layout(); save_fig('threshold_selection'); plt.show()
""")
md("""
**Why these numbers can be trusted:** every figure above comes from out-of-fold predictions on the
training set, produced with group-aware folds, so neither the holdout set nor identical twins influenced
the choice of model, calibration or cut-offs.
""")

# =============================================================================
md("""
## 11. Final Evaluation on the Untouched Holdout Test Set

The final model is built as follows: the calibrator is fitted on the group-aware out-of-fold scores
above, and the tuned pipeline is refitted on all training rows. It is then scored **once** on the 20%
holdout, whose policies share no profile with training.

**How to read the metrics**

- **ROC-AUC / PR-AUC:** ranking quality across all cut-offs.
- **Recall:** share of real claimants that the flag catches.
- **Precision:** share of flagged customers who really claim.
- **False positive rate:** share of non-claimants flagged anyway.
- **Brier score:** accuracy of the predicted probabilities (lower is better).
""")
code("""
final_model, _ = fit_calibrated_model(final_pipeline, X_train, y_train, groups_train, calibration_method, cv)
test_proba = final_model.predict_proba(X_test)[:, 1]
threshold = thresholds['Balanced (F1-optimal)']

holdout_report = probability_report(y_test, test_proba)
holdout_ops = operating_table(y_test, test_proba, thresholds)
holdout_metrics = {'ROC-AUC': holdout_report['ROC-AUC'], 'PR-AUC': holdout_report['PR-AUC'],
                   **holdout_ops.loc['Balanced (F1-optimal)', ['F1-score', 'Recall', 'Precision', 'False positive rate']].to_dict(),
                   'Brier score': holdout_report['Brier score'], 'ECE': holdout_report['ECE']}
display(pd.Series(holdout_metrics, name='holdout value').astype(float).round(4).to_frame())
display(holdout_ops.round(3))
print(f'Baseline PR-AUC (random ranking) = claim rate = {y_test.mean():.3f}')
""")
code("""
fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
fpr, tpr, _ = roc_curve(y_test, test_proba)
axes[0].plot(fpr, tpr, color=BLUE, lw=2, label=f"Model (AUC = {holdout_metrics['ROC-AUC']:.3f})")
axes[0].plot([0, 1], [0, 1], color=GREY, ls='--', lw=1, label='Random')
axes[0].set_xlabel('False positive rate'); axes[0].set_ylabel('True positive rate (recall)')
axes[0].set_title('ROC curve (holdout)'); axes[0].legend(loc='lower right')

p, r, _ = precision_recall_curve(y_test, test_proba)
axes[1].plot(r, p, color=BLUE, lw=2, label=f"Model (PR-AUC = {holdout_metrics['PR-AUC']:.3f})")
axes[1].axhline(y_test.mean(), color=GREY, ls='--', lw=1, label=f'Random ({y_test.mean():.3f})')
axes[1].set_xlabel('Recall'); axes[1].set_ylabel('Precision')
axes[1].set_title('Precision-recall curve (holdout)'); axes[1].legend(loc='upper right')

ConfusionMatrixDisplay(confusion_matrix(y_test, (test_proba >= threshold).astype(int)),
                       display_labels=['No claim', 'Claim']).plot(ax=axes[2], cmap='Blues', colorbar=False, values_format=',d')
axes[2].set_title(f'Confusion matrix at the balanced cut-off ({threshold:.2f})')
axes[2].grid(False)
plt.tight_layout(); save_fig('holdout_evaluation'); plt.show()
""")
md("""
### 11.1 Decile lift: where the claims are

Holdout customers are ranked by predicted probability and cut into ten equal groups (decile 1 = highest
risk). The table shows how many of the real claims each group contains.
""")
code("""
lift = decile_lift(y_test, test_proba)
display(lift.round(3))

fig, ax = plt.subplots(figsize=(10, 4.5))
ax.bar(lift.index.astype(str), lift['actual_rate'] * 100, color=BLUE, width=0.6, label='Actual claim rate')
ax.plot(lift.index.astype(str), lift['predicted_rate'] * 100, color=ORANGE, marker='o', lw=2, label='Predicted claim rate')
ax.axhline(y_test.mean() * 100, color=GREY, ls='--', lw=1, label='Portfolio average')
for x, v in enumerate(lift['actual_rate'] * 100):
    ax.text(x, v + 0.8, f'{v:.0f}%', ha='center', fontsize=9)
ax.set_xlabel('Risk decile (1 = highest predicted risk)'); ax.set_ylabel('Claim rate (%)')
ax.set_title('Holdout claim rate by risk decile'); ax.legend()
plt.tight_layout(); save_fig('decile_lift'); plt.show()
top3 = lift.loc[3, 'cumulative_share_of_claims']
print(f"Top decile lift: {lift.loc[1, 'lift']:.2f}x | top 30% of customers contain {top3:.1%} of claims | "
      f"bottom 50% contain {1 - lift.loc[5, 'cumulative_share_of_claims']:.1%}")
""")
md("""
### 11.2 Claims volume: does the forecast add up? (Objective O4)

Because the probabilities are calibrated, the **expected number of claims** in any group is simply the sum
of its probabilities. The real test for planning is whether the forecast matches the claims that actually
happened, overall and by product.
""")
code("""
volume = expected_claims(test_proba)
volume_by_product = (pd.DataFrame({'product': X_test['ProductName'].values, 'actual': y_test.values, 'expected': test_proba})
                     .groupby('product').agg(policies=('actual', 'size'), actual_claims=('actual', 'sum'),
                                             expected_claims=('expected', 'sum'))
                     .sort_values('actual_claims', ascending=False))
print(f"Holdout: {int(y_test.sum())} actual claims; forecast {volume['expected']:.0f} "
      f"(95% range {volume['low_95']:.0f} to {volume['high_95']:.0f})")
display(volume_by_product.round(1))

fig, ax = plt.subplots(figsize=(10, 4.5))
xpos = np.arange(len(volume_by_product))
ax.bar(xpos - 0.2, volume_by_product['actual_claims'], width=0.4, color=BLUE, label='Actual claims')
ax.bar(xpos + 0.2, volume_by_product['expected_claims'], width=0.4, color=ORANGE, label='Forecast (sum of probabilities)')
ax.set_xticks(xpos); ax.set_xticklabels(volume_by_product.index, rotation=20)
ax.set_ylabel('Claims in the holdout set'); ax.set_title('Forecast versus actual claims by product (holdout)')
ax.legend(); plt.tight_layout(); save_fig('claims_volume_holdout'); plt.show()
""")
md("""
### 11.3 Top drivers

**Permutation importance** measures how much holdout PR-AUC drops when one raw input column is randomly
shuffled. It works on the original business columns (not the many one-hot columns), so it is easy to
explain to non-technical stakeholders.
""")
code("""
perm = permutation_importance(final_model, X_test, y_test, scoring='average_precision',
                              n_repeats=10, random_state=RANDOM_STATE, n_jobs=1)
importance = (pd.DataFrame({'importance': perm.importances_mean, 'std': perm.importances_std}, index=X_test.columns)
              .drop(index=['ID', 'First Transaction Date']).sort_values('importance'))
fig, ax = plt.subplots(figsize=(10, 5))
ax.barh(importance.index, importance['importance'], xerr=importance['std'], color=BLUE, height=0.6,
        error_kw={'ecolor': GREY})
ax.set_xlabel('Drop in holdout PR-AUC when the column is shuffled')
ax.set_title('Top drivers of claim likelihood (permutation importance)')
plt.tight_layout(); save_fig('feature_importance'); plt.show()
display(importance.sort_values('importance', ascending=False).round(4))
results['importance'] = importance['importance'].sort_values(ascending=False).round(4).to_dict()
""")
md("""
**Reading the holdout results** (the numbers are printed above)

- The holdout is measured on policies whose profile the model has never seen, so it is an honest
  estimate for genuinely new customers. It is broadly in line with the out-of-fold training figures,
  so the model is not overfitting.
- The **lift table** is the clearest business view: the highest-risk deciles hold a large share of the
  claims, while the lowest deciles hold very few.
- The **claims-volume check** shows whether the probabilities can be used for planning: the forecast
  total should sit close to the actual number of claims.
""")

# =============================================================================
md("""
## 12. Model Persistence and Verification (Objective O5)

The whole calibrated pipeline (cleaning, preprocessing, model and calibrator) is saved as **one**
`.joblib` file, together with a metadata file holding the cut-offs, the holdout metrics and the values
the app needs. The app needs only these two files: no training CSV is required at scoring time.
""")
code("""
model_dir = PROJECT_ROOT / 'model'
model_dir.mkdir(exist_ok=True)
joblib.dump(final_model, model_dir / 'claim_model.joblib', compress=3)

to_python = lambda v: v.item() if hasattr(v, 'item') else v
def jsonable(obj):
    # JSON needs plain Python keys and values (pandas returns numpy numbers in places).
    if isinstance(obj, dict):
        return {str(to_python(k)): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    return to_python(obj)

state_lga = (train.dropna(subset=['State', 'LGA_Name']).groupby('State')['LGA_Name']
             .apply(lambda s: sorted(s.unique().tolist())).to_dict())
typical = train.drop(columns=[TARGET, 'Policy_Start_Quarter']).agg(
    lambda s: s.mode().iloc[0] if s.dtype == object or str(s.dtype) in ('str', 'string') else s.median())
metadata = {
    'model': best_model_name,
    'imbalance_strategy': best_strategy,
    'best_params': {k: to_python(v) for k, v in best_params.items()},
    'include_month': include_month,
    'calibration': calibration_method,
    'threshold': round(threshold, 4),
    'thresholds': {k: round(float(v), 4) for k, v in thresholds.items()},
    'low_risk_cutoff': 0.05,
    'cv_pr_auc_tuned': round(float(tuning.loc[0, 'cv_pr_auc_tuned']), 4),
    'holdout_metrics': {k: round(float(v), 4) for k, v in holdout_metrics.items()},
    'holdout_operating_points': holdout_ops.astype(float).round(4).to_dict('index'),
    'holdout_lift': lift.astype(float).round(4).assign(decile=range(1, 11)).to_dict('records'),
    'holdout_volume': {'actual': int(y_test.sum()), **{k: round(v, 1) for k, v in volume.items()}},
    'training_rows': int(len(X_train)),
    'holdout_rows': int(len(X_test)),
    'claim_rate_train': round(float(y_train.mean()), 4),
    'split': 'group-aware stratified 80/20 (identical profiles kept together)',
    'scikit_learn_version': sklearn.__version__,
    'app_url': APP_URL,
    'input_options': {c: sorted(train[c].dropna().unique().tolist())
                      for c in ['Gender', 'ProductName', 'Car_Category', 'Subject_Car_Make',
                                'Subject_Car_Colour', 'LGA_Name', 'State']},
    'state_lga': state_lga,
    'typical_policy': {k: to_python(v) for k, v in typical.items()},
}
(model_dir / 'model_metadata.json').write_text(json.dumps(jsonable(metadata), indent=2))
print(f"Saved model: {(model_dir / 'claim_model.joblib').stat().st_size / 1e6:.1f} MB")
""")
code("""
# Reload from disk and confirm the reloaded pipeline gives identical predictions.
reloaded = joblib.load(model_dir / 'claim_model.joblib')
saved = json.loads((model_dir / 'model_metadata.json').read_text())
sample = X_test.iloc[[0]]
display(sample)
print(f"Predicted claim probability: {reloaded.predict_proba(sample)[0, 1]:.1%}  (actual outcome: {y_test.iloc[0]})")
assert np.allclose(reloaded.predict_proba(X_test)[:, 1], test_proba), 'Reloaded model differs!'
print('Reloaded pipeline reproduces the holdout predictions exactly.')
""")

# =============================================================================
md("""
## 13. Live Batch Scoring Demo on `Test.csv`: Expected Claims Demand

`Test.csv` is loaded now, for the first time, straight from GitHub. The raw rows go directly into the
saved pipeline, which applies the same cleaning rules and the preprocessing learned from the training
set. Besides a probability and risk tier per customer, the output answers AutoInland's planning
question: **how many claims should we expect from these customers, and from which products and months?**
""")
code("""
test_raw = pd.read_csv(TEST_URL)
print(f'Test.csv: {test_raw.shape[0]:,} unlabelled policies; target column present: {TARGET in test_raw.columns}')

scored = test_raw[['ID', 'Policy Start Date', 'ProductName', 'Gender', 'Age', 'State']].copy()
scored['claim_probability'] = reloaded.predict_proba(test_raw)[:, 1].round(4)
scored['flagged'] = (scored['claim_probability'] >= saved['threshold']).astype(int)
scored['risk_tier'] = pd.cut(scored['claim_probability'], [0, saved['low_risk_cutoff'], saved['threshold'], 1.01],
                             labels=['Low', 'Medium', 'High'], right=False)   # a value on a cut-off goes up a tier
scored.drop(columns='Policy Start Date').to_csv(PROJECT_ROOT / 'data' / 'test_predictions.csv', index=False)

demand = expected_claims(scored['claim_probability'])
print(f"Expected claims from these {len(scored):,} customers: {demand['expected']:.0f} "
      f"(95% range {demand['low_95']:.0f} to {demand['high_95']:.0f})")
print(f"Flagged by the balanced cut-off: {scored['flagged'].sum():,} ({scored['flagged'].mean():.1%})")
display(scored['risk_tier'].value_counts().reindex(['Low', 'Medium', 'High']).to_frame('customers').T)

start = pd.to_datetime(scored['Policy Start Date'])
by_month = (scored.assign(start_month=start.dt.month).groupby('start_month')['claim_probability']
            .agg(customers='size', expected_claims='sum'))
by_product = scored.groupby('ProductName')['claim_probability'].agg(customers='size', expected_claims='sum').sort_values(
    'expected_claims', ascending=False)
display(by_product.round(1))

fig, axes = plt.subplots(1, 2, figsize=(16, 4.5))
axes[0].bar(by_month.index, by_month['expected_claims'], color=BLUE, width=0.6)
axes[0].set_xticks(range(1, 13)); axes[0].set_xlabel('Policy start month')
axes[0].set_ylabel('Expected claims'); axes[0].set_title('Expected claims by start month (Test.csv)')
axes[1].barh(by_product.index[::-1], by_product['expected_claims'][::-1], color=ORANGE, height=0.6)
axes[1].set_xlabel('Expected claims'); axes[1].set_title('Expected claims by product (Test.csv)')
plt.tight_layout(); save_fig('test_demand'); plt.show()
display(scored.sort_values('claim_probability', ascending=False).head(8))

results['test'] = {'customers': len(scored), 'expected': demand, 'flagged': int(scored['flagged'].sum()),
                   'tiers': scored['risk_tier'].value_counts().reindex(['Low', 'Medium', 'High']).astype(int).to_dict(),
                   'by_product': by_product['expected_claims'].round(1).to_dict(),
                   'by_month': by_month['expected_claims'].round(1).to_dict()}
results['holdout'] = {'metrics': metadata['holdout_metrics'], 'volume': metadata['holdout_volume'],
                      'top_decile_lift': float(lift.loc[1, 'lift']), 'top30_capture': float(top3),
                      'bottom50_capture': float(1 - lift.loc[5, 'cumulative_share_of_claims']),
                      'volume_by_product': volume_by_product.round(1).to_dict('index')}
results['model'] = {'name': best_model_name, 'strategy': best_strategy, 'calibration': calibration_method,
                    'cv_pr_auc_default': float(tuning.loc[0, 'cv_pr_auc_default']),
                    'cv_pr_auc_tuned': float(tuning.loc[0, 'cv_pr_auc_tuned'])}
(PROJECT_ROOT / 'docs').mkdir(exist_ok=True)
(PROJECT_ROOT / 'docs' / 'results.json').write_text(json.dumps(jsonable(results), indent=2))
print('Saved docs/results.json for the slide deck and the PDF report')
""")
md("""
**Takeaway:** the saved pipeline scores raw, unseen policies end to end, including messy values such as
`Age = 120` and `NO GENDER`. Summing the calibrated probabilities gives the expected claims demand from
these customers, with a range, broken down by product and by start month, which is exactly the input a
claims team needs for staffing and a finance team needs for reserves. The scored file is saved as
`data/test_predictions.csv`.
""")

# =============================================================================
# Section 14 is written from presentation/insights.json, the same source used by the slide deck and the
# PDF report, so all three always say the same thing.
import json as _json
N = _json.loads((Path(__file__).resolve().parents[1] / "presentation" / "insights.json").read_text(encoding="utf-8"))
_strip = lambda t: t.replace("<b>", "**").replace("</b>", "**")
_ins = "\n".join(f"| **{i['id']}** | {i['objective']} | **{i['headline']}.** {i['detail']} |" for i in N["insights"])
_rec = "\n".join(f"| **{r['id']}** | {r['insight']} | {r['objective']} | **{r['headline']}.** {r['detail']} "
                 f"*Expected effect:* {r['effect']} |" for r in N["recommendations"])
_trace = "\n".join(
    f"| **{o['id']}** | {o['short']} | "
    + ", ".join(i["id"] for i in N["insights"] if i["objective"] == o["id"]) + " | "
    + ", ".join(r["id"] for r in N["recommendations"] if r["objective"] == o["id"]) + " |"
    for o in N["objectives"])
_lim = "\n".join(f"- {_strip(t)}" for t in N["limitations"])
md(f"""
## 14. Insights and Actionable Recommendations

Every insight answers an objective from Section 1.2, and every recommendation acts on an insight.

### 14.1 Traceability: objective to insight to recommendation

| Objective | Aim | Insights | Recommendations |
|---|---|---|---|
{_trace}

### 14.2 Insights

| No. | Objective | Insight |
|---|---|---|
{_ins}

### 14.3 Recommendations

| No. | Insight | Objective | Recommendation |
|---|---|---|---|
{_rec}

### 14.4 Limitations

{_lim}

### 14.5 Deliverables

- Saved pipeline: `model/claim_model.joblib` with `model/model_metadata.json`
- Live app: {APP_URL_TEXT}
- Detailed write-up: `docs/AutoInland_Claims_Prediction_Report.pdf`; slides: `presentation/AutoInland_Claim_Prediction.pptx`
- Test.csv forecast: `data/test_predictions.csv`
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
