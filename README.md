# Moto Insurance Claim Predictor

Anticipating claims demand at AutoInland: which vehicle insurance customers will submit a claim in the next three months, and how many claims to plan for.

**Live app: [moto-insurance-claim-predictor.streamlit.app](https://moto-insurance-claim-predictor.streamlit.app)**

## About the Project

AutoInland is a West African motor insurer, with most of its book in Nigeria. Settling a claim is one of the few moments an insurer meets its customers, and when claims arrive faster than expected, customers wait and satisfaction falls. AutoInland wants to anticipate claims demand so it can plan claims staff and cash ahead of time and keep service levels high.

This project estimates, for each customer, the likelihood of a claim in the next three months, using only what is known when the policy starts. Because the likelihoods are calibrated, adding them up gives the expected number of claims for any group of customers.

**Objectives**

| No. | Objective |
|---|---|
| O1 | Make the policy data trustworthy with transparent cleaning rules applied identically to new customers |
| O2 | Identify which customer, vehicle and policy characteristics drive claims |
| O3 | Build a leakage-free model that ranks customers by claim likelihood, tested honestly on unseen policies |
| O4 | Turn the likelihoods into a reliable forecast of claims volume for staff and cash planning |
| O5 | Deliver one saved pipeline and a web app with clear tiers and actions |

The workflow covers data auditing and cleaning (with before and after histograms), exploratory analysis, group-aware validation, a benchmark of 22 model and imbalance-handling combinations, tuning, a calibration audit, an out-of-time check, a claims forecast, a deployed app, a slide deck and a detailed PDF report.

## Live Streamlit App

**Live app:** [https://moto-insurance-claim-predictor.streamlit.app](https://moto-insurance-claim-predictor.streamlit.app)

- **Check a Customer:** enter one customer's details to see the claim likelihood, how it compares with the average customer, the tier, a suggested action and the main reasons for the estimate. The LGA list follows the chosen State, and optional fields appear only when needed.
- **Forecast a Portfolio:** upload a CSV in the `Test.csv` layout, or use the sample, to get the expected number of claims with a likely range, a breakdown by product and start month, and a downloadable file. Files are checked for required columns, size and readable dates.
- **Model Performance:** how the model did on the holdout set, the flagging rules, and the claim rate by risk decile.
- **About and Glossary:** how to use the tool, the key terms and its limits.
- **Sidebar:** choose the balanced or high-coverage flagging rule, or set a custom cut-off.

## Data Source

The data comes from the Zindi AutoInland Vehicle Insurance Claim Challenge and is stored in [`data/`](data/). The notebook and the app read it from this repository's GitHub raw URLs.

| File | Description |
|---|---|
| `Train.csv` | 12,079 policies (almost all from 2010) with `target` = 1 if the customer claimed within three months |
| `Test.csv` | 1,202 policies without the outcome, used only at the end for a claims forecast |
| `NigerianStateNames.csv` | Official LGA-to-State list, used to repair location fields |
| `VariableDefinitions.csv` | Column definitions |

`Train.csv` and `Test.csv` were never combined. `Train.csv` was split 80/20 into training and holdout sets with a **group-aware** split: 54% of claims sit in groups of identical policies (same details, different ID), so each group was kept entirely on one side. A plain random split would have let 137 of the 291 holdout claims have an identical twin in training.

## Summary of Key Findings

- **Some "junk" values carry real signal (O1).** The default age of 120 (birth year 1890) claims at 21.3%, while other impossible ages claim at 5.4%. Vehicles with the colour "As Attached" (fleet schedules) claim at 23.5%, against 6.3% for a blank colour. Both were kept as labelled levels instead of being deleted.
- **Missing data is informative (O1).** Customers without a recorded location claim at 7.8%, against 17.0% with one, so "Missing" is kept as its own level.
- **The product drives claims demand (O2).** Muuve 69.9%, CVTP 25.6% and Car Plus 21.2%, against a 12.0% average; CarSafe 0.4%. Car Classic (54% of policies) produces 74% of all claims.
- **Companies, fleets and young drivers claim more (O2).** Companies 33.9%; four or more policies 26.1% against 10.9% for one; under-25s 19.8% against 6.1% for those aged 65 and over; commercial vehicles about twice saloons.
- **The model ranks claimants well on unseen profiles (O3).** The 30% of customers it ranks highest contain 75% of all claims; the bottom half contains 8%.
- **The forecast adds up (O4).** On the holdout set it forecast 311 claims (likely range 282 to 340) and 291 happened. An out-of-time test shows drift: late-year starts were under-forecast (7.0% predicted against 9.4% actual).
- **New customers (O5).** The 1,202 `Test.csv` customers are expected to produce about 139 claims in the next three months (likely range 119 to 159).

**Recommendations:** plan claims capacity from the forecast (R1), run a claims-readiness list for flagged customers (R2), give high-demand products and fleet customers dedicated capacity (R3), fix data capture at the point of sale (R4), put the app in the hands of claims and finance teams (R5), and compare forecast and actual claims monthly with regular retraining (R6). Each recommendation is traced to its insight and objective in the notebook (Insights and Recommendations), the slides and the PDF report.

## Chosen Model & Metrics

**Model:** HistGradientBoosting (gradient-boosted decision trees) with sigmoid probability calibration, inside one scikit-learn / imbalanced-learn pipeline that also holds the cleaning rules: [`model/claim_model.joblib`](model/claim_model.joblib).

**How it was chosen**

- Six model families (Logistic Regression, Random Forest, HistGradientBoosting, XGBoost, LightGBM, CatBoost) were tried with four imbalance strategies (none, class weighting, SMOTE, SMOTEENN), scored by group-aware 5-fold cross-validated PR-AUC.
- LightGBM and HistGradientBoosting tied at the top (0.400 and 0.397). Both were tuned; HistGradientBoosting reached 0.400 and was chosen. SMOTE and SMOTEENN never beat simpler options.
- The start month was kept after an out-of-time test (train on January to September, test on October to December).
- Sigmoid calibration was chosen over isotonic: equally accurate (Brier 0.088), but it keeps the ranking intact and never outputs a likelihood of exactly 0% or 100%.
- Cut-offs were chosen on out-of-fold training predictions, never on the holdout set.

**Results on 2,415 holdout policies whose profiles the model never saw**

| Metric | Value | What it means |
|---|---|---|
| Claims forecast vs actual | 311 vs 291 | Within the 95% range of 282 to 340 |
| ROC-AUC | 0.83 | Picks the claimant over the non-claimant 83% of the time when shown one of each (0.5 = coin toss) |
| PR-AUC | 0.41 | Ranking quality on the rare claimants; random ranking scores 0.12 |
| Top 30% capture | 75% | Share of all claims held by the 30% of customers with the highest scores |
| Recall (balanced rule, 18.5% cut-off) | 71% | Share of real claimants flagged |
| Precision (balanced rule) | 31% | Share of flagged customers who claim: 2.6 times the average |
| False positive rate (balanced rule) | 22% | Share of non-claimants flagged |
| Brier score | 0.087 | Average squared error of the likelihoods (lower is better) |

The high-coverage rule (6.9% cut-off, based on an assumed 10:1 cost of a missed claimant against an unnecessary contact) flags 52% of customers and covers 93% of claims.

**Top drivers** (permutation importance): product, age, policy dates, vehicle make and number of policies held.

## Project Deliverables

| Deliverable | Location |
|---|---|
| Detailed write-up (PDF) | [`docs/AutoInland_Claims_Prediction_Report.pdf`](docs/AutoInland_Claims_Prediction_Report.pdf) |
| Management presentation (12 slides) | [`presentation/AutoInland_Claim_Prediction.pptx`](presentation/AutoInland_Claim_Prediction.pptx) |
| Analysis notebook (executed, with outputs) | [`notebooks/auto_insurance_claim_prediction.ipynb`](notebooks/auto_insurance_claim_prediction.ipynb) |
| Cleaning rules, transformers, pipeline, validation helpers, retraining script | [`src/`](src/) |
| Saved pipeline and metadata | [`model/claim_model.joblib`](model/claim_model.joblib), [`model/model_metadata.json`](model/model_metadata.json) |
| Streamlit app | [`app/streamlit_app.py`](app/streamlit_app.py) |
| Unit and app tests | [`tests/`](tests/) |
| Charts | [`presentation/figures/`](presentation/figures/) |
| Test.csv forecast | [`data/test_predictions.csv`](data/test_predictions.csv) |

```
Moto-Insurance-Claim-Predictor/
├── data/            source CSVs and the Test.csv forecast
├── notebooks/       analysis notebook
├── src/             config, cleaning rules, transformers, pipeline, evaluation helpers, retraining CLI
├── model/           saved joblib pipeline and metadata
├── app/             Streamlit app
├── presentation/    slide deck, its build script, shared narrative (insights.json) and figures
├── docs/            PDF report, its build script and results.json
├── tests/           pytest suite
├── requirements.txt
└── README.md
```

## How to Run Locally

You need Python 3.12. Node.js is only needed to rebuild the slide deck.

```bash
git clone https://github.com/dougieboat/Moto-Insurance-Claim-Predictor.git
cd Moto-Insurance-Claim-Predictor
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Run the app:

```bash
streamlit run app/streamlit_app.py
```

Run the tests:

```bash
pytest
```

The notebook runs on its own: download just the `.ipynb` file, open it in Jupyter or Google Colab and run all cells (it reads the data from this repository, so it needs an internet connection). Run from inside `notebooks/` in a cloned copy, it also refreshes the figures, `docs/results.json`, `data/test_predictions.csv` and `model/model_metadata.json`:

```bash
cd notebooks
jupyter nbconvert --to notebook --execute --inplace auto_insurance_claim_prediction.ipynb
cd ..
```

Then rebuild the app's model file from those settings:

```bash
python -m src.train
```

Rebuild the PDF report and the slide deck:

```bash
python docs/build_report.py
npm install --prefix presentation
node presentation/build_presentation.js
```
