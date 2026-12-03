# Auto Insurance Claim Predictor

Predicting which new AutoInland vehicle insurance policies will lead to a claim within three months of the policy start date.

**Live app: [autoinland-claim-predictor-claude.streamlit.app](https://autoinland-claim-predictor-claude.streamlit.app)**

## About the Project

AutoInland is a vehicle insurer in Nigeria. A claim in the first 90 days of a policy is especially costly because it arrives before the insurer has earned most of the premium. This project builds an end-to-end machine learning solution that uses only the information known when a policy is written to estimate the probability of an early claim. Underwriters can use it to decide which policies to review, inspect or price differently.

The project covers the full workflow:

- auditing and cleaning messy real-world data, with fixed rules that are also applied to new policies
- exploring the data to find risk drivers
- comparing models and strategies for imbalanced data without leakage
- calibrating probabilities and choosing a referral threshold
- deploying an interactive web app
- presenting the findings to management

## Live Streamlit App

**Live app:** [https://autoinland-claim-predictor-claude.streamlit.app](https://autoinland-claim-predictor-claude.streamlit.app)

The app has four tabs:

- **Score a Policy:** enter one policy and get a calibrated claim probability and a Low / Medium / High risk band.
- **Batch Scoring:** upload a CSV of new policies, or use the sample Test.csv, then score them and download the results.
- **Model Performance:** holdout metrics in plain English, with the evaluation charts.
- **About and Glossary:** how the model works and what the terms mean.

## Data Source

The data comes from the Zindi AutoInland Vehicle Insurance Claim Challenge and is stored in [`data/`](data/). The notebook and app read it from this repository's GitHub raw URLs.

| File | Description |
|---|---|
| `Train.csv` | 12,079 historical policies (2010) with the `target` label: 1 = claimed within 3 months of inception |
| `Test.csv` | 1,202 unlabelled policies, scored at the end with the saved model |
| `NigerianStateNames.csv` | Official LGA-to-State lookup, used to repair location fields |
| `VariableDefinitions.csv` | Column definitions |

Only `Train.csv` is used for training, with a stratified 80/20 split into training and holdout sets. `Test.csv` is never combined with it.

## Summary of Key Findings

- **Early claims are rare.** 12.0% of policies claim within three months, about 7.3 non-claims for every claim.
- **The product sold is the strongest signal.**
  - Muuve policies claim early 69.9% of the time.
  - CVTP (25.6%) and Car Plus (21.2%) claim at about twice the average.
  - CarSafe claims at only 0.4% across 3,774 policies.
- **Commercial vehicles are riskier.** Mini buses (27.8%), pick-ups (26.7%) and trucks (24.7%) claim far above saloons (13.6%).
- **Company accounts are high risk.** Policies held by companies ("Entity") claim at 33.9%.
- **Younger drivers claim more.** Under-25s claim at 19.8%, against 6.1% for over-65s.
- **More policies, more claims.** Customers with four or more policies claim at 26.1%, against 10.9% for a single policy.
- **Timing matters.** Policies starting in January claim at 15.7%; those starting in December claim at 6.7%.
- **Missing data is informative, not random.**
  - About 54% of policies have no location recorded.
  - These policies claim at 7.8%, against 17.0% when location is recorded.
  - Missing location was therefore kept as its own "Missing" category instead of being filled with the most common State.
- **Data quality issues were fixed with documented rules:**
  - Sentinel ages (120, 320, negatives) were set to missing and imputed per segment.
  - LGAs typed into the State field and wrong States were mapped to the official States (111 raw State values became 32 real States).
  - Gender labels were merged.
  - Car make spellings were standardised.

## Chosen Model & Plain-English Metrics

**Model:** LightGBM (gradient-boosted decision trees), with class weighting for the imbalance and isotonic probability calibration. All of this sits inside one scikit-learn / imbalanced-learn pipeline, saved as [`model/claim_model.joblib`](model/claim_model.joblib).

**How it was chosen:**

- Five model families (Logistic Regression, Random Forest, XGBoost, LightGBM, CatBoost) were compared.
- Each was tried with four imbalance strategies (none, class weighting, SMOTE, SMOTEENN).
- Comparison used 5-fold stratified cross-validation, scored by PR-AUC.
- LightGBM with class weighting ranked best; tuning raised its cross-validated PR-AUC from 0.357 to 0.368.
- Calibration cut the Brier score from 0.154 to 0.090, so a score of 20% now means roughly a 20% chance of claiming.
- The referral threshold (0.20) maximises F1 on out-of-fold training predictions.

**Results on the 2,416 holdout policies the model never saw:**

| Metric | Value | What it means |
|---|---|---|
| ROC-AUC | 0.82 | Picks the claimer over the non-claimer 82% of the time when shown one of each (0.5 = coin toss) |
| PR-AUC | 0.35 | Ranking quality on the rare claims; random guessing scores 0.12 |
| Recall | 63% | Of all real early claims, 63% are flagged |
| Precision | 31% | Of flagged policies, 31% really claim: 2.6 times the 12% base rate |
| False positive rate | 19% | About 1 in 5 non-claiming policies is flagged for review |
| F1-score | 0.41 | Balance of precision and recall at the chosen threshold |
| Brier score | 0.090 | Average squared error of the probabilities (lower is better) |

**Top risk drivers** (permutation importance): product, then age, vehicle make, policy dates and number of policies.

**Test.csv:** 246 of the 1,202 new policies (20.5%) are flagged for review. Their scores are in [`data/test_predictions.csv`](data/test_predictions.csv).

## Project Deliverables

| Deliverable | Location |
|---|---|
| Analysis notebook (executed, with outputs) | [`notebooks/auto_insurance_claim_prediction.ipynb`](notebooks/auto_insurance_claim_prediction.ipynb) |
| Reusable cleaning, feature and pipeline code | [`src/`](src/) |
| Saved model pipeline and metadata | [`model/claim_model.joblib`](model/claim_model.joblib), [`model/model_metadata.json`](model/model_metadata.json) |
| Streamlit web app | [`app/streamlit_app.py`](app/streamlit_app.py) |
| Unit tests | [`tests/`](tests/) |
| Management presentation (12 slides) | [`presentation/AutoInland_Claim_Prediction.pptx`](presentation/AutoInland_Claim_Prediction.pptx) |
| Charts used in the deck | [`presentation/figures/`](presentation/figures/) |
| Test.csv predictions | [`data/test_predictions.csv`](data/test_predictions.csv) |

```
Auto-Insurance-Claim-Predictor-Claude/
├── data/            source CSVs and Test.csv predictions
├── notebooks/       analysis notebook and the script that generates it
├── src/             config, cleaning rules, custom transformers, pipeline, retraining CLI
├── model/           saved joblib pipeline and metadata
├── app/             Streamlit app
├── presentation/    slide deck, its build script and figures
├── tests/           pytest suite
├── requirements.txt
└── README.md
```

## How to Run Locally

You need Python 3.12. Node.js is only needed to rebuild the slide deck.

```bash
git clone https://github.com/dougieboat/Auto-Insurance-Claim-Predictor-Claude.git
cd Auto-Insurance-Claim-Predictor-Claude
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

Re-run the analysis notebook:

```bash
python notebooks/build_notebook.py
jupyter nbconvert --to notebook --execute --inplace notebooks/auto_insurance_claim_prediction.ipynb
```

Retrain and save the model with the tuned settings:

```bash
python -m src.train
```

Rebuild the slide deck:

```bash
npm install --prefix presentation
node presentation/build_presentation.js
```
