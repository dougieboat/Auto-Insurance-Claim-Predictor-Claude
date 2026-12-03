"""AutoInland Early-Claim Risk Scorer (Streamlit app).

Loads the single serialised pipeline (cleaning + preprocessing + calibrated model)
and scores raw policy details, either one policy at a time or a whole CSV batch.
No training data is needed at scoring time.
"""

import json
import sys
from datetime import date, timedelta
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # the saved pipeline references classes in src/

from src.config import RAW_COLUMNS, TEST_URL  # noqa: E402

st.set_page_config(page_title="AutoInland Claim Risk Scorer", layout="wide")


@st.cache_resource
def load_model():
    model = joblib.load(ROOT / "model" / "claim_model.joblib")
    metadata = json.loads((ROOT / "model" / "model_metadata.json").read_text())
    return model, metadata


def risk_band(probability, threshold):
    if probability >= threshold:
        return "High"
    if probability >= 0.05:
        return "Medium"
    return "Low"


def score(frame, model, threshold):
    out = frame.copy()
    out["claim_probability"] = model.predict_proba(frame[RAW_COLUMNS])[:, 1].round(4)
    out["predicted_claim"] = (out["claim_probability"] >= threshold).astype(int)
    out["risk_band"] = [risk_band(p, threshold) for p in out["claim_probability"]]
    return out


model, meta = load_model()
threshold = meta["threshold"]
options = meta["input_options"]
metrics = meta["holdout_metrics"]

st.title("AutoInland Early-Claim Risk Scorer")
st.write(
    "Estimates the probability that a vehicle insurance policyholder files a claim within the "
    "first three months of policy inception, so underwriters can prioritise reviews."
)

tab_single, tab_batch, tab_model, tab_about = st.tabs(
    ["Score a Policy", "Batch Scoring", "Model Performance", "About and Glossary"]
)

# ---------------------------------------------------------------------------
with tab_single:
    st.subheader("Single policy risk assessment")
    with st.form("policy_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            product = st.selectbox("Insurance product", options["ProductName"],
                                   index=options["ProductName"].index("Car Classic"))
            start = st.date_input("Policy start date", value=date(2010, 6, 1))
            duration = st.selectbox("Policy term", ["1 year", "6 months", "3 months", "Custom"])
            custom_days = st.number_input("Custom term (days)", min_value=1, max_value=4000, value=364,
                                          help="Used only when 'Custom' is selected.")
            no_pol = st.number_input("Number of policies held by the customer", 1, 20, 1)
        with c2:
            gender = st.selectbox("Policyholder type / gender", options["Gender"],
                                  index=options["Gender"].index("Male"))
            age_known = st.checkbox("Age (or company age) is known", value=True)
            age = st.number_input("Age in years (company age for Entity)", 1, 100, 35)
            state = st.selectbox("State", ["Not recorded"] + options["State"])
            lga = st.selectbox("Local Government Area (LGA)", ["Not recorded"] + options["LGA_Name"])
        with c3:
            category = st.selectbox("Vehicle category", ["Not recorded"] + options["Car_Category"])
            make = st.selectbox("Vehicle make", ["Not recorded"] + options["Subject_Car_Make"])
            colour = st.selectbox("Vehicle colour", ["Not recorded"] + options["Subject_Car_Colour"])
        submitted = st.form_submit_button("Assess risk", type="primary")

    if submitted:
        days = {"1 year": 364, "6 months": 181, "3 months": 90}.get(duration, int(custom_days))
        blank = lambda v: None if v == "Not recorded" else v  # noqa: E731
        policy = pd.DataFrame([{
            "ID": "APP_POLICY",
            "Policy Start Date": start.isoformat(),
            "Policy End Date": (start + timedelta(days=days)).isoformat(),
            "Gender": gender,
            "Age": age if age_known else None,
            "First Transaction Date": start.isoformat(),
            "No_Pol": no_pol,
            "Car_Category": blank(category),
            "Subject_Car_Colour": blank(colour),
            "Subject_Car_Make": blank(make),
            "LGA_Name": blank(lga),
            "State": blank(state),
            "ProductName": product,
        }])
        result = score(policy, model, threshold).iloc[0]
        p = result["claim_probability"]
        m1, m2, m3 = st.columns(3)
        m1.metric("Probability of an early claim", f"{p:.1%}")
        m2.metric("Portfolio average", f"{meta['claim_rate_train']:.1%}")
        m3.metric("Risk band", result["risk_band"])
        if result["predicted_claim"]:
            st.error(
                f"HIGH RISK: the probability is above the referral threshold of {threshold:.0%}. "
                "Refer to an underwriter for inspection, document checks or adjusted terms."
            )
        elif result["risk_band"] == "Medium":
            st.warning("MEDIUM RISK: standard acceptance, with routine checks.")
        else:
            st.success("LOW RISK: standard acceptance.")
        st.caption(
            "Probabilities are calibrated: a score of 20% means that roughly 20 in 100 similar "
            "policies claimed within three months in the historical data."
        )

# ---------------------------------------------------------------------------
with tab_batch:
    st.subheader("Score a file of policies")
    st.write(
        "Upload a CSV in the same layout as `Test.csv` (columns: " + ", ".join(f"`{c}`" for c in RAW_COLUMNS)
        + "). Raw, uncleaned values are fine: the pipeline applies the same cleaning rules used in training."
    )
    uploaded = st.file_uploader("Upload policies (CSV)", type="csv")
    use_sample = st.button("Or score the sample Test.csv (1,202 unlabelled policies)")

    batch = None
    if uploaded is not None:
        batch = pd.read_csv(uploaded)
    elif use_sample:
        batch = pd.read_csv(TEST_URL)

    if batch is not None:
        missing_cols = [c for c in RAW_COLUMNS if c not in batch.columns]
        if missing_cols:
            st.error(f"The file is missing required columns: {', '.join(missing_cols)}")
        else:
            scored = score(batch, model, threshold)
            b1, b2, b3 = st.columns(3)
            b1.metric("Policies scored", f"{len(scored):,}")
            b2.metric("Flagged for review", f"{scored['predicted_claim'].sum():,} "
                                            f"({scored['predicted_claim'].mean():.1%})")
            b3.metric("Average predicted risk", f"{scored['claim_probability'].mean():.1%}")
            st.bar_chart(scored["risk_band"].value_counts().reindex(["Low", "Medium", "High"]).fillna(0))
            st.dataframe(
                scored.sort_values("claim_probability", ascending=False)[
                    ["ID", "ProductName", "Gender", "Age", "State", "claim_probability", "risk_band"]
                ],
                width="stretch", hide_index=True,
            )
            st.download_button("Download scored file (CSV)", scored.to_csv(index=False).encode("utf-8"),
                               file_name="scored_policies.csv", mime="text/csv")

# ---------------------------------------------------------------------------
with tab_model:
    st.subheader("How well does the model work?")
    st.write(
        f"Model: **{meta['model']}** ({meta['imbalance_strategy']} imbalance handling), with isotonic "
        f"probability calibration. Results below are from a holdout set of {meta['holdout_rows']:,} "
        "policies that the model never saw during training or tuning."
    )
    k = st.columns(4)
    k[0].metric("ROC-AUC", f"{metrics['ROC-AUC']:.3f}")
    k[1].metric("PR-AUC", f"{metrics['PR-AUC']:.3f}", help=f"Random guessing scores about {meta['claim_rate_train']:.3f}")
    k[2].metric("Recall", f"{metrics['Recall']:.1%}")
    k[3].metric("Precision", f"{metrics['Precision']:.1%}")
    st.write(
        f"At the referral threshold of **{threshold:.0%}**, the model catches **{metrics['Recall']:.0%}** "
        f"of early claims, and **{metrics['Precision']:.0%}** of flagged policies go on to claim "
        f"(versus {meta['claim_rate_train']:.0%} for a random policy). "
        f"**{metrics['False Positive Rate']:.0%}** of non-claiming policies are flagged unnecessarily."
    )
    fig_dir = ROOT / "presentation" / "figures"
    col_a, col_b = st.columns(2)
    for col, name, caption in [
        (col_a, "feature_importance.png", "Top drivers of early-claim risk"),
        (col_b, "claim_rate_product_category.png", "Claim rate by product and vehicle category"),
    ]:
        if (fig_dir / name).exists():
            col.image(str(fig_dir / name), caption=caption, width="stretch")

# ---------------------------------------------------------------------------
with tab_about:
    st.subheader("About this tool")
    st.write(
        "Built from 12,079 historical AutoInland policies (2010). The target is whether the "
        "policyholder claimed within three months of policy inception. The full analysis, data "
        "cleaning rules and model comparison are documented in the project notebook on GitHub."
    )
    st.markdown(
        """
| Term | Meaning |
|---|---|
| Policy inception | The date the insurance cover starts. |
| Underwriter | The professional who decides whether to accept a risk and on what terms. |
| Probability of an early claim | The model's calibrated estimate that this policy claims within 3 months. |
| Referral threshold | The probability above which a policy is flagged for underwriter review. |
| Recall | Share of real early claims the flag catches. |
| Precision | Share of flagged policies that really claim. |
| False Positive Rate | Share of good policies flagged unnecessarily. |
| ROC-AUC / PR-AUC | Overall ranking quality; PR-AUC focuses on the rare claim class. |
"""
    )
    st.caption("For decision support only. Final underwriting decisions remain with qualified staff.")
