"""AutoInland Claims Demand Planner (Streamlit app).

Loads the single saved pipeline (cleaning + preprocessing + model + calibration) and
estimates how likely each customer is to submit a claim in the next three months,
one customer at a time or for a whole file. Summing the calibrated probabilities
gives the expected number of claims, which is what claims and finance teams plan with.
No training data is needed at scoring time.
"""

import json
import sys
from datetime import date, timedelta
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # the saved pipeline references classes in src/

from src.batch_checks import MAX_ROWS, check_batch  # noqa: E402
from src.config import RAW_COLUMNS, REPO_URL, REQUIRED_COLUMNS, TARGET, TEST_URL  # noqa: E402
from src.evaluation import expected_claims  # noqa: E402

st.set_page_config(page_title="AutoInland Claims Demand Planner", layout="wide")

NOT_RECORDED = "Not recorded"
TIER_ORDER = ["Low", "Medium", "High"]
TIER_COLOURS = ["#9fc5e8", "#f6b26b", "#cc4125"]
MAX_MB = 20  # also set as server.maxUploadSize in .streamlit/config.toml
PLACEHOLDER = "Placeholder Entry"
LABELS = {
    "ProductName": "Insurance product",
    "Gender": "Customer type",
    "Age": "Age",
    "No_Pol": "Policies held",
    "Term": "Policy term",
    "Month": "Start month",
    "Car_Category": "Vehicle category",
    "Subject_Car_Make": "Vehicle make",
    "Subject_Car_Colour": "Vehicle colour",
    "Location": "Location",
}


@st.cache_resource
def load_model():
    model = joblib.load(ROOT / "model" / "claim_model.joblib")
    metadata = json.loads((ROOT / "model" / "model_metadata.json").read_text())
    return model, metadata


@st.cache_data(show_spinner=False)
def load_sample():
    return pd.read_csv(TEST_URL)


def pct(v):
    """Percentage with one decimal, dropping a trailing .0 (18.5%, 5%)."""
    return f"{v * 100:.1f}%".replace(".0%", "%")


def risk_tier(p, low_cut, high_cut):
    return np.where(p >= high_cut, "High", np.where(p >= low_cut, "Medium", "Low"))


def predict(frame):
    rows = frame.reindex(columns=RAW_COLUMNS)
    return model.predict_proba(rows)[:, 1]


def raw_policy(v):
    """Turn the form values into one raw policy row in the Test.csv layout."""
    blank = lambda x: None if x in (NOT_RECORDED, None) else x  # noqa: E731
    return {
        "ID": "APP_POLICY",
        "Policy Start Date": v["start"].isoformat(),
        "Policy End Date": (v["start"] + timedelta(days=v["days"])).isoformat(),
        "Gender": v["gender"],
        "Age": v["age"],
        "First Transaction Date": v["start"].isoformat(),
        "No_Pol": v["no_pol"],
        "Car_Category": blank(v["category"]),
        "Subject_Car_Colour": blank(v["colour"]),
        "Subject_Car_Make": blank(v["make"]),
        "LGA_Name": blank(v["lga"]),
        "State": blank(v["state"]),
        "ProductName": v["product"],
    }


def reasons(values, p):
    """Main reasons for one score: swap one input at a time for its typical value and re-score."""
    t = meta["typical_policy"]
    typical = {
        "ProductName": {"product": t["ProductName"]},
        "Gender": {"gender": t["Gender"]},
        "Age": {"age": round(float(t["Age"]))},
        "No_Pol": {"no_pol": 1},
        "Term": {"days": 364},
        "Car_Category": {"category": t["Car_Category"]},
        "Subject_Car_Make": {"make": t["Subject_Car_Make"]},
        "Subject_Car_Colour": {"colour": NOT_RECORDED},
        "Location": {"state": NOT_RECORDED, "lga": NOT_RECORDED},
    }
    if meta.get("include_month", True):
        typical["Month"] = {"start": values["start"].replace(month=int(t["Policy_Start_Month"]), day=1)}
    shown = {
        "ProductName": values["product"], "Gender": values["gender"],
        "Age": "not known" if values["age"] is None else f"{values['age']}",
        "No_Pol": values["no_pol"], "Term": f"{values['days']} days",
        "Month": values["start"].strftime("%B"), "Car_Category": values["category"],
        "Subject_Car_Make": values["make"], "Subject_Car_Colour": values["colour"],
        "Location": values["lga"] if values["lga"] != NOT_RECORDED else values["state"],
    }
    rows, names = [], []
    for name, swap in typical.items():
        alt_values = {**values, **swap}
        if alt_values == values:
            continue
        rows.append(raw_policy(alt_values))
        names.append(name)
    if not rows:
        return pd.DataFrame()
    alt_p = predict(pd.DataFrame(rows))
    labels = {**LABELS, "Age": "Years in business" if values["gender"] == "Entity" else "Age"}
    out = pd.DataFrame({"Factor": [labels[n] for n in names], "This customer": [str(shown[n]) for n in names],
                        "Effect (percentage points)": (p - alt_p) * 100})
    out = out[out["Effect (percentage points)"].abs() >= 0.5]
    return out.reindex(out["Effect (percentage points)"].abs().sort_values(ascending=False).index).head(5)


def tier_chart(counts):
    data = pd.DataFrame({"Tier": TIER_ORDER, "Customers": [int(counts.get(t, 0)) for t in TIER_ORDER]})
    return alt.Chart(data).mark_bar(cornerRadiusEnd=4, size=40).encode(
        x=alt.X("Tier:N", sort=TIER_ORDER, title="Likelihood tier", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Customers:Q", title="Customers"),
        color=alt.Color("Tier:N", sort=TIER_ORDER, scale=alt.Scale(domain=TIER_ORDER, range=TIER_COLOURS), legend=None),
        tooltip=["Tier", "Customers"],
    ).properties(height=260)


model, meta = load_model()
options = meta["input_options"]
metrics = meta["holdout_metrics"]
base_rate = meta["claim_rate_train"]
low_cut_default = meta.get("low_risk_cutoff", 0.05)

# ---------------------------------------------------------------------------
# Sidebar: how customers are flagged
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Flagging rule")
    point_names = [n for n in meta["thresholds"] if n != "Default 0.5"] + ["Custom"]
    choice = st.radio(
        "Which customers should be flagged as likely claimants?", point_names,
        help="Balanced: best trade-off between catching claimants and avoiding false alarms. "
             "High coverage: catches more claimants for proactive service, at the cost of more contacts.")
    if choice == "Custom":
        threshold = st.slider("Flag customers at or above this likelihood", 0.06, 0.80,
                              float(meta["threshold"]), 0.01, format="%.2f")
    else:
        threshold = float(meta["thresholds"][choice])
    low_cut = min(low_cut_default, threshold)
    st.markdown(
        f"**Tiers**\n\n- Low: below {pct(low_cut)}\n- Medium: {pct(low_cut)} to {pct(threshold)}\n"
        f"- High (flagged): {pct(threshold)} and above")
    ops = meta["holdout_operating_points"]
    if choice in ops:
        o = ops[choice]
        st.caption(f"On the holdout policies this rule flagged {o['Share flagged']:.0%} of customers and "
                   f"caught {o['Recall']:.0%} of the claims; {o['Precision']:.0%} of those flagged claimed.")

st.title("AutoInland Claims Demand Planner")
st.write(
    "Estimates how likely each customer is to **submit a claim in the next three months**, and how many claims "
    "to expect across a group of customers, so the claims team can plan staff and the finance team can plan cash."
)

tab_single, tab_batch, tab_model, tab_about = st.tabs(
    ["Check a Customer", "Forecast a Portfolio", "Model Performance", "About and Glossary"])

# ---------------------------------------------------------------------------
with tab_single:
    st.subheader("One customer")
    c1, c2, c3 = st.columns(3)
    with c1:
        products = options["ProductName"]
        product = st.selectbox("Insurance product", products, index=products.index(meta["typical_policy"]["ProductName"]))
        start = st.date_input("Policy start date", value=date(2010, 6, 1),
                              min_value=date(2000, 1, 1), max_value=date(2035, 12, 31))
        term = st.selectbox("Policy term", ["1 year", "6 months", "3 months", "Custom"])
        if term == "Custom":
            days = int(st.number_input("Custom term (days)", min_value=1, max_value=4000, value=364))
        else:
            days = {"1 year": 364, "6 months": 181, "3 months": 90}[term]
        no_pol = int(st.number_input("Number of policies the customer holds", 1, 20, 1))
    with c2:
        genders = options["Gender"]
        gender = st.selectbox("Customer type", genders, index=genders.index("Male"),
                              help="'Entity' is a company account; 'Unknown' means it was not recorded.")
        age_known = st.checkbox("Age is known", value=True)
        age_label = "Years in business" if gender == "Entity" else "Age (years)"
        age_range = (1, 100) if gender == "Entity" else (18, 90)
        age = st.number_input(age_label, age_range[0], age_range[1], 35 if gender != "Entity" else 10,
                              disabled=not age_known)
        age = int(age) if age_known else None
        state_lga = meta["state_lga"]
        state = st.selectbox("State", [NOT_RECORDED] + sorted(state_lga))
        lga_choices = sorted(state_lga[state]) if state in state_lga else options["LGA_Name"]
        lga = st.selectbox("Local Government Area (LGA)", [NOT_RECORDED] + lga_choices,
                           help="Only the LGAs of the chosen State are listed.")
    with c3:
        category = st.selectbox("Vehicle category",
                                [NOT_RECORDED] + [c for c in options["Car_Category"] if c != PLACEHOLDER])
        make = st.selectbox("Vehicle make",
                            [NOT_RECORDED] + [m for m in options["Subject_Car_Make"] if m != PLACEHOLDER])
        colour = st.selectbox("Vehicle colour", [NOT_RECORDED] + options["Subject_Car_Colour"],
                              help="'Schedule Attached' means the vehicle details are on an attached fleet schedule.")

    if st.button("Estimate claim likelihood", type="primary"):
        values = dict(product=product, start=start, days=days, no_pol=no_pol, gender=gender, age=age,
                      state=state, lga=lga, category=category, make=make, colour=colour)
        p = float(predict(pd.DataFrame([raw_policy(values)]))[0])
        tier = str(risk_tier(np.array([p]), low_cut, threshold)[0])
        m1, m2, m3 = st.columns(3)
        m1.metric("Likelihood of a claim in the next 3 months", f"{p:.1%}")
        m2.metric("Compared with the average customer", f"{p / base_rate:.1f} times",
                  help=f"The average customer's likelihood is {base_rate:.1%}.")
        m3.metric("Tier", tier)
        if tier == "High":
            st.error("**Likely claimant.** Add to the claims-readiness list: assign a claims handler, confirm "
                     "contact details and documents, and send the claims guide so a claim can be settled quickly.")
        elif tier == "Medium":
            st.warning("**Possible claimant.** Include in routine service contact; no special handling needed.")
        else:
            st.success("**Unlikely to claim soon.** Standard service.")

        drivers = reasons(values, p)
        st.markdown("**Why this estimate?**")
        if drivers.empty:
            st.write("This customer looks like a typical policy, so no single detail moves the estimate much.")
        else:
            for _, r in drivers.iterrows():
                effect = r["Effect (percentage points)"]
                direction = "raises" if effect > 0 else "lowers"
                st.write(f"- {r['Factor']} ({r['This customer']}) {direction} the likelihood by "
                         f"{abs(effect):.1f} percentage points.")
            st.caption("Each effect compares this customer with the same customer given a typical value "
                       f"({meta['typical_policy']['ProductName']}, male, aged about "
                       f"{round(float(meta['typical_policy']['Age']))}, one policy, a one-year term, "
                       "no colour or location recorded).")
        st.caption("Likelihoods are calibrated: 20% means about 20 in 100 similar customers claimed within three "
                   "months in the historical data.")

# ---------------------------------------------------------------------------
with tab_batch:
    st.subheader("Forecast claims for a group of customers")
    st.write(
        "Upload a CSV in the same layout as `Test.csv`. Raw, uncleaned values are fine: the model applies the "
        f"same cleaning rules used in training. Required columns: {', '.join(f'`{c}`' for c in REQUIRED_COLUMNS)}; "
        f"the other columns may be blank or absent. Limit: {MAX_ROWS:,} rows and {MAX_MB} MB.")
    uploaded = st.file_uploader("Upload customers (CSV)", type="csv")
    if st.button("Or use the sample file (Test.csv, 1,202 customers)"):
        st.session_state["use_sample"] = True
    if uploaded is not None:
        st.session_state["use_sample"] = False

    batch, problems = None, []
    if uploaded is not None:
        if uploaded.size > MAX_MB * 1024 * 1024:
            problems.append(f"The file is larger than {MAX_MB} MB.")
        else:
            try:
                batch = pd.read_csv(uploaded)
            except Exception:  # noqa: BLE001
                problems.append("The file could not be read as a CSV.")
    elif st.session_state.get("use_sample"):
        batch = load_sample()

    warnings = []
    if batch is not None:
        found, warnings = check_batch(batch)
        problems += found
    for msg in problems:
        st.error(msg)

    if batch is not None and not problems:
        for msg in warnings:
            st.warning(msg)

        scored = batch.drop(columns=[TARGET], errors="ignore").copy()
        if "ID" not in scored.columns:
            scored.insert(0, "ID", [f"ROW_{i + 1}" for i in range(len(scored))])
        scored["claim_likelihood"] = predict(scored).round(4)
        scored["tier"] = risk_tier(scored["claim_likelihood"].to_numpy(), low_cut, threshold)
        scored["flagged"] = (scored["claim_likelihood"] >= threshold).astype(int)
        demand = expected_claims(scored["claim_likelihood"])

        # Two rows of two so the figures are never cut off on laptop screens with the sidebar open.
        b1, b2 = st.columns(2)
        b1.metric("Expected claims (next 3 months)", f"{demand['expected']:,.0f}",
                  help="The sum of the calibrated likelihoods.")
        b2.metric("Likely range (95%)", f"{demand['low_95']:,.0f} to {demand['high_95']:,.0f}")
        b3, b4 = st.columns(2)
        b3.metric("Customers", f"{len(scored):,}")
        b4.metric("Flagged as likely claimants", f"{scored['flagged'].sum():,} ({scored['flagged'].mean():.0%})")

        g1, g2 = st.columns(2)
        with g1:
            st.markdown("**Customers by tier**")
            st.altair_chart(tier_chart(scored["tier"].value_counts()), width="stretch")
        with g2:
            st.markdown("**Expected claims by product**")
            by_product = (scored.groupby("ProductName", dropna=False)["claim_likelihood"]
                          .agg(customers="size", expected_claims="sum").sort_values("expected_claims", ascending=False)
                          .reset_index())
            st.altair_chart(alt.Chart(by_product).mark_bar(cornerRadiusEnd=4, color="#257de0").encode(
                x=alt.X("expected_claims:Q", title="Expected claims"),
                y=alt.Y("ProductName:N", sort="-x", title=None),
                tooltip=["ProductName", "customers", alt.Tooltip("expected_claims:Q", format=".1f")],
            ).properties(height=260), width="stretch")

        start_month = pd.to_datetime(scored["Policy Start Date"], errors="coerce").dt.to_period("M")
        if start_month.notna().any():
            st.markdown("**Expected claims by policy start month** (claims arrive within three months of the start)")
            by_month = (scored.assign(month=start_month.astype(str)).groupby("month")["claim_likelihood"]
                        .sum().rename("Expected claims"))
            st.bar_chart(by_month, color="#257de0", height=240)

        show = ["ID", "ProductName", "Gender", "Age", "State", "claim_likelihood", "tier"]
        st.dataframe(scored.sort_values("claim_likelihood", ascending=False)[[c for c in show if c in scored]],
                     width="stretch", hide_index=True,
                     column_config={"ProductName": "Product", "Gender": "Customer type", "tier": "Tier",
                                    "claim_likelihood": st.column_config.ProgressColumn(
                                        "Claim likelihood", format="percent", min_value=0, max_value=1)})
        st.download_button("Download the forecast (CSV)", scored.to_csv(index=False).encode("utf-8"),
                           file_name="claims_forecast.csv", mime="text/csv")

# ---------------------------------------------------------------------------
with tab_model:
    st.subheader("How well does the model work?")
    st.write(
        f"Model: **{meta['model']}** with **{meta['calibration']}** probability calibration. The figures below come "
        f"from {meta['holdout_rows']:,} holdout policies kept aside from all training and tuning. Policies with "
        "identical details were kept on the same side of the split, so none of these profiles was seen in training.")
    vol = meta["holdout_volume"]
    k = st.columns(2) + st.columns(2)
    k[0].metric("Claims forecast vs actual", f"{vol['expected']:.0f} vs {vol['actual']}",
                help="Sum of predicted likelihoods against the claims that really happened.")
    k[1].metric("ROC-AUC", f"{metrics['ROC-AUC']:.3f}", help="0.5 is a coin toss; 1.0 is perfect ranking.")
    k[2].metric("PR-AUC", f"{metrics['PR-AUC']:.3f}", help=f"Random ranking scores about {base_rate:.3f}.")
    k[3].metric("Brier score", f"{metrics['Brier score']:.3f}", help="Accuracy of the likelihoods; lower is better.")

    lift = pd.DataFrame(meta["holdout_lift"])
    top3 = lift.loc[lift["decile"] == 3, "cumulative_share_of_claims"].iloc[0]
    st.write(
        f"**Ranking:** the 30% of customers with the highest scores contain **{top3:.0%}** of the claims. "
        f"**Volume:** the model expected {vol['expected']:.0f} claims (likely range {vol['low_95']:.0f} to "
        f"{vol['high_95']:.0f}) and {vol['actual']} happened.")

    st.markdown("**Flagging rules on the holdout policies**")
    ops_table = pd.DataFrame(meta["holdout_operating_points"]).T
    ops_table = ops_table[["Threshold", "Share flagged", "Recall", "Precision", "False positive rate"]].rename(columns={
        "Threshold": "Flag at or above", "Share flagged": "Customers flagged", "Recall": "Claims caught",
        "Precision": "Flagged who claimed", "False positive rate": "Non-claimants flagged"})
    st.dataframe(ops_table.style.format("{:.0%}").format("{:.1%}", subset=["Flag at or above"]), width="stretch")

    st.markdown("**Claim rate by risk decile** (decile 1 = highest predicted likelihood)")
    lift_long = lift.melt(id_vars="decile", value_vars=["actual_rate", "predicted_rate"], var_name="Series",
                          value_name="Claim rate").replace({"actual_rate": "Actual", "predicted_rate": "Predicted"})
    st.altair_chart(alt.Chart(lift_long).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X("decile:O", title="Risk decile", axis=alt.Axis(labelAngle=0)), xOffset="Series:N",
        y=alt.Y("Claim rate:Q", axis=alt.Axis(format="%")),
        color=alt.Color("Series:N", scale=alt.Scale(range=["#257de0", "#f6b26b"])),
        tooltip=["decile", "Series", alt.Tooltip("Claim rate:Q", format=".1%")],
    ).properties(height=280), width="stretch")

    fig_dir = ROOT / "presentation" / "figures"
    col_a, col_b = st.columns(2)
    for col, name, caption in [
        (col_a, "feature_importance.png", "Top drivers of claim likelihood"),
        (col_b, "claims_volume_holdout.png", "Forecast versus actual claims by product (holdout)"),
    ]:
        if (fig_dir / name).exists():
            col.image(str(fig_dir / name), caption=caption, width="stretch")

# ---------------------------------------------------------------------------
with tab_about:
    st.subheader("About this tool")
    st.write(
        "AutoInland wants to anticipate claims demand so it can manage staff and money ahead of time and keep "
        "service levels high. This tool was built from 12,079 historical policies (2010) labelled with whether "
        "the customer claimed within three months. It is one saved pipeline: the same cleaning rules, "
        "preprocessing and calibrated model used in the analysis.")
    st.markdown(
        f"""
**How to use it**

- *Check a Customer*: see one customer's likelihood, tier, the main reasons and a suggested action.
- *Forecast a Portfolio*: upload new customers to get the expected number of claims, by product and start month.
- The sidebar sets which customers are flagged. Use *Balanced* for a focused list and *High coverage* when a
  proactive contact is cheap.

| Term | Meaning |
|---|---|
| Claim likelihood | The calibrated chance that the customer submits a claim in the next three months. |
| Expected claims | The sum of the likelihoods for a group: the number of claims to plan for. |
| Likely range (95%) | The band the real number of claims should fall in 19 times out of 20, if conditions match 2010. |
| Flagged | A customer at or above the chosen likelihood, added to the claims-readiness list. |
| Recall (claims caught) | Share of real claimants that the flag catches. |
| Precision (flagged who claimed) | Share of flagged customers who really claim. |
| ROC-AUC / PR-AUC | Overall ranking quality; PR-AUC focuses on the rare claimants. |
| Brier score | Average squared gap between the likelihood and what happened (lower is better). |

**Limits:** the data covers policies starting in 2010. Claim patterns, prices and products change, so the model
should be checked against recent claims and retrained regularly. The 10:1 cost ratio behind *High coverage*
is an assumption to replace with AutoInland's own figures.

Source code, notebook, slides and the full write-up: [{REPO_URL}]({REPO_URL})
"""
    )
    st.caption("For planning and service support. Decisions about individual customers remain with AutoInland staff.")
