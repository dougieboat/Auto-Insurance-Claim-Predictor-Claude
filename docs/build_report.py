"""Builds docs/AutoInland_Claims_Prediction_Report.pdf, the detailed project write-up.

Numbers come from docs/results.json and model/model_metadata.json (both written by the
notebook), charts from presentation/figures, and the objectives, insights and
recommendations from presentation/insights.json (shared with the slide deck), so the
report, the deck and the notebook always agree.

Usage (from the repository root):  python docs/build_report.py
"""

import json
from datetime import date
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, CondPageBreak, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "presentation" / "figures"
OUT = ROOT / "docs" / "AutoInland_Claims_Prediction_Report.pdf"
R = json.loads((ROOT / "docs" / "results.json").read_text())
M = json.loads((ROOT / "model" / "model_metadata.json").read_text())
N = json.loads((ROOT / "presentation" / "insights.json").read_text())

NAVY, BLUE, ORANGE, GREY, LIGHT = (colors.HexColor(c) for c in ("#14213d", "#257de0", "#f47230", "#5f6b7a", "#f3f5f9"))
PAGE_W, PAGE_H = A4
MARGIN = 2.2 * cm
TEXT_W = PAGE_W - 2 * MARGIN

base = getSampleStyleSheet()
S = {
    "body": ParagraphStyle("body", parent=base["BodyText"], fontName="Helvetica", fontSize=11, leading=16,
                           spaceAfter=8),
    "bullet": ParagraphStyle("bullet", parent=base["BodyText"], fontName="Helvetica", fontSize=11, leading=16,
                             leftIndent=14, bulletIndent=2, spaceAfter=4),
    "h1": ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=18, leading=23, textColor=NAVY, spaceBefore=6,
                         spaceAfter=10, keepWithNext=1),
    "h2": ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=13.5, leading=18, textColor=BLUE, spaceBefore=10,
                         spaceAfter=6, keepWithNext=1),
    "caption": ParagraphStyle("caption", fontName="Helvetica-Oblique", fontSize=9.5, leading=13, textColor=GREY,
                              spaceBefore=3, spaceAfter=12),
    "cell": ParagraphStyle("cell", fontName="Helvetica", fontSize=9.5, leading=12.5),
    "cellb": ParagraphStyle("cellb", fontName="Helvetica-Bold", fontSize=9.5, leading=12.5, textColor=colors.white),
    "callout": ParagraphStyle("callout", fontName="Helvetica", fontSize=11, leading=16, backColor=LIGHT,
                              borderPadding=(8, 10, 8, 10), spaceBefore=6, spaceAfter=14, leftIndent=4,
                              rightIndent=4),
    "title": ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=28, leading=34, textColor=colors.white),
    "subtitle": ParagraphStyle("subtitle", fontName="Helvetica", fontSize=14, leading=20,
                               textColor=colors.HexColor("#cadcfc")),
}
story = []
fig_no = [0]


def pct(v, d=1):
    return f"{v * 100:.{d}f}%"


def p(text, style="body"):
    story.append(Paragraph(text, S[style]))


def bullets(items):
    for item in items:
        story.append(Paragraph(item, S["bullet"], bulletText="•"))
    story.append(Spacer(1, 4))


def h1(text):
    story.append(PageBreak())
    story.append(Paragraph(text, S["h1"]))


def h2(text):
    story.append(Paragraph(text, S["h2"]))


def figure(name, caption, width=TEXT_W):
    path = FIG / name
    if not path.exists():
        return
    from reportlab.lib.utils import ImageReader
    iw, ih = ImageReader(str(path)).getSize()
    height = width * ih / iw
    if height > 15 * cm:
        width, height = width * 15 * cm / height, 15 * cm
    fig_no[0] += 1
    story.append(KeepTogether([Image(str(path), width=width, height=height),
                               Paragraph(f"Figure {fig_no[0]}. {caption}", S["caption"])]))


def table(rows, widths, header=True):
    data = [[Paragraph(str(c), S["cellb"] if header and i == 0 else S["cell"]) for c in row]
            for i, row in enumerate(rows)]
    t = Table(data, colWidths=[w * TEXT_W for w in widths], repeatRows=1 if header else 0)
    style = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#d5dae3")),
             ("VALIGN", (0, 0), (-1, -1), "TOP"),
             ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
             ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT])]
    if header:
        style.append(("BACKGROUND", (0, 0), (-1, 0), NAVY))
    t.setStyle(TableStyle(style))
    # Keep a line that introduces the table (ending in ':') and a sub-heading just before it on the table's page.
    lead = []
    if story and isinstance(story[-1], Paragraph) and story[-1].text.rstrip().endswith(":"):
        lead.insert(0, story.pop())
    if story and isinstance(story[-1], Paragraph) and story[-1].style.name == "h2":
        lead.insert(0, story.pop())
    if len(rows) <= 14:
        story.append(KeepTogether(lead + [t, Spacer(1, 10)]))
    else:
        story.extend([CondPageBreak(6 * cm)] + lead + [t, Spacer(1, 10)])


def on_page(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8.5)
    canvas.setFillColor(GREY)
    canvas.drawString(MARGIN, 1.2 * cm, "AutoInland: predicting claims in the next three months")
    canvas.drawRightString(PAGE_W - MARGIN, 1.2 * cm, f"Page {doc.page}")
    canvas.restoreState()


def on_cover(canvas, doc):
    canvas.saveState()
    canvas.setFillColor(NAVY)
    canvas.rect(0, 0, PAGE_W, PAGE_H, fill=1, stroke=0)
    canvas.setFillColor(ORANGE)
    canvas.rect(MARGIN, PAGE_H - 6.7 * cm, 3 * cm, 0.18 * cm, fill=1, stroke=0)
    canvas.restoreState()


# ---------------------------------------------------------------------------
# Shared numbers
# ---------------------------------------------------------------------------
hm = R["holdout"]["metrics"]
vol = R["holdout"]["volume"]
test = R["test"]
ops = M["holdout_operating_points"]
bal, cov = ops["Balanced (F1-optimal)"], ops["High coverage (cost 10:1)"]
dup = R["duplicates"]
split = R["split"]
model = R["model"]
best = R["benchmark"]
oot = {str(r["start month used"]): r for r in R["out_of_time"]}
cal = R["calibration_audit"]

# ---------------------------------------------------------------------------
# Cover
# ---------------------------------------------------------------------------
story += [Spacer(1, 5.2 * cm),
          Paragraph("Anticipating Claims Demand", S["title"]), Spacer(1, 6),
          Paragraph("Predicting which AutoInland vehicle insurance customers will submit a claim in the next "
                    "three months, and how many claims to plan for", S["subtitle"]),
          Spacer(1, 7 * cm),
          Paragraph("Detailed project report", S["subtitle"]),
          Paragraph("Douglas Boateng", S["subtitle"]),
          Paragraph(date.today().strftime("%B %Y"), S["subtitle"]),
          Spacer(1, 14),
          Paragraph(f'Live app: <link href="{M["app_url"]}" color="#f47230">{M["app_url"]}</link>', S["subtitle"])]

# ---------------------------------------------------------------------------
# Contents and executive summary
# ---------------------------------------------------------------------------
story.append(PageBreak())
story.append(Paragraph("Contents", S["h1"]))
contents = ["Executive summary", "1. Introduction", "2. Objectives", "3. The data and how it was cleaned",
            "4. Missing data", "5. What drives claims", "6. Validation design: why the results can be trusted",
            "7. Model comparison, calibration and cut-offs", "8. Results on unseen policies",
            "9. Claims demand forecast for new customers", "10. Insights", "11. Recommendations",
            "12. Limitations and risks", "13. Using the app", "Appendix A. Glossary",
            "Appendix B. Cleaning rules", "Appendix C. Metric definitions"]
bullets(contents)

story.append(PageBreak())
story.append(Paragraph("Executive summary", S["h1"]))
p("AutoInland wants to anticipate how many claims its customers will submit, so it can plan claims staff and "
  "cash ahead of time and keep service levels high. This project built a model that estimates, for each "
  "customer, the likelihood of a claim in the next three months, and adds those likelihoods up into a claims "
  "forecast.")
story.append(Paragraph(
    f"<b>Headline:</b> on {split['holdout_rows']:,} past policies kept aside from all model building (none of them "
    f"sharing a profile with training), the model forecast <b>{vol['expected']:.0f} claims</b> (likely range "
    f"{vol['low_95']:.0f} to {vol['high_95']:.0f}) and <b>{vol['actual']} happened</b>. The 30% of customers it "
    f"ranks highest contain <b>{pct(R['holdout']['top30_capture'], 0)}</b> of all claims.", S["callout"]))
p("<b>Key findings</b>")
bullets([f"<b>{i['headline']}.</b> {i['slide']} ({i['objective']})" for i in N["insights"]])
p("<b>Top recommendations</b>")
bullets([f"<b>{r['headline']}.</b> {r['slide']} ({r['insight']}, {r['objective']})" for r in N["recommendations"]])

# ---------------------------------------------------------------------------
# 1. Introduction
# ---------------------------------------------------------------------------
h1("1. Introduction")
for para in N["introduction"]:
    p(para)
h2("The data")
table([["File", "What it holds"],
       ["Train.csv", f"{R['rows']:,} policies, almost all starting in 2010, with the outcome: did the customer claim "
                     f"within three months? ({pct(R['claim_rate'])} did)"],
       ["Test.csv", "1,202 new policies without the outcome. Used only at the end, to produce a claims forecast."],
       ["NigerianStateNames.csv", "Official list of Local Government Areas (LGAs) and their States, used to repair "
                                  "location fields."],
       ["VariableDefinitions.csv", "What each column means."]], [0.28, 0.72])
p("Train.csv and Test.csv were never combined. Every learning and evaluation step used Train.csv only.")

# ---------------------------------------------------------------------------
# 2. Objectives
# ---------------------------------------------------------------------------
h1("2. Objectives")
p("Five objectives were set at the start. Each one is traced through the work to at least one insight and one "
  "recommendation, so every recommendation can be followed back to the evidence behind it.")
table([["No.", "Objective", "Work done (report section)"]] +
      [[o["id"], o["title"], o["work"]] for o in N["objectives"]], [0.08, 0.5, 0.42])
h2("Traceability: objective to insight to recommendation")
trace = []
for o in N["objectives"]:
    ins = [i for i in N["insights"] if i["objective"] == o["id"]]
    recs = [r for r in N["recommendations"] if r["objective"] == o["id"]]
    trace.append([o["id"], "; ".join(f"{i['id']}: {i['headline']}" for i in ins),
                  "; ".join(f"{r['id']}: {r['headline']}" for r in recs)])
table([["Objective", "Insights", "Recommendations"]] + trace, [0.12, 0.44, 0.44])

# ---------------------------------------------------------------------------
# 3. Data and cleaning
# ---------------------------------------------------------------------------
h1("3. The data and how it was cleaned (O1)")
p("Real policy records are messy. Before any modelling, every numeric field was plotted as it arrived, the "
  "problems were fixed with fixed rules, and the same charts were drawn again with the same bins and axes.")
figure("histograms_before_after.png",
       "The same histograms before (grey, top) and after (blue, bottom) cleaning. Values beyond the axes are drawn "
       "in the edge bars. Only Age changes: impossible values are removed. Skew is shown in each title.")
p(f"Age skewness moved from {R['age_skew']['before']:.2f} (driven by errors such as an age of -6,099) to "
  f"{R['age_skew']['after']:.2f}, a sensible moderate right skew. The number of policies held, the policy term and "
  "the start month were left alone: their unusual values (fleet customers, short-term covers) are genuine.")
h2("3.1 The cleaning rules")
table([["Field", "Problem", "Rule"]] + [[c["field"], c["problem"], c["rule"]] for c in N["cleaning_rules"]],
      [0.16, 0.4, 0.44])
p("Every rule is stateless: a fixed mapping or bound, with nothing calculated from the data. That is why the same "
  "rules can run before the data is split, inside the saved model and inside the app, giving identical results.")
h2("3.2 Test before you blank")
p("Two kinds of entry looked like junk but were checked against the claim rate before deciding what to do:")
ast = R["age_status"]
table([["Entry", "Claim rate", "Decision"],
       ["Age = 120 (a default birth year of 1890)", pct(ast.get("Default 120", 0)), "Kept as a signal: Age_Status = 'Default 120'"],
       ["Other impossible ages (negative, 320, under 18)", pct(ast.get("Other Invalid", 0)), "Kept as a signal: Age_Status = 'Other Invalid'"],
       ["Valid ages", pct(ast.get("Valid", 0)), "Used as recorded"],
       ["Colour 'As Attached' (details on a fleet schedule)", f"{R['schedule_attached']['rate']:.1f}%",
        "Kept as its own level, 'Schedule Attached'"],
       ["Colour blank", f"{R['schedule_attached']['blank_rate']:.1f}%", "Kept as 'Missing'"]], [0.46, 0.16, 0.38])
p("The two kinds of unusable age point in opposite directions. Lumping them together as 'missing' would have "
  "averaged the signal away.")

# ---------------------------------------------------------------------------
# 4. Missing data
# ---------------------------------------------------------------------------
h1("4. Missing data (O1)")
figure("missing_profile.png", "Share of policies with each field missing after cleaning.", TEXT_W * 0.8)
rows = [["Field", "Missing", "Claim rate if missing", "Claim rate if present"]]
for col, v in R["missing"].items():
    rows.append([col, f"{v['missing_%']:.1f}%", f"{v['claim_rate_if_missing_%']:.1f}%", f"{v['claim_rate_if_present_%']:.1f}%"])
table(rows, [0.31, 0.19, 0.25, 0.25])
p("Policies without a recorded vehicle or location claim far less often than those with one, and missingness "
  "follows the product sold (CarSafe almost never records colour or location). Missingness is therefore "
  "information, not noise. No rows were dropped and no field was filled with its most common value; instead each "
  "categorical field keeps an explicit 'Missing' level, and Age is filled inside the model with a median learned "
  "from the training data only (separately for companies and people).")

# ---------------------------------------------------------------------------
# 5. Drivers
# ---------------------------------------------------------------------------
h1("5. What drives claims (O2)")
p(f"Each chart shows the claim rate for a group, with the number of policies. The dashed line is the "
  f"{pct(R['claim_rate'])} average.")
figure("claim_rate_product_category.png", "Claim rate by product and by vehicle category.")
figure("claim_rate_gender_age.png", "Claim rate by customer type and age band.")
figure("claim_rate_month_policies.png", "Claim rate by start month, number of policies held and policy term.")
for para in N["driver_notes"]:
    p(para)

# ---------------------------------------------------------------------------
# 6. Validation
# ---------------------------------------------------------------------------
h1("6. Validation design: why the results can be trusted (O3)")
p(f"Many policies are exact copies of one another apart from their ID, probably fleet vehicles or bulk purchases. "
  f"There are {dup['duplicate groups (2+ identical policies)']:,.0f} such groups covering "
  f"{dup['policies inside those groups']:,.0f} policies, and {pct(dup['share of all claims inside duplicate groups'], 0)} "
  "of all claims sit inside them.")
p(f"With an ordinary random 80/20 split, {split['random_twin_claims']} of the {split['random_claims']} holdout claims "
  "would have had an identical twin in the training data: the model would partly be recognising answers it had "
  "already seen. The project therefore used a <b>group-aware split</b>: every group of identical policies sits "
  f"entirely in training or entirely in the holdout set ({split['train_rows']:,} training and "
  f"{split['holdout_rows']:,} holdout policies, {split['group_twin_claims']} holdout claims with a twin). Every "
  "cross-validation fold followed the same rule.")
bullets(["All learned steps (filling gaps, scaling, encoding, resampling, tuning, calibration, cut-offs) sit inside one "
         "pipeline that is re-fitted inside each training fold.",
         "The holdout set was used once, at the end.",
         "Cut-offs were chosen on out-of-fold training predictions, never on the holdout set.",
         "Test.csv was only scored, never used for learning."])

# ---------------------------------------------------------------------------
# 7. Models
# ---------------------------------------------------------------------------
h1("7. Model comparison, calibration and cut-offs (O3, O4)")
figure("model_comparison.png", "Cross-validated PR-AUC of each model with its best imbalance strategy (group-aware "
                               "5-fold CV on the training set). Error bars show one standard deviation across folds.")
table([["Model", "Best strategy", "CV PR-AUC", "CV ROC-AUC"]] +
      [[k, v["strategy"], f"{v['pr_auc']:.3f} (sd {v['pr_auc_std']:.3f})", f"{v['roc_auc']:.3f}"]
       for k, v in sorted(best.items(), key=lambda kv: -kv[1]["pr_auc"])], [0.3, 0.2, 0.28, 0.22])
p(f"The two leading models were tuned. The selected model is <b>{model['name']}</b> ({model['strategy']} imbalance "
  f"handling), whose cross-validated PR-AUC moved from {model['cv_pr_auc_default']:.3f} to "
  f"{model['cv_pr_auc_tuned']:.3f} after tuning. SMOTE and SMOTEENN did not beat simpler options: synthetic policies "
  "built from encoded categories are unrealistic, and resampling distorts the probabilities this project needs for "
  "forecasting.")
h2("7.1 Should the start month be used?")
p("Claim rates fall from January to December starts. That could be seasonality or a recording lag (late-year "
  "policies had less time for a claim to be recorded). The model was tested with and without the month, including "
  "an out-of-time test: train on January to September starts and score October to December.")
table([["Start month used", "CV PR-AUC", "Oct-Dec PR-AUC", "Oct-Dec predicted", "Oct-Dec actual"]] +
      [[k, f"{v['CV PR-AUC']:.3f}", f"{v['Oct-Dec PR-AUC']:.3f}", f"{v['Oct-Dec mean predicted %']:.1f}%",
        f"{v['Oct-Dec actual claim rate %']:.1f}%"] for k, v in oot.items()], [0.2, 0.18, 0.2, 0.21, 0.21])
p(N["month_decision"])
h2("7.2 Calibration: can the probabilities be added up?")
figure("calibration_audit.png", "Reliability curves: predicted likelihood against the actual claim rate "
                                "(out-of-fold, training set). The dashed line is perfect calibration.", TEXT_W * 0.62)
table([["Calibration", "Brier", "Log-loss", "ECE", "Mean predicted", "Actual rate"]] +
      [[k, f"{v['Brier score']:.4f}", f"{v['Log-loss']:.4f}", f"{v['ECE']:.4f}", pct(v["Mean predicted"]),
        pct(v["Actual rate"])] for k, v in cal.items()], [0.2, 0.14, 0.16, 0.14, 0.18, 0.18])
p(f"Sigmoid and isotonic calibration were equally accurate (Brier {cal['sigmoid']['Brier score']:.4f} and "
  f"{cal['isotonic']['Brier score']:.4f}), and both fixed the raw model's under-prediction (mean "
  f"{pct(cal['none']['Mean predicted'])} against {pct(cal['none']['Actual rate'])} actual). <b>{R['calibration_method'].title()}</b> "
  f"was adopted because it keeps the ranking intact (PR-AUC {cal['sigmoid']['PR-AUC']:.3f} against "
  f"{cal['isotonic']['PR-AUC']:.3f}) and never gives a customer a likelihood of exactly 0% or 100%. Calibrated "
  "probabilities are what make the claims forecast possible: the expected number of claims in any group is the sum "
  "of its probabilities.")
h2("7.3 Cut-offs for flagging customers")
p("The cut-offs were chosen on out-of-fold training predictions; the figures below are holdout results. The balanced "
  "rule maximises the F1-score; the high-coverage rule minimises cost if missing a claimant is assumed to be ten "
  "times worse than an unnecessary contact (an assumption for management to replace with real costs).")
table([["Rule", "Flag at", "Customers flagged", "Claims caught", "Flagged who claimed"]] +
      [[k, pct(v["Threshold"]), pct(v["Share flagged"], 0), pct(v["Recall"], 0), pct(v["Precision"], 0)]
       for k, v in ops.items()], [0.32, 0.14, 0.18, 0.18, 0.18])

# ---------------------------------------------------------------------------
# 8. Results
# ---------------------------------------------------------------------------
h1("8. Results on unseen policies (O3, O4)")
table([["Measure", "Holdout value", "What it means"],
       ["ROC-AUC", f"{hm['ROC-AUC']:.3f}", f"Picks the claimant over the non-claimant {pct(hm['ROC-AUC'], 0)} of the "
                                         "time when shown one of each (0.5 is a coin toss)."],
       ["PR-AUC", f"{hm['PR-AUC']:.3f}", f"Ranking quality on the rare claimants; random ranking scores "
                                       f"{R['claim_rate']:.3f}."],
       ["Claims caught (recall)", pct(hm["Recall"], 0), "Share of real claimants flagged by the balanced rule."],
       ["Flagged who claimed (precision)", pct(hm["Precision"], 0),
        f"{hm['Precision'] / R['claim_rate']:.1f} times the average claim rate."],
       ["Non-claimants flagged", pct(hm["False positive rate"], 0), "Unnecessary contacts under the balanced rule."],
       ["Brier score", f"{hm['Brier score']:.3f}", "Average squared error of the probabilities (lower is better)."],
       ["Claims forecast vs actual", f"{vol['expected']:.0f} vs {vol['actual']}",
        f"Likely range {vol['low_95']:.0f} to {vol['high_95']:.0f}."]], [0.28, 0.17, 0.55])
figure("holdout_evaluation.png", "ROC curve, precision-recall curve and confusion matrix on the holdout set.")
figure("decile_lift.png", "Actual and predicted claim rate by risk decile on the holdout set (decile 1 = highest "
                          "predicted likelihood).")
lift = M["holdout_lift"]
table([["Decile", "Policies", "Claims", "Actual rate", "Predicted rate", "Lift", "Cumulative share of claims"]] +
      [[int(r["decile"]), int(r["policies"]), int(r["claims"]), pct(r["actual_rate"]), pct(r["predicted_rate"]),
        f"{r['lift']:.2f}x", pct(r["cumulative_share_of_claims"], 0)] for r in lift],
      [0.1, 0.12, 0.11, 0.15, 0.17, 0.1, 0.25])
figure("claims_volume_holdout.png", "Forecast (sum of probabilities) against actual claims by product, holdout set.")
figure("feature_importance.png", "Permutation importance: drop in holdout PR-AUC when each raw column is shuffled.")

# ---------------------------------------------------------------------------
# 9. Test forecast
# ---------------------------------------------------------------------------
h1("9. Claims demand forecast for new customers (O4, O5)")
p(f"The saved pipeline scored the {test['customers']:,} new customers in Test.csv straight from their raw values. "
  f"Adding up the probabilities, AutoInland should expect about <b>{test['expected']['expected']:.0f} claims</b> "
  f"from these customers in the next three months (likely range {test['expected']['low_95']:.0f} to "
  f"{test['expected']['high_95']:.0f}). The balanced rule flags {test['flagged']:,} customers for the "
  "claims-readiness list.")
figure("test_demand.png", "Expected claims from Test.csv customers by policy start month and by product.")
table([["Product", "Expected claims"]] + [[k, f"{v:.1f}"] for k, v in test["by_product"].items()], [0.5, 0.5])
table([["Tier", "Customers"]] + [[k, f"{v:,}"] for k, v in test["tiers"].items()], [0.5, 0.5])

# ---------------------------------------------------------------------------
# 10-11. Insights and recommendations
# ---------------------------------------------------------------------------
h1("10. Insights")
for i in N["insights"]:
    story.append(KeepTogether([Paragraph(f"{i['id']}. {i['headline']} <font color='#5f6b7a'>({i['objective']})</font>",
                                         S["h2"]), Paragraph(i["detail"], S["body"])]))
h1("11. Recommendations")
for r in N["recommendations"]:
    story.append(KeepTogether([
        Paragraph(f"{r['id']}. {r['headline']} <font color='#5f6b7a'>({r['insight']}, {r['objective']})</font>", S["h2"]),
        Paragraph(r["detail"], S["body"]),
        Paragraph(f"<b>Expected effect:</b> {r['effect']}", S["body"])]))

# ---------------------------------------------------------------------------
# 12-13. Limitations and app
# ---------------------------------------------------------------------------
h1("12. Limitations and risks")
bullets(N["limitations"])
h1("13. Using the app")
p(f'The model is deployed at <link href="{M["app_url"]}" color="#257de0">{M["app_url"]}</link>. It loads the same '
  "saved pipeline used in this report.")
bullets(["<b>Check a Customer:</b> enter one customer's details (the LGA list follows the chosen State; optional "
         "fields appear only when needed) to see the likelihood, how it compares with the average, the tier, a "
         "suggested action and the main reasons for the estimate.",
         "<b>Forecast a Portfolio:</b> upload a CSV in the Test.csv layout, or use the sample, to get the expected "
         "number of claims with a likely range, a breakdown by product and start month, and a downloadable file.",
         "<b>Model Performance:</b> holdout results in plain English, the flagging rules and the decile table.",
         "<b>Sidebar:</b> choose the balanced or high-coverage flagging rule, or set a custom cut-off."])

# ---------------------------------------------------------------------------
# Appendices
# ---------------------------------------------------------------------------
h1("Appendix A. Glossary")
table([["Term", "Meaning"]] + N["glossary"], [0.28, 0.72])
h1("Appendix B. Cleaning rules")
table([["Field", "Problem", "Rule"]] + [[c["field"], c["problem"], c["rule"]] for c in N["cleaning_rules"]],
      [0.16, 0.4, 0.44])
h1("Appendix C. Metric definitions")
table([["Metric", "Definition"],
       ["Recall", "Claims caught / all real claims."],
       ["Precision", "Claims caught / all flagged customers."],
       ["False positive rate", "Non-claimants flagged / all non-claimants."],
       ["F1-score", "2 x precision x recall / (precision + recall)."],
       ["ROC-AUC", "Probability that a random claimant is scored above a random non-claimant."],
       ["PR-AUC", "Average precision across all recall levels."],
       ["Brier score", "Mean of (predicted probability - actual outcome) squared."],
       ["ECE", "Average gap between predicted and actual claim rates across probability bands, weighted by size."],
       ["Lift", "Claim rate of a group divided by the overall claim rate."],
       ["Expected claims", "Sum of the calibrated probabilities. The 95% range uses the variance sum of p(1 - p)."]],
      [0.25, 0.75])

doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN, topMargin=2 * cm,
                        bottomMargin=2 * cm, title="AutoInland: Anticipating Claims Demand", author="Douglas Boateng")
doc.build(story, onFirstPage=on_cover, onLaterPages=on_page)
print(f"Wrote {OUT}")
