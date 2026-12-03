// Builds presentation/AutoInland_Claim_Prediction.pptx (12 slides).
// Numbers come from docs/results.json and model/model_metadata.json (written by the notebook);
// objectives, insights and recommendations come from presentation/insights.json, which the
// PDF report (docs/build_report.py) also uses, so the deck, report and notebook agree.
// Usage (from the repository root):  npm install --prefix presentation && node presentation/build_presentation.js

const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const ROOT = path.resolve(__dirname, "..");
const FIG = (name) => path.join(ROOT, "presentation", "figures", name);
const read = (p) => JSON.parse(fs.readFileSync(path.join(ROOT, p), "utf8"));
const meta = read("model/model_metadata.json");
const R = read("docs/results.json");
const N = read("presentation/insights.json");
const pct = (v, d = 0) => `${(v * 100).toFixed(d)}%`;
const hm = R.holdout.metrics, vol = R.holdout.volume, test = R.test;

// Palette: navy dominates, orange marks claims and risk, blue matches the notebook charts.
const NAVY = "14213D", ORANGE = "F47230", BLUE = "257DE0", INK = "191919", MUTED = "5F6B7A",
      LIGHT = "F3F5F9", WHITE = "FFFFFF", PALE = "CADCFC";
const HEAD = "Cambria", BODY = "Calibri";

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5 in
pres.author = "Douglas Boateng";
pres.title = "AutoInland: Anticipating Claims Demand";
const W = 13.33, M = 0.6;

function titled(title, sub, tag) {
  const s = pres.addSlide();
  s.background = { color: WHITE };
  s.addText(title, { x: M, y: 0.35, w: W - 2 * M - 1.6, h: 0.8, fontFace: HEAD, fontSize: 32, bold: true,
                     color: NAVY, margin: 0, isTextBox: true, objectName: "title" });
  if (tag) {
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: W - M - 1.4, y: 0.47, w: 1.4, h: 0.5, fill: { color: LIGHT },
                                                line: { color: LIGHT }, rectRadius: 0.1 });
    s.addText(tag, { x: W - M - 1.4, y: 0.47, w: 1.4, h: 0.5, fontFace: BODY, fontSize: 15, bold: true,
                     color: BLUE, align: "center", valign: "middle", margin: 0, isTextBox: true });
  }
  if (sub) s.addText(sub, { x: M, y: 1.12, w: W - 2 * M, h: 0.45, fontFace: BODY, fontSize: 18,
                            color: MUTED, margin: 0, isTextBox: true, objectName: "subtitle" });
  s.addText(`${pres.slides.length}`, { x: W - 1.0, y: 7.0, w: 0.5, h: 0.3, fontFace: BODY, fontSize: 12,
                                       color: MUTED, align: "right", margin: 0, isTextBox: true });
  return s;
}

function card(s, x, y, w, h, head, body, accent = BLUE, bodySize = 16, headH = 0.45, headSize = 19) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: LIGHT }, line: { color: LIGHT },
                                              rectRadius: 0.12 });
  s.addText(head, { x: x + 0.25, y: y + 0.18, w: w - 0.5, h: headH, fontFace: HEAD, fontSize: headSize, bold: true,
                    color: accent, valign: "top", margin: 0, isTextBox: true });
  s.addText(body, { x: x + 0.25, y: y + headH + 0.25, w: w - 0.5, h: h - headH - 0.4, fontFace: BODY, fontSize: bodySize,
                    color: INK, valign: "top", margin: 0, isTextBox: true });
}

function stat(s, x, y, w, value, label, color = NAVY, size = 44) {
  s.addText(value, { x, y, w, h: 0.9, fontFace: HEAD, fontSize: size, bold: true, color, margin: 0,
                     isTextBox: true });
  s.addText(label, { x, y: y + 0.92, w, h: 0.8, fontFace: BODY, fontSize: 16, color: MUTED, valign: "top",
                     margin: 0, isTextBox: true });
}

function chartStyle(extra = {}) {
  return Object.assign({
    catAxisLabelColor: "404040", valAxisLabelColor: "707070", catAxisLabelFontFace: BODY,
    valAxisLabelFontFace: BODY, catAxisLabelFontSize: 14, valAxisLabelFontSize: 12,
    dataLabelFontFace: BODY, dataLabelFontSize: 13, dataLabelColor: INK,
    valGridLine: { color: "E6E6E6", size: 0.75 }, catGridLine: { style: "none" },
    titleFontFace: HEAD, titleFontSize: 16, titleColor: NAVY, showTitle: true,
  }, extra);
}

// 1. Title -------------------------------------------------------------------------------
{
  const s = pres.addSlide();
  s.background = { color: NAVY };
  s.addShape(pres.shapes.RECTANGLE, { x: M, y: 1.75, w: 1.2, h: 0.08, fill: { color: ORANGE }, line: { color: ORANGE } });
  s.addText("Anticipating Claims Demand", { x: M, y: 2.0, w: 12, h: 1.2, fontFace: HEAD, fontSize: 48,
            bold: true, color: WHITE, margin: 0, isTextBox: true });
  s.addText("Which AutoInland customers will submit a claim in the next three months, and how many claims should we plan for?",
            { x: M, y: 3.25, w: 11.5, h: 1.0, fontFace: BODY, fontSize: 22, color: PALE, margin: 0, isTextBox: true });
  s.addText("Data cleaning, claim drivers, a calibrated model, a claims forecast and a live app",
            { x: M, y: 5.5, w: 11.5, h: 0.5, fontFace: BODY, fontSize: 17, color: PALE, margin: 0, isTextBox: true });
  s.addText("Douglas Boateng", { x: M, y: 6.05, w: 8, h: 0.45, fontFace: BODY, fontSize: 18, bold: true,
                                 color: ORANGE, margin: 0, isTextBox: true });
}

// 2. Introduction --------------------------------------------------------------------------
{
  const s = titled("Introduction: plan for claims before they arrive",
                   "A claim is one of the few moments an insurer meets its customer: being ready decides satisfaction");
  stat(s, M, 1.9, 2.9, R.rows.toLocaleString("en-GB"), "past policies (2010) with the outcome known");
  stat(s, M + 3.1, 1.9, 2.9, pct(R.claim_rate, 1), "claimed within three months", ORANGE);
  stat(s, M + 6.2, 1.9, 2.9, "7.3 : 1", "non-claims for every claim: a rare outcome");
  stat(s, M + 9.3, 1.9, 2.9, "1,202", "new customers to forecast");
  card(s, M, 4.3, 5.9, 2.45, "The business need", N.deck.intro_need, BLUE, 18);
  card(s, M + 6.2, 4.3, 5.9, 2.45, "The question", N.deck.intro_question, ORANGE, 18);
}

// 3. Objectives with traceability ---------------------------------------------------------------
{
  const s = titled("Objectives, and where each one leads", "Every insight and recommendation traces back to an objective");
  const hdr = (t) => ({ text: t, options: { bold: true, color: WHITE, fill: { color: NAVY }, fontSize: 16 } });
  const rows = [[hdr("Objective"), hdr("What we set out to do"), hdr("Insights"), hdr("Recommendations")]];
  N.objectives.forEach((o) => {
    rows.push([
      { text: o.id, options: { bold: true, color: BLUE } }, o.short,
      N.insights.filter((i) => i.objective === o.id).map((i) => i.id).join(", "),
      N.recommendations.filter((r) => r.objective === o.id).map((r) => r.id).join(", "),
    ]);
  });
  s.addTable(rows, { x: M, y: 1.8, w: W - 2 * M, colW: [1.4, 6.5, 1.8, 2.43], fontFace: BODY, fontSize: 17,
                     color: INK, border: { type: "solid", color: "D5DAE3", pt: 0.75 }, fill: { color: WHITE },
                     rowH: 0.78, valign: "middle", margin: 0.08 });
}

// 4. Key terms --------------------------------------------------------------------------------
{
  const s = titled("Key terms in plain English");
  const cw = 2.85, ch = 2.4, gx = 0.2;
  N.deck.terms.forEach(([h, b], i) => {
    const col = i % 4, row = Math.floor(i / 4);
    card(s, M + col * (cw + gx), 1.45 + row * (ch + 0.3), cw, ch, h, b, row === 0 ? NAVY : BLUE, 17);
  });
}

// 5. Data and cleaning (O1) -------------------------------------------------------------------
{
  const s = titled("Messy records, fixed with transparent rules", "Same histograms before (grey) and after (blue) cleaning", "O1");
  s.addImage({ path: FIG("histograms_before_after.png"), x: M, y: 1.65, w: 9.0, h: 3.7,
    altText: "Histograms of age, policies held, policy duration and start month, before (grey) and after (blue) cleaning, on the same bins and axes" });
  s.addText(`Only Age changes: impossible values removed, skew from ${R.age_skew.before.toFixed(1)} to ${R.age_skew.after.toFixed(2)}. `
            + `${R.location.states_before} raw State values became ${R.location.states_after} real States via the official LGA list.`,
            { x: M, y: 5.5, w: 9.0, h: 1.2, fontFace: BODY, fontSize: 17, color: INK, valign: "top", margin: 0, isTextBox: true });
  const ast = R.age_status;
  card(s, M + 9.25, 1.65, 2.88, 2.5, "Age 120 is a signal",
       `Default birth year 1890: ${pct(ast["Default 120"])} claim. Other impossible ages: ${pct(ast["Other Invalid"])}.`, ORANGE, 16, 0.45, 18);
  card(s, M + 9.25, 4.3, 2.88, 2.5, "'As Attached' too",
       `Fleet-schedule vehicles: ${R.schedule_attached.rate.toFixed(0)}% claim, vs ${R.schedule_attached.blank_rate.toFixed(0)}% for a blank colour.`, ORANGE, 16, 0.45, 18);
}

// 6. Drivers (O2) ---------------------------------------------------------------------------------
{
  const s = titled("The product sold drives claims demand", `Claim rate by product; the portfolio average is ${pct(R.claim_rate, 0)}`, "O2");
  const prod = Object.entries(R.product_rates).sort((a, b) => a[1] - b[1]);
  s.addChart(pres.charts.BAR, [{ name: "Claim rate", labels: prod.map((p) => p[0]), values: prod.map((p) => p[1] / 100) }],
    chartStyle({ x: M, y: 1.7, w: 7.4, h: 5.1, barDir: "bar", title: "Claim rate within three months",
                 chartColors: prod.map((p) => (p[1] / 100 > R.claim_rate ? ORANGE : BLUE)),
                 showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0%", valAxisLabelFormatCode: "0%",
                 valAxisMaxVal: 0.8, showLegend: false, barGapWidthPct: 45 }));
  const g = R.gender_rates, np = R.no_pol_rates, ab = R.age_band_rates;
  stat(s, M + 7.8, 1.8, 4.3, `${g.Entity.toFixed(0)}%`, "claim rate for company accounts, about three times individuals", ORANGE, 40);
  stat(s, M + 7.8, 3.5, 4.3, `${np["4+"].toFixed(0)}% vs ${np["1"].toFixed(0)}%`, "customers with 4+ policies vs one policy", NAVY, 40);
  stat(s, M + 7.8, 5.2, 4.3, `${ab["<25"].toFixed(0)}% vs ${ab["65+"].toFixed(0)}%`, "under-25s vs customers aged 65 and over", NAVY, 40);
}

// 7. Validation and model choice (O3) ---------------------------------------------------------------
{
  const s = titled("Honest testing: identical policies kept together", "Group-aware split and cross-validation", "O3");
  const d = R.duplicates, sp = R.split;
  stat(s, M, 1.8, 4.2, pct(d["share of all claims inside duplicate groups"]), "of all claims sit in groups of identical policies (fleets, bulk purchases)", ORANGE, 44);
  stat(s, M, 3.65, 4.2, `${sp.random_twin_claims} of ${sp.random_claims}`, "holdout claims would have had a twin in training with a random split. Our split: 0", NAVY, 40);
  s.addText(N.deck.validation_note, { x: M, y: 5.6, w: 4.2, h: 1.2, fontFace: BODY, fontSize: 15, color: INK,
                                      valign: "top", margin: 0, isTextBox: true });
  const b = Object.entries(R.benchmark).sort((a, c) => a[1].pr_auc - c[1].pr_auc);
  s.addChart(pres.charts.BAR, [{ name: "PR-AUC", labels: b.map(([k]) => k), values: b.map(([, v]) => v.pr_auc) }],
    chartStyle({ x: M + 4.6, y: 1.7, w: 7.5, h: 5.1, barDir: "bar",
                 title: `Cross-validated PR-AUC (orange = chosen; tied with LightGBM after tuning)`,
                 chartColors: b.map(([k]) => (k === R.model.name ? ORANGE : BLUE)), showValue: true,
                 dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000", valAxisLabelFormatCode: "0.00",
                 valAxisMinVal: 0, showLegend: false, barGapWidthPct: 45 }));
}

// 8. Holdout results and lift (O3) ------------------------------------------------------------------
{
  const s = titled("The model concentrates claims at the top", `Holdout: ${R.split.holdout_rows.toLocaleString("en-GB")} policies never seen in any form`, "O3");
  const lift = meta.holdout_lift;
  s.addChart(pres.charts.BAR, [
      { name: "Actual claim rate", labels: lift.map((r) => `${r.decile}`), values: lift.map((r) => r.actual_rate) },
      { name: "Predicted claim rate", labels: lift.map((r) => `${r.decile}`), values: lift.map((r) => r.predicted_rate) }],
    chartStyle({ x: M, y: 1.7, w: 8.2, h: 5.1, barDir: "col", title: "Claim rate by risk decile (1 = highest predicted)",
                 chartColors: [BLUE, ORANGE], showLegend: true, legendPos: "b", legendFontFace: BODY, legendFontSize: 14,
                 valAxisLabelFormatCode: "0%", barGapWidthPct: 40 }));
  stat(s, M + 8.6, 1.8, 3.6, pct(R.holdout.top30_capture), "of claims are in the top 30% of scores", ORANGE, 44);
  stat(s, M + 8.6, 3.55, 3.6, hm["ROC-AUC"].toFixed(2), "ROC-AUC (0.5 = coin toss)", NAVY, 40);
  stat(s, M + 8.6, 5.15, 3.6, hm["PR-AUC"].toFixed(2), `PR-AUC (random = ${R.claim_rate.toFixed(2)})`, NAVY, 40);
}

// 9. Claims volume and operating points (O4) -----------------------------------------------------------
{
  const s = titled("The forecast adds up", "Calibrated likelihoods summed into an expected number of claims", "O4");
  const vp = Object.entries(R.holdout.volume_by_product).filter(([, v]) => v.actual_claims > 0 || v.expected_claims > 2);
  s.addChart(pres.charts.BAR, [
      { name: "Actual claims", labels: vp.map(([k]) => k), values: vp.map(([, v]) => v.actual_claims) },
      { name: "Forecast", labels: vp.map(([k]) => k), values: vp.map(([, v]) => Math.round(v.expected_claims)) }],
    chartStyle({ x: M, y: 1.7, w: 6.9, h: 3.6, barDir: "col", title: "Holdout claims by product: actual vs forecast",
                 chartColors: [BLUE, ORANGE], showLegend: true, legendPos: "b", legendFontFace: BODY, legendFontSize: 13,
                 showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 11, catAxisLabelFontSize: 12,
                 barGapWidthPct: 40 }));
  stat(s, M + 7.3, 1.8, 4.8, `${vol.expected.toFixed(0)} vs ${vol.actual}`, `claims forecast vs actual on the holdout (range ${vol.low_95.toFixed(0)} to ${vol.high_95.toFixed(0)})`, ORANGE, 44);
  const hdr = (t) => ({ text: t, options: { bold: true, color: WHITE, fill: { color: NAVY } } });
  const ops = meta.holdout_operating_points;
  const rows = [[hdr("Flagging rule"), hdr("Flag at"), hdr("Customers flagged"), hdr("Claims caught"), hdr("Flagged who claimed")]];
  Object.entries(ops).forEach(([k, v]) => rows.push([k, pct(v.Threshold, 1), pct(v["Share flagged"]), pct(v.Recall), pct(v.Precision)]));
  s.addTable(rows, { x: M, y: 5.45, w: W - 2 * M, colW: [3.6, 1.6, 2.3, 2.3, 2.33], fontFace: BODY, fontSize: 15,
                     color: INK, border: { type: "solid", color: "D5DAE3", pt: 0.75 }, rowH: 0.34, margin: 0.05 });
  s.addText(N.deck.volume_note, { x: M + 7.3, y: 3.65, w: 4.8, h: 1.6, fontFace: BODY, fontSize: 15, color: INK,
                                  valign: "top", margin: 0, isTextBox: true });
}

// 10. Insights -------------------------------------------------------------------------------------------
{
  const s = titled("Insights");
  const cw = 3.9, ch = 2.55;
  N.insights.slice(0, 6).forEach((ins, i) => {
    const x = M + (i % 3) * (cw + 0.2), y = 1.4 + Math.floor(i / 3) * (ch + 0.3);
    card(s, x, y, cw, ch, `${ins.id}  ${ins.headline}`, `${ins.slide}  (${ins.objective})`, i % 2 ? NAVY : BLUE, 16, 0.95, 18);
  });
}

// 11. Recommendations ---------------------------------------------------------------------------------------
{
  const s = pres.addSlide();
  s.background = { color: NAVY };
  s.addText("Recommendations", { x: M, y: 0.4, w: 12, h: 0.8, fontFace: HEAD, fontSize: 34, bold: true,
            color: WHITE, margin: 0, isTextBox: true });
  const cw = 3.9, ch = 2.6;
  N.recommendations.slice(0, 6).forEach((r, i) => {
    const x = M + (i % 3) * (cw + 0.2), y = 1.45 + Math.floor(i / 3) * (ch + 0.3);
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: cw, h: ch, fill: { color: "22325A" },
                                                line: { color: "22325A" }, rectRadius: 0.12 });
    s.addText(r.id, { x: x + 0.25, y: y + 0.18, w: 0.8, h: 0.5, fontFace: HEAD, fontSize: 24, bold: true,
                      color: ORANGE, margin: 0, isTextBox: true });
    s.addText(`${r.insight} | ${r.objective}`, { x: x + 1.1, y: y + 0.22, w: cw - 1.35, h: 0.4, fontFace: BODY,
              fontSize: 13, color: PALE, align: "right", margin: 0, isTextBox: true });
    s.addText(r.headline, { x: x + 0.25, y: y + 0.72, w: cw - 0.5, h: 0.75, fontFace: HEAD, fontSize: 17, bold: true,
                            color: WHITE, valign: "top", margin: 0, isTextBox: true });
    s.addText(r.slide, { x: x + 0.25, y: y + 1.45, w: cw - 0.5, h: 1.05, fontFace: BODY, fontSize: 15,
                         color: "D8E2F5", valign: "top", margin: 0, isTextBox: true });
  });
}

// 12. App and next steps (O5) --------------------------------------------------------------------------------
{
  const s = titled("A live tool for claims and finance teams", "Streamlit app on the single saved pipeline", "O5");
  card(s, M, 1.8, 3.85, 1.9, "Check a customer", "Likelihood, tier, suggested action and the main reasons for the estimate.", NAVY, 16);
  card(s, M + 4.05, 1.8, 3.85, 1.9, "Forecast a portfolio", "Upload customers: expected claims with a likely range, by product and start month.", NAVY, 16);
  card(s, M + 8.1, 1.8, 4.03, 1.9, "Choose the flagging rule", "Balanced, high coverage or custom cut-off, with the trade-off shown.", NAVY, 16);
  const e = test.expected;
  stat(s, M, 4.45, 4.0, `${e.expected.toFixed(0)} claims`, `expected from the 1,202 new customers (range ${e.low_95.toFixed(0)} to ${e.high_95.toFixed(0)})`, ORANGE, 40);
  s.addText([{ text: "Live app: ", options: { bold: true } }, { text: meta.app_url, options: { hyperlink: { url: meta.app_url } } }],
            { x: M + 4.4, y: 4.5, w: 7.7, h: 0.5, fontFace: BODY, fontSize: 18, color: NAVY, margin: 0, isTextBox: true });
  s.addText(N.deck.next_steps.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < N.deck.next_steps.length - 1 } })),
            { x: M + 4.4, y: 5.1, w: 7.7, h: 1.75, fontFace: BODY, fontSize: 17, color: INK, valign: "top",
              paraSpaceAfter: 4, margin: 0, isTextBox: true });
}

pres.writeFile({ fileName: path.join(ROOT, "presentation", "AutoInland_Claim_Prediction.pptx") })
  .then((f) => console.log("Wrote " + f + " with " + pres.slides.length + " slides"));
