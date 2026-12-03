// Builds presentation/AutoInland_Claim_Prediction.pptx from the notebook's saved
// charts (presentation/figures) and metrics (model/model_metadata.json).
// Usage (from the repository root):  node presentation/build_presentation.js
// Requires: npm install pptxgenjs

const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const ROOT = path.resolve(__dirname, "..");
const FIG = (name) => path.join(ROOT, "presentation", "figures", name);
const meta = JSON.parse(fs.readFileSync(path.join(ROOT, "model", "model_metadata.json"), "utf8"));
const m = meta.holdout_metrics;
const insights = JSON.parse(fs.readFileSync(path.join(ROOT, "presentation", "insights.json"), "utf8"));
const APP_URL = meta.app_url || "Link in the GitHub README";
const pct = (v, d = 0) => `${(v * 100).toFixed(d)}%`;

// Palette: navy dominates, orange marks risk, blue matches the charts.
const NAVY = "14213D", ORANGE = "F47230", BLUE = "257DE0", INK = "191919", MUTED = "5F6B7A",
      LIGHT = "F3F5F9", WHITE = "FFFFFF";
const HEAD = "Cambria", BODY = "Calibri";

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5 in
pres.author = "Douglas Boateng";
pres.title = "AutoInland Early Claim Prediction";

const W = 13.33, M = 0.6;

function titled(title, sub) {
  const s = pres.addSlide();
  s.background = { color: WHITE };
  s.addText(title, { x: M, y: 0.35, w: W - 2 * M, h: 0.8, fontFace: HEAD, fontSize: 34, bold: true,
                     color: NAVY, margin: 0, isTextBox: true, objectName: "title" });
  if (sub) s.addText(sub, { x: M, y: 1.12, w: W - 2 * M, h: 0.45, fontFace: BODY, fontSize: 17,
                            color: MUTED, margin: 0, isTextBox: true, objectName: "subtitle" });
  s.addText(`${pres.slides.length}`, { x: W - 1.0, y: 7.0, w: 0.5, h: 0.3, fontFace: BODY, fontSize: 11,
                                       color: MUTED, align: "right", margin: 0, isTextBox: true });
  return s;
}

function bullets(s, items, x, y, w, h, size = 17) {
  s.addText(items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1 } })),
            { x, y, w, h, fontFace: BODY, fontSize: size, color: INK, valign: "top", paraSpaceAfter: 10,
              isTextBox: true });
}

function card(s, x, y, w, h, head, body, accent = BLUE, bodySize = 15) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: LIGHT }, line: { color: LIGHT },
                                              rectRadius: 0.12 });
  s.addText(head, { x: x + 0.25, y: y + 0.18, w: w - 0.5, h: 0.45, fontFace: HEAD, fontSize: 19, bold: true,
                    color: accent, margin: 0, isTextBox: true });
  s.addText(body, { x: x + 0.25, y: y + 0.68, w: w - 0.5, h: h - 0.82, fontFace: BODY, fontSize: bodySize,
                    color: INK, valign: "top", margin: 0, isTextBox: true });
}

function stat(s, x, y, w, value, label, color = NAVY) {
  s.addText(value, { x, y, w, h: 1.0, fontFace: HEAD, fontSize: 48, bold: true, color, margin: 0,
                     isTextBox: true });
  s.addText(label, { x, y: y + 1.0, w, h: 0.75, fontFace: BODY, fontSize: 16, color: MUTED, valign: "top",
                     margin: 0, isTextBox: true });
}

function image(s, name, x, y, w, h) {
  s.addImage({ path: FIG(name), x, y, w, h, sizing: { type: "contain", w, h } });
}

// 1. Title ---------------------------------------------------------------------
{
  const s = pres.addSlide();
  s.background = { color: NAVY };
  s.addText("Predicting Early Vehicle Insurance Claims", { x: M, y: 2.0, w: 11.5, h: 1.3, fontFace: HEAD,
            fontSize: 44, bold: true, color: WHITE, margin: 0, isTextBox: true });
  s.addText("Which new AutoInland policies are likely to claim within three months of inception?",
            { x: M, y: 3.35, w: 11.5, h: 0.7, fontFace: BODY, fontSize: 22, color: "CADCFC", margin: 0,
              isTextBox: true });
  s.addText("End-to-end machine learning project: data cleaning, risk analysis, model, deployed app",
            { x: M, y: 5.6, w: 11.5, h: 0.5, fontFace: BODY, fontSize: 16, color: "CADCFC", margin: 0,
              isTextBox: true });
  s.addText("Douglas Boateng", { x: M, y: 6.1, w: 8, h: 0.45, fontFace: BODY, fontSize: 16, bold: true,
                                 color: ORANGE, margin: 0, isTextBox: true });
}

// 2. Business problem -----------------------------------------------------------
{
  const s = titled("Early claims are the costliest claims",
                   "A claim in the first 90 days arrives before the insurer has earned most of the premium");
  stat(s, M, 1.95, 2.9, "12,079", "historical policies analysed (2010)");
  stat(s, M + 3.1, 1.95, 2.9, pct(meta.claim_rate_train, 1), "claimed within 3 months of policy inception", ORANGE);
  stat(s, M + 6.2, 1.95, 2.9, "7.3 : 1", "non-claims for every claim: a rare, imbalanced outcome");
  stat(s, M + 9.3, 1.95, 2.9, "1,202", "new unlabelled policies scored live by the model");
  card(s, M, 4.35, 5.9, 2.4, "The question",
       "Using only what is known when a policy is written, how likely is this customer to file a claim in the first three months?", BLUE, 18);
  card(s, M + 6.2, 4.35, 5.9, 2.4, "Why it matters",
       "A risk score lets underwriters prioritise reviews, request inspections or documents, and price risk accurately before money is paid out.", ORANGE, 18);
}

// 3. Glossary ----------------------------------------------------------------------
{
  const s = titled("Key terms in plain English");
  const terms = [
    ["Policy inception", "The date insurance cover starts."],
    ["Underwriter", "The person who decides whether to accept a risk and on what terms."],
    ["Deductible / excess", "The part of a claim the customer pays before the insurer pays."],
    ["Loss ratio", "Claims paid divided by premiums earned. Over 100% loses money."],
    ["Recall", "Of all real early claims, the share the model flags."],
    ["Precision", "Of all flagged policies, the share that really claim."],
    ["PR-AUC / ROC-AUC", "Overall ranking quality. PR-AUC focuses on the rare claims."],
    ["Data leakage", "Test information sneaking into training, giving falsely good results."],
  ];
  const cw = 2.85, ch = 2.45, gx = 0.2;
  terms.forEach(([h, b], i) => {
    const col = i % 4, row = Math.floor(i / 4);
    card(s, M + col * (cw + gx), 1.45 + row * (ch + 0.25), cw, ch, h, b, row === 0 ? NAVY : BLUE, 18);
  });
}

// 4. Data quality -----------------------------------------------------------------
{
  const s = titled("The raw data needed serious cleaning",
                   "Transparent, fixed rules applied identically to training data, new policies and the app");
  card(s, M, 1.85, 3.0, 2.3, "Age", "Sentinel ages 120 and 320, and negatives. 120 = default birth year 1890. Set to missing, then imputed per segment.", ORANGE, 15);
  card(s, M + 3.2, 1.85, 3.0, 2.3, "Location", "LGAs typed into the State field and wrong States (Kosofe recorded as Benue). Mapped to the official 36 States + FCT.", NAVY, 15);
  card(s, M, 4.35, 3.0, 2.3, "Gender", "NOT STATED, NO GENDER, SEX and blanks merged into one 'Unknown' group.", BLUE, 15);
  card(s, M + 3.2, 4.35, 3.0, 2.3, "Vehicle", "TOYOTA / Toyota, Buik, Caddillac, Dark Gray, 'As Attached' standardised or blanked.", BLUE, 15);
  image(s, "missing_profile.png", M + 6.45, 1.8, 5.7, 4.9);
}

// 5. Product driver -------------------------------------------------------------------
{
  const s = titled("The product sold is the strongest risk signal",
                   `Bars in orange are above the ${pct(meta.claim_rate_train, 1)} portfolio average`);
  image(s, "claim_rate_product_category.png", M, 1.75, 8.6, 4.4);
  bullets(s, insights.product_points, M + 8.85, 1.85, 3.3, 4.6, 18);
  s.addText("Pricing, excess and acceptance rules should differ by product.", { x: M, y: 6.35, w: 11.9, h: 0.5,
            fontFace: BODY, fontSize: 17, italic: true, color: NAVY, margin: 0, isTextBox: true });
}

// 6. Other signals ----------------------------------------------------------------------
{
  const s = titled("Timing, customer type and data gaps also matter");
  image(s, "claim_rate_month_policies.png", M, 1.35, 8.6, 2.9);
  image(s, "claim_rate_gender_age.png", M, 4.3, 8.6, 2.9);
  bullets(s, insights.other_points, M + 8.85, 1.5, 3.3, 5.5, 17);
}

// 7. Approach -----------------------------------------------------------------------
{
  const s = titled("How the model was built without data leakage",
                   "Every learned step sits inside one pipeline, re-fitted on training data only");
  const steps = [
    ["1", "Split first", "80% training, 20% holdout, stratified on claims"],
    ["2", "Clean", "Fixed rules for age, gender, location, vehicle"],
    ["3", "Prepare", "Segment age imputation, scaling, one-hot encoding with rare-level grouping"],
    ["4", "Compare", "5 model families x 4 imbalance strategies, 5-fold CV"],
    ["5", "Tune", "Random search, then isotonic probability calibration"],
    ["6", "Threshold", "Maximise F1 on out-of-fold training predictions"],
  ];
  const bw = 1.85, gap = 0.16;
  steps.forEach(([n, h, b], i) => {
    const x = M + i * (bw + gap);
    s.addShape(pres.shapes.OVAL, { x: x + bw / 2 - 0.4, y: 1.95, w: 0.8, h: 0.8, fill: { color: i === 5 ? ORANGE : NAVY },
                                   line: { color: WHITE } });
    s.addText(n, { x: x + bw / 2 - 0.4, y: 1.95, w: 0.8, h: 0.8, fontFace: HEAD, fontSize: 24, bold: true,
                   color: WHITE, align: "center", valign: "middle", margin: 0, isTextBox: true });
    card(s, x, 3.0, bw, 2.6, h, b, i === 5 ? ORANGE : NAVY, 16);
  });
  s.addText(`The untouched holdout (${meta.holdout_rows.toLocaleString()} policies) was scored once, at the very end.`,
            { x: M, y: 6.0, w: 12, h: 0.5, fontFace: BODY, fontSize: 17, italic: true, color: NAVY, margin: 0,
              isTextBox: true });
}

// 8. Model comparison --------------------------------------------------------------------
{
  const s = titled(`${meta.model} ranked claims best`,
                   "Cross-validated PR-AUC on the training set; random guessing scores about 0.12");
  image(s, "model_comparison.png", M, 1.75, 7.9, 4.9);
  bullets(s, insights.model_points, M + 8.2, 1.85, 3.9, 4.9, 18);
}

// 9. Holdout results -----------------------------------------------------------------------
{
  const s = titled("Results on policies the model never saw",
                   `Holdout set of ${meta.holdout_rows.toLocaleString()} policies, referral threshold ${pct(meta.threshold)}`);
  stat(s, M, 1.85, 2.4, m["ROC-AUC"].toFixed(2), "ROC-AUC: ranking quality (0.5 = coin toss)");
  stat(s, M, 3.75, 2.4, m["PR-AUC"].toFixed(2), `PR-AUC, versus ${meta.claim_rate_train.toFixed(2)} for random`);
  stat(s, M + 2.6, 1.85, 2.4, pct(m["Recall"]), "of real early claims are flagged (recall)", ORANGE);
  stat(s, M + 2.6, 3.75, 2.4, pct(m["Precision"]), `of flagged policies claim (vs ${pct(meta.claim_rate_train)} at random)`, ORANGE);
  image(s, "holdout_evaluation.png", M + 5.2, 1.75, 6.9, 2.6);
  s.addText(insights.holdout_text, { x: M + 5.2, y: 4.6, w: 6.9, h: 2.1, fontFace: BODY, fontSize: 18, color: INK,
            valign: "top", margin: 0, isTextBox: true });
}

// 10. Drivers ---------------------------------------------------------------------------
{
  const s = titled("What drives the model's risk score",
                   "Drop in holdout PR-AUC when each input is scrambled: longer bar = more important");
  image(s, "feature_importance.png", M, 1.75, 7.9, 4.9);
  bullets(s, insights.driver_points, M + 8.2, 1.85, 3.9, 4.9, 18);
}

// 11. Deployment ----------------------------------------------------------------------------
{
  const s = titled("A working tool for underwriters", "Streamlit web app built on the single saved pipeline");
  card(s, M, 1.85, 3.8, 2.3, "Score a policy", "Enter product, customer and vehicle details. Get a calibrated claim probability and a Low / Medium / High risk band.", NAVY, 17);
  card(s, M + 4.05, 1.85, 3.8, 2.3, "Batch scoring", "Upload a CSV of new policies (raw format), score all at once and download the results.", NAVY, 17);
  card(s, M + 8.1, 1.85, 3.8, 2.3, "Model performance", "Plain-English metrics and the top risk drivers, so users know how far to trust a score.", NAVY, 17);
  stat(s, M, 4.5, 3.8, insights.flagged_share, "of the 1,202 Test.csv policies flagged for review", ORANGE);
  s.addText([{ text: "Live app: ", options: { bold: true } }, { text: APP_URL }],
            { x: M + 4.05, y: 4.6, w: 7.85, h: 0.6, fontFace: BODY, fontSize: 18, color: NAVY, margin: 0, isTextBox: true });
  s.addText("Code, notebook and data: github.com/dougieboat/Auto-Insurance-Claim-Predictor-Claude",
            { x: M + 4.05, y: 5.3, w: 7.85, h: 0.6, fontFace: BODY, fontSize: 16, color: MUTED, margin: 0, isTextBox: true });
}

// 12. Recommendations ---------------------------------------------------------------------
{
  const s = pres.addSlide();
  s.background = { color: NAVY };
  s.addText("Recommendations for management", { x: M, y: 0.4, w: 12, h: 0.8, fontFace: HEAD, fontSize: 34,
            bold: true, color: WHITE, margin: 0, isTextBox: true });
  const recs = [
    ["Tighten high-risk products", "Review pricing, excess and 90-day terms for Muuve, CVTP and Car Plus."],
    ["Refer flagged policies", "Route model-flagged applications for inspection and document checks."],
    ["Fix data capture", "Make age, State, LGA and vehicle make mandatory drop-downs at sale."],
    ["Segment company clients", "Price companies and multi-policy customers separately."],
    ["Monitor and retrain", "Track flagged vs unflagged claim rates monthly; retrain yearly."],
    ["Price with probabilities", "Use calibrated scores for risk loading and loss-ratio forecasts."],
  ];
  const cw = 3.9, ch = 2.55;
  recs.forEach(([h, b], i) => {
    const x = M + (i % 3) * (cw + 0.2), y = 1.5 + Math.floor(i / 3) * (ch + 0.3);
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: cw, h: ch, fill: { color: "22325A" },
                                                line: { color: "22325A" }, rectRadius: 0.12 });
    s.addText(`${i + 1}`, { x: x + 0.25, y: y + 0.2, w: 0.6, h: 0.6, fontFace: HEAD, fontSize: 28, bold: true,
                            color: ORANGE, margin: 0, isTextBox: true });
    s.addText(h, { x: x + 0.25, y: y + 0.85, w: cw - 0.5, h: 0.5, fontFace: HEAD, fontSize: 19, bold: true,
                   color: WHITE, margin: 0, isTextBox: true });
    s.addText(b, { x: x + 0.25, y: y + 1.38, w: cw - 0.5, h: 1.1, fontFace: BODY, fontSize: 17,
                   color: "D8E2F5", valign: "top", margin: 0, isTextBox: true });
  });
}

pres.writeFile({ fileName: path.join(ROOT, "presentation", "AutoInland_Claim_Prediction.pptx") })
  .then((f) => console.log("Wrote " + f));
