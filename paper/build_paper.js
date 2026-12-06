// Builds the IEEE conference paper (Word, two columns) from the section modules and results.
const fs = require("fs");
const path = require("path");
process.chdir(path.join(__dirname, ".."));
const ieee = require("./ieee");
const { d, P, H1plain, FIG, REF, runs, numbering, FONT, CITE } = ieee;
const { Document, Packer, Paragraph, TextRun, AlignmentType, SectionType } = d;
const { introduction, related, method } = require("./static_sections");
const { setup } = require("./setup_section");
const { results, discussion } = require("./results_section");
const { REFS } = require("./references");
const N = require("../results/paper_numbers.json");

const TITLE = "Time-Aware Explainable Transformer for Early Chronic Disease Risk Prediction and Multimorbidity Trajectory Modelling from Longitudinal EHRs";
const f3 = (x) => x.toFixed(3);
const meanC = (m, s) => N.ablation[m][s].c_index;
const aep = N.expl["XTRA/aep"].mean;
const absCitl = (m) => ["CKD", "HF", "STROKE"].reduce((a, k) => a + Math.abs(N.pred[m].external[k].cal_intercept[0]), 0) / 3;

const D = N.derived;
const sm = N.expl["XTRA-softmax/aep"].mean;
const ABSTRACT = `Transformers trained on longitudinal electronic health records (EHRs) predict chronic disease well, but their explanations are usually added after training and rarely tested. We present XTRA, a time-aware transformer that predicts the 5-year risk of chronic kidney disease (CKD), heart failure and stroke in type 2 diabetes, with death as a competing risk. XTRA explains its predictions through Additive Evidence Pooling (AEP), which writes each hazard as the exact sum of an age baseline and signed contributions from individual events. To test explanations against a known truth, we simulated about 30,000 patients with known disease drivers, causal time windows and decoy codes, including a shifted external site. XTRA matched classical, recurrent and BEHRT-style baselines in discrimination (mean C-index ${f3(meanC("XTRA", "test"))} internal, ${f3(meanC("XTRA", "external"))} external). It also kept its absolute risk level under site shift (mean absolute calibration-in-the-large ${absCitl("XTRA").toFixed(2)}, against ${absCitl("XTRA-binary").toFixed(2)} with binary heads). Its built-in explanations recovered the true drivers with an AUROC of ${f3(aep.gt_auroc)}, compared with ${f3(D.posthoc_std_transformer_gt_min)}-${f3(D.posthoc_std_transformer_gt_max)} for post hoc attention and gradient methods on standard transformers, and were the most stable transformer explanations across seeds. Ablations show that continuous time encoding is the component that matters most for accuracy, and that replacing AEP's gates with a softmax lowers driver recovery to ${f3(sm.gt_auroc)}. Ground-truth testing also exposed failures: attention credited protective events as risky, and transformer explanations, AEP included, located evidence in time less well than a recurrent model explained with integrated gradients. Code, including a MIMIC-IV loader, is released.`;
const KEYWORDS = "Electronic health records, explainable AI, transformer, competing risks, survival analysis, chronic kidney disease, multimorbidity, early risk prediction";

const titleBlock = [
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 0, after: 200 },
    children: [new TextRun({ text: TITLE, font: FONT, size: 48 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 0 },
    children: [new TextRun({ text: "N. Leelavathy Narkedamilly", font: FONT, size: 22 })] }),
  ...["Department of Computer Science and Engineering, School of Computing", "Godavari Global University",
    "Rajamahendravaram, Andhra Pradesh, India", "ORCID: 0000-0002-2850-1507"].map((t) =>
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 0 },
      children: [new TextRun({ text: t, font: FONT, size: 18, italics: t.startsWith("Godavari") ? false : false })] })),
  new Paragraph({ spacing: { after: 240 }, children: [] }),
];

const body = [
  new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { after: 80 },
    children: [new TextRun({ text: "Abstract", font: FONT, size: 18, bold: true, italics: true }),
      new TextRun({ text: "—", font: FONT, size: 18, bold: true }), ...runs(ABSTRACT, { size: 18, bold: true })] }),
  new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { after: 120 },
    children: [new TextRun({ text: "Index Terms", font: FONT, size: 18, bold: true, italics: true }),
      new TextRun({ text: "—" + KEYWORDS, font: FONT, size: 18, bold: true })] }),
  ...introduction(),
  ...related(),
];
const afterFig = [
  ...method(),
  ...setup(),
];
const resultsPart = results();
const ending = [...discussion()];

// --- full-width figures sit in their own single-column continuous sections ---
const COLS = { count: 2, space: 360, equalWidth: true };
const page = { size: { width: 12240, height: 15840 }, margin: { top: 1080, bottom: 1440, left: 900, right: 900 } };
const fig1 = FIG("figures/fig1_architecture.png",
  "XTRA. Each recorded event is embedded with its code, type, age and distance from the prediction time; a transformer contextualises the events; Additive Evidence Pooling turns them into gated, signed contributions whose sum is the hazard logit for each outcome and 6-month bin, giving cumulative incidence with death as a competing risk.", 7.0, 1);
const fig2 = FIG("figures/fig2_lead_traj.png",
  "(a) Early warning: AUROC when the record is cut 3 to 36 months before diagnosis (cases) versus patients who never develop the disease (mean of 3 seeds for neural models). (b) Population trajectories: XTRA's mean predicted cumulative incidence (dashed) against Aalen-Johansen estimates (solid) at the internal test and external sites.", 5.9, 2);

// references in order of first citation
const refParas = () => {
  const order = [...CITE.entries()].sort((a, b) => a[1] - b[1]);
  return [H1plain("References"), ...order.map(([orig, n]) => REF(n, REFS[Number(orig) - 1]))];
};
// cite numbers are assigned while building paragraphs, so build references last
const doc = () => new Document({
  creator: "N. Leelavathy Narkedamilly",
  title: TITLE,
  styles: { default: { document: { run: { font: FONT, size: 20 } } } },
  numbering,
  sections: [
    { properties: { page }, children: titleBlock },
    { properties: { page, type: SectionType.CONTINUOUS, column: COLS }, children: body },
    { properties: { page, type: SectionType.CONTINUOUS }, children: fig1 },
    { properties: { page, type: SectionType.CONTINUOUS, column: COLS }, children: [...afterFig, ...resultsPart.A] },
    { properties: { page, type: SectionType.CONTINUOUS }, children: fig2 },
    { properties: { page, type: SectionType.CONTINUOUS, column: COLS }, children: [...resultsPart.B, ...ending, ...refParas()] },
  ],
});

const uncited = REFS.map((_, i) => String(i + 1)).filter((k) => !CITE.has(k));
if (uncited.length) console.log("uncited references (omitted):", uncited.join(", "));
Packer.toBuffer(doc()).then((buf) => {
  fs.mkdirSync("paper/out", { recursive: true });
  fs.writeFileSync("paper/out/XTRA_IEEE_paper.docx", buf);
  console.log("written paper/out/XTRA_IEEE_paper.docx");
});
