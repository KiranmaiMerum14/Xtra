// Helpers for an IEEE two-column conference layout in Word (US Letter, Times New Roman 10 pt).
const fs = require("fs");
const d = require("docx");
const {
  Paragraph, TextRun, AlignmentType, Table, TableRow, TableCell, WidthType, BorderStyle,
  ImageRun, TabStopType, Math: OMath, MathRun, MathSubScript, MathSuperScript, MathSubSuperScript,
  MathSum, MathFraction, LevelFormat,
} = d;

const FONT = "Times New Roman";
const COL_W = 5040;          // 3.5 in in DXA
const FULL_W = 10440;        // 7.25 in

// --- citations: source numbers [n] are renumbered in order of first appearance ---
const CITE = new Map();
function cite(text) {
  return text.replace(/\[(\d+)\]/g, (_, n) => {
    if (!CITE.has(n)) CITE.set(n, CITE.size + 1);
    return `[${CITE.get(n)}]`;
  });
}

// --- inline markup: **bold**, *italic*, _{sub}, ^{sup} -------------------------
function runs(text, base = {}) {
  text = cite(text);
  const out = [];
  const re = /(\*\*[^*]+\*\*|\*[^*]+\*|_\{[^}]+\}|\^\{[^}]+\})/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), font: FONT, ...base }));
    const t = m[0];
    if (t.startsWith("**")) out.push(new TextRun({ text: t.slice(2, -2), bold: true, font: FONT, ...base }));
    else if (t.startsWith("*")) out.push(new TextRun({ text: t.slice(1, -1), italics: true, font: FONT, ...base }));
    else if (t.startsWith("_{")) out.push(new TextRun({ text: t.slice(2, -1), subScript: true, font: FONT, ...base }));
    else out.push(new TextRun({ text: t.slice(2, -1), superScript: true, font: FONT, ...base }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), font: FONT, ...base }));
  return out;
}

const P = (text, opts = {}) => new Paragraph({
  children: runs(text, opts.run || {}),
  alignment: opts.align || AlignmentType.JUSTIFIED,
  indent: opts.noIndent ? undefined : { firstLine: 202 },
  spacing: { before: 0, after: opts.after || 0, line: 240 },
});

const ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"];
let h1n = 0, h2n = 0;
const H1 = (text) => {
  const num = ROMAN[h1n++]; h2n = 0;
  return new Paragraph({
    children: [new TextRun({ text: `${num}. ${text}`, font: FONT, smallCaps: true, size: 20 })],
    alignment: AlignmentType.CENTER, spacing: { before: 160, after: 80 }, keepNext: true,
  });
};
const H1plain = (text) => new Paragraph({
  children: [new TextRun({ text, font: FONT, smallCaps: true, size: 20 })],
  alignment: AlignmentType.CENTER, spacing: { before: 160, after: 80 }, keepNext: true,
});
const H2 = (text) => {
  const l = String.fromCharCode(65 + h2n++);
  return new Paragraph({
    children: [new TextRun({ text: `${l}. ${text}`, font: FONT, italics: true, size: 20 })],
    spacing: { before: 100, after: 40 }, keepNext: true,
  });
};

// --- equations ------------------------------------------------------------------
const M = (t) => new MathRun(t);
const sub = (b, s) => new MathSubScript({ children: [M(b)], subScript: [M(s)] });
const sup = (b, s) => new MathSuperScript({ children: [M(b)], superScript: [M(s)] });
const subsup = (b, s, p) => new MathSubSuperScript({ children: [M(b)], subScript: [M(s)], superScript: [M(p)] });
const sum = (lo, body, hi) => new MathSum({ children: body, subScript: [M(lo)], ...(hi ? { superScript: [M(hi)] } : {}) });
const frac = (n, dd) => new MathFraction({ numerator: n, denominator: dd });
let eqn = 0;
// Equations are 300-dpi images (render identically in Word, LibreOffice and Google Docs);
// the LaTeX source is kept in the image's alt text.
const EQ = (png, tex, width = COL_W) => {
  eqn += 1;
  const buf = fs.readFileSync(png);
  const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20);
  return new Paragraph({
    tabStops: [{ type: TabStopType.CENTER, position: Math.round(width / 2) }, { type: TabStopType.RIGHT, position: width }],
    spacing: { before: 80, after: 80 }, keepLines: true,
    children: [new TextRun({ text: "\t", font: FONT }),
      new ImageRun({ type: "png", data: buf, transformation: { width: Math.round(w / 300 * 96), height: Math.round(h / 300 * 96) },
        altText: { title: `Equation ${eqn}`, description: tex, name: `eq${eqn}` } }),
      new TextRun({ text: `\t(${eqn})`, font: FONT })],
  });
};

// --- tables -----------------------------------------------------------------------
const thin = { style: BorderStyle.SINGLE, size: 4, color: "000000" };
const none = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
let tabn = 0;
function TABLE(title, header, rows, widths, opts = {}) {
  tabn += 1;
  const total = widths.reduce((a, b) => a + b, 0);
  const cell = (text, i, isHead, rowIdx, nRows) => new TableCell({
    width: { size: widths[i], type: WidthType.DXA },
    margins: { top: 20, bottom: 20, left: 50, right: 50 },
    borders: {
      top: isHead || (opts.groupRows && opts.groupRows.includes(rowIdx)) ? thin : none,
      bottom: isHead ? thin : rowIdx === nRows - 1 ? thin : none,
      left: none, right: none,
    },
    children: [new Paragraph({
      keepNext: rowIdx < nRows - 1, keepLines: true,
      alignment: i === 0 ? AlignmentType.LEFT : AlignmentType.CENTER,
      children: runs(String(text), { size: 15, bold: isHead }),
    })],
  });
  const trs = [new TableRow({ tableHeader: true, children: header.map((h, i) => cell(h, i, true, -1, rows.length)) })];
  rows.forEach((r, ri) => trs.push(new TableRow({ cantSplit: true, children: r.map((c, i) => cell(c, i, false, ri, rows.length)) })));
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 120, after: 0 }, keepNext: true,
      children: [new TextRun({ text: `TABLE ${ROMAN[tabn - 1]}`, font: FONT, size: 16, smallCaps: true })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 0, after: 60 }, keepNext: true,
      children: runs(title, { size: 16, smallCaps: true }) }),
    new Table({ width: { size: total, type: WidthType.DXA }, columnWidths: widths, rows: trs, alignment: AlignmentType.CENTER }),
    ...(opts.note ? [new Paragraph({ spacing: { before: 40, after: 120 }, children: runs(opts.note, { size: 14 }) })]
      : [new Paragraph({ spacing: { before: 0, after: 100 }, children: [] })]),
  ];
}

// --- figures ------------------------------------------------------------------------
function FIG(path, caption, widthIn, fign) {
  const buf = fs.readFileSync(path);
  // read PNG size
  const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20);
  const pxW = Math.round(widthIn * 96), pxH = Math.round(pxW * h / w);
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 100, after: 40 }, keepNext: true,
      children: [new ImageRun({ type: "png", data: buf, transformation: { width: pxW, height: pxH },
        altText: { title: `Fig. ${fign}`, description: caption, name: `fig${fign}` } })] }),
    new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { before: 0, after: 120 },
      children: [new TextRun({ text: `Fig. ${fign}. `, font: FONT, size: 16 }), ...runs(caption, { size: 16 })] }),
  ];
}

const REF = (n, text) => new Paragraph({
  children: [new TextRun({ text: `[${n}]\t`, font: FONT, size: 16 }), ...runs(text, { size: 16 })],
  tabStops: [{ type: TabStopType.LEFT, position: 360 }],
  indent: { left: 360, hanging: 360 }, alignment: AlignmentType.JUSTIFIED, spacing: { after: 20 },
});

const numbering = {
  config: [{ reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
    style: { paragraph: { indent: { left: 288, hanging: 180 } } } }] }],
};
const BUL = (text) => new Paragraph({ numbering: { reference: "bullets", level: 0 }, alignment: AlignmentType.JUSTIFIED,
  children: runs(text), spacing: { after: 20 } });

module.exports = { CITE, d, P, H1, H1plain, H2, EQ, M, sub, sup, subsup, sum, frac, TABLE, FIG, REF, BUL, runs, numbering, FONT, COL_W, FULL_W };
