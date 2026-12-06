"""Verify a run against the published reference results.

1. Every headline metric in results/*.json is compared with reference/*.json
   (the values reported in the paper) within a tolerance.
2. Every decimal number printed in the built paper is traced to a value in the
   results files (catches any number that was typed rather than computed).
Exit code 0 = all checks passed.
"""
import json
import os
import re
import sys
import zipfile

TOL = {"c_index": 0.02, "auprc": 0.03, "gt_auroc": 0.05, "temporal_auroc": 0.05, "stability": 0.10, "auroc": 0.03}
DIS = ["CKD", "HF", "STROKE"]
ok = True


def load(d, f):
    return json.load(open(os.path.join(d, f)))


def check(label, new, ref, tol):
    global ok
    diff = abs(new - ref)
    flag = "OK " if diff <= tol else "DIFF"
    if diff > tol:
        ok = False
    print(f"  [{flag}] {label:48s} reproduced {new:.3f}  reference {ref:.3f}  (tolerance {tol})")


if not os.path.isdir("reference"):
    sys.exit("reference/ folder missing: it holds the published values")

print("1) Prediction (5-year C-index, internal and external)")
P, R = load("results", "prediction.json")["prediction"], load("reference", "prediction.json")["prediction"]
for m in ("XTRA", "BEHRT", "GRU", "GBM", "LR"):
    for site in ("test", "external"):
        for d in DIS:
            check(f"{m} {site} {d}", P[m][site][d]["c_index"][0], R[m][site][d]["c_index"][0], TOL["c_index"])

print("2) Explanation faithfulness (mean over diseases)")
E, RE = load("results", "explanation.json")["explanation"], load("reference", "explanation.json")["explanation"]
for key in ("XTRA/aep", "XTRA-CLS/attention", "BEHRT/ig", "GRU/ig"):
    mdl, meth = key.split("/")
    for metric in ("gt_auroc", "temporal_auroc"):
        new = sum(E[mdl][meth][d][metric][0] for d in DIS) / 3
        ref = sum(RE[mdl][meth][d][metric][0] for d in DIS) / 3
        check(f"{key} {metric}", new, ref, TOL[metric])

print("3) Early warning (AUROC 36 months before diagnosis)")
L, RL = load("results", "leadtime.json")["leadtime"], load("reference", "leadtime.json")["leadtime"]
for d in DIS:
    for m in ("XTRA", "BEHRT", "GBM"):
        check(f"{m} {d} lead 36", L[d]["36"][m]["auroc"], RL[d]["36"][m]["auroc"], TOL["auroc"])

print("4) Every decimal number in the paper is traceable to results")
paper = "paper/out/XTRA_IEEE_paper.docx"
if os.path.exists(paper):
    xml = zipfile.ZipFile(paper).read("word/document.xml").decode("utf8")
    text = " ".join(re.findall(r"<w:t[^>]*>([^<]*)</w:t>", xml))
    body = text.split("References")[0]
    pool = set()

    def walk(o):
        if isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
        elif isinstance(o, (int, float)):
            for x in (o, 100 * o, -100 * o, abs(o)):
                for f in ("{:.3f}", "{:.2f}", "{:.1f}"):
                    pool.add(f.format(x))
    for f in os.listdir("results"):
        if f.endswith(".json"):
            walk(load("results", f))
    nums = set(re.findall(r"(?<![\w.])\d+\.\d+", body))
    missing = sorted(n for n in nums if n not in pool)
    if missing:
        ok = False
    print(f"  {len(nums)} decimal numbers found; not traceable: {missing or 'none'}")
else:
    print("  paper not built yet; skipped")

print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS DIFFER: see lines marked DIFF")
sys.exit(0 if ok else 1)
