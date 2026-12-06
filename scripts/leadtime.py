"""Early-warning experiment and a patient-level trajectory case study.

Lead time: for test patients who develop disease k, we predict from the record
truncated m months before the diagnosis (m = 3..36) and compare with patients who
never develop k. AUROC and sensitivity at 90% specificity are reported per m.
Case study: one CKD patient's predicted 5-year risk at successive landmarks,
with XTRA's built-in contributions grouped by clinical category.
"""
import json
import os
import pickle
import sys

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.train_all import CONFIGS  # noqa: E402
from xtra.dataset import build, count_features  # noqa: E402
from xtra.explain import attributions  # noqa: E402
from xtra.train import predict  # noqa: E402
from xtra.synth import OUTCOMES, VOCAB  # noqa: E402

torch.set_num_threads(int(os.environ.get("THREADS", 2)))
DATA, RUNS, RES = "data", "runs", "results"
LEADS = [3, 6, 12, 24, 36]
GROUPS = {
    "Glycaemic (HbA1c)": ["HBA1C_HIGH", "HBA1C_MOD", "HBA1C_OK"],
    "Kidney labs (eGFR, UACR)": ["EGFR_GE90", "EGFR_75_89", "EGFR_60_74", "EGFR_45_59", "EGFR_30_44", "EGFR_LT30", "UACR_HIGH", "UACR_NORMAL"],
    "Blood pressure": ["SBP_HIGH", "SBP_NORMAL", "DX_HTN", "MED_ACEI_ARB"],
    "SGLT2 inhibitor": ["MED_SGLT2I"],
}


def load_model(name, seed):
    m = CONFIGS[name]()
    m.load_state_dict(torch.load(f"{RUNS}/{name}_s{seed}.pt"))
    return m.eval()


def sens_at_spec(y, s, spec=0.9):
    thr = np.quantile(s[y == 0], spec)
    return float((s[y == 1] > thr).mean())


def main():
    raw = pickle.load(open(f"{DATA}/raw_test.pkl", "rb"))
    P, LM = raw["patients"], raw["landmarks"]
    models = {n: [load_model(n, s) for s in range(3)] for n in ("XTRA", "BEHRT", "GRU")}
    # GBM refit on training data for the same comparison
    from sklearn.ensemble import HistGradientBoostingClassifier
    from xtra.metrics import horizon_labels
    tr = {k: v for k, v in np.load(f"{DATA}/train.npz").items()}
    Xtr = count_features(tr)
    gbm = {}
    for k in range(3):
        m = tr["mask"][:, k] == 1
        y, known = horizon_labels(tr["time"][m, k], tr["event"][m, k], tr["time"][m, 3], tr["event"][m, 3])
        gbm[k] = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                                l2_regularization=1.0, random_state=0).fit(Xtr[m][known], y[known])
    out = {}
    for k, dn in enumerate(OUTCOMES):
        ctrl = [i for i, p in enumerate(P) if p["onset"][dn] < 0]
        d_ctrl = build([P[i] for i in ctrl], LM[ctrl])
        out[dn] = {}
        for lead in LEADS:
            cases = [i for i, p in enumerate(P) if p["onset"][dn] >= 36 + lead]
            d_case = build([P[i] for i in cases], np.array([P[i]["onset"][dn] - lead for i in cases]))
            y = np.r_[np.ones(len(cases)), np.zeros(len(ctrl))]
            res = {"n_cases": len(cases)}
            for name, ms in models.items():
                sc = np.mean([np.r_[predict(m, d_case)[0][:, k], predict(m, d_ctrl)[0][:, k]] for m in ms], 0)
                res[name] = {"auroc": float(roc_auc_score(y, sc)), "sens90": sens_at_spec(y, sc)}
            sc = np.r_[gbm[k].predict_proba(count_features(d_case))[:, 1], gbm[k].predict_proba(count_features(d_ctrl))[:, 1]]
            res["GBM"] = {"auroc": float(roc_auc_score(y, sc)), "sens90": sens_at_spec(y, sc)}
            out[dn][lead] = res
            print(dn, lead, {n: round(v["auroc"], 3) for n, v in res.items() if isinstance(v, dict)}, "cases", len(cases), flush=True)
    # case study: CKD patient with a long record before onset and rising risk
    m0 = models["XTRA"][0]
    cand = [i for i, p in enumerate(P) if p["onset"]["CKD"] >= 100]
    best, best_gain = None, -1
    for i in cand[:150]:
        on = P[i]["onset"]["CKD"]
        lms = np.array([on - 48, on - 3])
        r = predict(m0, build([P[i]] * 2, lms))[0][:, 0]
        if r[1] - r[0] > best_gain:
            best, best_gain = i, r[1] - r[0]
    p = P[best]
    on = p["onset"]["CKD"]
    lms = np.arange(on - 54, on, 6)
    d = build([p] * len(lms), lms)
    risk = predict(m0, d)[0][:, 0]
    A = attributions(m0, d, np.arange(len(lms)), 0, "aep")
    groups = {}
    for g, toks in GROUPS.items():
        ids = [VOCAB.index(t) for t in toks]
        groups[g] = [float((A[j] * np.isin(d["tok"][j], ids)).sum()) for j in range(len(lms))]
    all_ids = [VOCAB.index(t) for ts in GROUPS.values() for t in ts]
    groups["Other events"] = [float((A[j] * (~np.isin(d["tok"][j], all_ids))).sum()) for j in range(len(lms))]
    case = {"months_before_onset": (on - lms).tolist(), "risk5": risk.tolist(), "contrib": groups,
            "age_at_onset": p["age0"] + on / 12, "sex": "male" if p["sex_m"] else "female"}
    json.dump({"leadtime": out, "case": case}, open(f"{RES}/leadtime.json", "w"), indent=1)


if __name__ == "__main__":
    main()
