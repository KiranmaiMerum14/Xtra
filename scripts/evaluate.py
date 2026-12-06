"""Prediction experiments: classical baselines, metrics for every model/seed,
subgroup (fairness) metrics, and predicted-vs-observed population trajectories."""
import json
import os
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from xtra.dataset import BIN, NBINS, count_features  # noqa: E402
from xtra.metrics import H, horizon_labels, prediction_metrics  # noqa: E402

DATA, RUNS, RES = "data", "runs", "results"
DIS = ["CKD", "HF", "STROKE"]
NEURAL = ["XTRA", "BEHRT", "GRU", "XTRA-noTime", "XTRA-binary", "XTRA-CLS", "XTRA-softmax"]


def load(name):
    return {k: v for k, v in np.load(f"{DATA}/{name}.npz").items()}


def classical(tr, te, ex):
    Xtr, Xte, Xex = count_features(tr), count_features(te), count_features(ex)
    out = {"LR": [np.zeros((len(te["tok"]), 4)), np.zeros((len(ex["tok"]), 4))],
           "GBM": [np.zeros((len(te["tok"]), 4)), np.zeros((len(ex["tok"]), 4))]}
    for k in range(3):
        m = tr["mask"][:, k] == 1
        y, known = horizon_labels(tr["time"][m, k], tr["event"][m, k], tr["time"][m, 3], tr["event"][m, 3])
        X, yy = Xtr[m][known], y[known]
        lr = LogisticRegression(C=0.5, max_iter=3000).fit(X, yy)
        gbm = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                             l2_regularization=1.0, random_state=0).fit(X, yy)
        for name, mdl in (("LR", lr), ("GBM", gbm)):
            out[name][0][:, k] = mdl.predict_proba(Xte)[:, 1]
            out[name][1][:, k] = mdl.predict_proba(Xex)[:, 1]
    return out


def aalen_johansen(time, ev_k, ev_d, grid):
    """Nonparametric cumulative incidence of cause k with death competing."""
    t_all = np.minimum(time, H)
    order = np.argsort(t_all)
    t_all, ek, ed = t_all[order], ev_k[order], ev_d[order]
    S, F, res, gi = 1.0, 0.0, [], 0
    uniq = np.unique(t_all)
    cif_at = {}
    for u in uniq:
        at_risk = (t_all >= u).sum()
        dk = ((t_all == u) & (ek == 1)).sum()
        dd = ((t_all == u) & (ed == 1)).sum()
        if at_risk == 0:
            continue
        F += S * dk / at_risk
        S *= 1 - (dk + dd) / at_risk
        cif_at[u] = F
    keys = np.array(sorted(cif_at))
    vals = np.array([cif_at[x] for x in keys])
    return [float(vals[keys <= g][-1]) if (keys <= g).any() else 0.0 for g in grid]


def main():
    os.makedirs(RES, exist_ok=True)
    tr, te, ex = load("train"), load("test"), load("external")
    preds = {}
    for name, (pt, pe) in classical(tr, te, ex).items():
        preds[name] = [{"test": pt, "external": pe}]
    for name in NEURAL:
        runs = []
        for s in range(3):
            f = f"{RUNS}/{name}_s{s}_pred.npz"
            if os.path.exists(f):
                runs.append(dict(np.load(f)))
        if runs:
            preds[name] = runs
    results = {}
    for name, runs in preds.items():
        results[name] = {}
        for site, d in (("test", te), ("external", ex)):
            results[name][site] = {}
            for k, dn in enumerate(DIS):
                per_seed = [prediction_metrics(r[site], d, k) for r in runs]
                agg = {m: [float(np.mean([p[m] for p in per_seed])), float(np.std([p[m] for p in per_seed]))]
                       for m in per_seed[0]}
                results[name][site][dn] = agg
    # subgroup metrics (internal test)
    sub = {}
    groups = {"female": te["sex"] == 0, "male": te["sex"] == 1,
              "age<60": te["age_lm"] < 60, "age>=60": te["age_lm"] >= 60}
    for name in ("XTRA", "BEHRT", "GBM"):
        if name not in preds:
            continue
        sub[name] = {}
        for g, gm in groups.items():
            dg = {kk: v[gm] for kk, v in te.items()}
            sub[name][g] = {}
            for k, dn in enumerate(DIS):
                vals = [prediction_metrics(r["test"][gm], dg, k) for r in preds[name]]
                sub[name][g][dn] = {m: float(np.mean([v[m] for v in vals]))
                                    for m in ("c_index", "auroc", "cal_intercept", "events", "n")}
    # population trajectories: mean predicted CIF vs Aalen-Johansen, XTRA seed 0
    traj = {}
    if "XTRA" in preds:
        import torch
        from xtra.models import cif
        grid = [BIN * (i + 1) for i in range(NBINS)]
        for site, d in (("test", te), ("external", ex)):
            z = torch.as_tensor(np.mean([r[f"z_{site}"] for r in preds["XTRA"]], 0))
            c = cif(z).numpy()
            traj[site] = {}
            for k, dn in enumerate(DIS):
                m = d["mask"][:, k] == 1
                tk, ek = d["time"][m, k], d["event"][m, k]
                td, ed = d["time"][m, 3], d["event"][m, 3]
                ek_h = ek * (tk < H)
                ed_h = ((ek == 0) & (ed == 1) & (td <= tk) & (td < H)).astype(int)  # died first
                obs = aalen_johansen(tk, ek_h, ed_h, grid)
                traj[site][dn] = {"months": grid, "observed": obs, "predicted": c[m, k].mean(0).tolist()}
    json.dump({"prediction": results, "subgroups": sub, "trajectories": traj}, open(f"{RES}/prediction.json", "w"), indent=1)
    # print a compact table
    for site in ("test", "external"):
        print(f"\n== {site}: C-index / AUROC@5y / AUPRC@5y")
        for name in results:
            row = "  ".join(f"{dn}: {results[name][site][dn]['c_index'][0]:.3f} {results[name][site][dn]['auroc'][0]:.3f} "
                            f"{results[name][site][dn]['auprc'][0]:.3f}" for dn in DIS)
            print(f"{name:12s} {row}")


if __name__ == "__main__":
    main()
