"""Evaluation metrics for competing-risk prediction and for explanations."""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

H = 60  # 5-year horizon in months


def c_index(risk, time, event):
    """Harrell's C for one cause (other causes and censoring treated as censored).
    O(n log n) via sorting; ties in time counted only when one is an event."""
    order = np.argsort(time, kind="mergesort")
    t, e, r = time[order], event[order], risk[order]
    conc, perm = 0.0, 0.0
    # compare each event with every patient still at risk after it (vectorised per event)
    ev_idx = np.nonzero(e == 1)[0]
    for i in ev_idx:
        later = t > t[i]
        if not later.any():
            continue
        rj = r[later]
        conc += (r[i] > rj).sum() + 0.5 * (r[i] == rj).sum()
        perm += later.sum()
    return conc / perm if perm > 0 else np.nan


def horizon_labels(time_k, event_k, time_d, event_d, horizon=H):
    """Binary labels at the horizon with death as a competing event.
    case: disease before horizon; control: followed to horizon without disease,
    or died before horizon without disease. Censored before horizon: excluded."""
    case = (event_k == 1) & (time_k < horizon)
    died = (event_d == 1) & (time_d < horizon) & ~case
    ctrl = (~case) & ((time_k >= horizon) | died)
    known = case | ctrl
    return case.astype(int), known


def calibration(p, y):
    """Calibration intercept (calibration-in-the-large) and slope via logistic recalibration."""
    p = np.clip(p, 1e-6, 1 - 1e-6)
    lp = np.log(p / (1 - p)).reshape(-1, 1)
    slope = LogisticRegression(C=1e6, max_iter=1000).fit(lp, y).coef_[0, 0]
    citl = np.log(y.mean() / (1 - y.mean())) - np.log(p.mean() / (1 - p.mean()))
    return float(citl), float(slope)


def prediction_metrics(risk, d, k):
    """All prediction metrics for disease k (0..2) given 5-year risks (N,4) and dataset d."""
    m = d["mask"][:, k] == 1
    r = risk[m, k]
    tk, ek = d["time"][m, k], d["event"][m, k]
    td, ed = d["time"][m, 3], d["event"][m, 3]
    y, known = horizon_labels(tk, ek, td, ed)
    yk, rk = y[known], r[known]
    citl, slope = calibration(rk, yk)
    return {
        "c_index": float(c_index(r, np.minimum(tk, H), ek * (tk < H))),
        "auroc": float(roc_auc_score(yk, rk)),
        "auprc": float(average_precision_score(yk, rk)),
        "brier": float(np.mean((rk - yk) ** 2)),
        "cal_intercept": citl,
        "cal_slope": slope,
        "prevalence": float(yk.mean()),
        "n": int(known.sum()),
        "events": int(yk.sum()),
    }


def bootstrap_ci(fn, n, B=200, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        try:
            vals.append(fn(idx))
        except ValueError:
            pass
    return np.percentile(vals, [2.5, 97.5])


# ----------------------------------------------------------------------------
# explanation metrics
# ----------------------------------------------------------------------------

def _auc(pos_scores, neg_scores):
    if len(pos_scores) == 0 or len(neg_scores) == 0:
        return np.nan
    y = np.r_[np.ones(len(pos_scores)), np.zeros(len(neg_scores))]
    return roc_auc_score(y, np.r_[pos_scores, neg_scores])


def gt_auroc(attr, gt, valid):
    """Per-patient AUROC of |attribution| separating true driver events from all
    other events; averaged over patients that have both."""
    vals = []
    for a, g, v in zip(attr, gt, valid):
        a, g = np.abs(a[v]), g[v]
        if g.sum() == 0 or g.sum() == len(g):
            continue
        vals.append(_auc(a[g == 1], a[g == 0]))
    return float(np.nanmean(vals)), len(vals)


def temporal_auroc(attr, gt, tdecoy, valid):
    """Per-patient AUROC separating in-window driver events from the *same kind*
    of event recorded outside its causal window (e.g. an HbA1c-high result from
    four years ago). Tests whether an explanation knows *when* evidence matters."""
    vals = []
    for a, g, td, v in zip(attr, gt, tdecoy, valid):
        a = np.abs(a[v])
        pos, neg = a[(g[v] == 1)], a[(td[v] == 1)]
        if len(pos) and len(neg):
            vals.append(_auc(pos, neg))
    return float(np.nanmean(vals)) if vals else np.nan, len(vals)


def decoy_share(attr, decoy, valid):
    """Share of total |attribution| placed on decoy codes (correlated, non-causal)."""
    num, den = 0.0, 0.0
    for a, dc, v in zip(attr, decoy, valid):
        a = np.abs(a[v])
        num += a[dc[v] == 1].sum()
        den += a.sum()
    return float(num / den) if den > 0 else np.nan


def rank_stability(attr_list, valid):
    """Mean Spearman correlation of per-patient attributions across seeds."""
    vals = []
    S = len(attr_list)
    for i in range(len(valid)):
        v = valid[i]
        if v.sum() < 3:
            continue
        for s1 in range(S):
            for s2 in range(s1 + 1, S):
                rho = spearmanr(np.abs(attr_list[s1][i][v]), np.abs(attr_list[s2][i][v])).correlation
                if not np.isnan(rho):
                    vals.append(rho)
    return float(np.mean(vals))
