"""Explanation experiments against the simulator's ground truth."""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.train_all import CONFIGS  # noqa: E402
from xtra.explain import attributions, deletion_effect  # noqa: E402
from xtra.metrics import decoy_share, gt_auroc, rank_stability, temporal_auroc  # noqa: E402
from xtra.synth import TOK, VOCAB  # noqa: E402

torch.set_num_threads(int(os.environ.get("THREADS", 2)))
DATA, RUNS, RES = "data", "runs", "results"
DIS = ["CKD", "HF", "STROKE"]
N_PER = int(os.environ.get("N_EXPLAIN", 400))
PLAN = {
    "XTRA": ["aep", "attention", "gradxinput", "ig"],
    "XTRA-CLS": ["attention", "gradxinput", "ig"],
    "BEHRT": ["attention", "gradxinput", "ig"],
    "GRU": ["gradxinput", "ig"],
    "XTRA-softmax": ["aep"],
    "XTRA-noTime": ["aep"],
    "XTRA-binary": ["aep"],
}
DT_BINS = [(0, 6), (6, 12), (12, 24), (24, 36), (36, 60), (60, 1000)]


def load_model(name, seed):
    m = CONFIGS[name]()
    m.load_state_dict(torch.load(f"{RUNS}/{name}_s{seed}.pt"))
    m.eval()
    return m


def main():
    os.makedirs(RES, exist_ok=True)
    te = {k: v for k, v in np.load(f"{DATA}/test.npz").items()}
    rng = np.random.default_rng(0)
    rows_k = {}
    for k in range(3):
        ok = (te["mask"][:, k] == 1) & (te["gt"][:, k].sum(1) >= 1) & ((~te["pad"]).sum(1) - te["gt"][:, k].sum(1) >= 1)
        idx = np.nonzero(ok)[0]
        rows_k[k] = np.sort(rng.choice(idx, size=min(N_PER, len(idx)), replace=False))
    only = sys.argv[1:]
    prev = json.load(open(f"{RES}/explanation.json")) if (only and os.path.exists(f"{RES}/explanation.json")) else {}
    res, profiles = prev.get("explanation", {}), prev.get("profiles", {})
    hb, sbp = TOK["HBA1C_HIGH"], TOK["SBP_HIGH"]
    for name, methods in PLAN.items():
        if only and name not in only:
            continue
        if not os.path.exists(f"{RUNS}/{name}_s2.pt"):
            print("skip", name)
            continue
        models = [load_model(name, s) for s in range(3)]
        res[name] = {}
        for meth in methods:
            res[name][meth] = {}
            for k, dn in enumerate(DIS):
                rows = rows_k[k]
                valid = ~te["pad"][rows]
                gt, td, dc = te["gt"][rows, k], te["tdecoy"][rows, k], te["decoy"][rows]
                per_seed, attrs = [], []
                for s, m in enumerate(models):
                    A = attributions(m, te, rows, k, meth)
                    attrs.append(A)
                    g, ng = gt_auroc(A, gt, valid)
                    t, nt = temporal_auroc(A, gt, td, valid)
                    top, rnd = deletion_effect(m, te, rows, k, A)
                    per_seed.append({"gt_auroc": g, "temporal_auroc": t, "decoy_share": decoy_share(A, dc, valid),
                                     "del_top": top, "del_random": rnd, "n_gt": ng, "n_temporal": nt})
                agg = {key: [float(np.nanmean([p[key] for p in per_seed])), float(np.nanstd([p[key] for p in per_seed]))]
                       for key in per_seed[0]}
                agg["stability"] = rank_stability(attrs, valid)
                res[name][meth][dn] = agg
                print(name, meth, dn, {kk: round(v[0], 3) if isinstance(v, list) else round(v, 3) for kk, v in agg.items()}, flush=True)
                # temporal profile of |attribution| on HbA1c-high (CKD) / SBP-high (STROKE) by age of the record
                if k in (0, 2):
                    tokid = hb if k == 0 else sbp
                    prof = []
                    A0 = np.abs(attrs[0])
                    A0 = A0 / np.maximum(A0.sum(1, keepdims=True), 1e-9)
                    for lo, hi in DT_BINS:
                        sel = (te["tok"][rows] == tokid) & valid & (te["dt"][rows] > lo) & (te["dt"][rows] <= hi)
                        prof.append(float(A0[sel].mean()) if sel.any() else 0.0)
                    profiles.setdefault(dn, {})[f"{name}/{meth}"] = prof
    # global importance from XTRA's built-in contributions (seed 0): mean signed contribution per token type
    glob = prev.get("global", {})
    gname = os.environ.get("GLOBAL_MODEL", "XTRA")
    if gname in res and (not only or gname in only):
        glob = {}
        m = load_model(gname, 0)
        for k, dn in enumerate(DIS):
            rows = np.nonzero(te["mask"][:, k] == 1)[0][:1500]
            A = attributions(m, te, rows, k, "aep")
            toks = te["tok"][rows]
            imp = {}
            for t in np.unique(toks[~te["pad"][rows]]):
                sel = (toks == t) & ~te["pad"][rows]
                per_patient = (A * sel).sum(1)
                has = sel.any(1)
                imp[VOCAB[t]] = float(per_patient[has].mean())
            glob[dn] = dict(sorted(imp.items(), key=lambda x: -abs(x[1]))[:12])
    halves = prev.get("half_life", {})
    if "XTRA-decay" in res and (not only or "XTRA-decay" in only):
        halves = {}
        for s_ in range(3):
            m = load_model("XTRA-decay", s_)
            for dn, toks in (("CKD", ["HBA1C_HIGH", "EGFR_45_59", "SBP_HIGH", "UACR_HIGH"]),
                             ("HF", ["DX_MI", "DX_AF", "SBP_HIGH", "EGFR_45_59"]),
                             ("STROKE", ["DX_AF", "SBP_HIGH", "SMOKER"])):
                k = DIS.index(dn)
                for t in toks:
                    halves.setdefault(dn, {}).setdefault(t, []).append(m.half_life(TOK[t], k))
    json.dump({"explanation": res, "profiles": profiles, "dt_bins": DT_BINS, "global": glob, "half_life": halves},
              open(f"{RES}/explanation.json", "w"), indent=1)


if __name__ == "__main__":
    main()
