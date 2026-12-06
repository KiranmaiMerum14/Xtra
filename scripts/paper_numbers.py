"""Collect every number used in the paper into results/paper_numbers.json, formatted,
so the paper text and tables are generated from results rather than retyped."""
import json

P = json.load(open("results/prediction.json"))
E = json.load(open("results/explanation.json"))
LT = json.load(open("results/leadtime.json"))
DIS = ["CKD", "HF", "STROKE"]


def f3(x):
    return f"{x:.3f}"


def ms(v, d=3):
    return f"{v[0]:.{d}f} ± {v[1]:.{d}f}" if v[1] > 0 else f"{v[0]:.{d}f}"


out = {"pred": {}, "ablation": {}, "expl": {}, "lead": {}, "sub": P["subgroups"], "traj": P["trajectories"], "case": LT["case"]}
for model, sites in P["prediction"].items():
    out["pred"][model] = {}
    for site, dd in sites.items():
        out["pred"][model][site] = {dn: {m: dd[dn][m] for m in dd[dn]} for dn in DIS}
# mean over diseases for ablation table
for model, sites in P["prediction"].items():
    out["ablation"][model] = {site: {m: sum(sites[site][dn][m][0] for dn in DIS) / 3 for m in ("c_index", "auprc", "brier", "cal_slope")}
                              for site in sites}
for model, meths in E["explanation"].items():
    for meth, dd in meths.items():
        key = f"{model}/{meth}"
        out["expl"][key] = {dn: dd[dn] for dn in DIS}
        out["expl"][key]["mean"] = {m: sum(dd[dn][m][0] if isinstance(dd[dn][m], list) else dd[dn][m] for dn in DIS) / 3
                                    for m in ("gt_auroc", "temporal_auroc", "decoy_share", "del_top", "del_random", "stability")}
out["lead"] = LT["leadtime"]
# ---- derived values quoted in the text (so every printed number traces to this file) ----
der = {}
der["citl_abs_mean"] = {m: {site: sum(abs(P["prediction"][m][site][d]["cal_intercept"][0]) for d in DIS) / 3
                            for site in ("test", "external")} for m in P["prediction"]}
seq = ["GRU", "BEHRT", "XTRA"]
der["seq_spread_internal"] = max(max(P["prediction"][m]["test"][d]["c_index"][0] for m in seq) -
                                 min(P["prediction"][m]["test"][d]["c_index"][0] for m in seq) for d in DIS)
der["max_seed_sd"] = max(P["prediction"][m]["test"][d]["c_index"][1] for m in seq for d in DIS)
main5 = ["LR", "GBM", "GRU", "BEHRT", "XTRA"]
drops = [P["prediction"][m]["test"][d]["c_index"][0] - P["prediction"][m]["external"][d]["c_index"][0]
         for m in main5 for d in ("CKD", "HF")]
der["max_external_drop_ckd_hf"] = max(drops)
der["min_lead36_xtra_behrt"] = min(LT["leadtime"][d]["36"][m]["auroc"] for d in DIS for m in ("XTRA", "BEHRT"))
post = [sum(E["explanation"][m][meth][d]["gt_auroc"][0] for d in DIS) / 3
        for m, meth in (("XTRA-CLS", "attention"), ("XTRA-CLS", "ig"), ("XTRA-CLS", "gradxinput"),
                        ("BEHRT", "attention"), ("BEHRT", "ig"), ("BEHRT", "gradxinput"))]
der["posthoc_std_transformer_gt_min"], der["posthoc_std_transformer_gt_max"] = min(post), max(post)
shares = {}
for k, v in E["profiles"]["CKD"].items():
    shares[k] = sum(v[:3]) / sum(v)
der["hba1c_window_share"] = shares
tr = [v for k, v in shares.items() if not k.startswith("GRU")]
der["hba1c_window_share_transformer_min"], der["hba1c_window_share_transformer_max"] = min(tr), max(tr)
der["mean_c_all_models_internal"] = sum(P["prediction"][m]["test"][d]["c_index"][0] for m in main5 for d in DIS) / 15
VS = json.load(open("results/validation_selection.json"))
der["validation_means"] = {m: {kind: sum(VS[m][f"{d}_{kind}"] for d in DIS) / 3 for kind in ("driver", "temporal")} for m in VS}
der["l1_lambdas"] = [0.01, 0.05]  # hyperparameters of the L1 ablation (Table V)
out["derived"] = der
out["profiles"] = E["profiles"]
out["global"] = E["global"]
json.dump(out, open("results/paper_numbers.json", "w"), indent=1)
print("ok")
