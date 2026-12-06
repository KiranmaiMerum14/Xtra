"""Paper figures (IEEE single-column width 3.5 in, print-safe: colour + marker + line style)."""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

RES, FIG = "results", "figures"
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
                     "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.6, "grid.color": "#e6e6e6", "grid.linewidth": 0.5,
                     "savefig.dpi": 300})
INK, MUTED = "#191919", "#666666"
STYLE = {  # model: (colour, marker, linestyle)
    "XTRA": ("#257de0", "o", "-"),
    "BEHRT": ("#f47230", "s", "--"),
    "GRU": ("#00b894", "^", "-."),
    "GBM": ("#7a7a7a", "D", ":"),
}
DIS = ["CKD", "HF", "STROKE"]
DIS_NAME = {"CKD": "Chronic kidney disease", "HF": "Heart failure", "STROKE": "Stroke"}


def fig_architecture():
    fig, ax = plt.subplots(figsize=(7.16, 2.0))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 28)
    ax.axis("off")

    def box(x, y, w, h, title, lines, accent=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8",
                                    fc="#e9f2fc" if accent else "white", ec="#257de0" if accent else "#8c8c8c",
                                    lw=1.0 if accent else 0.7))
        ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontsize=6.6, weight="bold", color=INK)
        for i, ln in enumerate(lines):
            ax.text(x + w / 2, y + h - 6.0 - 3.1 * i, ln, ha="center", va="top", fontsize=5.8, color=MUTED)

    def arrow(x0, x1, y=14):
        ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=7, lw=0.7, color="#555555"))

    W = 17.6
    xs = [0.6, 20.9, 41.2, 61.5, 81.8]
    box(xs[0], 3, W, 22, "Patient record", ["diagnoses, medicines,", "lab results, BP;", "each stamped with", "age and months", "before prediction"])
    box(xs[1], 3, W, 22, "Event embedding", ["token + type", "+ Time2Vec(age)", "+ Time2Vec(log", "months before)", "(no position index)"])
    box(xs[2], 3, W, 22, "Transformer", ["2 pre-norm layers", "4 heads, d = 64", "self-attention", "over all events"])
    box(xs[3], 3, W, 22, "Additive Evidence", ["Pooling (AEP)", "gate $g_{jk}$ per event", "evidence $v_{jkt}$", r"$z=b+f(a_L)+\Sigma_j\, g_{jk}v_{jkt}$", "exact, signed credits"], accent=True)
    box(xs[4], 3, W, 22, "Competing risks", ["hazards: CKD, HF,", "stroke, death", "10 six-month bins", "cumulative incidence", "5-year risk + reasons"])
    for a in xs[:-1]:
        arrow(a + W + 0.5, a + W + 2.2)
    fig.savefig(f"{FIG}/fig1_architecture.png", bbox_inches="tight")
    plt.close(fig)


def fig_leadtime():
    lt = json.load(open(f"{RES}/leadtime.json"))["leadtime"]
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 1.9), sharey=True)
    for ax, dn in zip(axes, DIS):
        leads = sorted(int(x) for x in lt[dn])
        for name, (c, mk, ls) in STYLE.items():
            ys = [lt[dn][str(m)][name]["auroc"] for m in leads]
            ax.plot(leads, ys, color=c, marker=mk, ls=ls, lw=1.2, ms=3.5, label=name)
        ax.set_title(DIS_NAME[dn], color=INK)
        ax.set_xlabel("Months before diagnosis")
        ax.set_xticks(leads)
        ax.invert_xaxis()
        ax.grid(axis="y")
    axes[0].set_ylabel("AUROC (cases vs never-cases)")
    axes[0].legend(frameon=False, loc="lower left")
    fig.tight_layout(w_pad=0.8)
    fig.savefig(f"{FIG}/fig2_leadtime.png", bbox_inches="tight")
    plt.close(fig)


def fig_lead_traj():
    lt = json.load(open(f"{RES}/leadtime.json"))["leadtime"]
    tr = json.load(open(f"{RES}/prediction.json"))["trajectories"]
    fig, axes = plt.subplots(2, 3, figsize=(7.16, 3.6))
    for j, dn in enumerate(DIS):
        ax = axes[0, j]
        leads = sorted(int(x) for x in lt[dn])
        for name, (c, mk, ls) in STYLE.items():
            ax.plot(leads, [lt[dn][str(m)][name]["auroc"] for m in leads], color=c, marker=mk, ls=ls, lw=1.2, ms=3.2,
                    label=name)
        ax.set_title(DIS_NAME[dn], color=INK)
        ax.set_xticks(leads)
        ax.invert_xaxis()
        ax.set_xlabel("Months before diagnosis")
        ax.grid(axis="y")
        ax = axes[1, j]
        for site, c, lab in (("test", "#257de0", "internal"), ("external", "#f47230", "external")):
            t = tr[site][dn]
            ax.plot(t["months"], [100 * v for v in t["observed"]], color=c, lw=1.3, ls="-", label=f"{lab}: observed")
            ax.plot(t["months"], [100 * v for v in t["predicted"]], color=c, lw=1.0, ls="--", marker="o", ms=2.3,
                    label=f"{lab}: XTRA predicted")
        ax.set_xlabel("Months after prediction")
        ax.set_xticks([12, 24, 36, 48, 60])
        ax.grid(axis="y")
    axes[0, 0].set_ylabel("AUROC")
    axes[1, 0].set_ylabel("Cumulative incidence (%)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.03))
    h, l = axes[1, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.505))
    for ax, t in zip(axes[:, 0], ["(a)", "(b)"]):
        ax.text(-0.30, 1.22, t, transform=ax.transAxes, fontsize=8, weight="bold")
    fig.tight_layout(w_pad=0.8, h_pad=2.6)
    fig.subplots_adjust(top=0.92)
    fig.savefig(f"{FIG}/fig2_lead_traj.png", bbox_inches="tight")
    plt.close(fig)


def fig_temporal_profile():
    ex = json.load(open(f"{RES}/explanation.json"))
    prof = ex["profiles"]["CKD"]
    bins = ex["dt_bins"]
    labels = [f"{lo}-{hi}" if hi < 1000 else f">{lo}" for lo, hi in bins]
    show = [("XTRA/aep", "XTRA (built-in AEP)", "#257de0", ""), ("XTRA/ig", "XTRA + IG", "#9bc3f0", "//"),
            ("BEHRT/attention", "BEHRT attention", "#f47230", ""), ("BEHRT/ig", "BEHRT + IG", "#f8b089", "\\\\")]
    fig, ax = plt.subplots(figsize=(3.5, 1.9))
    w = 0.2
    for j, (key, lab, c, hatch) in enumerate(show):
        if key not in prof:
            continue
        v = prof[key]
        tot = sum(v) or 1
        ax.bar([i + (j - 1.5) * w for i in range(len(v))], [x / tot for x in v], width=w * 0.9, color=c,
               hatch=hatch, edgecolor="white", lw=0.3, label=lab)
    ax.axvline(2.5, color="#555555", lw=0.7, ls="--")
    ax.text(2.6, ax.get_ylim()[1] * 0.97, "outside the 24-month\ncausal window", ha="left", va="top", fontsize=6, color=MUTED)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_xlabel("Age of the HbA1c-high result (months before prediction)")
    ax.set_ylabel("Share of attribution")
    ax.legend(frameon=False, ncol=2, loc="upper right", bbox_to_anchor=(1.0, 1.25))
    ax.grid(axis="y")
    fig.savefig(f"{FIG}/fig3_temporal.png", bbox_inches="tight")
    plt.close(fig)


def fig_case():
    case = json.load(open(f"{RES}/leadtime.json"))["case"]
    x = [-m for m in case["months_before_onset"]]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.5, 2.8), sharex=True, gridspec_kw={"height_ratios": [1, 1.4]})
    a1.plot(x, [100 * r for r in case["risk5"]], color="#257de0", marker="o", ms=3, lw=1.2)
    a1.set_ylabel("5-year CKD risk (%)")
    a1.grid(axis="y")
    cols = ["#257de0", "#00b894", "#f47230", "#6a4ce2", "#b0b0b0"]
    hatches = ["", "//", "", "..", ""]
    width = 4.2
    pos_base = [0.0] * len(x)
    neg_base = [0.0] * len(x)
    for (g, vals), c, h in zip(case["contrib"].items(), cols, hatches):
        bottoms = [pb if v >= 0 else nb for v, pb, nb in zip(vals, pos_base, neg_base)]
        a2.bar(x, vals, width=width, bottom=bottoms, color=c, hatch=h, edgecolor="white", lw=0.3, label=g)
        pos_base = [pb + max(v, 0) for v, pb in zip(vals, pos_base)]
        neg_base = [nb + min(v, 0) for v, nb in zip(vals, neg_base)]
    a2.axhline(0, color="#555555", lw=0.6)
    a2.set_ylabel("Evidence (log-hazard)")
    a2.set_xlabel("Months relative to CKD diagnosis")
    a2.legend(frameon=False, fontsize=5.8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.32))
    a2.grid(axis="y")
    fig.tight_layout(h_pad=0.4)
    fig.savefig(f"{FIG}/fig4_case.png", bbox_inches="tight")
    plt.close(fig)


def fig_trajectories():
    tr = json.load(open(f"{RES}/prediction.json"))["trajectories"]
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 1.8))
    for ax, dn in zip(axes, DIS):
        for site, c in (("test", "#257de0"), ("external", "#f47230")):
            t = tr[site][dn]
            ax.plot(t["months"], [100 * v for v in t["observed"]], color=c, lw=1.2, ls="-", label=f"{site} observed")
            ax.plot(t["months"], [100 * v for v in t["predicted"]], color=c, lw=1.2, ls="--", marker="o", ms=2.5,
                    label=f"{site} predicted")
        ax.set_title(DIS_NAME[dn], color=INK)
        ax.set_xlabel("Months after prediction")
        ax.grid(axis="y")
    axes[0].set_ylabel("Cumulative incidence (%)")
    axes[0].legend(frameon=False, loc="upper left")
    fig.tight_layout(w_pad=0.8)
    fig.savefig(f"{FIG}/fig5_trajectory.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig_architecture()
    for f in (fig_lead_traj, fig_temporal_profile, fig_case):
        try:
            f()
        except FileNotFoundError as e:
            print("skip", f.__name__, e)
    print("figures written to", FIG)
