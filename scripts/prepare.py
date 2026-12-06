"""Simulate the internal and external sites and build train/val/test arrays."""
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from xtra.dataset import build, cohort  # noqa: E402
from xtra.synth import simulate  # noqa: E402

OUT = os.environ.get("XTRA_DATA", "data")
N_INT, N_EXT = int(os.environ.get("N_INT", 24000)), int(os.environ.get("N_EXT", 8000))


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(2026)
    if os.environ.get("XTRA_SOURCE") == "mimic":
        # Real data: MIMIC-IV for development; a random 20% of patients is held out as a
        # pseudo-external split (replace with a second hospital's data when available).
        from xtra.mimic import load_mimic
        allp = load_mimic(os.environ["MIMIC_DIR"])
        lo, hi = int(os.environ.get("LM_LO", 12)), int(os.environ.get("LM_HI", 60))
        perm0 = rng.permutation(len(allp))
        cut = int(0.8 * len(allp))
        internal = [allp[i] for i in perm0[:cut]]
        external = [allp[i] for i in perm0[cut:]]
        ip, il, ife = cohort(internal, rng, lm_lo=lo, lm_hi=hi, loss_mean=1e9)
        ep, el, efe = cohort(external, rng, lm_lo=lo, lm_hi=hi, loss_mean=1e9)
        # follow-up ends at the last recorded event (or death), not at a simulated loss time
        last = lambda ps: np.array([max(m for m, _ in p["events"]) for p in ps])  # noqa: E731
        ife, efe = np.maximum(last(ip), il), np.maximum(last(ep), el)
    else:
        internal = simulate(N_INT, seed=7, site="internal")
        external = simulate(N_EXT, seed=99, site="external")
        ip, il, ife = cohort(internal, rng)
        ep, el, efe = cohort(external, rng)
    perm = rng.permutation(len(ip))
    n_tr, n_va = int(0.7 * len(ip)), int(0.15 * len(ip))
    splits = {"train": perm[:n_tr], "val": perm[n_tr:n_tr + n_va], "test": perm[n_tr + n_va:]}
    for name, idx in splits.items():
        d = build([ip[i] for i in idx], il[idx], ife[idx])
        np.savez_compressed(f"{OUT}/{name}.npz", **d)
        print(name, len(idx), "events/1000:", (d["event"][:, :3].sum(0) / len(idx) * 1000).round(1))
    d = build(ep, el, efe)
    np.savez_compressed(f"{OUT}/external.npz", **d)
    print("external", len(ep), "events/1000:", (d["event"][:, :3].sum(0) / len(ep) * 1000).round(1))
    # raw patients kept for lead-time and trajectory experiments
    with open(f"{OUT}/raw_test.pkl", "wb") as f:
        pickle.dump({"patients": [ip[i] for i in splits["test"]], "landmarks": il[splits["test"]],
                     "follow_end": ife[splits["test"]]}, f)
    with open(f"{OUT}/raw_external.pkl", "wb") as f:
        pickle.dump({"patients": ep, "landmarks": el, "follow_end": efe}, f)


if __name__ == "__main__":
    main()
