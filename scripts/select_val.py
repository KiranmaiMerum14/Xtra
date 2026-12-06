"""Model selection on the VALIDATION set only: compare AEP variants on fit and
on explanation recovery, before looking at test-set explanation results."""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.train_all import CONFIGS  # noqa: E402
from xtra.explain import attributions  # noqa: E402
from xtra.metrics import gt_auroc, temporal_auroc  # noqa: E402
from xtra.train import evaluate_loss, label_tensors  # noqa: E402

torch.set_num_threads(int(os.environ.get("THREADS", 2)))
va = {k: v for k, v in np.load("data/val.npz").items()}
rng = np.random.default_rng(1)
rows_k = {}
for k in range(3):
    ok = (va["mask"][:, k] == 1) & (va["gt"][:, k].sum(1) >= 1)
    rows_k[k] = np.sort(rng.choice(np.nonzero(ok)[0], 300, replace=False))
out = {}
for name in sys.argv[1:]:
    vals = []
    seeds = [s for s in range(3) if os.path.exists(f"runs/{name}_s{s}.pt")]
    for s in seeds:
        m = CONFIGS[name]()
        m.load_state_dict(torch.load(f"runs/{name}_s{s}.pt"))
        m.eval()
        r = {"val_loss": evaluate_loss(m, va, label_tensors(va))}
        for k, dn in enumerate(["CKD", "HF", "STROKE"]):
            rows = rows_k[k]
            valid = ~va["pad"][rows]
            A = attributions(m, va, rows, k, "aep")
            r[f"{dn}_driver"] = gt_auroc(A, va["gt"][rows, k], valid)[0]
            r[f"{dn}_temporal"] = temporal_auroc(A, va["gt"][rows, k], va["tdecoy"][rows, k], valid)[0]
        vals.append(r)
    out[name] = {key: float(np.mean([v[key] for v in vals])) for key in vals[0]}
    out[name]["seeds"] = len(seeds)
    print(name, {k: round(v, 3) for k, v in out[name].items()}, flush=True)
json.dump(out, open("results/validation_selection.json", "w"), indent=1)
