"""Record the fitted evidence half-lives of the XTRA-decay ablation (months after which an
event keeps half its weight). Values far beyond the 15-year record mean the decay stayed flat."""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.train_all import CONFIGS  # noqa: E402
from xtra.synth import TOK  # noqa: E402

out = {}
for s in range(3):
    m = CONFIGS["XTRA-decay"]()
    m.load_state_dict(torch.load(f"runs/XTRA-decay_s{s}.pt"))
    for dn, k, toks in (("CKD", 0, ["HBA1C_HIGH", "EGFR_45_59", "SBP_HIGH"]), ("STROKE", 2, ["SBP_HIGH", "DX_AF"])):
        for t in toks:
            out.setdefault(f"{dn}/{t}", []).append(m.half_life(TOK[t], k))
summary = {k: {"min_half_life_months": min(v), "record_length_months": 180} for k, v in out.items()}
json.dump(summary, open("results/decay_half_life.json", "w"), indent=1)
print(json.dumps({k: f"{v['min_half_life_months']:.3g}" for k, v in summary.items()}))
