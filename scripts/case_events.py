"""List the case-study patient's lab and BP results by time window before CKD diagnosis
(used to check the narrative in the paper's patient-level section)."""
import json
import os
import sys
import pickle
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from xtra.synth import VOCAB  # noqa: E402

case = json.load(open("results/leadtime.json"))["case"]
P = pickle.load(open("data/raw_test.pkl", "rb"))["patients"]
match = [p for p in P if p["onset"]["CKD"] >= 100 and (not p["sex_m"]) == (case["sex"] == "female")
         and abs(p["age0"] + p["onset"]["CKD"] / 12 - case["age_at_onset"]) < 1e-6]
assert len(match) == 1, len(match)
p = match[0]
on = p["onset"]["CKD"]
out = {}
for hi, lo in [(54, 36), (36, 30), (30, 24), (24, 0)]:
    c = Counter(VOCAB[t] for m, t in p["events"] if lo < on - m <= hi and VOCAB[t].startswith(("EGFR", "UACR", "SBP", "HBA1C")))
    out[f"{hi}-{lo} months before"] = dict(c.most_common())
json.dump(out, open("results/case_events.json", "w"), indent=1)
print(json.dumps(out, indent=1))
