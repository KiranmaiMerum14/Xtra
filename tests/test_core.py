"""Quick correctness checks that do not need trained models (runs in seconds)."""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from xtra.dataset import NBINS, build, to_bins  # noqa: E402
from xtra.metrics import c_index, horizon_labels  # noqa: E402
from xtra.models import XTRA, cif  # noqa: E402
from xtra.synth import TOK, simulate  # noqa: E402
from xtra.train import batch_of  # noqa: E402


def test_aep_exact():
    """The hazard logit must equal bias + age baseline + sum of event contributions."""
    torch.manual_seed(0)
    ps = simulate(50, seed=3)
    d = build(ps, np.full(len(ps), 90))
    m = XTRA().eval()
    z, parts = m(batch_of(d, np.arange(16)), return_parts=True)
    recon = m.bias + parts["base"] + parts["contrib"].sum(1)
    assert torch.allclose(z, recon, atol=1e-5), "AEP decomposition is not exact"


def test_cif_bounds():
    z = torch.randn(8, 4, NBINS)
    c = cif(z)
    assert (c >= 0).all() and (c <= 1).all()
    assert (c[:, :, 1:] >= c[:, :, :-1] - 1e-7).all(), "cumulative incidence must be non-decreasing"


def test_labels_and_ground_truth():
    p = {"pid": "t", "site": "internal", "sex_m": True, "age0": 50.0,
         "events": [(0, TOK["SEX_M"]), (10, TOK["HBA1C_HIGH"]), (70, TOK["HBA1C_HIGH"]), (75, TOK["DX_AF"])],
         "onset": {"CKD": 100, "HF": -1, "STROKE": 40, "DEATH": -1}}
    d = build([p], np.array([80]))
    assert d["event"][0, 0] == 1 and d["time"][0, 0] == 20          # CKD 20 months after landmark
    assert d["mask"][0, 2] == 0                                      # stroke before landmark -> masked
    toks = d["tok"][0][~d["pad"][0]].tolist()
    gt_ckd = d["gt"][0, 0][~d["pad"][0]].tolist()
    td_ckd = d["tdecoy"][0, 0][~d["pad"][0]].tolist()
    i_old, i_new = toks.index(TOK["HBA1C_HIGH"]), len(toks) - 1 - toks[::-1].index(TOK["HBA1C_HIGH"])
    assert gt_ckd[i_new] == 1 and gt_ckd[i_old] == 0 and td_ckd[i_old] == 1   # 70 months old = outside 24-month window
    b, e = to_bins(np.array([[5.0, 61.0]]), np.array([[1, 1]]))
    assert b.tolist() == [[0, NBINS]] and e.tolist() == [[1, 0]]


def test_metrics():
    t = np.array([1.0, 2, 3, 4]); e = np.array([1, 1, 0, 0])
    assert c_index(np.array([4.0, 3, 2, 1]), t, e) == 1.0
    y, known = horizon_labels(np.array([10.0, 70, 20]), np.array([1, 0, 0]), np.array([10.0, 70, 20]), np.array([0, 0, 1]))
    assert y.tolist() == [1, 0, 0] and known.tolist() == [True, True, True]


if __name__ == "__main__":
    for f in (test_aep_exact, test_cif_bounds, test_labels_and_ground_truth, test_metrics):
        f()
        print("passed:", f.__name__)
