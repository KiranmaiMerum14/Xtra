"""Turn patient event lists into fixed-length model inputs, survival labels and
ground-truth explanation masks.

Prediction setup (landmarking): at a landmark month L we look at everything
recorded before L and predict, for each disease k in {CKD, HF, STROKE} and for
death, the time to onset over the next 60 months in 10 bins of 6 months.
Patients who already have disease k before L are masked out for that disease.
"""
from __future__ import annotations

import numpy as np

from .synth import GROUND_TRUTH, OUTCOMES, TOK, TYPE_OF, VOCAB

HEADS = OUTCOMES + ["DEATH"]          # 4 outputs: CKD, HF, STROKE, DEATH
BIN = 6                                # months per bin
NBINS = 10                             # 60-month horizon
HORIZON = BIN * NBINS
MAXLEN = 192
TYPE_ARR = np.array([TYPE_OF[t] for t in VOCAB])
DECOYS = {TOK["DX_RETINOPATHY"], TOK["DX_NEUROPATHY"]}


def build(patients, landmarks, follow_end=None, maxlen=MAXLEN):
    """Build arrays for the given patients at the given landmark months.

    follow_end[i]: last month of follow-up for patient i (administrative censoring
    or loss to follow-up). Defaults to landmark + HORIZON.
    """
    n = len(patients)
    tok = np.zeros((n, maxlen), np.int64)
    typ = np.zeros((n, maxlen), np.int64)
    age = np.zeros((n, maxlen), np.float32)
    dt = np.zeros((n, maxlen), np.float32)        # months before landmark
    pad = np.ones((n, maxlen), bool)               # True = padding
    gt = np.zeros((n, 3, maxlen), np.int8)         # ground-truth driver (1) per disease
    tdecoy = np.zeros((n, 3, maxlen), np.int8)     # same token type, but outside the driver window
    decoy = np.zeros((n, maxlen), np.int8)         # correlated decoy codes
    time = np.zeros((n, 4), np.float32)            # months from landmark to event/censor
    event = np.zeros((n, 4), np.int8)
    mask = np.ones((n, 4), np.int8)                # 0 = already had disease at landmark
    sex = np.zeros(n, np.int8)
    age_lm = np.zeros(n, np.float32)

    gt_ids = {k: {TOK[t]: w for t, w in GROUND_TRUTH[k].items()} for k in OUTCOMES}
    for i, p in enumerate(patients):
        L = int(landmarks[i])
        fe = L + HORIZON if follow_end is None else int(follow_end[i])
        hist = [(m, t) for (m, t) in p["events"] if m < L]
        hist = hist[-maxlen:]
        k0 = maxlen - len(hist)                    # left-pad so the most recent event is last
        for j, (m, t) in enumerate(hist):
            pos = k0 + j
            tok[i, pos] = t
            typ[i, pos] = TYPE_ARR[t]
            age[i, pos] = p["age0"] + m / 12.0
            dt[i, pos] = L - m
            pad[i, pos] = False
            if t in DECOYS:
                decoy[i, pos] = 1
            for kk, k in enumerate(OUTCOMES):
                if t in gt_ids[k]:
                    w = gt_ids[k][t]
                    if w is None or (L - m) <= w:
                        gt[i, kk, pos] = 1
                    else:
                        tdecoy[i, kk, pos] = 1
        sex[i] = p["sex_m"]
        age_lm[i] = p["age0"] + L / 12.0
        death = p["onset"]["DEATH"]
        end = min(fe, L + HORIZON)
        if death >= 0:
            end_d = min(end, death)
        else:
            end_d = end
        # death head
        if death >= 0 and death <= end:
            time[i, 3], event[i, 3] = death - L, 1
        else:
            time[i, 3], event[i, 3] = end - L, 0
        for kk, k in enumerate(OUTCOMES):
            on = p["onset"][k]
            if 0 <= on < L:
                mask[i, kk] = 0
                continue
            if on >= 0 and on <= end_d:
                time[i, kk], event[i, kk] = on - L, 1
            else:
                time[i, kk], event[i, kk] = end_d - L, 0
    return dict(tok=tok, typ=typ, age=age, dt=dt, pad=pad, gt=gt, tdecoy=tdecoy, decoy=decoy,
                time=time, event=event, mask=mask, sex=sex, age_lm=age_lm)


def cohort(patients, rng, lm_lo=48, lm_hi=120, loss_mean=150.0):
    """Choose a landmark per patient; keep those alive at the landmark.
    Adds random loss to follow-up."""
    keep, lms, fes = [], [], []
    for p in patients:
        L = int(rng.integers(lm_lo, lm_hi + 1))
        d = p["onset"]["DEATH"]
        if 0 <= d < L:
            continue
        keep.append(p)
        lms.append(L)
        fes.append(L + int(rng.exponential(loss_mean)))
    return keep, np.array(lms), np.array(fes)


def to_bins(time, event):
    """Discrete-time bin index of each event/censor time. Times >= HORIZON are
    treated as censored at the end of the last bin."""
    b = np.clip((time // BIN).astype(int), 0, NBINS)
    ev = event.copy()
    ev[time >= HORIZON] = 0
    b[time >= HORIZON] = NBINS
    return b, ev


def count_features(d):
    """Bag-of-codes features for classical baselines: counts per token in the
    last 12 months, 12-36 months and >36 months, plus age and sex."""
    V = len(VOCAB)
    n = d["tok"].shape[0]
    X = np.zeros((n, 3 * V + 2), np.float32)
    for w, (lo, hi) in enumerate([(0, 12), (12, 36), (36, 1e9)]):
        sel = (~d["pad"]) & (d["dt"] > lo) & (d["dt"] <= hi) if lo > 0 else (~d["pad"]) & (d["dt"] <= hi)
        for i in range(n):
            np.add.at(X[i], w * V + d["tok"][i][sel[i]], 1)
    X[:, :3 * V] = np.log1p(X[:, :3 * V])
    X[:, -2] = (d["age_lm"] - 60.0) / 10.0
    X[:, -1] = d["sex"]
    return X
