"""Synthetic longitudinal EHR generator for a type-2-diabetes cohort.

Each patient is simulated month by month for 180 months. Hidden clinical states
(HbA1c, blood pressure control, eGFR, atrial fibrillation, MI, ...) evolve over
time and are *observed* only through irregular visits that emit diagnosis,
medication and lab tokens. Onsets of chronic kidney disease (CKD), heart failure
(HF), stroke and death follow known, time-varying hazard functions of the hidden
states. Because these functions are known, every patient carries a ground-truth
list of which recorded events actually drive each disease risk, and within which
time window. That ground truth is what lets us test explanation faithfulness.

Two "sites" can be generated: an internal development site and an external site
with a shifted population, sparser visits, sparser lab testing, less
copy-forwarding and a decoy code (retinopathy) that is no longer linked to HbA1c.
The disease biology (hazard functions) is identical at both sites.
"""
from __future__ import annotations

import numpy as np

MONTHS = 180

# ----------------------------------------------------------------------------
# Vocabulary
# ----------------------------------------------------------------------------
SPECIAL = ["[PAD]", "[CLS]"]
STATIC = ["SEX_F", "SEX_M", "SMOKER", "NON_SMOKER"]
DX = ["DX_T2D", "DX_HTN", "DX_OBESITY", "DX_AF", "DX_MI", "DX_HYPERLIPID",
      "DX_RETINOPATHY", "DX_NEUROPATHY", "DX_DEPRESSION", "DX_OSTEOARTHRITIS",
      "DX_GERD", "DX_CATARACT", "DX_BACKPAIN", "DX_URTI", "DX_COPD",
      "DX_CKD", "DX_HF", "DX_STROKE"]
MED = ["MED_METFORMIN", "MED_INSULIN", "MED_SGLT2I", "MED_ACEI_ARB", "MED_STATIN",
       "MED_ANTICOAG", "MED_PPI", "MED_SSRI", "MED_NSAID"]
LAB = ["HBA1C_OK", "HBA1C_MOD", "HBA1C_HIGH",
       "EGFR_GE90", "EGFR_75_89", "EGFR_60_74", "EGFR_45_59", "EGFR_30_44", "EGFR_LT30",
       "UACR_HIGH", "UACR_NORMAL", "SBP_HIGH", "SBP_NORMAL", "LDL_HIGH", "LDL_OK",
       "BMI_HIGH"]
VOCAB = SPECIAL + STATIC + DX + MED + LAB
TOK = {t: i for i, t in enumerate(VOCAB)}
TYPE_OF = {}
for t in VOCAB:
    if t in SPECIAL:
        TYPE_OF[t] = 0
    elif t in STATIC:
        TYPE_OF[t] = 1
    elif t in DX:
        TYPE_OF[t] = 2
    elif t in MED:
        TYPE_OF[t] = 3
    else:
        TYPE_OF[t] = 4
OUTCOMES = ["CKD", "HF", "STROKE"]          # diseases (death is the competing event)
OUTCOME_DX = {"CKD": "DX_CKD", "HF": "DX_HF", "STROKE": "DX_STROKE"}

# Ground-truth drivers: token -> (recency window in months, or None = any time).
# A recorded token is a true driver of disease k at the landmark if its type is
# listed here for k and it falls inside the window before the landmark.
GROUND_TRUTH = {
    # every recorded measurement of a causal state inside its causal window
    "CKD": {"HBA1C_HIGH": 24, "HBA1C_MOD": 24, "HBA1C_OK": 24,
            "EGFR_GE90": 12, "EGFR_75_89": 12, "EGFR_60_74": 12, "EGFR_45_59": 12, "EGFR_30_44": 12, "EGFR_LT30": 12,
            "UACR_HIGH": None, "UACR_NORMAL": 12, "SBP_HIGH": 12, "SBP_NORMAL": 12, "MED_SGLT2I": None},
    "HF": {"DX_MI": None, "DX_AF": None, "SBP_HIGH": 12, "SBP_NORMAL": 12,
           "EGFR_GE90": 12, "EGFR_75_89": 12, "EGFR_60_74": 12, "EGFR_45_59": 12, "EGFR_30_44": 12, "EGFR_LT30": 12,
           "MED_SGLT2I": None},
    "STROKE": {"DX_AF": None, "SBP_HIGH": 12, "SBP_NORMAL": 12, "SMOKER": None, "NON_SMOKER": None,
               "MED_ANTICOAG": None},
}


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def simulate(n: int, seed: int = 0, site: str = "internal") -> list[dict]:
    """Simulate `n` patients. Returns a list of patient dicts with event lists
    and true onset months for CKD, HF, stroke and death."""
    rng = np.random.default_rng(seed)
    ext = site == "external"

    # --- site-level parameters (external = shifted population and recording) ---
    age_shift = 5.0 if ext else 0.0
    visit_mult = 0.6 if ext else 1.0
    lab_p = 0.35 if ext else 0.60
    copy_fwd = 0.30 if ext else 0.60
    vasc_shift = 0.30 if ext else 0.0
    anticoag_rate = 0.03 if ext else 0.05

    sex_m = rng.random(n) < 0.5
    age0 = rng.uniform(35, 65, n) + age_shift
    smoker = rng.random(n) < (0.30 if ext else 0.25)
    m_lat = rng.normal(0, 1, n)                 # metabolic severity
    v_lat = rng.normal(vasc_shift, 1, n)        # vascular susceptibility
    r_lat = rng.normal(0, 1, n)                 # renal susceptibility
    ldl_high_base = rng.random(n) < 0.35
    d0 = rng.integers(0, 37, n)                 # month of T2D diagnosis

    # hidden state arrays
    hba1c = 7.2 + 0.9 * m_lat + rng.normal(0, 0.3, n)
    egfr = np.clip(100 - 0.5 * (age0 - 40) + rng.normal(0, 6, n), 60, 120)
    htn = rng.random(n) < _sig(-1.0 + 0.6 * v_lat + 0.04 * (age0 - 50))
    sbp_unctrl = htn & (rng.random(n) < 0.6)
    af = np.zeros(n, bool)
    mi = np.zeros(n, bool)
    retino = np.zeros(n, bool)
    neuro = np.zeros(n, bool)
    alb = np.zeros(n, bool)
    on_met = np.zeros(n, bool)
    on_ins = np.zeros(n, bool)
    on_sglt2 = np.zeros(n, bool)
    on_acei = np.zeros(n, bool)
    on_statin = np.zeros(n, bool)
    on_anticoag = np.zeros(n, bool)
    never_anticoag = rng.random(n) < 0.4
    other_dx = {d: rng.random(n) < p for d, p in
                [("DX_DEPRESSION", 0.15), ("DX_OSTEOARTHRITIS", 0.2), ("DX_GERD", 0.2),
                 ("DX_CATARACT", 0.1), ("DX_COPD", 0.08)]}
    obese = m_lat + rng.normal(0, 0.7, n) > 0.4
    hba1c_hist = np.zeros((n, MONTHS))
    sbp_hist = np.zeros((n, MONTHS), bool)

    onset = {k: np.full(n, -1) for k in OUTCOMES + ["DEATH"]}
    events = [[] for _ in range(n)]

    def emit(i_mask, month, token):
        for i in np.nonzero(i_mask)[0]:
            events[i].append((month, TOK[token]))

    # static tokens at month 0
    for i in range(n):
        events[i].append((0, TOK["SEX_M" if sex_m[i] else "SEX_F"]))
        events[i].append((0, TOK["SMOKER" if smoker[i] else "NON_SMOKER"]))

    alive = np.ones(n, bool)
    for t in range(MONTHS):
        age = age0 + t / 12.0
        diab = t >= d0
        # ---------------- hidden state dynamics ----------------
        # treatment
        new_met = diab & ~on_met & (rng.random(n) < 0.3)
        on_met |= new_met
        sustained_high = (t >= 6) & (hba1c_hist[:, max(t - 6, 0):max(t, 1)].mean(1) > 8.0)
        new_ins = diab & ~on_ins & sustained_high & (rng.random(n) < 0.04)
        on_ins |= new_ins
        new_sglt2 = diab & ~on_sglt2 & (rng.random(n) < (0.004 + 0.006 * (hba1c > 8)))
        on_sglt2 |= new_sglt2
        new_acei = htn & ~on_acei & (rng.random(n) < 0.03)
        on_acei |= new_acei
        new_statin = (ldl_high_base | mi) & ~on_statin & (rng.random(n) < 0.03)
        on_statin |= new_statin
        new_ac = af & ~on_anticoag & ~never_anticoag & (rng.random(n) < anticoag_rate)
        on_anticoag |= new_ac

        target = 7.2 + 0.9 * m_lat - 0.5 * on_met - 1.6 * on_ins - 0.3 * on_sglt2 + 0.02 * t / 12
        hba1c = 0.9 * hba1c + 0.1 * target + rng.normal(0, 0.12, n)
        hba1c_hist[:, t] = hba1c
        # hypertension onset and control
        new_htn = ~htn & (rng.random(n) < 0.002 * np.exp(0.5 * v_lat + 0.04 * (age - 55)))
        htn |= new_htn
        p_unctrl = np.where(on_acei, 0.25, 0.65)
        flip = rng.random(n) < 0.03
        sbp_unctrl = np.where(flip, htn & (rng.random(n) < p_unctrl), sbp_unctrl & htn)
        sbp_hist[:, t] = sbp_unctrl
        # kidney function
        slope = (0.04 + 0.10 * _sig(1.5 * r_lat) + 0.12 * (hba1c > 8.0) + 0.08 * sbp_unctrl
                 - 0.05 * on_sglt2 - 0.04 * on_acei)
        egfr = egfr - np.clip(slope, 0.005, None) + rng.normal(0, 0.15, n)
        alb |= (~alb) & (rng.random(n) < 0.002 * np.exp(1.2 * (hba1c > 8.0) + 0.8 * sbp_unctrl + 0.6 * r_lat))
        # cardiovascular events (non-outcome diagnoses)
        af |= (~af) & (rng.random(n) < 0.0007 * np.exp(0.06 * (age - 60) + 0.6 * v_lat))
        mi |= (~mi) & (rng.random(n) < 0.0006 * np.exp(0.05 * (age - 60) + 0.6 * v_lat + 0.5 * smoker
                                                        + 0.4 * (ldl_high_base & ~on_statin)))
        # decoys: retinopathy/neuropathy track HbA1c (internal) but do not affect outcomes
        if ext:
            retino |= (~retino) & (rng.random(n) < 0.002)
        else:
            retino |= (~retino) & (rng.random(n) < 0.0008 * np.exp(1.5 * (hba1c > 8.0)))
        neuro |= (~neuro) & (rng.random(n) < 0.0008 * np.exp(1.0 * (hba1c > 8.0)))

        # ---------------- outcome hazards (identical at both sites) ----------------
        hba1c_recent = hba1c_hist[:, max(t - 24, 0):t + 1].mean(1) > 8.0
        sbp_recent = sbp_hist[:, max(t - 12, 0):t + 1].mean(1) > 0.5
        egfr_low = egfr < 60
        h = {}
        h["CKD"] = np.exp(-7.5 + 0.09 * np.clip(90 - egfr, 0, None) + 1.3 * alb + 0.9 * hba1c_recent
                          + 0.6 * sbp_recent - 0.7 * on_sglt2)
        h["HF"] = np.exp(-7.3 + 1.6 * mi + 1.2 * af + 0.7 * sbp_recent + 0.7 * egfr_low
                         + 0.05 * (age - 60) - 0.7 * on_sglt2)
        h["STROKE"] = np.exp(-7.8 + 1.9 * (af & ~on_anticoag) + 0.3 * (af & on_anticoag)
                             + 0.9 * sbp_recent + 0.7 * smoker + 0.06 * (age - 60))
        h["DEATH"] = np.exp(-7.4 + 0.08 * (age - 60) + 0.6 * mi + 0.5 * (onset["HF"] >= 0)
                            + 0.4 * (onset["CKD"] >= 0) + 0.4 * (onset["STROKE"] >= 0) + 0.3 * smoker)
        for k in OUTCOMES + ["DEATH"]:
            new = alive & (onset[k] < 0) & (rng.random(n) < 1 - np.exp(-h[k]))
            onset[k][new] = t
            if k == "DEATH":
                alive &= ~new
            else:
                emit(new, t, OUTCOME_DX[k])

        # ---------------- recording: visits emit tokens ----------------
        n_cond = htn.astype(int) + af + mi + alb + (egfr < 60) + diab
        p_visit = np.clip((0.12 + 0.05 * n_cond) * visit_mult, 0, 0.7)
        visit = alive & (rng.random(n) < p_visit)
        if not visit.any():
            continue
        # new diagnoses are always recorded at the first visit after onset; old ones copy-forward
        dx_state = {"DX_T2D": diab, "DX_HTN": htn, "DX_OBESITY": obese, "DX_AF": af, "DX_MI": mi,
                    "DX_HYPERLIPID": ldl_high_base, "DX_RETINOPATHY": retino, "DX_NEUROPATHY": neuro}
        dx_state.update(other_dx)
        for dname, st in dx_state.items():
            recorded = rng.random(n) < copy_fwd
            emit(visit & st & recorded, t, dname)
        emit(visit & (rng.random(n) < 0.15), t, "DX_URTI")
        emit(visit & (rng.random(n) < 0.08), t, "DX_BACKPAIN")
        # medications (repeat prescriptions)
        for mname, st in [("MED_METFORMIN", on_met), ("MED_INSULIN", on_ins), ("MED_SGLT2I", on_sglt2),
                          ("MED_ACEI_ARB", on_acei), ("MED_STATIN", on_statin), ("MED_ANTICOAG", on_anticoag)]:
            emit(visit & st & (rng.random(n) < 0.7), t, mname)
        emit(visit & other_dx["DX_GERD"] & (rng.random(n) < 0.5), t, "MED_PPI")
        emit(visit & other_dx["DX_DEPRESSION"] & (rng.random(n) < 0.5), t, "MED_SSRI")
        emit(visit & (rng.random(n) < 0.06), t, "MED_NSAID")
        # labs
        lab = visit & (rng.random(n) < lab_p)
        emit(lab & diab & (hba1c > 8.0), t, "HBA1C_HIGH")
        emit(lab & diab & (hba1c > 7.0) & (hba1c <= 8.0), t, "HBA1C_MOD")
        emit(lab & diab & (hba1c <= 7.0), t, "HBA1C_OK")
        lab2 = visit & (rng.random(n) < lab_p)
        e_obs = egfr + rng.normal(0, 3, n)
        emit(lab2 & (e_obs >= 90), t, "EGFR_GE90")
        emit(lab2 & (e_obs >= 75) & (e_obs < 90), t, "EGFR_75_89")
        emit(lab2 & (e_obs >= 60) & (e_obs < 75), t, "EGFR_60_74")
        emit(lab2 & (e_obs >= 45) & (e_obs < 60), t, "EGFR_45_59")
        emit(lab2 & (e_obs >= 30) & (e_obs < 45), t, "EGFR_30_44")
        emit(lab2 & (e_obs < 30), t, "EGFR_LT30")
        lab3 = visit & (rng.random(n) < lab_p * 0.5)
        emit(lab3 & alb, t, "UACR_HIGH")
        emit(lab3 & ~alb, t, "UACR_NORMAL")
        bp = visit & (rng.random(n) < 0.7)
        emit(bp & sbp_unctrl, t, "SBP_HIGH")
        emit(bp & ~sbp_unctrl, t, "SBP_NORMAL")
        lab4 = visit & (rng.random(n) < lab_p * 0.4)
        emit(lab4 & ldl_high_base & ~on_statin, t, "LDL_HIGH")
        emit(lab4 & ~(ldl_high_base & ~on_statin), t, "LDL_OK")
        emit(visit & obese & (rng.random(n) < 0.2), t, "BMI_HIGH")

    patients = []
    for i in range(n):
        ev = sorted(events[i])
        patients.append({
            "pid": f"{site[:3]}{seed}_{i}",
            "site": site,
            "sex_m": bool(sex_m[i]),
            "age0": float(age0[i]),
            "events": ev,  # list of (month, token_id)
            "onset": {k: int(onset[k][i]) for k in OUTCOMES + ["DEATH"]},
        })
    return patients


if __name__ == "__main__":
    import time
    t0 = time.time()
    ps = simulate(2000, seed=1)
    print("sim time", round(time.time() - t0, 1))
    for k in OUTCOMES + ["DEATH"]:
        on = np.array([p["onset"][k] for p in ps])
        print(k, "ever", (on >= 0).mean().round(3))
    print("mean events", np.mean([len(p["events"]) for p in ps]))
