"""MIMIC-IV (v2.x / v3.x, `hosp` module) -> XTRA event lists.

Produces the same patient dicts as `synth.simulate`, so `scripts/prepare.py`
can run unchanged with `--source mimic`. Requires credentialed PhysioNet access;
files are read from MIMIC_DIR/hosp/*.csv.gz.

Mapping (edit the lists below to change definitions):
  diagnoses_icd (ICD-9/10 prefixes) -> DX_* tokens; first CKD/HF/stroke code = onset
  prescriptions (drug-name substrings) -> MED_* tokens
  labevents (matched by d_labitems label) -> HBA1C_*, EGFR_* (CKD-EPI 2021 from creatinine), UACR_*, LDL_*
  omr (outpatient measurements) -> SBP_*, BMI_HIGH
  patients.dod / admissions.deathtime -> DEATH onset

Time origin is each patient's first recorded event; months are 30.44-day units.
Limitations: MIMIC-IV is a single US academic centre with mainly hospital
encounters, so outpatient history is incomplete and smoking is under-coded.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .synth import TOK

DX_MAP = {  # token: (ICD-10 prefixes, ICD-9 prefixes)
    "DX_T2D": (["E11"], ["25000", "25002", "25010", "25012", "25020", "25022", "25030", "25032",
                         "25040", "25042", "25050", "25052", "25060", "25062", "25070", "25072",
                         "25080", "25082", "25090", "25092"]),
    "DX_HTN": (["I10", "I11", "I12", "I13", "I15", "I16"], ["401", "402", "403", "404", "405"]),
    "DX_OBESITY": (["E66"], ["2780"]),
    "DX_AF": (["I48"], ["42731"]),
    "DX_MI": (["I21", "I22", "I252"], ["410", "412"]),
    "DX_HYPERLIPID": (["E78"], ["272"]),
    "DX_RETINOPATHY": (["E113", "H350"], ["3620"]),
    "DX_NEUROPATHY": (["E114", "G62"], ["3572"]),
    "DX_DEPRESSION": (["F32", "F33"], ["2962", "2963", "311"]),
    "DX_OSTEOARTHRITIS": (["M15", "M16", "M17", "M18", "M19"], ["715"]),
    "DX_GERD": (["K21"], ["53081"]),
    "DX_CATARACT": (["H25", "H26"], ["366"]),
    "DX_BACKPAIN": (["M54"], ["724"]),
    "DX_URTI": (["J06"], ["465"]),
    "DX_COPD": (["J44"], ["496"]),
    "DX_CKD": (["N18"], ["585"]),
    "DX_HF": (["I50"], ["428"]),
    "DX_STROKE": (["I63", "I64"], ["43301", "43311", "43321", "43331", "43381", "43391",
                                   "43401", "43411", "43491", "436"]),
}
SMOKING = (["F17", "Z720", "Z87891"], ["3051", "V1582"])
MED_MAP = {
    "MED_METFORMIN": ["metformin"],
    "MED_INSULIN": ["insulin"],
    "MED_SGLT2I": ["empagliflozin", "dapagliflozin", "canagliflozin", "ertugliflozin"],
    "MED_ACEI_ARB": ["lisinopril", "enalapril", "ramipril", "captopril", "benazepril", "quinapril",
                     "losartan", "valsartan", "irbesartan", "olmesartan", "candesartan", "telmisartan"],
    "MED_STATIN": ["atorvastatin", "simvastatin", "rosuvastatin", "pravastatin", "lovastatin", "pitavastatin"],
    "MED_ANTICOAG": ["warfarin", "apixaban", "rivaroxaban", "dabigatran", "edoxaban"],
    "MED_PPI": ["omeprazole", "pantoprazole", "lansoprazole", "esomeprazole", "rabeprazole"],
    "MED_SSRI": ["sertraline", "fluoxetine", "citalopram", "escitalopram", "paroxetine"],
    "MED_NSAID": ["ibuprofen", "naproxen", "ketorolac", "diclofenac", "meloxicam"],
}
LAB_LABELS = {  # lower-case substrings of d_labitems.label (blood unless stated)
    "hba1c": ["hemoglobin a1c"],
    "creatinine": ["creatinine"],
    "uacr": ["albumin/creatinine"],
    "ldl": ["ldl"],
}
OUTCOME_TOK = {"CKD": "DX_CKD", "HF": "DX_HF", "STROKE": "DX_STROKE"}


def _read(d, name, **kw):
    for ext in (".csv.gz", ".csv"):
        p = os.path.join(d, "hosp", name + ext)
        if os.path.exists(p):
            return pd.read_csv(p, **kw)
    raise FileNotFoundError(name)


def egfr_ckd_epi_2021(scr, age, female):
    """CKD-EPI 2021 race-free creatinine equation (mL/min/1.73m2)."""
    k = np.where(female, 0.7, 0.9)
    a = np.where(female, -0.241, -0.302)
    v = 142 * np.minimum(scr / k, 1) ** a * np.maximum(scr / k, 1) ** -1.2 * 0.9938 ** age
    return v * np.where(female, 1.012, 1.0)


def _icd_token(code, ver):
    code = str(code).replace(".", "").upper()
    hits = []
    for tok, (p10, p9) in DX_MAP.items():
        if any(code.startswith(p) for p in (p10 if ver == 10 else p9)):
            hits.append(tok)
    return hits


def load_mimic(mimic_dir: str, max_patients: int | None = None) -> list[dict]:
    pts = _read(mimic_dir, "patients", usecols=["subject_id", "gender", "anchor_age", "anchor_year", "dod"])
    adm = _read(mimic_dir, "admissions", usecols=["subject_id", "hadm_id", "admittime", "deathtime"])
    dx = _read(mimic_dir, "diagnoses_icd", usecols=["subject_id", "hadm_id", "icd_code", "icd_version"])
    dx = dx.merge(adm[["hadm_id", "admittime"]], on="hadm_id", how="left").rename(columns={"admittime": "time"})
    # cohort: anyone with a type 2 diabetes code
    dx["toks"] = [_icd_token(c, v) for c, v in zip(dx.icd_code, dx.icd_version)]
    t2d = dx[dx.toks.apply(lambda t: "DX_T2D" in t)].subject_id.unique()
    if max_patients:
        t2d = t2d[:max_patients]
    keep = set(t2d)
    dx = dx[dx.subject_id.isin(keep)]
    smk = dx[[any(str(c).replace(".", "").upper().startswith(p) for p in (SMOKING[0] if v == 10 else SMOKING[1]))
              for c, v in zip(dx.icd_code, dx.icd_version)]].subject_id.unique()

    rx = _read(mimic_dir, "prescriptions", usecols=["subject_id", "starttime", "drug"])
    rx = rx[rx.subject_id.isin(keep)].rename(columns={"starttime": "time"})
    rx["drug"] = rx.drug.str.lower()

    items = _read(mimic_dir, "d_labitems", usecols=["itemid", "label", "fluid"])
    items["label"] = items.label.str.lower()
    item_kind = {}
    for kind, subs in LAB_LABELS.items():
        sel = items.label.apply(lambda s: any(x in s for x in subs))
        if kind == "creatinine":
            sel &= items.fluid.str.lower().eq("blood") & items.label.str.strip().eq("creatinine")
        for i in items[sel].itemid:
            item_kind[i] = kind
    labs = []
    for chunk in _read(mimic_dir, "labevents", usecols=["subject_id", "itemid", "charttime", "valuenum"],
                       chunksize=5_000_000):
        chunk = chunk[chunk.subject_id.isin(keep) & chunk.itemid.isin(item_kind)]
        labs.append(chunk)
    labs = pd.concat(labs) if labs else pd.DataFrame(columns=["subject_id", "itemid", "charttime", "valuenum"])
    labs["kind"] = labs.itemid.map(item_kind)
    labs = labs.rename(columns={"charttime": "time"}).dropna(subset=["valuenum"])

    try:
        omr = _read(mimic_dir, "omr", usecols=["subject_id", "chartdate", "result_name", "result_value"])
        omr = omr[omr.subject_id.isin(keep)].rename(columns={"chartdate": "time"})
    except FileNotFoundError:
        omr = pd.DataFrame(columns=["subject_id", "time", "result_name", "result_value"])

    deaths = adm.dropna(subset=["deathtime"]).groupby("subject_id").deathtime.min()
    patients = []
    for sid in t2d:
        p = pts[pts.subject_id == sid].iloc[0]
        female = p.gender == "F"
        ev = []  # (timestamp, token)
        for t, toks in dx[dx.subject_id == sid][["time", "toks"]].itertuples(index=False):
            ev += [(t, tok) for tok in toks]
        for t, drug in rx[rx.subject_id == sid][["time", "drug"]].itertuples(index=False):
            for tok, subs in MED_MAP.items():
                if any(s in str(drug) for s in subs):
                    ev.append((t, tok))
        pl = labs[labs.subject_id == sid]
        for t, kind, v in pl[["time", "kind", "valuenum"]].itertuples(index=False):
            if kind == "hba1c":
                ev.append((t, "HBA1C_HIGH" if v > 8 else "HBA1C_MOD" if v > 7 else "HBA1C_OK"))
            elif kind == "creatinine" and v > 0:
                age = p.anchor_age + (pd.Timestamp(t).year - p.anchor_year)
                e = float(egfr_ckd_epi_2021(v, age, female))
                ev.append((t, "EGFR_GE90" if e >= 90 else "EGFR_75_89" if e >= 75 else "EGFR_60_74" if e >= 60 else "EGFR_45_59" if e >= 45
                           else "EGFR_30_44" if e >= 30 else "EGFR_LT30"))
            elif kind == "uacr":
                ev.append((t, "UACR_HIGH" if v >= 30 else "UACR_NORMAL"))
            elif kind == "ldl":
                ev.append((t, "LDL_HIGH" if v >= 130 else "LDL_OK"))
        for t, name, val in omr[omr.subject_id == sid][["time", "result_name", "result_value"]].itertuples(index=False):
            name = str(name).lower()
            try:
                if name.startswith("blood pressure"):
                    ev.append((t, "SBP_HIGH" if float(str(val).split("/")[0]) >= 140 else "SBP_NORMAL"))
                elif name.startswith("bmi") and float(val) >= 30:
                    ev.append((t, "BMI_HIGH"))
            except ValueError:
                pass
        if not ev:
            continue
        ev = [(pd.Timestamp(t), tok) for t, tok in ev if pd.notna(t)]
        t0 = min(t for t, _ in ev)
        month = lambda t: int((pd.Timestamp(t) - t0).days / 30.44)  # noqa: E731
        events = [(0, TOK["SEX_F" if female else "SEX_M"]),
                  (0, TOK["SMOKER" if sid in set(smk) else "NON_SMOKER"])]
        events += sorted((month(t), TOK[tok]) for t, tok in ev)
        onset = {}
        for k, tok in OUTCOME_TOK.items():
            ms = [m for m, t in events if t == TOK[tok]]
            onset[k] = min(ms) if ms else -1
        death_t = p.dod if pd.notna(p.dod) else deaths.get(sid, np.nan)
        onset["DEATH"] = month(death_t) if pd.notna(death_t) else -1
        age0 = p.anchor_age + (t0.year - p.anchor_year)
        patients.append({"pid": f"mimic_{sid}", "site": "mimic", "sex_m": not female, "age0": float(age0),
                         "events": events, "onset": onset})
    return patients
