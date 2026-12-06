# XTRA: Time-Aware Explainable Transformer for Early Chronic-Disease Risk and Multimorbidity Trajectories

Code, trained models and results for the paper *"Time-Aware Explainable Transformer for Early Chronic
Disease Risk Prediction and Multimorbidity Trajectory Modelling from Longitudinal EHRs"*.

XTRA reads a patient's coded history (diagnoses, medicines, lab results) as a sequence of events, each
stamped with the patient's age and the time before the prediction. It predicts the 5-year risk of
**chronic kidney disease (CKD), heart failure (HF) and stroke**, with **death as a competing risk**, in ten
6-month steps. Its **Additive Evidence Pooling (AEP)** layer writes each risk as an exact sum of an age
baseline and per-event contributions, so every prediction comes with its own explanation.

> **Scope.** All results come from a simulator with known disease drivers. It makes explanation
> faithfulness measurable, but it is not patient data. Clinical claims need validation on real cohorts.

---

## 1. What is in this folder

| Path | Purpose |
| --- | --- |
| `xtra/synth.py` | Simulator: type 2 diabetes cohort, hidden clinical states, known disease drivers, internal and external sites |
| `xtra/mimic.py` | MIMIC-IV `hosp` loader that returns the same event format (ICD-9/10, drug, lab and OMR mappings) |
| `xtra/dataset.py` | Landmarking, survival labels, ground-truth explanation masks, count features |
| `xtra/models.py` | XTRA and its variants, BEHRT-style and GRU models, losses, cumulative incidence |
| `xtra/train.py` | Training with length bucketing and early stopping; prediction |
| `xtra/explain.py` | AEP credits, attention, gradient x input, integrated gradients, deletion test |
| `xtra/metrics.py` | C-index, AUROC/AUPRC with competing death, Brier, calibration, explanation metrics |
| `scripts/` | One script per experiment (see Section 3) |
| `tests/test_core.py` | Fast correctness checks (AEP exactness, labels, metrics) |
| `runs/` | Trained model weights for every model and seed (`*.pt`) |
| `results/` | All numbers reported in the paper (`*.json`) |
| `reference/` | A frozen copy of `results/` as published, used by the verification script |
| `figures/` | Paper figures and equation images |
| `paper/` | Scripts that build the Word paper from `results/`; output in `paper/out/` |
| `run_all.sh` | Runs every step below in order |

---

## 2. Set up (once)

1. Install **Python 3.10 or newer** (tested with 3.13) and, to rebuild the paper only, **Node.js 18+**.
2. Open a terminal in this folder and create an environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate          # Windows: .venv\Scripts\activate
   pip install -r requirements.txt     # CPU is enough; no GPU needed
   npm install docx                    # only needed for step 8 (building the paper)
   ```
3. Check the installation (takes a few seconds):
   ```bash
   python tests/test_core.py
   ```
   You should see four lines starting with `passed:`.

---

## 3. Reproduce everything, step by step

Run all steps at once with `bash run_all.sh` (about 3 hours on a 2-core laptop), or run them one by one:

| Step | Command | Time (2 cores) | Produces | Used in paper |
| --- | --- | --- | --- | --- |
| 1 | `python scripts/prepare.py` | 10 s | `data/*.npz`, `data/raw_*.pkl` | Section IV-A, cohort numbers |
| 2 | `python tests/test_core.py` | 5 s | console checks | |
| 3 | `python scripts/train_all.py XTRA BEHRT GRU XTRA-CLS XTRA-noTime XTRA-binary XTRA-softmax XTRA-decay` | about 2 h | `runs/<model>_s<seed>.pt` and predictions | all results |
| 3b | `SEEDS=1 python scripts/train_all.py XTRA-L1-0.01 XTRA-L1-0.05` | 10 min | L1 ablation weights | Table V |
| 4 | `python scripts/evaluate.py` | 2 min | `results/prediction.json` | Table II, Table IV, Fig. 2(b), subgroups |
| 5 | `python scripts/explain_eval.py` | 15 min | `results/explanation.json` | Table III, Table IV, Fig. 3 |
| 6 | `python scripts/leadtime.py` then `python scripts/case_events.py` | 10 min | `results/leadtime.json`, `results/case_events.json` | Fig. 2(a), Fig. 4, Section V-E |
| 7 | `python scripts/select_val.py XTRA XTRA-decay XTRA-L1-0.01 XTRA-L1-0.05` | 3 min | `results/validation_selection.json` | Table V |
| 8 | `python scripts/paper_numbers.py && python scripts/figures.py && python scripts/equations.py && node paper/build_paper.js` | 1 min | `results/paper_numbers.json`, `figures/`, `paper/out/XTRA_IEEE_paper.docx` | the paper |
| 9 | `python scripts/verify_results.py` | 5 s | console report | checks the run |

Steps 1 to 7 skip any model whose weights already exist in `runs/`. To check the published numbers
**without retraining**, keep the supplied `runs/` folder and run steps 1, 4 to 9 (about 30 minutes).
To retrain from scratch, delete `runs/` first.

Use `THREADS=4 python ...` to let PyTorch use more CPU cores.

---

## 4. Verify the results

`python scripts/verify_results.py` does two things.

1. It compares the headline numbers in your `results/` with the published values in `reference/`
   (C-index for every model, site and disease; explanation driver and temporal AUROC; lead-time
   AUROC). Each line prints `OK` or `DIFF` with the tolerance used.
2. It reads the built paper and checks that **every decimal number printed in it** can be found in the
   `results/*.json` files, so no number in the paper was typed by hand.

The run ends with `ALL CHECKS PASSED` or lists what differs.

**Expected differences.** With the supplied weights (`runs/`), steps 4 to 7 reproduce the published values
up to the last printed digit on the same software versions. Retraining from scratch on a different CPU,
operating system or PyTorch version can shift results slightly, because floating-point summation order
differs. Typical shifts are within 0.01 for the C-index and 0.03 for explanation AUROCs; the tolerances
in the script allow for this. Conclusions should not change.

### Where each number in the paper comes from

| Paper item | File and key |
| --- | --- |
| Table I (ground truth) | `xtra/synth.py`, `GROUND_TRUTH` and the hazard functions in `simulate()` |
| Cohort sizes, event counts | `results/cohort.json` |
| Table II (C-index) | `results/prediction.json` -> `prediction.<model>.<test or external>.<disease>.c_index` [mean, SD] |
| Calibration (CITL) | `prediction.json` -> `cal_intercept`; averaged in `paper_numbers.json` -> `derived.citl_abs_mean` |
| Table III (explanations) | `results/explanation.json` -> `explanation.<model>.<method>.<disease>` |
| Table IV (ablation) | `paper_numbers.json` -> `ablation` and `expl` |
| Table V (design choices) | `results/validation_selection.json` |
| Fig. 2(a) lead time | `results/leadtime.json` -> `leadtime.<disease>.<months>.<model>.auroc` |
| Fig. 2(b) trajectories | `prediction.json` -> `trajectories` |
| Fig. 3 | `explanation.json` -> `profiles.CKD` |
| Fig. 4 and its text | `leadtime.json` -> `case`; `results/case_events.json` |

---

## 5. Run on MIMIC-IV (real data)

1. Get credentialed access to MIMIC-IV on PhysioNet, complete the required training, and download the
   `hosp` module (version 2.2 or later).
2. Open `xtra/mimic.py` and check `LAB_LABELS` against your version's `d_labitems` table.
3. Build the data and run the same pipeline:
   ```bash
   XTRA_SOURCE=mimic MIMIC_DIR=/path/to/mimiciv/3.1 LM_LO=12 LM_HI=60 python scripts/prepare.py
   python scripts/train_all.py XTRA BEHRT GRU
   python scripts/evaluate.py
   python scripts/leadtime.py
   ```
4. `explain_eval.py` needs ground-truth drivers, which only the simulator has. On real data, report the
   deletion test and seed stability, and run a clinician review of the explanations.

MIMIC-IV is mostly hospital data, so outpatient history is incomplete and smoking is under-coded. To use
another hospital's data, for example an Indian cohort, write a loader that returns the same patient
dictionaries as `simulate()` (`events` as `(month, token_id)` pairs, `onset` months, `age0`, `sex_m`).

---

## 6. Troubleshooting

| Problem | Fix |
| --- | --- |
| `ModuleNotFoundError: xtra` | Run commands from this folder, not from inside `scripts/` |
| Training is slow | Set `THREADS` to your number of CPU cores; GPU is not required |
| `verify_results.py` reports DIFF after retraining | Check the size of the difference against Section 4; compare package versions with `requirements.txt` |
| `node paper/build_paper.js` fails | Run `npm install docx` in this folder |

## 7. Design decisions tried and dropped

- **L1 penalty on AEP credits:** raised validation loss and lowered driver recovery (Table V).
- **Learned per-code evidence decay** (`XTRA-decay`): fitted rates stayed almost flat; no validation gain (Table V).
- **Softmax pooling in AEP** (`XTRA-softmax`): same accuracy, much worse explanations (Table IV).

The code for these variants is kept so the ablations can be reproduced.
