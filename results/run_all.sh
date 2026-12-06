#!/usr/bin/env bash
# Reproduce every result, figure and the paper, step by step.
# Total time on a 2-core CPU laptop: about 3 hours (training is ~2 h of it).
set -euo pipefail
cd "$(dirname "$0")"
export THREADS=${THREADS:-2}

echo "Step 1/9  Simulate the internal and external sites and build datasets"
python scripts/prepare.py

echo "Step 2/9  Unit checks (AEP exactness, label construction)"
python tests/test_core.py

echo "Step 3/9  Train main models and ablations (3 seeds each)"
python scripts/train_all.py XTRA BEHRT GRU XTRA-CLS XTRA-noTime XTRA-binary XTRA-softmax XTRA-decay
SEEDS=1 python scripts/train_all.py XTRA-L1-0.01 XTRA-L1-0.05

echo "Step 4/9  Prediction metrics, classical baselines, subgroups, trajectories"
python scripts/evaluate.py

echo "Step 5/9  Explanation faithfulness against simulator ground truth"
python scripts/explain_eval.py

echo "Step 6/9  Early-warning (lead-time) experiment and patient case study"
python scripts/leadtime.py
python scripts/case_events.py

echo "Step 7/9  Validation-set design choices (L1 penalty, learned decay)"
python scripts/select_val.py XTRA XTRA-decay XTRA-L1-0.01 XTRA-L1-0.05

echo "Step 8/9  Figures, equations and paper"
python scripts/paper_numbers.py
python scripts/figures.py
python scripts/equations.py
node paper/build_paper.js

echo "Step 9/9  Verify results against the published reference values"
python scripts/verify_results.py
