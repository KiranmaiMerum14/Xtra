"""Train all neural models (3 seeds each) and save weights + test/external predictions."""
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from xtra.models import XTRA, GRUModel, n_params  # noqa: E402
from xtra.train import fit, predict  # noqa: E402

torch.set_num_threads(int(os.environ.get("THREADS", 2)))
DATA, RUNS = os.environ.get("XTRA_DATA", "data"), os.environ.get("XTRA_RUNS", "runs")
EPOCHS = int(os.environ.get("EPOCHS", 10))

CONFIGS = {
    "XTRA": lambda: XTRA(time_enc="continuous", pooling="aep", head="hazard"),
    "XTRA-decay": lambda: XTRA(time_enc="continuous", pooling="aep", head="hazard", decay=True),
    "BEHRT": lambda: XTRA(time_enc="position", pooling="cls", head="binary"),
    "GRU": lambda: GRUModel(),
    "XTRA-noTime": lambda: XTRA(time_enc="position", pooling="aep", head="hazard"),
    "XTRA-binary": lambda: XTRA(time_enc="continuous", pooling="aep", head="binary"),
    "XTRA-CLS": lambda: XTRA(time_enc="continuous", pooling="cls", head="hazard"),
    "XTRA-softmax": lambda: XTRA(time_enc="continuous", pooling="aep_softmax", head="hazard"),
    "XTRA-L1-0.01": lambda: XTRA(l1=0.01),
    "XTRA-L1-0.05": lambda: XTRA(l1=0.05),
}


def load(name):
    return {k: v for k, v in np.load(f"{DATA}/{name}.npz").items()}


def main():
    os.makedirs(RUNS, exist_ok=True)
    tr, va, te, ex = load("train"), load("val"), load("test"), load("external")
    names = sys.argv[1:] or list(CONFIGS)
    for name in names:
        for seed in range(int(os.environ.get("SEEDS", 3))):
            tag = f"{name}_s{seed}"
            if os.path.exists(f"{RUNS}/{tag}.pt"):
                continue
            torch.manual_seed(seed)
            model = CONFIGS[name]()
            t0 = time.time()
            print(f"== {tag} ({n_params(model)} params)", flush=True)
            model, best = fit(model, tr, va, epochs=EPOCHS, seed=seed, log=lambda s: print(s, flush=True))
            r_te, z_te = predict(model, te)
            r_ex, z_ex = predict(model, ex)
            torch.save(model.state_dict(), f"{RUNS}/{tag}.pt")
            np.savez_compressed(f"{RUNS}/{tag}_pred.npz", test=r_te, external=r_ex, z_test=z_te, z_external=z_ex)
            with open(f"{RUNS}/{tag}.json", "w") as f:
                json.dump({"val_loss": best, "params": n_params(model), "seconds": time.time() - t0}, f)
            print(f"   done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
