"""Training utilities for the neural models."""
from __future__ import annotations

import copy
import time

import numpy as np
import torch

from .dataset import to_bins
from .models import binary_nll, hazard_nll, risk5

INPUT_KEYS = ["tok", "typ", "age", "dt", "pad"]


def batch_of(d, idx, device="cpu"):
    """Inputs for the given rows, trimmed to the longest history in the batch
    (histories are left-padded, so the last columns hold the events)."""
    lens = (~d["pad"][idx]).sum(1)
    L = max(int(lens.max()), 1)
    b = {k: torch.as_tensor(d[k][idx][:, -L:], device=device) for k in INPUT_KEYS}
    return b


def bucketed(perm, lens, bs, rng, chunk=50):
    """Shuffle, then sort by length within chunks so batches have similar lengths."""
    batches = []
    for c in range(0, len(perm), bs * chunk):
        part = perm[c:c + bs * chunk]
        part = part[np.argsort(lens[part], kind="stable")]
        batches += [part[s:s + bs] for s in range(0, len(part), bs)]
    order = rng.permutation(len(batches))
    return [batches[i] for i in order]


def label_tensors(d):
    bins, ev = to_bins(d["time"], d["event"])
    return (torch.as_tensor(bins), torch.as_tensor(ev.astype(np.int64)),
            torch.as_tensor(d["mask"].astype(np.int64)),
            torch.as_tensor(d["time"]), torch.as_tensor(d["event"].astype(np.int64)))


def loss_fn(model, z, lab, idx, train=False):
    bins, ev, mask, time_, event = lab
    if model.head == "binary":
        loss = binary_nll(z, time_[idx], event[idx], mask[idx])
    else:
        loss = hazard_nll(z, bins[idx], ev[idx], mask[idx])
    if train and getattr(model, "l1", 0) and hasattr(model, "_l1"):
        loss = loss + model.l1 * model._l1          # sparse evidence (AEP only)
    return loss


def fit(model, tr, va, epochs=12, bs=64, lr=1e-3, wd=1e-4, seed=0, patience=3, log=print):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * ((len(tr["tok"]) + bs - 1) // bs))
    lab_tr, lab_va = label_tensors(tr), label_tensors(va)
    tr_lens = (~tr["pad"]).sum(1)
    best, best_state, bad = 1e9, None, 0
    for ep in range(epochs):
        t0 = time.time()
        model.train()
        perm = rng.permutation(len(tr["tok"]))
        tot = 0.0
        for idx in bucketed(perm, tr_lens, bs, rng):
            z = model(batch_of(tr, idx))
            loss = loss_fn(model, z, lab_tr, torch.as_tensor(idx), train=True)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
        vl = evaluate_loss(model, va, lab_va, bs=256)
        log(f"  epoch {ep + 1} train {tot / len(perm):.4f} val {vl:.4f} ({time.time() - t0:.0f}s)")
        if vl < best - 1e-4:
            best, best_state, bad = vl, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, best


@torch.no_grad()
def evaluate_loss(model, d, lab, bs=256):
    model.eval()
    tot, n = 0.0, len(d["tok"])
    order = np.argsort((~d["pad"]).sum(1))
    for s in range(0, n, bs):
        idx = order[s:s + bs]
        z = model(batch_of(d, idx))
        tot += loss_fn(model, z, lab, torch.as_tensor(idx)).item() * len(idx)
    return tot / n


@torch.no_grad()
def predict(model, d, bs=256):
    """5-year risks (N,4) and full hazard logits."""
    model.eval()
    n = len(d["tok"])
    order = np.argsort((~d["pad"]).sum(1))
    out, zs = None, None
    for s in range(0, n, bs):
        idx = order[s:s + bs]
        z = model(batch_of(d, idx))
        r = risk5(model, z).numpy()
        if out is None:
            out = np.zeros((n,) + r.shape[1:], np.float32)
            zs = np.zeros((n,) + tuple(z.shape[1:]), np.float32)
        out[idx], zs[idx] = r, z.numpy()
    return out, zs
