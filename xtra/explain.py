"""Per-event attributions for disease k from a trained model.

Methods
  aep        - XTRA's built-in Additive Evidence Pooling contributions (exact, no extra passes)
  attention  - AEP attention weights (XTRA) or last-layer [CLS] attention (CLS models)
  gradxinput - gradient x input embedding
  ig         - integrated gradients (zero-embedding baseline, 16 steps)
All attributions are returned at full sequence length (zeros on padding).
"""
from __future__ import annotations

import numpy as np
import torch

from .models import risk5
from .train import batch_of


def _target(model, z, k):
    # log-hazard evidence summed over time bins (hazard models) or the 5-year logit (binary)
    return z[:, k, :].sum(-1)


def attributions(model, d, rows, k, method, bs=64, ig_steps=16):
    model.eval()
    maxlen = d["tok"].shape[1]
    out = np.zeros((len(rows), maxlen), np.float32)
    order = np.argsort((~d["pad"][rows]).sum(1))
    for s in range(0, len(rows), bs):
        sel = order[s:s + bs]
        idx = rows[sel]
        b = batch_of(d, idx)
        L = b["tok"].shape[1]
        if method in ("aep", "attention"):
            with torch.no_grad():
                z, parts = model(b, return_parts=True)
            if method == "aep":
                a = parts["contrib"][:, :, k, :].sum(-1)
            elif model.pooling in ("aep", "aep_softmax"):
                a = parts["a"][:, :, k]
            else:  # CLS attention in the last layer, CLS row, token columns
                a = parts["attns"][-1][:, 0, 1:]
        else:
            emb = model.embed(b).detach()
            if method == "gradxinput":
                e = emb.clone().requires_grad_(True)
                z = model(b, emb=e)
                g, = torch.autograd.grad(_target(model, z, k).sum(), e)
                a = (g * emb).sum(-1)
            elif method == "ig":
                tot = torch.zeros_like(emb)
                for alpha in (np.arange(ig_steps) + 0.5) / ig_steps:
                    e = (emb * float(alpha)).requires_grad_(True)
                    z = model(b, emb=e)
                    g, = torch.autograd.grad(_target(model, z, k).sum(), e)
                    tot += g
                a = (emb * tot / ig_steps).sum(-1)
            else:
                raise ValueError(method)
        a = a.detach().masked_fill(b["pad"], 0.0).numpy()
        out[sel, -L:] = a
    return out


@torch.no_grad()
def deletion_effect(model, d, rows, k, attr, n_del=5, seed=0):
    """Remove the n_del events with the largest positive attribution and record the
    relative drop in predicted 5-year risk of disease k; compare with deleting
    n_del random events. Returns (mean drop top-k, mean drop random)."""
    rng = np.random.default_rng(seed)
    model.eval()
    drops_top, drops_rand = [], []
    bs = 64
    order = np.argsort((~d["pad"][rows]).sum(1))
    for s in range(0, len(rows), bs):
        sel = order[s:s + bs]
        idx = rows[sel]
        b = batch_of(d, idx)
        L = b["tok"].shape[1]
        base = risk5(model, model(b))[:, k]
        A = torch.as_tensor(attr[sel][:, -L:])
        pad = b["pad"]
        A = A.masked_fill(pad, -1e9)
        top = A.topk(min(n_del, L), 1).indices
        p_top = pad.clone()
        p_top.scatter_(1, top, True)
        # random deletion among real events
        p_rand = pad.clone()
        for r in range(len(idx)):
            real = np.nonzero(~pad[r].numpy())[0]
            pick = rng.choice(real, size=min(n_del, len(real)), replace=False)
            p_rand[r, pick] = True
        for pmask, store in ((p_top, drops_top), (p_rand, drops_rand)):
            # keep at least one event so the sequence is not empty
            empty = pmask.all(1)
            pmask[empty, -1] = False
            bb = dict(b)
            bb["pad"] = pmask
            new = risk5(model, model(bb))[:, k]
            store.append(((base - new) / base.clamp(min=1e-6)).numpy())
    return float(np.concatenate(drops_top).mean()), float(np.concatenate(drops_rand).mean())
