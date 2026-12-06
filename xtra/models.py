"""Models.

XTRA  - eXplainable Time-aware tRAjectory transformer (proposed):
        token + type + continuous-time embeddings -> transformer encoder ->
        Additive Evidence Pooling (AEP) -> cause-specific discrete-time hazards
        for CKD, HF, stroke and death (competing risk).
        AEP makes every hazard logit an exact sum of an age baseline and
        per-event contributions:
            z[k,t] = b[k,t] + f_k(age at landmark)[t] + sum_i g[i,k] * v[i,k,t]
        with an independent sigmoid gate g (not a softmax, so contributions are
        evidence, not shares of attention) and an L1 sparsity penalty on the
        contributions, so uninformative events receive ~zero credit. The
        explanation is part of the forward pass, not computed afterwards.

Variants (for ablation and baselines) are selected with constructor flags:
  time_enc = "continuous" | "position"      (position = learned index embedding + age bucket, BEHRT-style)
  pooling  = "aep" | "cls"                   (cls = [CLS] token, standard)
  head     = "hazard" | "binary"             (binary = one 5-year logit per disease)
GRUModel - recurrent baseline with the same embeddings and hazard head.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dataset import NBINS
from .synth import TOK, VOCAB

K = 4  # CKD, HF, STROKE, DEATH


class TimeEncoding(nn.Module):
    """Time2Vec-style encoding of a continuous scalar (age in years or log months
    before landmark): one linear and (d-1) periodic components."""

    def __init__(self, d):
        super().__init__()
        self.lin = nn.Linear(1, 1)
        self.per = nn.Linear(1, d - 1)

    def forward(self, x):
        x = x.unsqueeze(-1)
        return torch.cat([self.lin(x), torch.sin(self.per(x))], -1)


class EncoderLayer(nn.Module):
    """Pre-norm transformer layer that also returns attention weights."""

    def __init__(self, d, h, ff, drop):
        super().__init__()
        self.attn = nn.MultiheadAttention(d, h, dropout=drop, batch_first=True)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Dropout(drop), nn.Linear(ff, d))
        self.drop = nn.Dropout(drop)

    def forward(self, x, pad):
        y = self.n1(x)
        y, w = self.attn(y, y, y, key_padding_mask=pad, need_weights=True, average_attn_weights=True)
        x = x + self.drop(y)
        x = x + self.drop(self.ff(self.n2(x)))
        return x, w


class Embed(nn.Module):
    def __init__(self, d, time_enc="continuous", maxlen=256):
        super().__init__()
        self.time_enc = time_enc
        self.tok = nn.Embedding(len(VOCAB), d, padding_idx=0)
        self.typ = nn.Embedding(5, d)
        if time_enc == "continuous":
            self.age_enc = TimeEncoding(d)
            self.dt_enc = TimeEncoding(d)
        else:
            self.pos = nn.Embedding(maxlen + 1, d)
            self.age_emb = nn.Embedding(120, d)   # BEHRT uses an age-in-years embedding

    def forward(self, b):
        e = self.tok(b["tok"]) + self.typ(b["typ"])
        if self.time_enc == "continuous":
            e = e + self.age_enc((b["age"] - 60.0) / 10.0) + self.dt_enc(torch.log1p(b["dt"]))
        else:
            L = b["tok"].shape[1]
            idx = torch.arange(L, device=e.device).unsqueeze(0).expand_as(b["tok"])
            e = e + self.pos(idx) + self.age_emb(b["age"].long().clamp(0, 119))
        return e


class XTRA(nn.Module):
    def __init__(self, d=64, heads=4, layers=2, ff=128, drop=0.1,
                 time_enc="continuous", pooling="aep", head="hazard", maxlen=256, l1=0.0, decay=False):
        super().__init__()
        self.l1, self.decay = l1, decay
        self.pooling, self.head = pooling, head
        self.T = NBINS if head == "hazard" else 1
        self.embed = Embed(d, time_enc, maxlen)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.layers = nn.ModuleList([EncoderLayer(d, heads, ff, drop) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        if pooling in ("aep", "aep_softmax"):
            self.score = nn.Linear(d, K)               # gate: does this event count, per outcome
            nn.init.constant_(self.score.bias, -2.0)   # start with most gates nearly closed
            self.evid = nn.Linear(d, K * self.T)       # signed evidence per outcome and time bin
            self.age_base = nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, K * self.T))
            if decay:
                # learned evidence window per code and outcome:
                # kappa = sigmoid(alpha - softplus(beta) * log(1 + months before landmark))
                self.dec_a = nn.Embedding(len(VOCAB), K)
                self.dec_b = nn.Embedding(len(VOCAB), K)
                nn.init.constant_(self.dec_a.weight, 3.0)
                nn.init.constant_(self.dec_b.weight, -2.0)
        else:
            self.out = nn.Linear(d, K * self.T)
        self.bias = nn.Parameter(torch.full((K, self.T), -3.0))

    def encode(self, b, emb=None):
        e = self.embed(b) if emb is None else emb
        pad = b["pad"]
        if self.pooling == "cls":
            B = e.shape[0]
            e = torch.cat([self.cls.expand(B, -1, -1), e], 1)
            pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=pad.device), pad], 1)
        attns = []
        x = e
        for lyr in self.layers:
            x, w = lyr(x, pad)
            attns.append(w)
        return self.norm(x), pad, attns

    def forward(self, b, emb=None, return_parts=False):
        h, pad, attns = self.encode(b, emb)
        B, L, _ = h.shape
        if self.pooling in ("aep", "aep_softmax"):
            if self.pooling == "aep":
                a = torch.sigmoid(self.score(h)).masked_fill(pad.unsqueeze(-1), 0.0)  # B,L,K gates
            else:  # ablation: softmax weights over events (a weighted average, not a sum)
                a = torch.softmax(self.score(h).masked_fill(pad.unsqueeze(-1), -1e9), 1)
            if self.decay:
                a = a * self.kappa(b["tok"], b["dt"])
            v = self.evid(h).view(B, L, K, self.T)                               # B,L,K,T
            contrib = a.unsqueeze(-1) * v                                        # B,L,K,T
            age_l = (b["age"][:, -1] + b["dt"][:, -1] / 12.0 - 60.0) / 10.0      # age at landmark
            base = self.age_base(age_l.unsqueeze(-1)).view(B, K, self.T)
            z = self.bias.unsqueeze(0) + base + contrib.sum(1)                   # B,K,T
            self._l1 = contrib.sum(-1).abs().sum(1).mean()                       # sparsity term
            if return_parts:
                return z, dict(a=a, v=v, contrib=contrib, base=base, attns=attns)
            return z
        z = self.bias.unsqueeze(0) + self.out(h[:, 0]).view(B, K, self.T)
        if return_parts:
            return z, dict(attns=attns)
        return z


    def kappa(self, tok, dt):
        """Evidence decay in (0,1) for each event and outcome: B,L,K."""
        return torch.sigmoid(self.dec_a(tok) - F.softplus(self.dec_b(tok)) * torch.log1p(dt).unsqueeze(-1))

    def half_life(self, token, k):
        """Months after which an event of this code keeps half its weight for outcome k."""
        a = self.dec_a.weight[token, k].item()
        b = F.softplus(self.dec_b.weight[token, k]).item()
        return float(math.expm1(a / b)) if b > 0 else float("inf")


class GRUModel(nn.Module):
    def __init__(self, d=64, drop=0.1):
        super().__init__()
        self.head, self.T, self.pooling = "hazard", NBINS, "last"
        self.embed = Embed(d, "continuous")
        self.gru = nn.GRU(d, d, num_layers=2, batch_first=True, dropout=drop)
        self.out = nn.Linear(d, K * NBINS)
        self.bias = nn.Parameter(torch.full((K, NBINS), -3.0))

    def forward(self, b, emb=None, return_parts=False):
        e = self.embed(b) if emb is None else emb
        e = e.masked_fill(b["pad"].unsqueeze(-1), 0.0)   # left padding -> zeros before the history
        h, _ = self.gru(e)
        z = self.bias.unsqueeze(0) + self.out(h[:, -1]).view(-1, K, NBINS)
        return (z, {}) if return_parts else z


# ----------------------------------------------------------------------------
# Losses and risk summaries
# ----------------------------------------------------------------------------

def hazard_nll(z, bins, ev, mask):
    """Discrete-time cause-specific hazard likelihood.
    z: B,K,T logits; bins: B,K bin index (T = survived all bins); ev: B,K; mask: B,K."""
    B, Kk, T = z.shape
    t_idx = torch.arange(T, device=z.device).view(1, 1, T)
    logS = F.logsigmoid(-z)       # log(1-h)
    logH = F.logsigmoid(z)        # log h
    before = (t_idx < bins.unsqueeze(-1)).float()
    at = (t_idx == bins.unsqueeze(-1)).float() * ev.unsqueeze(-1).float()
    ll = (before * logS).sum(-1) + (at * logH).sum(-1)
    m = mask.float()
    return -(ll * m).sum() / m.sum().clamp(min=1)


def binary_nll(z, time, ev, mask, horizon=60):
    """5-year binary label; patients censored before 5 years without event are excluded."""
    y = ((ev == 1) & (time < horizon)).float()
    known = ((time >= horizon) | (ev == 1) | (y == 1)).float()
    # death before 5y without disease counts as a known non-case for diseases
    known[:, :3] = torch.maximum(known[:, :3], ((ev[:, 3:4] == 1) & (time[:, 3:4] < horizon)).float())
    m = mask.float() * known
    l = F.binary_cross_entropy_with_logits(z[..., 0], y, reduction="none")
    return (l * m).sum() / m.sum().clamp(min=1)


def cif(z):
    """Cumulative incidence of each disease (k<3) with death as competing risk,
    and cumulative incidence of death. z: B,K,T -> B,K,T."""
    h = torch.sigmoid(z)
    hd = h[:, 3]
    out = []
    for k in range(3):
        hk = h[:, k]
        surv = torch.cumprod(torch.cat([torch.ones_like(hk[:, :1]), ((1 - hk) * (1 - hd))[:, :-1]], 1), 1)
        out.append(torch.cumsum(surv * hk, 1))
    sd = torch.cumprod(torch.cat([torch.ones_like(hd[:, :1]), (1 - hd)[:, :-1]], 1), 1)
    out.append(torch.cumsum(sd * hd, 1))
    return torch.stack(out, 1)


def risk5(model, z):
    """Predicted 5-year risk per outcome (B,K)."""
    if model.head == "binary":
        return torch.sigmoid(z[..., 0])
    return cif(z)[..., -1]


def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
