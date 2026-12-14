"""Frozen attention-read interventions on the reference pathology view.

Only the attention that pools patch tokens into 29 pathway vectors is changed.
patch_encoder, fusion, pathway_queries, query_residual, dense_path, the RNA side
and every trained weight stay exactly as saved. No weight is updated.
"""
import math

import torch

SCHEMES = ("A", "B2", "B4", "B8", "B16", "FC20", "FC10", "FC05", "I", "J")
GAINS = {"A": 1, "B2": 2, "B4": 4, "B8": 8, "B16": 16}
COSINE = {"FC20": 0.20, "FC10": 0.10, "FC05": 0.05}


def normalize(x, eps=1e-12):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)


def _masked_softmax(scores, valid):
    return scores.masked_fill(~valid[:, None, :], -torch.inf).softmax(2)


def logits_of(tokens, queries, scheme):
    """Return [B,K,N] logits (valid positions only meaningful) for one scheme."""
    h = tokens.size(-1)
    if scheme in GAINS:
        return GAINS[scheme] * (queries @ tokens.transpose(-1, -2)) / (math.sqrt(h) * 0.2)
    if scheme in COSINE:
        return (normalize(queries) @ normalize(tokens).transpose(-1, -2)) / COSINE[scheme]
    raise ValueError(scheme)


def attention_of(tokens, queries, valid, scheme, random_queries=None):
    """Return normalized attention [B,K,N] over valid patches for a scheme."""
    if scheme == "I":
        w = valid[:, None, :].expand(-1, queries.size(1), -1).to(tokens.dtype)
        return w / w.sum(-1, keepdim=True)
    q = random_queries if scheme == "J" else queries
    if q is None:
        raise ValueError("J needs random queries")
    return _masked_softmax(logits_of(tokens, q, "A" if scheme == "J" else scheme), valid)


def project(tokens, attention, dense_path):
    """Pooled [B,K,H] tokens then [B,K,D] projections."""
    pooled = torch.einsum("bkn,bnh->bkh", attention, tokens)
    return pooled, dense_path(pooled)


def random_queries(base_queries, generator, mode="rotation"):
    """Same-norm random query directions (mode 'rotation' keeps relative geometry)."""
    h = base_queries.size(-1)
    if mode == "rotation":
        g = torch.randn(h, h, generator=generator, dtype=base_queries.dtype)
        q, _ = torch.linalg.qr(g)
        return base_queries @ q
    d = torch.randn(base_queries.shape, generator=generator, dtype=base_queries.dtype)
    return d * (base_queries.norm(dim=-1, keepdim=True) / d.norm(dim=-1, keepdim=True).clamp_min(1e-12))


def match_temperature(tokens, queries, valid, target_effective, lo=1e-3, hi=1e3, iters=60):
    """Temperature for a random query whose effective patch fraction matches target.

    Uses fit patients only, which carry no expression target or survival label.
    """
    base = normalize(queries) @ normalize(tokens).transpose(-1, -2)   # [B,K,N]
    best, best_err = 1.0, math.inf
    for _ in range(iters):
        mid = math.sqrt(lo * hi)
        a = _masked_softmax(base / mid, valid)
        eff = float((a.square().sum(-1).reciprocal()
                     / valid.sum(-1)[:, None]).mean())
        err = abs(eff - target_effective)
        if err < best_err:
            best, best_err = mid, err
        if eff > target_effective:      # too flat -> lower temperature
            hi = mid
        else:
            lo = mid
        if best_err < 1e-3:
            break
    return best


def matched_random(tokens, queries, valid, target_effective, generator):
    rq = random_queries(queries, generator)
    temp = match_temperature(tokens, rq, valid, target_effective)
    logits = (normalize(rq) @ normalize(tokens).transpose(-1, -2)) / temp
    return _masked_softmax(logits, valid), temp, rq
