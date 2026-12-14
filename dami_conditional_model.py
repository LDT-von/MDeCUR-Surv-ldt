"""Opt-in residual warmup and interpretable conditional hazard model for DAMI."""
import math

import torch
from torch import nn

from cancer_parity import discrete_nll
from dami_pathway_model import PathwaySurvival
from dami_conditional_evidence import apply_route


class ResidualWarmup(PathwaySurvival):
    """D with a centered expression score. The prediction path stays unchanged."""
    def pathway_scores(self, dense):
        # A patient-specific common translation and readout bias cancel.
        value = super().pathway_scores(dense)
        centered = value-value.mean(1, keepdim=True)
        # Scale a typically small contrast with a noise floor. The denominator
        # includes no other patient. An exactly flat map yields exactly zero.
        return centered/(.05**2 + centered.square().mean(1, keepdim=True)).sqrt()


@torch.no_grad()
def extract(net, inp, rows):
    net.eval()
    groups = []
    for ix in rows.split(20):
        f = net.model.encode_batch(*inp.batch(ix))
        groups.append((torch.stack((f["gp"][:, 0, 0], f["gr"][:, 0, 0]), 1).cpu(),
                       torch.stack((f["p"][:, 0], f["r"][:, 0]), 1).cpu(),
                       f["attention"][:, 0].cpu()))
    g, d, a = [torch.cat(part) for part in zip(*groups)]
    return (g, d), a


def channels(route):
    """Shared coordinates have a single tied coefficient. Innovations are separate."""
    x, w, sign = (route[k] for k in ("x", "weight", "sign"))
    if (x.ndim != 4 or x.shape != w.shape or x.size(1) != 2 or x.size(2) < 2
            or sign.shape != x[:, 0].shape or (sign.abs() != 1).any()
            or not torch.isfinite(x).all() or not torch.isfinite(w).all()
            or (w < 0).any() or (w > 1).any()):
        raise ValueError("Invalid route")
    u = w*x
    private = x-u
    shared = (u[:, 0] + sign*u[:, 1])/math.sqrt(2.)
    out = torch.stack((shared, private[:, 0], private[:, 1]), 1)
    # Give global and dense blocks comparable variance budgets under a unit
    # diagonal reference. No learned attention over the evaluation cohort.
    out[:, :, 0] /= math.sqrt(2*x.size(3))
    out[:, :, 1:] /= math.sqrt(2*x.size(3)*(x.size(2)-1))
    return out


class Hazard(nn.Module):
    """Additive proportional log-odds across four time bins; no synergy branch."""
    def __init__(self, shape, bins=4):
        super().__init__()
        self.intercept = nn.Parameter(torch.zeros(bins, dtype=torch.double))
        self.coef = nn.Parameter(torch.zeros(shape, dtype=torch.double))

    def forward(self, z):
        contributions = z*self.coef
        return self.intercept + contributions.sum((1, 2, 3))[:, None], contributions


def fit_head(route, y, c, order, bins=4):
    """Fit from the same zero initialization and the exact same minibatch schedule."""
    z = channels(route)
    head = Hazard(z.shape[1:], bins)
    opt = torch.optim.AdamW(head.parameters(), lr=.025, weight_decay=0.)
    history = []
    for epoch in order:
        if not torch.equal(torch.cat(epoch).sort().values, torch.arange(len(z))):
            raise ValueError("Head training must cover fit rows exactly once")
        total = 0.
        for ix in epoch:
            logits, _ = head(z[ix])
            loss = discrete_nll(logits, y[ix], c[ix], alpha=.5)
            objective = loss + .001*head.coef.square().sum()
            opt.zero_grad(set_to_none=True)
            objective.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 5., error_if_nonfinite=True)
            opt.step()
            total += float(loss.detach())*len(ix)/len(z)
        history.append(total)
    return head.eval(), history


def checkpoint(net, router, mode, head):
    return dict(format="conditional_dami_v1", backbone=net.checkpoint(),
                route=router, mode=mode, head=head.state_dict())


@torch.no_grad()
def predict(state, x, r, n):
    """Inference from a single reference batch. Returns exact additive explanations."""
    if state.get("format") != "conditional_dami_v1" or x.size(1) != 1 or r.size(1) != 1:
        raise ValueError("Use a conditional checkpoint with unaugmented reference views")
    net = PathwaySurvival.restore(state["backbone"], x.device)
    f = net.model.encode_batch(x, r, n)
    pair = (torch.stack((f["gp"][:, 0, 0], f["gr"][:, 0, 0]), 1),
            torch.stack((f["p"][:, 0], f["r"][:, 0]), 1))
    route = apply_route(state["route"], pair, state["mode"])
    feat = channels(route)
    head = Hazard(feat.shape[1:], net.model.bins)
    head.load_state_dict(state["head"])
    logits, terms = head(feat)
    return dict(logits=logits, terms=terms, intercept=head.intercept.detach(),
                share=route["weight"], evidence=route["score"])
