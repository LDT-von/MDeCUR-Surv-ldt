"""Known-state survival challenge on simulated embeddings only.

Run with python -X utf8 -B synthetic_conditional_survival.py.
Each seed generates a new cohort. Arms are paired only within a cohort
and outcome scenario. No encoder, patient files or model outputs define truth.
"""
import argparse
import math

import torch

from cancer_parity import discrete_nll
from dami_conditional_evidence import apply_route, crossfit
from dami_conditional_model import channels, fit_head
from dami_conditional_stats import compare


SEEDS = (3, 17, 42)
FIT, EVAL, K = 236, 512, 29
EPOCHS, BATCHES = 5, 12


def simulate(seed):
    rng = torch.Generator().manual_seed(seed)
    n = FIT + EVAL
    # Independent state per subject and token. Axis 0 exposes the state
    # on each side. Axis 1 has identical N(0,1) marginals in both states.
    state = torch.rand(n, K+1, generator=rng) < .5
    x = torch.randn(n, 2, K+1, 8, generator=rng, dtype=torch.double)
    x[:, :, :, 0] = (2*state.long()-1)[:, None]
    rho = .98 * state.double()
    a, b = x[:, 0, :, 1], x[:, 1, :, 1]
    b.copy_(rho*a + (1-rho.square()).sqrt()*b)
    # The same quantity is harmful when shared and protective when private.
    # Fixed alternating local effects and a global effect each supply half
    # the population variance. All other axes are irrelevant to prognosis.
    effect = (2*state.long()-1)*(a+b)/(2+2*rho).sqrt()
    signs = 1 - 2*(torch.arange(K) % 2)
    risk = (effect[:, 0] + (effect[:, 1:]*signs).sum(1)/math.sqrt(K))/math.sqrt(2)
    noise = torch.randn(n, generator=rng, dtype=torch.double)
    outcomes = {}
    for name, eta in (("role", risk), ("null", noise)):
        hazard = torch.sigmoid(torch.tensor([-2., -1.5, -1., -.5]) + 1.5*eta[:, None])
        hits = torch.rand(n, 4, generator=rng) < hazard
        event = hits.any(1)
        # Administrative censoring at the end of bin 3.
        y = torch.where(event, hits.long().argmax(1), 3)
        outcomes[name] = (y, (~event).double())
    return (x[:, :, 0], x[:, :, 1:]), state, outcomes


def oracle(route, state):
    # Same normalized features and head as the fitted arms, known roles.
    w = torch.zeros_like(route["weight"])
    w[..., 0] = 1.
    w[..., 1] = state[:, None]
    return dict(route, weight=w, sign=torch.ones_like(route["sign"]))


def run(seed, hidden=False):
    pair, state, outcomes = simulate(seed)
    if hidden:
        # Keep the exact same target, cohort, noise and conditional correlation.
        # Without the marker, neither marginal observation identifies state.
        for x in pair:
            x[..., 0] = 0.
    train, models = crossfit(tuple(v[:FIT] for v in pair))
    held = {m: apply_route(model, tuple(v[FIT:] for v in pair), m)
            for m, model in models.items()}
    for routes, truth in ((train, state[:FIT]), (held, state[FIT:])):
        routes["oracle"] = oracle(routes["adaptive"], truth)
    rng = torch.Generator().manual_seed(137)
    order = [torch.randperm(FIT, generator=rng).tensor_split(BATCHES) for _ in range(EPOCHS)]
    # Average both modalities first. Gaps refer only to the simulated axis.
    weights = held["adaptive"]["weight"][..., 1].mean(1)
    for scale, ix in (("global", 0), ("dense", slice(1, None))):
        w, shared = weights[:, ix], state[FIT:, ix]
        print(f"seed={seed} {scale} w_shared={w[shared].mean():.5f} "
              f"w_private={w[~shared].mean():.5f}")
    for scenario, (y, c) in outcomes.items():
        arms = {}
        for m in train:
            head, _ = fit_head(train[m], y[:FIT], c[:FIT], order)
            with torch.no_grad():
                logits, _ = head(channels(held[m]))
                risk = -(1-logits.sigmoid()).cumprod(1).sum(1)
                loss = discrete_nll(logits, y[FIT:], c[FIT:], alpha=.5, reduction="none")
                arms[m] = (risk[None], loss[None])
        # Only point estimates are printed. Never pool distinct seed cohorts.
        report = compare(arms, y[FIT:], 1-c[FIT:], draws=1)
        for m, row in report["arms"].items():
            print(f"{seed:2d} {scenario} {m:8s} C={row['c_index']:.5f} "
                  f"NLL(alpha=.5)={row['nll']:.5f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hidden", action="store_true", help="Remove the observable state marker")
    args = parser.parse_args()
    torch.set_num_threads(1)
    for seed in SEEDS:
        run(seed, args.hidden)
