"""Read-only audit of the two original D endpoints. Export aggregates only."""

import csv

import numpy as np
import torch
from torch.nn import functional as F

from cancer_parity import dct_bin_edges, discrete_nll
from dami_conditional_metrics import patient_scores
from dami_conditional_stats import compare
from dami_pathway_model import PathwaySurvival


def load(path):
    # Only use checkpoints created by the local training job.
    return torch.load(path, weights_only=True, map_location="cpu")


def check_bins(inp, ref):
    """Independently check the locked split, boundary convention and labels."""
    with ref.open(encoding="utf-8-sig", newline="") as f:
        pool = {
            r["patient_id"].strip(): (float(r["time"]), int(float(r["event"])))
            for r in csv.DictReader(f)
            if r["split"].strip() == "train"
        }
    inner = set(inp.ids[inp.size :])
    train = [value for pid, value in pool.items() if pid not in inner]
    if len(train) != inp.size + 8 or len(inner) != len(inp.val):
        raise ValueError("Unexpected training or reserve count")
    edges = dct_bin_edges(*zip(*train), n_bins=4)
    if not np.array_equal(edges, np.array(inp.meta["bin_edges"], dtype=float)):
        raise ValueError("Reference bin boundaries do not match input plan")
    t, e = np.array([pool[pid] for pid in inp.ids]).T
    y = np.searchsorted(edges[1:-1], t, side="right")
    if (
        not np.array_equal(y, inp.y.numpy())
        or not np.array_equal(1 - e, inp.c.numpy())
        or not np.array_equal(t[inp.size :], inp.time)
        or not np.array_equal(e[inp.size :], inp.event)
    ):
        raise ValueError("Time, bin or censoring mismatch")
    # The original code computes boundaries before reserving the 8 donors.
    # Do not use the alternative assignment for fitting or evaluation.
    fit_edges = dct_bin_edges(t[: inp.size], e[: inp.size], n_bins=4)
    different = np.searchsorted(fit_edges[1:-1], t, side="right") != y
    return dict(
        train_for_edges=len(train),
        fit=inp.size,
        time_unit_from_protocol="months",
        thresholds=edges[1:-1].tolist(),
        fit_only_thresholds=fit_edges[1:-1].tolist(),
        changed_if_excluding_reserve=dict(
            fit=int(different[: inp.size].sum()), inner=int(different[inp.size :].sum())
        ),
    )


def loss_profile(logits, y, c):
    """Keep the legacy alpha=.5 metric; also calculate its unclipped log-space analogue."""
    if logits.device.type != "cpu" or y.shape != c.shape or y.shape != (len(logits),):
        raise ValueError("Expected aligned CPU data and one time bin per patient")
    scored = discrete_nll(logits, y, c, alpha=0.5, reduction="none").double()
    event = c == 0
    steps = torch.arange(logits.shape[1])[None, :]
    before = steps < y[:, None]
    at = steps == y[:, None]
    hazard = logits.sigmoid()
    # Independent risk-set construction, with the original 1e-7 probability floors.
    survival = torch.where(before | (at & ~event[:, None]), 1 - hazard, 1.0).prod(1)
    hit = torch.where(at, hazard, 0.0).sum(1)
    exposure = -survival.double().clamp_min(1e-7).log()
    hit_cost = -hit.double().clamp_min(1e-7).log()
    manual = torch.where(event, exposure + hit_cost, 0.5 * exposure)
    torch.testing.assert_close(manual, scored, rtol=2e-6, atol=2e-6)
    stable = (F.softplus(logits.double()) * (before | (at & ~event[:, None]))).sum(1)
    stable = torch.where(event, stable + (F.softplus(-logits.double()) * at).sum(1), 0.5 * stable)
    n = len(scored)
    if n < 1:
        raise ValueError("Expected a nonempty split")
    tail = scored.sort(descending=True).values

    def group(mask):
        rows = scored[mask]
        return dict(
            count=len(rows),
            mean=float(rows.mean()) if len(rows) else None,
            contribution=float(rows.sum() / n),
        )

    return dict(
        n=n,
        weighted_nll=float(scored.mean()),
        max_formula_error=float((manual - scored).abs().max()),
        logspace_nll=float(stable.mean()),
        floored_rows=int(((survival < 1e-7) | (event & (hit < 1e-7))).sum()),
        event=group(event),
        censored=group(~event),
        event_survive_before=float(exposure[event].sum() / n),
        event_hit=float(hit_cost[event].sum() / n),
        by_bin=[
            dict(bin=j, event=group(event & (y == j)), censored=group(~event & (y == j)))
            for j in range(logits.shape[1])
        ],
        loss_share_top5=float(tail[:5].sum() / tail.sum()) if tail.sum() else None,
        loss_share_top1=float(tail[0] / tail.sum()) if tail.sum() else None,
        mean_without_top5=float(tail[5:].mean()) if n > 5 else None,
        absolute_logit_p95=float(torch.quantile(logits.double().abs(), 0.95)),
        extreme_hazard_fraction=float(((hazard < 0.01) | (hazard > 0.99)).double().mean()),
        # Diagnostic only, no temperature fitting or use for model selection.
        nll_if_logits_halved=float(discrete_nll(logits * 0.5, y, c, alpha=0.5)),
    )


@torch.no_grad()
def infer(net, inp, rows):
    net.eval()
    return torch.cat([net(*inp.batch(ix))["logits"].cpu() for ix in rows.split(20)])


def as_arrays(values):
    return {name: tuple(np.asarray(v)[None, :] for v in pair) for name, pair in values.items()}


def loss_change(first, second, event):
    """How much of the worsening is concentrated in a few cases? No patient output."""
    difference = second.astype(np.float64) - first
    increases = np.maximum(difference, 0.0)
    mass = increases.sum()
    return dict(
        mean_increase=float(difference.mean()),
        worsened=int((difference > 0).sum()),
        event_contribution=float(difference[event].sum() / len(event)),
        censored_contribution=float(difference[~event].sum() / len(event)),
        top5_fraction_of_increases=float(np.sort(increases)[-5:].sum() / mass) if mass else None,
    )


def archive_audit(inp, folder, ref, expected):
    """No model fitting, no validation-driven decisions. Use old cached metrics as anchor."""
    cached = load(folder / "completed.pt")["scores"]["original_D"]
    scores = {"archived": cached}
    profiles = {}
    for stage, filename in (("stage1", "stage1.pt"), ("stage2", "original_stage2.pt")):
        state = load(folder / filename)
        if state["variant"] != "D" or state["model_kwargs"] != inp.kw:
            raise ValueError("Wrong original D backbone or feature mapping")
        net = PathwaySurvival.restore(state, inp.device)
        profiles[stage] = {}
        for split, ix in (("fit", inp.fit), ("inner", inp.val)):
            logits = infer(net, inp, ix)
            profiles[stage][split] = loss_profile(logits, inp.y[ix], inp.c[ix])
            if split == "inner":
                scores[stage] = patient_scores(inp, logits)
    stats = compare(as_arrays(scores), inp.time, inp.event)
    for k in ("c_index", "nll"):
        if abs(stats["arms"]["archived"][k] - expected[k]) > 1e-6:
            raise ValueError("Archived cache does not reproduce the reported " + k)
    # Near thresholds CPU and CUDA hard routing can differ. Report mismatch,
    # never substitute replayed scores for the archived result.
    error = {
        k: float(np.max(np.abs(t.numpy() - a)))
        for k, t, a in zip(("risk", "nll"), cached, scores["stage2"], strict=True)
    }
    return dict(
        binning=check_bins(inp, ref),
        endpoints=profiles,
        scores=stats["arms"],
        max_abs_replay_error=error,
        replay_matches=max(error.values()) <= 1e-4,
        stage2_vs_stage1=stats["comparisons"][-1],
        inner_loss_change=loss_change(scores["stage1"][1], scores["stage2"][1], inp.event),
        replay_device=str(inp.device),
        interpretation="All stage diagnostics use replayed logits. "
        "NLL weights censored observations by 0.5.",
    )
