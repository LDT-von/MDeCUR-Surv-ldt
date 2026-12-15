"""One DAMI-Surv training policy. No model variants or outer-fold selection."""

from copy import deepcopy
from dataclasses import dataclass
import json
import math
from time import perf_counter

import torch
from torch.nn import functional as F
from sksurv.metrics import concordance_index_censored

from cancer_parity import dct_risk, discrete_nll, discrete_survival
from cancer_parity_bag import patient_batches
from dami_unified import UnifiedSurv, COMPONENTS
from dami_unified_predict import load_model, risk_attribution


@dataclass(frozen=True)
class Recipe:
    seed: int = 3
    patches: int = 512
    batch: int = 20
    warmup: int = 2
    epochs: int = 20
    patience: int = 5
    warm_lr: float = 5e-4
    lr: float = 3e-4
    decay: float = 5e-4
    rank_weight: float = 0.2
    shrink_weight: float = 0.1
    stop_nll_weight: float = 0.05


def save(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    if path.suffix == ".json":
        tmp.write_text(
            json.dumps(obj, allow_nan=False, ensure_ascii=False, indent=2), encoding="utf8"
        )
    else:
        torch.save(obj, tmp)
    tmp.replace(path)


def hazard_prior(y, c):
    """Smoothed hazard of a constant predictor for each bin under the weighted loss."""
    steps = torch.arange(4, device=y.device)[None, :]
    at_risk = steps <= y[:, None]
    exposure = (at_risk * (1 - 0.5 * c[:, None])).sum(0)
    hits = ((steps == y[:, None]) & (c[:, None] == 0)).sum(0)
    return (hits + 0.5) / (exposure + 1.0)


def survival_loss(logits, y, c, times, prior):
    """Clipping-free training analogue of alpha=.5 NLL and a smooth Harrell surrogate."""
    steps = torch.arange(4, device=logits.device)[None, :]
    event = c == 0
    hit = (y[:, None] == steps) & event[:, None]
    survived = (steps < y[:, None]) | ((steps == y[:, None]) & ~event[:, None])
    cost = F.softplus(-logits) * hit + F.softplus(logits) * survived
    nll = (cost.sum(1) * (1 - 0.5 * c)).mean()
    # Negative area under the predicted four-step survival curve. Use true
    # times rather than discretized labels. An event precedes a tied censor.
    surv = torch.ones_like(logits[:, 0])
    risk = torch.zeros_like(surv)
    for z in logits.unbind(1):
        surv = surv * torch.sigmoid(-z)
        risk = risk - surv
    earlier = times[:, None] < times[None, :]
    tied = (times[:, None] == times[None, :]) & ~event[None, :]
    pairs = event[:, None] & (earlier | tied)
    count = pairs.sum()
    rank = (F.softplus(risk[None, :] - risk[:, None]) * pairs).sum() / count.clamp_min(1)
    # KL(Bernoulli(fit prior) || Bernoulli(predicted hazard)) is finite for
    # extreme logits and penalizes overconfidence in either direction.
    entropy = -(prior * prior.log() + (1 - prior) * torch.log1p(-prior))
    shrink = (F.softplus(logits) - prior * logits - entropy).mean()
    return nll, rank, shrink, count


def train_epoch(net, inp, opt, recipe, epoch, prior):
    net.train()
    device = torch.device(inp.device)
    rng = torch.Generator().manual_seed(recipe.seed * 10000 + epoch)
    batches = patient_batches(
        inp.fit[torch.randperm(len(inp.fit), generator=rng)], recipe.batch, 17
    )
    sums = {}
    support = {}
    total_pairs = 0
    for ix in batches:
        opt.zero_grad(set_to_none=True)
        out = net(*inp.batch(ix, seed=recipe.seed * 1000 + epoch))
        y, c, t = (v[ix].to(device) for v in (inp.y, inp.c, inp.all_time))
        nll, rank, shrink, n = survival_loss(out["logits"], y, c, t, prior)
        loss = (
            nll
            + recipe.rank_weight * rank
            + recipe.shrink_weight * shrink
            + out["aux"]
            + out["reg"]
        )
        if not torch.isfinite(loss) or len(out["terms"]) != 8:
            raise FloatingPointError("Nonfinite loss or incomplete dual-view terms")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0, error_if_nonfinite=True)
        opt.step()
        total_pairs += int(n)
        metrics = dict(
            loss=loss,
            nll=nll,
            rank=rank,
            shrink=shrink,
            aux=out["aux"],
            reg=out["reg"],
            grad_norm=norm,
            **out["terms"],
        )
        for k, v in metrics.items():
            sums[k] = sums.get(k, 0.0) + float(v.detach()) * len(ix) / len(inp.fit)
        for k, v in out["support"].items():
            support[k] = support.get(k, 0) + int(v)
        del out, loss, metrics
    return dict(
        sums, steps=len(batches), comparable_pairs=total_pairs, valid_correlation_cells=support
    )


@torch.no_grad()
def evaluate(net, inp, rows, *, details=False):
    """Score a fixed set of patients; no per-patient values leave this function."""
    net.eval()
    logits, parts, token_terms = [], [], []
    gates = [[], []]
    for ix in rows.split(20):
        out = net(*inp.batch(ix), explain=details)
        logits.append(out["logits"].cpu())
        if details:
            parts.append(out["components"].cpu())
            token_terms.append(out["token_terms"].cpu())
            for target, values in zip(gates, out["gates"], strict=True):
                target.append(values.cpu())
    z = torch.cat(logits)
    nll = float(discrete_nll(z, inp.y[rows], inp.c[rows], alpha=0.5))
    risk = dct_risk(discrete_survival(z).numpy())
    score = concordance_index_censored(
        inp.all_event[rows].numpy().astype(bool), inp.all_time[rows].numpy(), risk, tied_tol=1e-8
    )[0]
    if not (math.isfinite(nll) and math.isfinite(score)):
        raise ValueError("Undefined survival score")
    result = dict(
        patients=len(z), events=int(inp.all_event[rows].sum()), c_index=float(score), nll=nll
    )
    if details:
        contrib = torch.cat(parts)
        torch.testing.assert_close(contrib.sum(1), z, atol=1e-5, rtol=1e-5)
        result["mean_absolute_logit_by_bin"] = dict(
            zip(COMPONENTS, contrib.abs().mean(0).tolist(), strict=True)
        )
        base, terms = risk_attribution(z, net.common_head.bias.cpu(), torch.cat(token_terms))
        torch.testing.assert_close(
            base + terms.sum((1, 2)), torch.as_tensor(risk), rtol=1e-5, atol=1e-5
        )
        result["mean_absolute_risk_contribution"] = dict(
            zip(("shared", *COMPONENTS[1:]), terms.sum(1).abs().mean(0).tolist(), strict=True)
        )
        result["pathway_mean_absolute_risk"] = [
            dict(pathway=p, mean_absolute_risk=float(v))
            for p, v in zip(inp.pathways, terms[:, 1:].sum(2).abs().mean(0), strict=True)
        ]
        hazard = z.sigmoid()
        result["extreme_hazard_fraction"] = float(
            ((hazard < 0.01) | (hazard > 0.99)).float().mean()
        )
        result["sharing"] = {}
        for scale, group, gate in zip(("global", "dense"), gates, net.gates, strict=True):
            g = torch.cat(group).float()
            result["sharing"][scale] = dict(
                changed_from_prior=(g.bool() != (gate.prior.cpu() > 0))
                .float()
                .mean((0, 2, 3))
                .tolist(),
                mean_per_side=g.mean((0, 2, 3)).tolist(),
                mean_patient_sd=g.std(0, correction=0).mean((1, 2)).tolist(),
                absolute_difference=float((g[:, 0] - g[:, 1]).abs().mean()),
                mean_per_side_token=g.mean((0, 3)).tolist(),
            )
    return result


def optimizer(net, lr, recipe):
    return torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=recipe.decay, foreach=False)


def train_fold(inp, dest, plan_sha256, recipe=Recipe()):
    """Two warmup epochs, then fit-only routing calibration and internal early stopping."""
    device = torch.device(inp.device)
    cuda = device.type == "cuda"
    torch.manual_seed(recipe.seed)
    net = UnifiedSurv(**inp.kw).to(device)
    prior = hazard_prior(inp.y[inp.fit], inp.c[inp.fit]).to(device)
    opt = optimizer(net, recipe.warm_lr, recipe)
    path = dest / "resume.pt"
    history, best, stale = [], None, 0
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["key"] != plan_sha256:
            raise ValueError("Attempted to resume a different training plan")
        net.load_state_dict(state["model"], strict=True)
        opt.load_state_dict(state["optimizer"])
        history, best, stale = state["history"], state["best"], state["stale"]
        torch.set_rng_state(state["cpu"])
        if cuda:
            torch.cuda.set_rng_state(state["gpu"], device)
        del state
    for epoch in range(len(history) + 1, recipe.warmup + recipe.epochs + 1):
        if stale >= recipe.patience:
            break
        start = perf_counter()
        warm = epoch <= recipe.warmup
        if epoch == recipe.warmup + 1:
            net.eval()
            with torch.no_grad():
                net.calibrate(inp.batch(ix) for ix in inp.fit.split(recipe.batch))
            opt = optimizer(net, recipe.lr, recipe)
        if cuda:
            torch.cuda.reset_peak_memory_stats(device)
        train = train_epoch(net, inp, opt, recipe, epoch, prior)
        row = dict(epoch=epoch, warmup=warm, train=train)
        if not warm:
            net.eval()
            net.refresh(inp.batch(ix) for ix in inp.fit.split(recipe.batch))
            stop = evaluate(net, inp, inp.stop)
            score = stop["c_index"] - recipe.stop_nll_weight * stop["nll"]
            row.update(stop=stop, selection_score=score)
            if best is None or score > best["score"] + 1e-5:
                best = dict(score=score, epoch=epoch, model=deepcopy(net.state_dict()))
                stale = 0
            else:
                stale += 1
        if cuda:
            torch.cuda.synchronize(device)
            row["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
        row["seconds"] = perf_counter() - start
        history.append(row)
        save(
            path,
            dict(
                key=plan_sha256,
                model=net.state_dict(),
                optimizer=opt.state_dict(),
                history=history,
                best=best,
                stale=stale,
                cpu=torch.get_rng_state(),
                gpu=torch.cuda.get_rng_state(device) if cuda else None,
            ),
        )
        save(dest / "history.json", history)
        print(
            f"{dest.name} epoch {epoch} train NLL {train['nll']:.4f}",
            row.get("stop", "warmup"),
            flush=True,
        )
    if best is None:
        raise RuntimeError("No eligible checkpoint")
    save(dest / "history.json", history)
    save(
        dest / "best.pt",
        dict(
            format="dami_unified_v1",
            plan_sha256=plan_sha256,
            epoch=best["epoch"],
            kwargs=inp.kw,
            edges=list(map(float, inp.edges)),
            patches=recipe.patches,
            components=list(COMPONENTS),
            model=best["model"],
            pathways=inp.pathways,
            gene_sha256=inp.gene_sha256,
        ),
    )
    # Score the outer partition only after reloading the selected weights.
    chosen, _ = load_model(dest / "best.pt", device=str(device))
    return dict(
        best_epoch=best["epoch"],
        epochs_run=len(history),
        fit_patients=len(inp.fit),
        stop=history[best["epoch"] - 1]["stop"],
        outer=evaluate(chosen, inp, inp.val, details=True),
    )
