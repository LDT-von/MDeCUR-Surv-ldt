"""Cross-fitted incremental evidence for the two-scale DAMI survival readout.

All statistics are CPU float64 and are fitted on training rows only. The OOF
guarantee concerns these regressions conditional on a frozen encoder, not the
encoder itself. No validation embedding participates in a fitted map.
"""
import torch


def folds(n):
    if n < 12:
        raise ValueError("At least twelve patients needed for four patient folds")
    order = torch.randperm(n, generator=torch.Generator().manual_seed(137))
    for held in order.chunk(4):
        yield order[~torch.isin(order, held)], held


def _check(x):
    if not x.is_floating_point() or not torch.isfinite(x).all():
        raise ValueError("Expected finite floating point data")
    return x.detach().cpu().double()


def patch_means(x, length):
    if (x.ndim != 3 or not len(x) or not x.size(-1) or not x.is_floating_point()
            or length.shape != (len(x),) or length.dtype not in (torch.int32, torch.int64)):
        raise ValueError("Expected [N,P,D] and integer lengths")
    if (length < 1).any() or (length > x.shape[1]).any():
        raise ValueError("Invalid patch length")
    # Never read padded values into the global expression teacher.
    return _check(torch.stack([row[:int(n)].double().mean(0) for row, n in zip(x, length)]))


def expression_residual(mean, y):
    """Raw WSI-mean ridge baseline. Dimension-normalized linear kernel."""
    mean, y = map(_check, (mean, y))
    if mean.ndim != 2 or y.ndim != 2 or len(mean) != len(y) or not mean.size(1) or not y.size(1):
        raise ValueError("Expected paired mean vectors and targets")
    residual = torch.empty_like(y)
    for tr, ho in folds(len(y)):
        loc = mean[tr].mean(0)
        scale = mean[tr].std(0, correction=0).clamp_min(1e-6)
        a, b = [(mean[ix]-loc)/scale for ix in (tr, ho)]
        center = y[tr].mean(0)
        gram = a @ a.T / a.size(1)
        alpha = torch.linalg.solve(gram + torch.eye(len(tr), dtype=gram.dtype), y[tr]-center)
        residual[ho] = y[ho] - center - (b @ a.T / a.size(1)) @ alpha
    return _check(residual)


def _project(g, d):
    # Center across pathways BEFORE fitting a linear projection. This discards
    # the dense centroid rather than letting 29 copies vote as local evidence.
    center, mean = g.mean(0), d.mean(0)
    x = g-center
    y = (d-mean).flatten(1)
    beta = torch.linalg.lstsq(x, y, driver="gelsd", rcond=1e-6).solution
    err = y-x @ beta
    sd = err.square().mean(0).sqrt()
    # Reject affine copies including float32 roundoff. Do not magnify a tiny
    # residual of an otherwise well-explained direction into a unit feature.
    floor = (.02*y.square().mean(0).sqrt()).clamp_min(1e-5)
    keep = sd > floor
    inv = torch.where(keep, 1/sd.clamp_min(1e-5), 0.)
    return dict(center=center, mean=mean, beta=beta, inv=inv)


def _local(g, d, p):
    y = (d-p["mean"]).flatten(1)
    return ((y-(g-p["center"]) @ p["beta"])*p["inv"]).reshape_as(d)


def _center(x):
    return x-x.mean(2, keepdim=True)


def _prepare(pair):
    # pair = (global [N,2,D], dense [N,2,K,D])
    g, d = map(_check, pair)
    if (g.ndim != 3 or g.size(1) != 2 or d.ndim != 4 or d.shape[:2] != g.shape[:2]
            or d.size(3) != g.size(2) or d.size(2) < 2 or not g.size(2) or not len(g)):
        raise ValueError("Expected aligned global and pathway coordinates on both sides")
    return g, _center(d)


def _fit_normalizer(g, d):
    return dict(loc=g.mean(0), sd=g.std(0, correction=0).clamp_min(1e-5),
                own=[_project(g[:, s], d[:, s]) for s in range(2)])


def _features(g, d, norm):
    # Source-local, including at batch size one. No partner and no other
    # prediction requests enter a patient's representation or route.
    glob = (g-norm["loc"])/norm["sd"]
    dense = torch.stack([_local(g[:, s], d[:, s], norm["own"][s]) for s in range(2)], 1)
    return torch.cat((glob.unsqueeze(2), dense), 2).clamp(-4, 4)


def _teacher(g, d, gv, dv):
    # Dense evidence is more demanding than a source-local feature: partial
    # out BOTH globals on the teaching fold. These maps are never deployed.
    joint, query = g.flatten(1), gv.flatten(1)
    norm = _fit_normalizer(g, d)
    x, v = _features(g, d, norm), _features(gv, dv, norm)
    for side in (0, 1):
        p = _project(joint, d[:, side])
        x[:, side, 1:] = _local(joint, d[:, side], p).clamp(-4, 4)
        v[:, side, 1:] = _local(query, dv[:, side], p).clamp(-4, 4)
    # A common coordinate must correspond to the same axis of the other
    # source, allowing a sign reversal. Unit variance with fixed shrinkage.
    other = x.flip(1)
    beta = (x*other).mean(0)/(other.square().mean(0) + .25)
    pred = v.flip(1)*beta
    # Bounded signed reduction from baseline squared error. Zero prediction
    # gets zero credit; incorrect predictions can receive negative evidence.
    gain = (v.square()-(v-pred).square())/(v.square()+pred.square()+.5)
    return gain, beta


def _design(x):
    return torch.cat((x, .5*(x.square()-1)), -1)


def _score(x, model):
    return model["average"] + torch.einsum(
        "nski,skid->nskd", _design(x)-model["design_mean"], model["weights"])


def _gate(score):
    # A nonpositive expected improvement is allowed to abstain entirely.
    # No quota or forced intersection. Scores >= .40 fully share.
    return (score/.40).clamp(0., 1.)


def _fit(g, d, shuffle):
    norm = _fit_normalizer(g, d)
    x = _features(g, d, norm)
    target = torch.empty_like(x)
    for tr, ho in folds(len(g)):
        target[ho], _ = _teacher(g[tr], d[tr], g[ho], d[ho])
    if shuffle:
        # A fixed derangement within this training partition, never moving
        # targets or outcomes between fit and validation.
        order = torch.randperm(len(g), generator=torch.Generator().manual_seed(997))
        target[order] = target[order.roll(1)].clone()
    avg = target.mean(0)
    design = _design(x)
    loc = design.mean(0)
    a = (design-loc).permute(1, 2, 0, 3)
    gram = a.mT @ a
    rhs = a.mT @ (target-avg).permute(1, 2, 0, 3)
    weights = torch.linalg.solve(gram + len(g)*torch.eye(a.size(-1), dtype=a.dtype), rhs)
    _, beta = _teacher(g, d, g, d)
    model = dict(norm=norm, average=avg, weights=weights, design_mean=loc,
                 sign=torch.where(beta[0] < 0, -1., 1.).double())
    model["static"] = _gate(_score(x, model)).mean(0)
    return model


MODES = ("private", "fixed", "shuffled", "global", "dense", "adaptive")


def _apply(model, g, d, mode):
    if mode not in MODES or bool(model["shuffle"]) != (mode == "shuffled"):
        raise ValueError("Mismatch between route estimator and requested control")
    x = _features(g, d, model["norm"])
    score = _score(x, model)
    w = _gate(score)
    if mode == "private":
        w.zero_()
    if mode in ("fixed", "global"):
        w[:, :, 1:] = model["static"][:, 1:]
    if mode in ("fixed", "dense"):
        w[:, :, :1] = model["static"][:, :1]
    return dict(x=x, weight=w, score=score, sign=model["sign"].expand(len(g), -1, -1))


def apply_route(model, pair, mode):
    g, d = _prepare(pair)
    if model["average"].shape != (2, d.size(2)+1, g.size(2)):
        raise ValueError("Unexpected pathway count or embedding size")
    return _apply(model, g, d, mode)


def crossfit(pair, modes=MODES):
    """Outer holdouts get a router that never saw their frozen embeddings.

    Inside each outer train split, estimate pairwise gain out of fold. The
    final deployment router uses the entire fit set with inner OOF gains.
    """
    g, d = _prepare(pair)
    if len(g) < 20 or not modes or set(modes)-set(MODES):
        raise ValueError("Need >=20 fitting patients and known modes")
    result, deployed = {}, {}
    for shuffle in (False, True):
        names = [name for name in modes if (name == "shuffled") == shuffle]
        if not names:
            continue
        for tr, ho in folds(len(g)):
            model = dict(_fit(g[tr], d[tr], shuffle), shuffle=shuffle)
            for name in names:
                batch = _apply(model, g[ho], d[ho], name)
                if name not in result:
                    result[name] = {k: t.new_empty(len(g), *t.shape[1:]) for k, t in batch.items()}
                for key, value in batch.items():
                    result[name][key][ho] = value
        final = dict(_fit(g, d, shuffle), shuffle=shuffle)
        for name in names:
            deployed[name] = final
    return result, deployed


def heldout_evidence(fit, held):
    """Diagnosis only; this array must never feed route selection or fitting."""
    g, d = _prepare(fit)
    gv, dv = _prepare(held)
    if d.shape[1:] != dv.shape[1:] or len(g) < 20:
        raise ValueError("Mismatched shapes or insufficient fitting rows")
    return _teacher(g, d, gv, dv)[0]
