"""Fit-only pathway probes. All x arrays inside ridge helpers are [groups, rows, inputs]."""
import math

import torch
from torch import nn


DTYPE = torch.float64
GRID = torch.tensor([.001, .01, .1, 1., 10.], dtype=DTYPE)
EPS = 1e-12


def _check(*tensors):
    if any(not t.isfinite().all() for t in tensors):
        raise ValueError("Nonfinite probe input or intermediate result")


def _data(f, v, y, t, active):
    if any(not torch.is_tensor(z) or not z.is_floating_point() for z in (f, v, y, t)):
        raise ValueError("Features and targets must be floating tensors")
    if (f.ndim != 3 or v.ndim != 3 or f.shape[1:] != v.shape[1:] or f.size(2) == 0
            or len(f) < 20 or len(v) < 2 or f.size(1) < 2 or y.shape != f.shape[:2]
            or t.shape != v.shape[:2] or not torch.is_tensor(active)
            or active.dtype != torch.bool or active.shape != (f.size(1),)):
        raise ValueError("Need >=20 fit rows, >=2 val rows, >=2 aligned pathways and a boolean mask")
    f, v, y, t = [z.detach().to(device="cpu", dtype=DTYPE) for z in (f, v, y, t)]
    _check(f, v, y, t)
    active = active.detach().cpu() & (y.std(0, correction=0) >= EPS)
    if not active.any():
        raise ValueError("No active pathways with variable fitting targets")
    return f, v, y, t, active


def _folds(n, seed):
    order = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    return [(order[~torch.isin(order, hold)], hold) for hold in order.tensor_split(5)]


def _standardize(x, *others):
    sd, center = torch.std_mean(x, dim=1, correction=0, keepdim=True)
    keep = sd >= EPS
    sd = torch.where(keep, sd, 1.)
    return [torch.where(keep, (z - center) / sd, 0.) for z in (x, *others)]


def _predict(x, y, *others):
    """All five ridge solutions, with unpenalized intercept. Output [5, K, M, T]."""
    z, *query = _standardize(x, *others)
    center = y.mean(1, keepdim=True)
    yc = y - center
    k, _, d = z.shape
    eye = torch.eye(d, dtype=z.dtype)
    gram, rhs = z.mT @ z, z.mT @ yc
    _check(gram, rhs, *query)
    systems = gram[None] + GRID[:, None, None, None] * eye
    eig = torch.linalg.eigvalsh(gram)
    bad = (eig[:, 0] <= 1e-12 * eig[:, -1].clamp_min(1))
    weights = z.new_empty(len(GRID), k, d, y.size(2))
    good = ~bad
    if good.any():
        weights[:, good] = torch.linalg.solve(systems[:, good], rhs[None, good])
    if bad.any():
        # The augmented least-squares form keeps exactly the same ridge penalty.
        for j, penalty in enumerate(GRID):
            n = int(bad.sum())
            design = torch.cat([z[bad], penalty.sqrt() * eye.expand(n, -1, -1)], 1)
            target = torch.cat([yc[bad], y.new_zeros(n, d, y.size(2))], 1)
            weights[j, bad] = torch.linalg.lstsq(design, target, driver="gelsd").solution
    result = [q.unsqueeze(0) @ weights + center for q in query]
    _check(weights, *result)
    return result


def _pick(x, y, folds, fold_designs=None):
    losses = []
    for j, (train, val) in enumerate(folds):
        a, b = ((x[:, train], x[:, val]) if fold_designs is None else fold_designs[j])
        pred, = _predict(a, y[:, train], b)
        losses.append((pred - y[:, val]).square().sum(2))
    total = torch.stack(losses).sum(0)
    _check(total)
    return total.argmin(0)


def _chosen(pred, index):
    ix = index[None, :, None, :].expand(1, -1, pred.size(2), -1)
    return pred.gather(0, ix)[0]


def _remove_global(g, d, gv, dv, folds):
    """Regress each pathway-coordinate on G, with inner CV and a numerical guard."""
    x, xval = g[None], gv[None]
    y = d.flatten(1)[None]
    chosen = _pick(x, y, folds)
    train, held = (_chosen(p, chosen)[0] for p in _predict(x, y, x, xval))
    raw = (d - train.reshape_as(d), dv - held.reshape_as(dv))
    # A positive ridge lambda leaves a deterministic multiple of G even for
    # exact affine copies. Never amplify that shrinkage artefact via z-scoring.
    z, = _standardize(x)
    centered = y - y.mean(1, keepdim=True)
    ls = torch.linalg.lstsq(z, centered, driver="gelsd").solution
    error = (centered - z @ ls).square().mean(1).sqrt()
    _check(error)
    redundant = (error <= EPS * centered.square().mean(1).sqrt().clamp_min(1)).reshape(d.shape[1:])
    return tuple(r.masked_fill(redundant, 0.) for r in raw), raw, redundant


def _design(g, local):
    return torch.cat([g[:, None].expand_as(local), local], -1).transpose(0, 1)


def _regress(y, train, *query, folds, fold_designs=None):
    targets = y.T.unsqueeze(-1)
    index = _pick(train, targets, folds, fold_designs)
    predictions = [_chosen(p, index).squeeze(-1).T for p in _predict(train, targets, *query)]
    return predictions, GRID[index[:, 0]]


def _nonlinear_global(g, y, gv, seed):
    """A fixed-width, fixed-budget multi-output MLP. No tuning on held-out patients."""
    train, val = _standardize(g[None], gv[None])
    with torch.random.fork_rng(devices=[]), torch.enable_grad():
        torch.random.default_generator.manual_seed(seed + 37)
        model = nn.Sequential(nn.Linear(g.size(1), 32, dtype=DTYPE), nn.Tanh(),
                              nn.Linear(32, y.size(1), dtype=DTYPE))
        opt = torch.optim.AdamW(model.parameters(), lr=.01, weight_decay=.01)
        for _ in range(100):
            opt.zero_grad(set_to_none=True)
            loss = (model(train[0]) - y).square().mean()
            _check(loss)
            loss.backward()
            opt.step()
        return model(val[0]).detach()


def diagnose_detailed(fit_dense, val_dense, fit_y, val_y, active, seed=0):
    f, v, y, t, active = _data(fit_dense, val_dense, fit_y, val_y, active)
    if not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("Invalid seed")
    g, gv = f.mean(1), v.mean(1)
    d, dv = f - g[:, None], v - gv[:, None]
    folds = _folds(len(g), seed)
    (r, rv), raw, redundant = _remove_global(g, d, gv, dv, folds)
    # Each M2 CV fold gets its own residual regressions, including ridge choice.
    nested, raw_nested = [], []
    for train, hold in folds:
        pair, unguarded, _ = _remove_global(g[train], d[train], g[hold], d[hold],
                                            _folds(len(train), seed))
        for matrices, values in ((nested, pair), (raw_nested, unguarded)):
            matrices.append((_design(g[train], values[0]), _design(g[hold], values[1])))
    k = y.size(1)
    (m0,), lam0 = _regress(y, g[None].expand(k, -1, -1),
                            gv[None].expand(k, -1, -1), folds=folds)
    (m1,), lam1 = _regress(y, _design(g, d), _design(gv, dv), folds=folds)
    (m2, m3), lam2 = _regress(y, _design(g, r), _design(gv, rv),
                               _design(gv, rv.roll(1, 1)), folds=folds, fold_designs=nested)
    if redundant.any():
        (strict2, strict3), _ = _regress(y, _design(g, raw[0]), _design(gv, raw[1]),
                                          _design(gv, raw[1].roll(1, 1)),
                                          folds=folds, fold_designs=raw_nested)
    else:
        strict2, strict3 = m2, m3
    def noise(shape, offset):
        return torch.randn(shape, dtype=DTYPE, generator=torch.Generator().manual_seed(seed + offset))
    (m4,), _ = _regress(y, _design(g, noise(r.shape, 11)), _design(gv, noise(rv.shape, 13)),
                        folds=folds)
    m5 = _nonlinear_global(g, y[:, active], gv, seed)
    losses = {key: (pred[:, active] - t[:, active]).square() for key, pred in
              dict(m0=m0, m1=m1, m2=m2, m3=m3, m4=m4, mean=y.mean(0, keepdim=True),
                   strict2=strict2, strict3=strict3).items()}
    losses["m5"] = (m5 - t[:, active]).square()
    losses["shift"] = (m2[:, active] - t[:, active].roll(1, 0)).square()
    _check(*losses.values())
    mse = {key: value.mean(0) for key, value in losses.items()}
    if (mse["mean"] <= 0).any():
        raise ValueError("Skill undefined for a validation target equal to fit mean everywhere")

    def per(values):
        out = y.new_full((k,), float("nan"))
        out[active] = values
        return out

    def gain(a, b):
        return float((mse[a] - mse[b]).mean())

    variation = d.var(0, correction=0)
    # Constant deviations are exactly explained by the intercept.
    rsq = torch.where(variation < EPS**2, 1., 1 - r.square().mean(0) / variation)
    explained = rsq.mean(1)
    rv_var = rv.var(0, correction=0).mean(1)
    matrix = rv.flatten(1)
    matrix = matrix[:, matrix.var(0, correction=0) >= 1e-10]
    rank = int(torch.linalg.matrix_rank(matrix)) if matrix.numel() else 0
    _check(rsq, rv_var)
    metrics = dict(original_local_gain=gain("m0", "m1"), residual_local_gain=gain("m0", "m2"),
                   residual_pathway_gain=gain("m3", "m2"), residual_patient_gain=gain("shift", "m2"),
                   noise_control_gain=gain("m0", "m4"), nonlinear_global_mse=float(mse["m5"].mean()),
                   global_mse=float(mse["m0"].mean()),
                   nonlinear_skill=float((1 - mse["m5"] / mse["mean"]).mean()),
                   matched_skill=float((1 - mse["m2"] / mse["mean"]).mean()),
                   linear_explain=float(explained.mean()), residual_variance=float(rv_var.mean()),
                   residual_effective_rank=rank,
                   low_variance_fraction=float((v.var(1, correction=0) < 1e-4).double().mean()),
                   lam0=float(lam0[active].median()), lam1=float(lam1[active].median()),
                   lam2=float(lam2[active].median()), per_pathway_mse0=per(mse["m0"]),
                   per_pathway_mse2=per(mse["m2"]), per_pathway_linear_explain=per(explained[active]),
                   per_pathway_residual_var=per(rv_var[active]))
    if not all(math.isfinite(val) for val in metrics.values() if not torch.is_tensor(val)):
        raise ValueError("Nonfinite summary")
    extra = dict(exact_affine_columns=int(redundant.sum()),
                 ridge_only_local_gain=gain("m0", "strict2"),
                 ridge_only_pathway_gain=gain("strict3", "strict2"),
                 mse2=float(mse["m2"].mean()), gain_vs_nonlinear_global=gain("m5", "m2"))
    return metrics, losses, extra, (lam0, lam1, lam2)


def diagnose(fit_dense, val_dense, fit_y, val_y, active, seed=0):
    """Inactive or constant-fit targets have NaN in all four per-pathway tensors."""
    return diagnose_detailed(fit_dense, val_dense, fit_y, val_y, active, seed)[0]
