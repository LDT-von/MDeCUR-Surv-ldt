"""Training-only RNA targets and frozen readout checks for pathway experiments.

Inputs are aligned patients. No function uses survival outcomes. Validation
patients affect reported metrics but never target scaling or ridge fitting.
"""
from dataclasses import dataclass

import torch


def _values(x, ndim):
    if (not isinstance(x, torch.Tensor) or x.ndim != ndim or not x.numel()
            or not x.is_floating_point()):
        raise ValueError("Expected a nonempty floating point tensor")
    x = x.detach().to(device="cpu", dtype=torch.float64)
    if not x.isfinite().all():
        raise ValueError("Nonfinite inputs")
    return x


def _normalizer(x):
    std, mean = torch.std_mean(x, dim=0, correction=0)
    return mean, torch.where(std > 1e-6, std.reciprocal(), 0.)


@dataclass(frozen=True)
class PathwayTargets:
    gene_mean: torch.Tensor
    gene_scale: torch.Tensor
    membership: torch.Tensor
    pathway_mean: torch.Tensor
    pathway_scale: torch.Tensor

    @property
    def active(self):
        return self.pathway_scale > 0

    def transform(self, rna):
        """Return CPU float32 targets. Ignore inactive columns in the loss."""
        x = _values(rna, 2)
        if x.shape[1] != self.gene_mean.numel():
            raise ValueError("RNA feature count differs from fitting data")
        values = ((x - self.gene_mean) * self.gene_scale) @ self.membership
        target = ((values - self.pathway_mean) * self.pathway_scale).float()
        if not target.isfinite().all():
            raise ValueError("Nonfinite pathway targets")
        return target


def fit_pathway_targets(train_rna, pathway_indices):
    """Standardize genes, pool each gene set, then standardize each pooled score.

    Both steps use population standard deviations on fitting patients only.
    A gene or score with SD <= 1e-6 contributes zero even on held-out inputs.
    Scores are expression summaries, not ground-truth pathway activities.
    """
    x = _values(train_rna, 2)
    groups = list(pathway_indices)
    if len(x) < 2 or not groups:
        raise ValueError("Need at least two fitting patients and one pathway")
    membership = x.new_zeros((x.shape[1], len(groups)))
    for j, indices in enumerate(groups):
        ix = torch.as_tensor(indices, device="cpu")
        if (ix.ndim != 1 or not ix.numel() or ix.dtype not in (torch.int32, torch.int64)
                or ix.unique().numel() != ix.numel() or ix.min() < 0 or ix.max() >= x.size(1)):
            raise ValueError("Each pathway needs distinct, in-range gene indices")
        membership[ix.long(), j] = 1. / ix.numel()
    mu, scale = _normalizer(x)
    pooled = ((x - mu) * scale) @ membership
    return PathwayTargets(mu, scale, membership, *_normalizer(pooled))


def _ridge(x, y):
    # x [N, K, D], y [N, K]. A separate intercept and ridge model per target.
    mu, scale = _normalizer(x)
    z = ((x - mu) * scale).transpose(0, 1)
    center = y.mean(0)
    rhs = z.transpose(1, 2) @ (y - center).T.unsqueeze(-1)
    gram = z.transpose(1, 2) @ z
    penalty = .2 * len(x) * torch.eye(x.shape[2], dtype=x.dtype)
    w = torch.linalg.solve(gram + penalty, rhs).squeeze(-1)
    return mu, scale, w, center


def pathway_metrics(fit_dense, val_dense, fit_y, val_y, active):
    """Probe WSI-only pre-mask tokens against train-standardized RNA targets.

    Local gain compares pooled features with pooled + local deviation. For
    swapped MSE, keep every fitted head, target, and pooled input fixed, then
    average errors over all other pathway positions within each patient.
    Shuffled MSE pairs each matched prediction with every other patient's RNA.
    Both controls average errors, never the predictions. Positive gains favor
    the matched representation. Skills use the fitting mean as the reference.
    """
    x, v = _values(fit_dense, 3), _values(val_dense, 3)
    y, t = _values(fit_y, 2), _values(val_y, 2)
    k, d = x.shape[1:]
    if (min(len(x), len(v), k) < 2 or x.shape[1:] != v.shape[1:]
            or y.shape != x.shape[:2] or t.shape != v.shape[:2]):
        raise ValueError("Need aligned patients, features and at least two pathways")
    if (not isinstance(active, torch.Tensor) or active.dtype != torch.bool
            or active.shape != (k,) or not active.any()):
        raise ValueError("Expected a nonempty active pathway mask")
    active = active.cpu()
    gx = x.mean(1, keepdim=True).expand_as(x)
    gv = v.mean(1, keepdim=True).expand_as(v)
    gmu, gs, gw, center = _ridge(gx, y)
    pooled = center + ((gv - gmu) * gs * gw).sum(-1)
    mu, scale, weights, _ = _ridge(torch.cat([gx, x - gx], dim=-1), y)
    # Matrix entry [patient, target j, source h] uses j's fitted normalization.
    base = center + ((gv - mu[:, :d]) * scale[:, :d] * weights[:, :d]).sum(-1)
    local_w = scale[:, d:] * weights[:, d:]
    base = base - (mu[:, d:] * local_w).sum(-1)
    all_positions = base.unsqueeze(-1) + torch.einsum("nhd,jd->njh", v - gv, local_w)
    matched = all_positions.diagonal(dim1=1, dim2=2)
    off = ~torch.eye(k, dtype=torch.bool)
    wrong = (all_positions - t.unsqueeze(-1)).square()[:, off].reshape(len(v), k, k - 1)
    paired_loss = (matched - t).square()
    # Sum over wrong patients analytically without materializing [N,N,K].
    total = len(v) * ((matched - t.mean(0)).square().sum(0)
                      + (t - t.mean(0)).square().sum(0))
    shuffled = (total - paired_loss.sum(0)).clamp_min(0) / (len(v) * (len(v) - 1))
    losses = dict(mean_mse=(t - center).square().mean(0),
                  pooled_mse=(pooled - t).square().mean(0),
                  matched_mse=paired_loss.mean(0), swapped_mse=wrong.mean((0, 2)),
                  shuffled_mse=shuffled)
    if not torch.stack(list(losses.values())).isfinite().all():
        raise ValueError("Nonfinite probe results")

    def report(index):
        out = {name: float(value[index].mean()) for name, value in losses.items()}
        loss = out["matched_mse"]
        out.update(local_gain=out["pooled_mse"] - loss,
                   pathway_gain=out["swapped_mse"] - loss,
                   patient_gain=out["shuffled_mse"] - loss,
                   matched_skill=1 - loss / out["mean_mse"] if out["mean_mse"] > 1e-12 else None)
        return out

    per_pathway = [dict(index=j, active=bool(active[j]), **(report(j) if active[j] else {}))
                   for j in range(k)]
    return dict(active_pathways=int(active.sum()), per_pathway=per_pathway, **report(active))


def attention_metrics(attention, lengths, dense):
    """Mean shared probability mass, relative patch count, and low variance.

    Dense is the pre-mask projection [patients,pathways,dimensions]. For each
    patch, the sum of pairwise minima is a weighted sum of its sorted weights.
    This avoids constructing a [patients,pathways,pathways,patches] array.
    """
    a, x = _values(attention, 3), _values(dense, 3)
    n, k, p = a.shape
    lengths = torch.as_tensor(lengths, device="cpu")
    if (k < 2 or x.shape[:2] != (n, k) or lengths.shape != (n,)
            or lengths.dtype not in (torch.int32, torch.int64)
            or lengths.min() < 1 or lengths.max() > p):
        raise ValueError("Invalid pathway, projection or patch dimensions")
    padded = torch.arange(p)[None, :] >= lengths[:, None]
    if ((a < 0).any() or (a.masked_select(padded[:, None]) != 0).any()
            or (a.sum(-1) - 1).abs().max() > 1e-5):
        raise ValueError("Expected normalized nonnegative attention with zero padding")
    a = a / a.sum(-1, keepdim=True)
    multiplicities = torch.arange(k - 1, -1, -1, dtype=a.dtype)
    minima = a.sort(1).values.sum(-1) @ multiplicities
    overlap = minima.mean() / (k * (k - 1) / 2)
    effective = a.square().sum(-1).reciprocal() / lengths[:, None]
    return dict(mean_pairwise_overlap=float(overlap.clamp(0, 1)),
                effective_patch_fraction=float(effective.mean().clamp(0, 1)),
                low_variance_fraction=float((x.var(1, correction=0) < 1e-4).double().mean()))
