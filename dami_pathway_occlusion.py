"""Validation-only, paired input occlusions for the pathology pathway readout."""
import torch


@torch.no_grad()
def occlusion_metrics(net, x, rna, length, encoded):
    """Mean squared change of pre-routing pathology projections.

    For each patient, zero the input features of the highest-attention 10%
    (rounded up) of valid patches for one pathway at a time. Preserve sequence
    positions and lengths. Re-encoding includes any change in dynamic queries.
    Compare each target with all other pathways' masks and three fixed random
    masks of the same size. Averages weight patients equally. These effects
    measure sensitivity, not spatial localization of gene expression.
    """
    if net.model.training or x.ndim != 4 or x.size(1) != 1 or not len(x):
        raise ValueError("Expected a nonempty reference batch in evaluation mode")
    b, _, n, _ = x.shape
    scores, reference = encoded["attention"], encoded["p"]
    if (length.shape != (b,) or length.dtype not in (torch.int32, torch.int64)
            or (length <= 0).any() or (length > n).any()
            or rna.shape[:2] != (b, 1) or scores.ndim != 4 or reference.ndim != 4
            or scores.shape[:2] != (b, 1) or scores.shape[3] != n
            or scores.shape[:3] != reference.shape[:3] or scores.size(2) < 2
            or not scores.isfinite().all()):
        raise ValueError("Misaligned reference projections, attention or patch lengths")
    k = scores.size(2)
    # The same random rankings across patients and arms make the negative
    # control independent of batch boundaries, patient data and training RNG.
    rng = torch.Generator(device="cpu").manual_seed(23017)
    random = torch.rand((3, n), generator=rng, device="cpu").to(scores).expand(b, -1, -1)
    ranking = torch.cat((scores[:, 0], random), dim=1)
    padding = torch.arange(n, device=x.device)[None, None, :] >= length[:, None, None]
    order = ranking.masked_fill(padding, -torch.inf).argsort(dim=-1, descending=True, stable=True)
    masks = order.argsort(-1) < ((length + 9) // 10)[:, None, None]

    # Keep one perturbed input batch at a time. Each forward yields the
    # responses for the matched pathway and all other pathways together.
    shifts = []
    for mask in masks.unbind(1):
        perturbed = x.masked_fill(mask[:, None, :, None], 0)
        p = net.model.encode_batch(perturbed, rna, length)["p"]
        shifts.append((p[:, 0] - reference[:, 0]).float().square().mean(-1))
    effects = torch.stack(shifts, dim=1).double()  # patient, mask, target
    if not effects.isfinite().all():
        raise FloatingPointError("Nonfinite pathology occlusion effect")
    top = effects[:, :k]
    own = float(top.diagonal(dim1=1, dim2=2).mean())
    other = float(top[:, ~torch.eye(k, device=x.device, dtype=torch.bool)].mean())
    random_mean = float(effects[:, k:].mean())
    return dict(own_mse=own, other_mse=other, random_mse=random_mean,
                own_minus_other=own - other, own_minus_random=own - random_mean)
