"""Reference-view V1 inference. No cohort statistics are recomputed."""

import math

import torch

from cancer_parity import discrete_survival
from dami_unified import COMPONENTS, UnifiedSurv
from dense_routed_layers import PATH_ATTENTION_WINDOW


def load_model(path, device="cpu"):
    state = torch.load(path, weights_only=True, map_location="cpu")
    if (
        state["format"] != "dami_unified_v1"
        or tuple(state["components"]) != COMPONENTS
        or len(state["pathways"]) != len(state["kwargs"]["pathway_indices"])
        or len(state["edges"]) != 3
        or not all(math.isfinite(x) for x in state["edges"])
        or not state["edges"][0] < state["edges"][1] < state["edges"][2]
        or state["patches"] <= 0
        or state["patches"] % PATH_ATTENTION_WINDOW
    ):
        raise ValueError("Invalid V1 checkpoint or bin boundaries")
    model = UnifiedSurv(**state["kwargs"])
    model.load_state_dict(state.pop("model"), strict=True)
    if not all(gate.ready for gate in model.gates) or not all(
        torch.isfinite(x).all() for x in model.state_dict().values() if torch.is_tensor(x)
    ):
        raise ValueError("Expected a calibrated finite model")
    return model.to(device).eval(), state


def risk_attribution(logits, intercept, token_terms):
    """Attribute risk relative to the intercept along a straight path in hazard space.

    For R=-sum_k prod_{j<=k}(1-h_j), each partial derivative along this path
    is a polynomial of degree at most three. Two Gauss points integrate it
    exactly. Within a bin use the sigmoid secant slope to split the change
    over additive logit terms, using its derivative if the net change is zero.
    """
    z, b = logits.double(), intercept.double()
    h, h0 = z.sigmoid(), b.sigmoid()
    gap = z - b
    same = gap.abs() < 1e-8
    slope = torch.where(same, h0 * (1 - h0), (h - h0) / gap.masked_fill(same, 1))
    derivative = torch.zeros_like(z)
    for point in (0.5 - math.sqrt(1 / 12), 0.5 + math.sqrt(1 / 12)):
        survival = 1 - (h0 + point * (h - h0))
        for j in range(4):
            # Exclude the j-th factor from each cumulative product containing it.
            factors = survival.clone()
            factors[:, j] = 1
            derivative[:, j] += 0.5 * factors.cumprod(1)[:, j:].sum(1)
    base = -(1 - h0).cumprod(0).sum()
    token_risk = (token_terms.double() * (slope * derivative)[:, None, None, :]).sum(-1)
    return base, token_risk


@torch.no_grad()
def predict(net, meta, patches, rna, lengths):
    """Same gene order, raw RNA and evenly sampled/padded WSI features as the training fold."""
    kw = meta["kwargs"]
    if (
        patches.ndim != 3
        or len(patches) == 0
        or patches.shape[1:] != (meta["patches"], kw["path_dim"])
        or rna.shape != (len(patches), kw["rna_dim"])
        or lengths.shape != (len(patches),)
        or lengths.dtype not in (torch.int32, torch.int64)
        or not torch.isfinite(rna).all()
        or not torch.isfinite(patches).all()
        or not patches.is_floating_point()
        or not rna.is_floating_point()
    ):
        raise ValueError("Invalid reference features or lengths")
    device = next(net.parameters()).device
    result = net.eval()(
        patches.float().to(device)[:, None],
        rna.float().to(device)[:, None],
        lengths.to(device),
        explain=True,
    )
    logits = result["logits"].cpu()
    if not torch.isfinite(logits).all():
        raise FloatingPointError("Invalid logits")
    survival = discrete_survival(logits)
    terms = result["token_terms"].cpu()
    intercept = result["intercept"].detach().cpu().clone()
    base, risk_terms = risk_attribution(logits, intercept, terms)
    return dict(
        logits=logits,
        hazards=logits.sigmoid(),
        survival=survival,
        token_terms=terms,
        intercept=intercept,
        routing={
            key: {k: v.detach().cpu().clone() for k, v in info.items()}
            for key, info in result["routing"].items()
        },
        risk_base=base,
        token_risk=risk_terms,
        risk_contributions=dict(
            zip(("shared", *COMPONENTS[1:]), risk_terms.sum(1).unbind(1), strict=True)
        ),
        risk=-survival.double().sum(1),
        edges=meta["edges"],
        pathways=meta["pathways"],
        contributions=dict(zip(COMPONENTS, result["components"].cpu().unbind(1), strict=True)),
        shared_fraction={
            k: g.cpu().mean(-1) for k, g in zip(("global", "dense"), result["gates"], strict=True)
        },
    )
