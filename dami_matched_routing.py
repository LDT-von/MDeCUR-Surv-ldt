"""Stage-two policies for an equal-count, two-scale experiment on original D."""

import torch
from dami_pathway_model import PathwaySurvival
from dami_transfer_warmup import TransferPartition

# The threshold arm is an additional native reference, outside the 2 x 2 design.
ARMS = {
    "original_D": ("native", "native"),
    "fixed": ("fixed", "fixed"),
    "global_only": ("rank", "fixed"),
    "dense_only": ("fixed", "rank"),
    "both": ("rank", "rank"),
}


def top_mask(values, count):
    # Centering in float32 can split a mathematical tie by a few ulps.
    # Only the hard ordering uses a fixed 1e-6 grid, then coordinate index.
    keys = (values.detach().double() * 1_000_000).round()
    order = keys.argsort(dim=-1, descending=True, stable=True)
    return order.argsort(dim=-1) < count.unsqueeze(-1)


@torch.no_grad()
def fit_policy(net, inp):
    """One count and coordinate template per modality and token. Fit rows only."""
    net.eval()
    if not torch.equal(inp.fit, torch.arange(inp.size)):
        raise ValueError("Calibration must use only the contiguous fit block")
    rows = [[], []]
    for ix in inp.fit.split(20):
        parts = net(*inp.batch(ix))["parts"]
        for acc, part in zip(rows, parts, strict=True):
            acc.append(
                tuple(
                    torch.stack([r[key].cpu() for r in part["routes"]], 1)
                    for key in ("score", "mask")
                )
            )
    policy = []
    for samples in rows:
        score, mask = [torch.cat(x) for x in zip(*samples)]
        # Match the rounded mean count in the original stage-one hard decisions.
        count = mask.sum(-1).double().mean(0).round().long()
        policy.append(dict(mean=score.double().mean(0).float(), count=count))
    return policy


class MatchedPartition(TransferPartition):
    """Same D scores and evidence supervision; only the reference assignment changes."""

    def __init__(self, base, spec, mode):
        super().__init__(base.tokens, base.dim)
        self.load_state_dict(base.state_dict())
        self.mode = mode
        avg, count = spec["mean"], spec["count"]
        if (
            mode not in ("fixed", "rank")
            or avg.shape != (2, self.tokens, self.dim)
            or count.shape != avg.shape[:-1]
            or count.dtype != torch.long
            or not torch.isfinite(avg).all()
            or not ((count > 0) & (count < self.dim)).all()
        ):
            raise ValueError("Invalid matched assignment policy")
        self.register_buffer("fit_mean", avg.detach().clone())
        self.register_buffer("budget", count.detach().clone())
        self.register_buffer("template", top_mask(avg, count))

    def route(self, x, side):
        # Keep the native raw score for the unchanged evidence loss in all arms.
        status = super().route(x, side)
        values = status["score"]
        if self.mode == "fixed":
            mask = self.template[side].expand_as(values)
            weight = mask.to(x)
        else:
            if self.tokens > 1:
                # Remove this patient's pathway-wide coordinate shift relative to
                # the fitted pathway means. Never reduce across patients or sides.
                values = values - (values - self.fit_mean[side]).mean(1, keepdim=True)
            k = self.budget[side]
            mask = top_mask(values, k)
            # Straight-through surrogate centered on the k/(k+1) boundary.
            # Remove the common mode so the surrogate sum also has zero gradient.
            ordered = values.detach().sort(dim=-1, descending=True).values
            j = k[None, :, None].expand(len(x), -1, 1)
            midpoint = (ordered.gather(-1, j - 1) + ordered.gather(-1, j)) * 0.5
            soft = torch.sigmoid((values - midpoint) / 0.15)
            tangent = soft - soft.mean(-1, keepdim=True)
            weight = mask.to(x) + (tangent - tangent.detach()).to(x)
        status.update(
            mask=mask,
            weight=weight,
            forced=mask != status["natural"],
            emergency=torch.zeros_like(mask),
        )
        return status


def install(net, arm, policy):
    if net.variant != "D" or net.arm != "base" or len(policy) != 2:
        raise ValueError("Use an original D backbone and two fit policies")
    for name, mode, spec in zip(
        ("global_partition", "dense_partition"), ARMS[arm], policy, strict=True
    ):
        old = getattr(net.model, name)
        if type(old) is not TransferPartition or old.anchor_strength:
            raise ValueError("Install once, after completing warmup")
        if mode != "native":
            mod = MatchedPartition(old, spec, mode).to(old.center.device)
            setattr(net.model, name, mod)
    return net.eval()


def restore(state, device="cpu"):
    """Full checkpoint for inference. Do not use the legacy D loader on these arms."""
    if state["format"] != "matched_d_v1" or state["modes"] != ARMS[state["arm"]]:
        raise ValueError("Unexpected matched checkpoint format or policy")
    net = install(PathwaySurvival(state["kwargs"], "D"), state["arm"], state["policy"])
    net.load_state_dict(state["model"], strict=True)
    if not net.head.ready or not all(p.ready for p in net.partitions):
        raise ValueError("Missing fit calibration")
    return net.to(device).eval()


@torch.no_grad()
def measurements(net, inp, rows, policy):
    """Measure hard assignment and overlap separately from score threshold crossings."""
    net.eval()
    data = [[], []]
    logits = []
    for ix in rows.split(20):
        out = net(*inp.batch(ix))
        logits.append(out["logits"].cpu())
        for acc, part in zip(data, out["parts"], strict=True):
            acc.append(
                tuple(
                    torch.stack([r[k].cpu() for r in part["routes"]], 1)
                    for k in ("mask", "natural", "emergency")
                )
            )
    stats = {}
    for name, entries, spec in zip(("global", "dense"), data, policy, strict=True):
        chosen, raw, emergency = [torch.cat(x) for x in zip(*entries)]
        template = top_mask(spec["mean"], spec["count"])
        overlap = chosen[:, 0] & chosen[:, 1]
        both_private = ~chosen[:, 0] & ~chosen[:, 1]
        stats[name] = dict(
            unit="patient" if name == "global" else "patient_pathway",
            shared_on_both=float(overlap.double().mean()),
            private_on_both=float(both_private.double().mean()),
            different_sides=float((chosen[:, 0] != chosen[:, 1]).double().mean()),
            no_shared_intersection=float((~overlap.any(-1)).double().mean()),
            patients_without_any_intersection=float((~overlap.flatten(1).any(-1)).double().mean()),
        )
        for i, side in enumerate(("path", "rna")):
            mask = chosen[:, i]
            stats[name][side] = dict(
                shared_fraction=float(mask.double().mean()),
                raw_threshold_fraction=float(raw[:, i].double().mean()),
                native_emergency_rate=float(emergency[:, i].any(-1).double().mean()),
                fraction_changed_from_fixed=float((mask != template[i]).double().mean()),
                mean_patient_sd=float(mask.double().std(0, correction=0).mean()),
                mean_by_token=mask.double().mean((0, 2)).tolist(),
            )
    return torch.cat(logits), stats
