"""Opt-in joint private readout for the continuation of DAMI-Surv.

The same two blocks as the frozen-head experiment read the *reference* dense
private pathways. "Global" here is an interaction of their pooled values.
No changes are made to DAMISurv, its checkpoints or its original CLI.
"""
from math import isfinite
import torch
from torch import nn

from dami_private_interactions import PrivateCorrection


class JointPrivate(nn.Module):
    """Attach during continuation, before computing survival NLL, never to A/B.

    The caller owns the backbone and adds its original eight auxiliary losses.
    fit_train_reference must see only the fit partition of the initial backbone.
    Each normalization buffer remains fixed across all epochs and at inference.
    """
    ARMS = ("base", "add", "stop", "joint")

    def __init__(self, arm, pathways=29, dim=8, rank=4, bins=4, scales="both"):
        super().__init__()
        if arm not in self.ARMS or scales not in ("global", "dense", "both"):
            raise ValueError("Unknown training arm or interaction scale")
        if any(type(n) is not int or n < 1 for n in (pathways, dim, rank, bins)):
            raise ValueError("Expected positive integer dimensions")
        self.arm = arm
        self.rank = rank
        self.scales = scales
        self.shape = (pathways, dim)
        self.bins = bins
        mode = ("add_" if arm == "add" else "") + scales
        self.correction = (None if arm == "base" else
                           PrivateCorrection(mode, pathways, dim, rank, bins))
        self.register_buffer("ready", torch.tensor(arm == "base"))
        self.register_load_state_dict_pre_hook(self._validate_state)

    def get_extra_state(self):
        # Add and multiply have identical tensor shapes. A tensor-only strict
        # load cannot distinguish them, or recover the stop-gradient policy.
        return (1, self.arm, self.scales, *self.shape, self.rank, self.bins)

    def set_extra_state(self, state):
        if state != self.get_extra_state():
            raise RuntimeError("Private readout configuration differs from the checkpoint")

    def _validate_state(self, module, state, prefix, *args):
        self.set_extra_state(state.get(prefix + "_extra_state"))
        ready = state.get(prefix + "ready")
        if not torch.is_tensor(ready) or ready.shape != () or ready.dtype != torch.bool:
            raise RuntimeError("Missing or invalid readout readiness flag")
        if self.correction is not None:
            for name, target in self.correction.state_dict().items():
                v = state.get(prefix + "correction." + name)
                if not torch.is_tensor(v) or v.shape != target.shape or not v.is_floating_point():
                    raise RuntimeError(f"Invalid readout tensor: {name}")
                cast = v.to(dtype=target.dtype)
                if not torch.isfinite(cast).all() or (name == "scale" and (cast <= 0).any()):
                    raise RuntimeError(f"Unsafe readout tensor: {name}")

    def _check(self, p, r):
        if p.ndim != 3 or p.shape != r.shape or p.shape[1:] != self.shape or len(p) == 0:
            raise ValueError("Expected paired [patients, pathways, coordinates]")
        if not p.is_floating_point() or not r.is_floating_point():
            raise ValueError("Private features must be floating point")
        if not (torch.isfinite(p).all() and torch.isfinite(r).all()):
            raise ValueError("Nonfinite private features")

    @torch.no_grad()
    def fit_train_reference(self, p, r):
        if self.ready.item() or self.correction is None:
            raise RuntimeError("Refusing to overwrite fitted reference statistics")
        self._check(p, r)
        if len(p) < 2:
            raise ValueError("Expected multiple fit samples")
        # Fit on one device even if the batch collector returned CPU tensors.
        # Preserve the original float32 math for ordinary inputs. When a
        # square overflows, recompute in float64 before converting buffers.
        target = self.correction.location
        x = torch.stack((p, r)).to(device=target.device)
        def statistics(values):
            center = values.mean(1)
            spread = (values-center[:, None]).square().mean((1, 2)).sqrt().clamp_min(.03)
            return center.to(target), spread[:, None].to(target)
        center, spread = statistics(x.float() if x.element_size() < 4 else x)
        if not (torch.isfinite(center).all() and torch.isfinite(spread).all()):
            center, spread = statistics(x.double())
        if not (torch.isfinite(center).all() and torch.isfinite(spread).all()):
            raise FloatingPointError("Normalization statistics exceed the readout dtype")
        self.correction.location.copy_(center)
        self.correction.scale.copy_(spread)
        self.ready.fill_(True)

    def forward(self, baseline, p, r):
        self._check(p, r)
        if baseline.shape != (len(p), self.bins):
            raise ValueError("One logit per patient and time bin required")
        if not baseline.is_floating_point() or not torch.isfinite(baseline).all():
            raise ValueError("Expected finite floating-point baseline logits")
        if not self.ready.item():
            raise RuntimeError("Fit normalization on the training fold first")
        if self.correction is None:
            return baseline, torch.zeros_like(baseline)
        # The stop arm trains both the head and the ordinary baseline. It
        # removes only the direct feature gradient through the interaction.
        if self.arm == "stop":
            p, r = p.detach(), r.detach()
        delta = self.correction(p, r)
        result = baseline + delta
        if not torch.isfinite(result).all():
            raise FloatingPointError("Nonfinite joint prediction")
        return result, delta

    def from_dense(self, baseline, dense):
        p, r = dense["private_path"], dense["private_rna"]
        if p.ndim != 4 or p.shape != r.shape or p.size(1) not in (1, 3):
            raise ValueError("Expected paired reference or reference/A/B views")
        return self(baseline, p[:, 0], r[:, 0])

    def from_native(self, output):
        """Direct adapter for the dictionary returned by DAMISurv.forward."""
        return self.from_dense(output["baseline"], output["dense"])


class JointDAMI(nn.Module):
    """Optional adapter for the original paired-mask DAMISurv training objective.

    Construct after loading the backbone warmup, then calibrate on fit batches.
    In the native paired model a private coordinate can depend on the other side.
    Use SourceDAMI with JointPrivate.from_dense for source-isolated experiments.
    """
    def __init__(self, backbone, arm="joint", rank=4, scales="both"):
        super().__init__()
        self.backbone = backbone
        self.readout = JointPrivate(arm, pathways=backbone.pathways.count,
                                    dim=backbone.local_dim, rank=rank, bins=backbone.bins,
                                    scales=scales).to(backbone.pathway_queries)

    @torch.no_grad()
    def fit_train_reference(self, fit_batches, chunk_size):
        if self.readout.correction is None:
            return
        was_training = self.backbone.training
        self.backbone.eval()
        p, r = [], []
        try:
            for batch in fit_batches:
                d = self.backbone(batch["bags"], batch["rna"], chunk_size)["dense"]
                p.append(d["private_path"][:, 0])
                r.append(d["private_rna"][:, 0])
            if not p:
                raise ValueError("Training fold has no batches")
            self.readout.fit_train_reference(torch.cat(p), torch.cat(r))
        finally:
            self.backbone.train(was_training)

    def forward(self, bags, rna, chunk_size, *, view_seed=None, include_patch_views=False):
        out = self.backbone(bags, rna, chunk_size, view_seed=view_seed,
                            include_patch_views=include_patch_views)
        combined, delta = self.readout.from_native(out)
        return dict(out, raw_baseline=out["baseline"], correction=delta, baseline=combined)


def branch_gradient(baseline, delta, parameters, loss_fn):
    """Measure ONLY the VJP through the added readout, excluding base and A/B.

    Holding baseline fixed gives the same upstream loss derivative as the
    combined training loss. No .grad is accumulated by this diagnostic.
    """
    names, tensors = zip(*parameters.items())
    if not delta.requires_grad:
        return {k: 0. for k in names}
    loss = loss_fn(baseline.detach() + delta)
    grads = torch.autograd.grad(loss, tensors, allow_unused=True, retain_graph=True)
    result = {k: float(g.detach().norm()) if g is not None else 0.
              for k, g in zip(names, grads)}
    if not all(isfinite(v) for v in result.values()):
        raise FloatingPointError("Nonfinite correction gradient")
    return result
