"""DAMI-Surv V1. One source-local allocation and one joint survival readout."""

import torch
from torch import nn
from torch.nn import functional as F

from dami_predictive_routing import _out_of_fold_targets, _moments, _design
from dami_source_routing import SourceDAMI, auxiliary, split_side
from dense_routed_baseline import DAMISurv
from dense_routed_layers import PATH_ATTENTION_WINDOW

COMPONENTS = ("shared_with_intercept", "wsi_private", "rna_private", "interaction")


class PatientGate(nn.Module):
    """Learn deviations from a fold-specific prior using only the current modality."""

    def __init__(self, tokens, dim, common):
        super().__init__()
        self.common = common
        self.register_buffer("location", torch.zeros(2, tokens, dim))
        self.register_buffer("scale", torch.ones(2, tokens, dim))
        self.register_buffer("orientation", torch.ones(tokens, dim))
        self.register_buffer(
            "prior", torch.where(torch.arange(dim) < common, 0.6, -0.6).repeat(tokens, 1)
        )
        self.register_buffer("center", torch.zeros(2, tokens, dim * 2))
        self.register_buffer("coef", torch.zeros(2, tokens, dim * 2, dim))
        self.register_buffer("spread", torch.ones(tokens, dim))
        self.register_buffer("ready", torch.tensor(False))
        # Share parameters across pathways but never mix patients or modalities.
        self.adjust = nn.Parameter(torch.zeros(2, dim * 2, dim))
        self.confidence = nn.Parameter(torch.zeros(2, dim * 2, dim))
        self.offset = nn.Parameter(torch.full((2, dim), -0.5))

    @torch.no_grad()
    def calibrate(self, pair):
        if self.ready or pair.shape[1] < 17 or pair.shape[0] != 2 or not torch.isfinite(pair).all():
            raise ValueError("Use one complete set of finite fitting reference pairs")
        # CPU double precision. Each target is formed without including that
        # patient in the statistics or the mismatch bank used for that target.
        x = pair.detach().cpu().double()
        target = _out_of_fold_targets(x)
        loc, scale, sign, z = _moments(x)
        mean = target.mean(0)
        dim = mean.size(-1)
        design = _design(z)
        center = design.mean(1)
        features = (design - center[:, None]).transpose(1, 2)
        gram = features.transpose(-1, -2) @ features
        rhs = features.transpose(-1, -2) @ (target - mean).transpose(0, 1)
        coef = torch.linalg.solve(gram + 0.5 * x.size(1) * torch.eye(dim * 2, dtype=x.dtype), rhs)
        coef = 0.75 * coef + 0.25 * coef.mean(1, keepdim=True)
        spread = (features @ coef).std((0, 2), correction=0).clamp_min(0.05)
        # The initial allocation is learned by pathway. Keep the strongest and
        # weakest coordinates as common and private anchors on both sides.
        order = mean.argsort(dim=-1, descending=True, stable=True).argsort(-1)
        levels = mean.sort(-1, descending=True).values
        threshold = levels[:, self.common - 1 : self.common + 1].mean(-1, keepdim=True)
        magnitude = 0.18 + 0.72 * ((mean - threshold).abs() / spread).tanh()
        prior = torch.where(order < self.common, magnitude, -magnitude)
        prior = torch.where((order == 0) | (order == dim - 1), 3.0 * prior.sign(), prior)
        for name, value in dict(
            location=loc,
            scale=scale,
            orientation=sign,
            prior=prior,
            center=center,
            coef=coef,
            spread=spread,
        ).items():
            if not torch.isfinite(value).all():
                raise FloatingPointError("Nonfinite calibration")
            getattr(self, name).copy_(value)
        self.ready.fill_(True)

    @torch.no_grad()
    def align(self, pair):
        # The encoder moves during continuation. Recenter and rescale from
        # current fit rows without changing the prior, orientation or ridge map.
        loc, scale, _, z = _moments(pair.cpu().double())
        self.location.copy_(loc)
        self.scale.copy_(scale)
        self.center.copy_(_design(z).mean(1))

    def side(self, x, i):
        z = ((x - self.location[i]) / self.scale[i]).clamp(-4, 4)
        phi = _design(z) - self.center[i]
        predicted = torch.einsum("bki,kid->bkd", phi, self.coef[i]) / self.spread
        candidate = predicted + phi @ self.adjust[i]
        if candidate.size(1) > 1:
            # Remove an overall patient shift from local evidence only.
            candidate = candidate - candidate.mean(1, keepdim=True)
        delta = candidate.tanh()
        reliability = torch.sigmoid(phi @ self.confidence[i] + self.offset[i])
        # |correction| < 2.5, hence anchors at +/-3 cannot be reversed.
        score = self.prior + 2.5 * reliability * delta
        prob = torch.sigmoid(score / 0.5)
        hard = (score > 0).to(prob)
        return hard + (prob - prob.detach()), prob, reliability, delta

    def forward(self, p, r, *, explain=False):
        wp, pp, lp, dp = self.side(p[:, 0], 0)
        wr, pr, lr, dr = self.side(r[:, 0], 1)
        cp, up = split_side(p, wp)
        cr, ur = split_side(r, wr)
        d = dict(
            path=p,
            rna=r,
            common_path=cp,
            common_rna=cr * self.orientation,
            private_path=up,
            private_rna=ur,
            mp=wp.bool(),
            mr=wr.bool(),
        )
        if explain:
            d["routing"] = dict(
                prior=self.prior,
                reliability=torch.stack((lp, lr), 1),
                delta=torch.stack((dp, dr), 1),
                shared=torch.stack((wp, wr), 1).bool(),
            )
        template = torch.sigmoid(self.prior / 0.5)
        reg = (
            0.02 * (pp - pr).square().mean()
            + 0.005 * ((pp - template).square() + (pr - template).square()).mean()
        )
        return d, torch.stack((wp, wr), 1), reg


class Interaction(nn.Module):
    """Low-rank mixed terms. No claim that their values identify PID synergy."""

    def __init__(self, dim, rank, tokens):
        super().__init__()
        self.p = nn.Linear(dim, rank, bias=False)
        self.r = nn.Linear(dim, rank, bias=False)
        self.register_buffer("centers", torch.zeros(2, tokens, rank))

    def factors(self, part):
        a, b = self.p(part["private_path"][:, 0]), self.r(part["private_rna"][:, 0])
        if a.shape[1] > 1:
            a, b = a - a.mean(1, keepdim=True), b - b.mean(1, keepdim=True)
        return torch.stack((a.tanh(), b.tanh()))

    def forward(self, part):
        # At a refreshed checkpoint each factor averages to zero over its
        # own empirical fit marginal. Never center on an inference batch.
        a, b = (self.factors(part) - self.centers[:, None]).unbind(0)
        return a * b


class UnifiedSurv(DAMISurv):
    """Keep the DAMI encoder and additive heads. Only reference features predict."""

    encode_batch = SourceDAMI.encode_batch

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        d = self.local_dim
        if d < 3 or self.pathways.count < 2 or self.bins != 4:
            raise ValueError(
                "Need two or more pathways, four time bins and at least three coordinates"
            )
        self.global_partition = PatientGate(1, d, self.local_common)
        self.dense_partition = PatientGate(self.pathways.count, d, self.local_common)
        self.interactions = nn.ModuleList(
            [Interaction(d, 4, 1), Interaction(d, 4, self.pathways.count)]
        )
        self.mixed_head = nn.Linear(8, self.bins, bias=False)
        # Compact diagonal Gaussian bottleneck on the four readout inputs.
        self.log_std = nn.Parameter(torch.full((6 * d + 8,), -3.0))

    @property
    def gates(self):
        return self.global_partition, self.dense_partition

    @torch.no_grad()
    def calibrate(self, batches):
        self.refresh(batches, initialize=True)

    @torch.no_grad()
    def refresh(self, batches, *, initialize=False):
        if self.training:
            raise ValueError("Calibrate in evaluation mode")
        rows = [[], []]
        for x, r, n in batches:
            if x.shape[1] != 1 or r.shape[1] != 1:
                raise ValueError("Calibration requires reference views only")
            f = self.encode_batch(x, r, n)
            for group, (a, b) in zip(rows, (("gp", "gr"), ("p", "r")), strict=True):
                group.append(torch.stack((f[a][:, 0], f[b][:, 0])).cpu())
        for gate, group, layer in zip(self.gates, rows, self.interactions, strict=True):
            pair = torch.cat(group, 1)
            if initialize:
                gate.calibrate(pair)
            elif gate.ready:
                gate.align(pair)
            else:
                raise ValueError("Missing prior")
            p, r = pair.to(self.log_std.device).unbind(0)
            part, _, _ = gate(p[:, None], r[:, None])
            layer.centers.copy_(layer.factors(part).mean(1))

    def forward(self, x, r, n, *, explain=False):
        if (
            x.ndim != 4
            or r.ndim != 3
            or x.shape[:2] != r.shape[:2]
            or n.shape != (len(x),)
            or x.shape[1] not in (1, 3)
            or x.size(2) % PATH_ATTENTION_WINDOW
            or (n <= 0).any()
            or (n > x.size(2)).any()
        ):
            raise ValueError("Expected aligned reference or reference/A/B batches")
        f = self.encode_batch(x, r, n)
        parts, weights, penalties = zip(
            self.global_partition(f["gp"], f["gr"], explain=explain),
            self.dense_partition(f["p"], f["r"], explain=explain),
            strict=True,
        )

        def pooled(key):
            return torch.cat([part[key][:, 0].mean(1) for part in parts], -1)

        common = 0.5 * (pooled("common_path") + pooled("common_rna"))
        products = [layer(part) for layer, part in zip(self.interactions, parts, strict=True)]
        interaction = torch.cat([values.mean(1) for values in products], -1)
        mean = torch.cat((common, pooled("private_path"), pooled("private_rna"), interaction), -1)
        log_std = self.log_std.clamp(-6.0, -1.0)
        kl = 0.5 * (mean.square() + (2 * log_std).exp() - 1 - 2 * log_std).mean()
        code = mean + log_std.exp() * torch.randn_like(mean) if self.training else mean
        common, up, ur, mixed = code.split([2 * self.local_dim] * 3 + [8], dim=1)
        p_weight, r_weight = self.private_head.weight.chunk(2, dim=1)
        joint = self.mixed_head(mixed)
        parts_out = torch.stack(
            (self.common_head(common), F.linear(up, p_weight), F.linear(ur, r_weight), joint), 1
        )
        result = dict(logits=parts_out.sum(1), components=parts_out, gates=weights)
        if explain:
            if self.training:
                raise ValueError("Use eval mode for deterministic contributions")
            per_scale = []
            for j, (part, product) in enumerate(zip(parts, products, strict=True)):
                shared = 0.5 * (part["common_path"][:, 0] + part["common_rna"][:, 0])
                entries = [
                    F.linear(value, weight.chunk(2, 1)[j])
                    for value, weight in (
                        (shared, self.common_head.weight),
                        (part["private_path"][:, 0], p_weight),
                        (part["private_rna"][:, 0], r_weight),
                        (product, self.mixed_head.weight),
                    )
                ]
                per_scale.append(torch.stack(entries, 2) / shared.size(1))
            result["token_terms"] = torch.cat(per_scale, 1)
            result["intercept"] = self.common_head.bias
            result["routing"] = {
                k: part["routing"] for k, part in zip(("global", "dense"), parts, strict=True)
            }
        if x.shape[1] == 3:
            aux, terms, support = auxiliary(parts, f)
            reg = sum(penalties) + 0.001 * kl + 0.005 * joint.square().mean()
            result.update(aux=aux, terms=terms, support=support, reg=reg)
        return result
