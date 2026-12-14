"""Matched transfer training and held-out checks for the four query variants."""
from collections import defaultdict

import torch
from torch.nn import functional as F
from sksurv.metrics import concordance_index_censored

from cancer_parity import dct_risk, discrete_nll, discrete_survival
from dami_pair_warmup import paired_loss
from dami_pathway_metrics import attention_metrics, pathway_metrics
from dami_pathway_occlusion import occlusion_metrics
from dami_transfer_warmup import snapshot_teachers, learning_terms
from evaluate_dami_roles import role_diagnostic


SCALES = ("global", "dense")
PATHWAY_WEIGHT = .05


def warmup(net, opt, inp, batches, aug_seed, epoch, epochs):
    """Mirror transfer_epoch. Only C/D add an expression loss on reference WSI."""
    if not torch.equal(torch.cat(batches).sort().values, inp.fit):
        raise ValueError("Expected one pass over fitting patients")
    steps = len(batches)
    if steps * epochs < 2:
        raise ValueError("Warmup needs at least two steps for anchor decay")
    teachers = snapshot_teachers(net, inp.refs)
    net.train()
    watch = dict(query=net.model.query_residual.weight, readout=net.model.pathway_readout.weight,
                 patch=net.model.patch_encoder[0].weight, global_router=net.partitions[0].adjust,
                 dense_router=net.partitions[1].adjust)
    sums, counts, gradients = defaultdict(float), defaultdict(int), []
    for j, rows in enumerate(batches):
        strength = 1 - (epoch * steps + j) / (epochs * steps - 1)
        for router in net.partitions:
            router.anchor_strength = strength
        x, r, n, y, c = inp.training(rows, aug_seed)
        opt.zero_grad(set_to_none=True)
        out = net.model(x, r, n)
        total, stat = net.model.objective(net.head, out, y, c, evidence_weight=.02)
        log = {k: stat[k] for k in ("nll", "aux", "global_evidence", "dense_evidence")}
        log.update(stat["terms"])
        for name, router, part, bank in zip(SCALES, net.partitions, out[1], teachers, strict=True):
            a, b = part["routes"]
            pair = paired_loss(part["path"][:, 0], part["rna"][:, 0],
                               a["prob"], b["prob"], router.orientation)
            terms = learning_terms(part, bank, rows)
            total = total + .02 * pair + .05 * sum(terms.values())
            log[name + "_pair"] = pair
            log.update({name + "_" + k: v for k, v in terms.items()})
        if net.supervised:
            scores = net.pathway_scores(out[2]["p"][:, 0])
            target = inp.train_target[rows][:, inp.active].to(scores)
            expression = F.smooth_l1_loss(scores[:, inp.active.to(scores.device)], target)
            total = total + PATHWAY_WEIGHT * expression
            log["expression"] = expression
        if not torch.isfinite(total):
            raise FloatingPointError("Nonfinite warmup loss")
        total.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), float("inf"), error_if_nonfinite=True)
        gradients.append(dict(strength=strength, **{
            k: float(w.grad.norm()) if w.grad is not None else None for k, w in watch.items()}))
        opt.step()
        for k, value in dict(total=total, **log).items():
            sums[k] += len(rows) * float(value.detach()) / inp.size
        for k, value in stat["support"].items():
            counts[k] += int(value)
    return dict(patients=inp.size, loss=dict(sums), valid_cells=dict(counts), gradients=gradients)


def score(inp, logits):
    ix = inp.val
    risk = dct_risk(discrete_survival(logits).numpy())
    c = concordance_index_censored(inp.event, inp.time, risk, tied_tol=1e-8)[0]
    return dict(c_index=float(c), nll=float(discrete_nll(logits, inp.y[ix], inp.c[ix], alpha=.5)))


@torch.no_grad()
def validate(net, inp):
    net.eval()
    return score(inp, torch.cat([net(*inp.batch(ix))["logits"].cpu() for ix in inp.val.split(20)]))


def _check_swap(net, x, rna, n, parts, f):
    # This check concerns pathology alone. Survival logits also use RNA.
    _, other, g = net.model(x, rna.roll(1, 0), n)
    for key in ("queries", "attention", "gp", "p"):
        torch.testing.assert_close(f[key], g[key], rtol=0, atol=0)
    for orig, swap in zip(parts, other, strict=True):
        for key in ("common_path", "private_path", "mp"):
            torch.testing.assert_close(orig[key], swap[key], rtol=0, atol=0)


@torch.no_grad()
def diagnose(net, inp):
    net.eval()
    def collect(indices, validation):
        outputs = defaultdict(list)
        occlusion = defaultdict(float)
        for ix in indices.split(20):
            x, rna, n = inp.batch(ix)
            logits, parts, f = net.model(x, rna, n)
            for scale, part in zip(SCALES, parts, strict=True):
                for i, side in enumerate(("path", "rna")):
                    outputs[scale, side].append(part[side][:, 0].cpu())
                    if validation:
                        for key in ("natural", "mask"):
                            outputs[scale, side, key].append(part["routes"][i][key].cpu())
            if validation:
                outputs["logits"].append(logits.cpu())
                outputs["attention"].append(f["attention"][:, 0].cpu())
                if len(ix) > 1:
                    _check_swap(net, x, rna, n, parts, f)
                for k, v in occlusion_metrics(net, x, rna, n, f).items():
                    occlusion[k] += v * len(ix) / len(indices)
        return {k: torch.cat(vals) for k, vals in outputs.items()}, dict(occlusion)

    fit, _ = collect(inp.fit, False)
    val, occlusion = collect(inp.val, True)
    roles, rates = {}, {}
    for scale in SCALES:
        keys = ("path", "rna")
        masks = {name: [val[scale, k, name] for k in keys] for name in ("natural", "mask")}
        roles[scale] = role_diagnostic([fit[scale, k] for k in keys],
                                       [val[scale, k] for k in keys], masks)
        rates[scale] = {}
        for k, raw, used in zip(keys, masks["natural"], masks["mask"]):
            rates[scale][k] = dict(raw_common=float(raw.float().mean()),
                                   raw_empty=float((~raw.any(-1)).float().mean()),
                                   raw_full=float(raw.all(-1).float().mean()),
                                   guard_rate=float((raw != used).any(-1).float().mean()))
    dense = val["dense", "path"]
    probes = pathway_metrics(fit["dense", "path"], dense, inp.train_target,
                             inp.val_target, inp.active)
    attention = attention_metrics(val["attention"], inp.length[inp.val], dense)
    return dict(validation=score(inp, val["logits"]), probe=probes, attention=attention,
                roles=roles, rates=rates, occlusion=occlusion, rna_swap_invariant=True)
