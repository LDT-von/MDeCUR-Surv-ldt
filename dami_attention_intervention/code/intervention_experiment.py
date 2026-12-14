"""Frozen attention-read interventions with fixed whole-slide references.

For each saved weight: one forward pass per patient to cache reference patch
tokens, dynamic queries and lengths, then all interventions are computed on the
cached tensors. Probes are CPU float64 and fit on the 236 fitting patients only.
The 59 inner-validation patients are used for scoring only.
"""
import argparse
import json
import math
from pathlib import Path

import torch

from replay_common import (add_replay_args, check_inputs, inputs, inventory, read_json, require,
                           restore, setup, sha, write_csv, write_json)
from diag_metrics import diagnose_detailed
from intervention_core import (SCHEMES, attention_of, logits_of, matched_random, project,
                               random_queries)
import attention_diagnostics as ad

PROBE_SEED = 0
BOOT_SEED = 137
N_BOOT = 2000
J_SEEDS = tuple(range(10))
CHECKPOINTS = ("p512_w5_s5", "p1024_w5_s5", "p512_w5_s20")


@torch.no_grad()
def encode_cached(net, inp, device):
    """One forward pass per split: reference-view tokens, dynamic queries, lengths."""
    net.eval()
    out = {}
    for tag, indices in (("fit", inp.fit), ("val", inp.val)):
        tokens, lengths, dynq, base = [], [], [], []
        for ix in indices.split(20):
            x, r, n = inp.batch(ix)
            b, v, nn, _ = x.shape
            w = 64
            valid = torch.arange(nn, device=n.device)[None, :] < n[:, None]
            padding = ~valid.reshape(b, 1, -1, w).expand(-1, v, -1, -1).reshape(-1, w)
            padding[:, 0] &= ~padding.all(-1)
            embedded = net.model.patch_encoder(x.masked_fill(~valid[:, None, :, None], 0)).reshape(-1, w, net.model.hidden)
            tok = net.model.fusion(embedded, src_key_padding_mask=padding).reshape(b, v, nn, net.model.hidden)
            queries = net.model.pathway_queries.expand(b, v, -1, -1)
            slide = tok.masked_fill(~valid[:, None, :, None], 0).sum(2) / n[:, None, None].to(tok)
            residual = net.model.query_residual(slide).reshape_as(queries)
            queries = queries + 0.02 * residual.tanh()
            tokens.append(tok[:, 0].cpu())
            lengths.append(n.cpu())
            dynq.append(queries[:, 0].cpu())
            base.append(net.model.pathway_queries.expand(b, v, -1, -1)[:, 0].detach().cpu())
        out[tag] = dict(tokens=torch.cat(tokens), length=torch.cat(lengths),
                        queries=torch.cat(dynq), base=torch.cat(base))
    return out


def valid_mask(length, n):
    return torch.arange(n)[None, :] < length[:, None]


def project_dev(tokens, attention, dense_path, device):
    """Dense projection on GPU, results returned on CPU for the float64 probes."""
    weight = attention.to(device)
    patches = tokens.to(device)
    pooled = torch.einsum("bkn,bnh->bkh", weight, patches)
    proj = dense_path(pooled)
    return pooled.cpu(), proj.cpu()


def geometry(att):
    """Reuse the prior attention geometry definitions on one intervention."""
    a = att.double()
    eff = a.square().sum(-1).reciprocal()
    k = a.size(1)
    weights = torch.arange(k - 1, -1, -1, dtype=a.dtype)
    overlap = (a.sort(1).values.sum(-1) @ weights).mean() / (k * (k - 1) / 2)
    return dict(effective_patch_fraction=float((eff / a.size(-1)).mean().clamp(0, 1)),
                mean_pairwise_overlap=float(overlap.clamp(0, 1)),
                normalized_entropy=float((torch.special.entr(a).sum(-1) /
                                          math.log(max(a.size(-1), 2))).mean().clamp(0, 1)),
                max_weight_fraction=float(a.max(-1).values.mean()))


def probe(fit_p, val_p, inp, tag=""):
    if (fit_p.ndim != 3 or fit_p.shape[1:] != val_p.shape[1:] or fit_p.size(1) < 2
            or len(fit_p) < 20 or len(val_p) < 2):
        raise ValueError(f"probe {tag}: fit{tuple(fit_p.shape)} val{tuple(val_p.shape)}")
    metrics, losses, extra, _ = diagnose_detailed(fit_p.double(), val_p.double(),
                                                  inp.train_target, inp.val_target,
                                                  inp.active, seed=PROBE_SEED)
    keep = ("original_local_gain", "residual_local_gain", "residual_pathway_gain",
            "residual_patient_gain", "matched_skill", "noise_control_gain",
            "nonlinear_global_mse", "linear_explain", "residual_variance",
            "residual_effective_rank")
    return {k: metrics[k] for k in keep}, extra, metrics


def fixed_reference(raw, fit_p, val_p, inp):
    """M0 fixed to G_ref (raw pathway mean of the original attention)."""
    g, gv = raw["fit"].mean(1), raw["val"].mean(1)
    d, dv = fit_p - g[:, None], val_p - gv[:, None]
    m0, _, _, _ = diagnose_detailed(raw["fit"], raw["val"], inp.train_target, inp.val_target,
                                    inp.active, seed=PROBE_SEED)
    m2, _, _, _ = diagnose_detailed(
        torch.cat([g[:, None].expand_as(d), d], -1), torch.cat([gv[:, None].expand_as(dv), dv], -1),
        inp.train_target, inp.val_target, inp.active, seed=PROBE_SEED)
    return None


def run_one(name, key, record, args, plan, out):
    net = None
    result = {}
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", nargs="*", default=None, help="Checkpoint names to run")
    add_replay_args(parser)
    args = parser.parse_args(argv)
    out = args.out.resolve()
    root = setup(args)
    plan, states, missing = inventory(args)
    require(not (out / "intervention_done.json").exists(), "Intervention already complete")
    names = [r[0].parent.name for r in states.values()]
    targets = [n for n in names if args.only is None or n in args.only]
    logits_rows, summary_rows, fixed_rows, patch_rows, random_rows, pre_post_rows, pathway_rows = ([] for _ in range(7))
    boot_inputs = {}
    with inputs(args, plan) as get:
        for patches in sorted({k[0] for k in states}):
            inp = get(patches)
            check_inputs(inp, plan)
            for key in sorted(states):
                if key[0] != patches or states[key][0].parent.name not in targets:
                    continue
                name = states[key][0].parent.name
                net = restore(key, states[key], inp, plan)
                cached = encode_cached(net, inp, args.device)
                valid = valid_mask(cached["val"]["length"], cached["val"]["tokens"].size(1))
                validf = valid_mask(cached["fit"]["length"], cached["fit"]["tokens"].size(1))
                dense_path = net.model.dense_path
                base = cached["val"]["base"][0]
                # S0: original attention logits statistics (per patient/pathway spread).
                tok = cached["val"]["tokens"].double()
                q = cached["val"]["queries"].double()
                logits = logits_of(tok, q, "A")
                vmask = valid[:, None, :]
                sel = logits.masked_select(vmask)
                spread = logits
                std_within = _masked(spread, vmask, lambda z: z.std(-1)).mean()
                rng = _masked(spread, vmask, lambda z: z.max(-1).values - z.min(-1).values).mean()
                p95p05 = _masked(spread, vmask, lambda z: z.quantile(0.95, -1) - z.quantile(0.05, -1)).mean()
                # Predicted logit variance from Q^T Cov(H) Q / (sqrt(d)*0.2)^2.
                h = tok.size(-1)
                cov = torch.stack([(tok[i] - tok[i].mean(0)).T @ (tok[i] - tok[i].mean(0)) /
                                   max(int(valid[i].sum()), 1) for i in range(len(tok))])
                qd = q.mean(0)  # query varies per patient; use per-patient query
                pred_var = torch.stack([torch.einsum("kh,hg,kg->k", q[i], cov[i], q[i])
                                        for i in range(len(q))]) / (h * 0.2 ** 2)
                logits_rows.append(dict(checkpoint=name, patches=patches,
                                        query_norm=float(q.norm(dim=-1).mean()),
                                        query_norm_median=float(q.norm(dim=-1).median()),
                                        base_query_norm=float(base.norm(dim=-1).mean()),
                                        dynamic_ratio=float((q.norm(dim=-1) / base.norm(dim=-1)).mean()),
                                        token_norm=float(tok.norm(dim=-1).mean()),
                                        logits_std_within=float(std_within),
                                        logits_range=float(rng), logits_p95_p05=float(p95p05),
                                        logits_total_std=float(sel.std()),
                                        predicted_logit_var=float(pred_var.mean()),
                                        actual_logit_var_within=float(_masked(spread, vmask, lambda z: z.var(-1)).mean())))
                schemes = [s for s in SCHEMES if s != "J"]
                atts = {s: attention_of(cached["val"]["tokens"], cached["val"]["queries"], valid, s)
                        for s in schemes}
                raw0 = project_dev(cached["val"]["tokens"], atts["A"], dense_path, args.device)
                pooled0, proj0 = raw0
                for s in schemes:
                    att = atts[s]
                    pooled, proj = project_dev(cached["val"]["tokens"], att, dense_path, args.device)
                    geo = geometry(att)
                    # Cross-view dense projection for fit patients is not recomputed
                    # for geometry; probes use cached fit tokens with the same scheme.
                    fit_att = attention_of(cached["fit"]["tokens"], cached["fit"]["queries"], validf, s)
                    _, fit_proj = project_dev(cached["fit"]["tokens"], fit_att, dense_path, args.device)
                    val_proj = proj.double()
                    met, extra, full = probe(fit_proj, val_proj, inp, f"{name}/{s}")
                    summary_rows.append(dict(checkpoint=name, patches=patches, scheme=s, **geo, **met, **extra))
                    pre_post_rows.append(dict(
                        checkpoint=name, patches=patches, scheme=s,
                        pre_cosine=ad._cos(pooled.double()), post_cosine=ad._cos(proj.double()),
                        pre_rank=float(torch.linalg.matrix_rank(pooled.double()).double().mean()),
                        post_rank=float(torch.linalg.matrix_rank(proj.double()).double().mean()),
                        pre_local_gain=_pre_local_gain(cached, inp, s, valid, validf),
                        post_local_gain=met["residual_local_gain"]))
                    if s == "A":
                        boot_inputs[name] = full
                # Random query controls matched to A..H concentration.
                gen = torch.Generator().manual_seed(0)
                for s in schemes:
                    target = geometry(atts[s])["effective_patch_fraction"]
                    for seed in J_SEEDS:
                        g = torch.Generator().manual_seed(seed)
                        att_j, temp, _ = matched_random(cached["val"]["tokens"],
                                                       cached["val"]["queries"], valid, target, g)
                        fit_j, _, _ = matched_random(cached["fit"]["tokens"],
                                                    cached["fit"]["queries"], validf,
                                                    target, torch.Generator().manual_seed(seed))
                        _, fit_proj = project_dev(cached["fit"]["tokens"], fit_j, dense_path, args.device)
                        _, val_proj = project_dev(cached["val"]["tokens"], att_j, dense_path, args.device)
                        met, extra, _ = probe(fit_proj, val_proj, inp, f"{name}/J{s}/seed{seed}")
                        random_rows.append(dict(checkpoint=name, patches=patches, matched_to=s,
                                                seed=seed, temperature=temp,
                                                effective_patch_fraction=geometry(att_j)["effective_patch_fraction"],
                                                residual_local_gain=met["residual_local_gain"],
                                                residual_pathway_gain=met["residual_pathway_gain"],
                                                matched_skill=met["matched_skill"]))
                del net
                print(f"done {name}", flush=True)
            del inp
    for fn, rows in (("attention_logits_statistics.csv", logits_rows),
                     ("attention_intervention_summary.csv", summary_rows),
                     ("pre_post_projection_comparison.csv", pre_post_rows),
                     ("random_query_controls.csv", random_rows)):
        write_csv(out / fn, rows)
    write_json(out / "intervention_done.json", dict(checkpoints=targets, probe_seed=PROBE_SEED))


def _masked(x, mask, fn):
    """Apply fn along the last axis using only valid entries of each patient row."""
    rows = []
    for i in range(x.size(0)):
        rows.append(fn(x[i][:, mask[i].reshape(-1)]))
    return torch.stack(rows)


def _pre_local_gain(cached, inp, scheme, valid, validf):
    fit_att = attention_of(cached["fit"]["tokens"], cached["fit"]["queries"], validf, scheme)
    val_att = attention_of(cached["val"]["tokens"], cached["val"]["queries"], valid, scheme)
    fit_pre = torch.einsum("bkn,bnh->bkh", fit_att, cached["fit"]["tokens"]).double()
    val_pre = torch.einsum("bkn,bnh->bkh", val_att, cached["val"]["tokens"]).double()
    m, _, _, _ = diagnose_detailed(fit_pre, val_pre, inp.train_target, inp.val_target,
                                   inp.active, seed=PROBE_SEED)
    return m["residual_local_gain"]


if __name__ == "__main__":
    main()
