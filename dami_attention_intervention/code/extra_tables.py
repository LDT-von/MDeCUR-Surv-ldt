"""Fixed-reference probe, mismatched-pathway average and paired bootstrap.

Reuses the cached feature extraction in intervention_experiment. Only the 236
fitting patients fit probes; the 59 inner-validation patients score them.
"""
import argparse
from pathlib import Path

import torch

from replay_common import add_replay_args, check_inputs, inputs, inventory, restore, setup, write_csv, write_json
from diag_metrics import diagnose_detailed
from intervention_core import SCHEMES, attention_of
from intervention_experiment import encode_cached, probe, valid_mask, _masked

N_BOOT, BOOT_SEED, MISMATCH = 2000, 137, 28


def boot_diff(a, b, n_boot=N_BOOT, seed=BOOT_SEED):
    """Patient-paired bootstrap of mean(a - b) over pathway losses."""
    d = (a - b).mean(1)
    n = d.numel()
    g = torch.Generator().manual_seed(seed)
    ix = torch.randint(n, (n_boot, n), generator=g)
    stats = d[ix].mean(1)
    return dict(estimate=float(d.mean()),
                lo=float(torch.quantile(stats, .025)), hi=float(torch.quantile(stats, .975)),
                n_boot=n_boot, seed=seed)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--only", nargs="*", default=None)
    add_replay_args(p)
    args = p.parse_args(argv)
    out = args.out.resolve()
    setup(args)
    plan, states, _ = inventory(args)
    fixed, pathway, boot = [], [], []
    with inputs(args, plan) as get:
        for patches in sorted({k[0] for k in states}):
            inp = get(patches)
            check_inputs(inp, plan)
            for key in sorted(states):
                if key[0] != patches:
                    continue
                name = states[key][0].parent.name
                if args.only and name not in args.only:
                    continue
                net = restore(key, states[key], inp, plan)
                c = encode_cached(net, inp, args.device)
                valid, validf = valid_mask(c["val"]["length"], c["val"]["tokens"].size(1)), \
                    valid_mask(c["fit"]["length"], c["fit"]["tokens"].size(1))
                dp = net.model.dense_path
                from intervention_experiment import project_dev
                losses, mse0 = {}, None
                for s in [x for x in SCHEMES if x != "J"]:
                    av = attention_of(c["val"]["tokens"], c["val"]["queries"], valid, s)
                    af = attention_of(c["fit"]["tokens"], c["fit"]["queries"], validf, s)
                    _, vp = project_dev(c["val"]["tokens"], av, dp, args.device)
                    _, fp = project_dev(c["fit"]["tokens"], af, dp, args.device)
                    _, losses_s, _, _ = diagnose_detailed(fp.double(), vp.double(), inp.train_target,
                                                          inp.val_target, inp.active, seed=0)
                    losses[s] = losses_s
                # Fixed original whole-slide reference G_ref = mean(P_original).
                a0 = attention_of(c["val"]["tokens"], c["val"]["queries"], valid, "A")
                a0f = attention_of(c["fit"]["tokens"], c["fit"]["queries"], validf, "A")
                _, p0 = project_dev(c["val"]["tokens"], a0, dp, args.device)
                _, p0f = project_dev(c["fit"]["tokens"], a0f, dp, args.device)
                g, gv = p0f.mean(1), p0.mean(1)
                for s in [x for x in SCHEMES if x != "J"]:
                    av = attention_of(c["val"]["tokens"], c["val"]["queries"], valid, s)
                    af = attention_of(c["fit"]["tokens"], c["fit"]["queries"], validf, s)
                    _, vp = project_dev(c["val"]["tokens"], av, dp, args.device)
                    _, fp = project_dev(c["fit"]["tokens"], af, dp, args.device)
                    variant_metric, _, _ = probe(fp, vp, inp, f"{name}/fixed/{s}")
                    d, dv = fp - g[:, None], vp - gv[:, None]
                    dc, dvc = fp - fp.mean(1, keepdim=True), vp - vp.mean(1, keepdim=True)
                    def gain(xf, xv):
                        m, ls, _, _ = diagnose_detailed(torch.cat([g[:, None].expand_as(xf), xf], -1),
                                                       torch.cat([gv[:, None].expand_as(xv), xv], -1),
                                                       inp.train_target, inp.val_target, inp.active, seed=0)
                        return m["residual_local_gain"], ls
                    fixed_rlg, fixed_ls = gain(d, dv)
                    centered_rlg, _ = gain(dc, dvc)
                    # M0 must be identical across interventions.
                    k = g.size(1)
                    m0, m0ls, _, _ = diagnose_detailed(g[:, None].expand(-1, inp.train_target.size(1), -1),
                                                     gv[:, None].expand(-1, inp.val_target.size(1), -1),
                                                     inp.train_target, inp.val_target, inp.active, seed=0)
                    if mse0 is None:
                        mse0 = m0ls["m0"]
                    else:
                        assert torch.equal(mse0, m0ls["m0"]), "M0 changed across interventions"
                    fixed.append(dict(checkpoint=name, patches=patches, scheme=s,
                                      fixed_residual_local_gain=fixed_rlg,
                                      centered_residual_local_gain=centered_rlg,
                                      variant_residual_local_gain=variant_metric["residual_local_gain"]))
                    # Mismatched pathways: keep fitted predictor, swap the local
                    # input of each validation patient to each other pathway.
                    for k in range(29):
                        wrong = torch.stack([losses[s]["m2"][:, (k + j) % 29] for j in range(1, 29)], 1)
                        pathway.append(dict(checkpoint=name, patches=patches, scheme=s, pathway=k,
                                            matched_mse=float(losses[s]["m2"][:, k].mean()),
                                            mismatched_mse=float(wrong.mean())))
                    boot.append(dict(checkpoint=name, patches=patches, scheme=s,
                                     **{f"diff_{m}": v for m, v in
                                        boot_diff(losses["A"]["m2"], losses[s]["m2"]).items()}))
                del net
                print("done", name, flush=True)
            del inp
    write_csv(out / "fixed_global_comparison.csv", fixed)
    write_csv(out / "pathway_level_intervention.csv", pathway)
    write_csv(out / "paired_bootstrap.csv", boot)


if __name__ == "__main__":
    main()
