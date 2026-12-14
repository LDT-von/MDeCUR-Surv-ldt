"""Whole-slide reference from the plain mean of valid Transformer patch tokens.

G_patch8 = dense_path(mean(tokens)) and G_patch16 = mean(tokens) are fixed
references; each intervention's local deviation is probed against them.
"""
import argparse
from pathlib import Path

import torch

from replay_common import add_replay_args, check_inputs, inputs, inventory, restore, setup, write_csv
from diag_metrics import diagnose_detailed
from intervention_core import SCHEMES, attention_of
from intervention_experiment import encode_cached, project_dev, valid_mask


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    add_replay_args(p)
    args = p.parse_args(argv)
    setup(args)
    plan, states, _ = inventory(args)
    rows = []
    with inputs(args, plan) as get:
        for patches in sorted({k[0] for k in states}):
            inp = get(patches)
            check_inputs(inp, plan)
            for key in sorted(states):
                if key[0] != patches:
                    continue
                name = states[key][0].parent.name
                net = restore(key, states[key], inp, plan)
                c = encode_cached(net, inp, args.device)
                valid, validf = valid_mask(c["val"]["length"], c["val"]["tokens"].size(1)), \
                    valid_mask(c["fit"]["length"], c["fit"]["tokens"].size(1))
                for tag, tok in (("fit", c["fit"]["tokens"]), ("val", c["val"]["tokens"])):
                    pass
                vm = valid.float()[:, :, None]
                vmf = validf.float()[:, :, None]
                mean16 = (c["val"]["tokens"] * vm).sum(1) / vm.sum(1)
                mean16f = (c["fit"]["tokens"] * vmf).sum(1) / vmf.sum(1)
                with torch.no_grad():
                    mean8 = net.model.dense_path(mean16.to(args.device)).cpu()
                    mean8f = net.model.dense_path(mean16f.to(args.device)).cpu()
                for s in [x for x in SCHEMES if x != "J"]:
                    av = attention_of(c["val"]["tokens"], c["val"]["queries"], valid, s)
                    af = attention_of(c["fit"]["tokens"], c["fit"]["queries"], validf, s)
                    _, pv = project_dev(c["val"]["tokens"], av, net.model.dense_path, args.device)
                    _, pf = project_dev(c["fit"]["tokens"], af, net.model.dense_path, args.device)
                    for ref_name, g, gv in (("patch8", mean8f, mean8),):
                        d, dv = pf - g[:, None], pv - gv[:, None]
                        m, _, _, _ = diagnose_detailed(
                            torch.cat([g[:, None].expand_as(d), d], -1),
                            torch.cat([gv[:, None].expand_as(dv), dv], -1),
                            inp.train_target, inp.val_target, inp.active, seed=0)
                        base, _, _, _ = diagnose_detailed(g[:, None].expand(-1, inp.train_target.size(1), -1),
                                                         gv[:, None].expand(-1, inp.val_target.size(1), -1),
                                                         inp.train_target, inp.val_target, inp.active, seed=0)
                        rows.append(dict(checkpoint=name, patches=patches, scheme=s, reference=ref_name,
                                         residual_local_gain=m["residual_local_gain"],
                                         global_mse=base["global_mse"]))
                    # Raw 16-d patch mean is only a whole-slide baseline: it cannot be
                    # subtracted from the 8-d dense features.
                    m16, _, _, _ = diagnose_detailed(mean16f[:, None].expand(-1, inp.train_target.size(1), -1),
                                                     mean16[:, None].expand(-1, inp.val_target.size(1), -1),
                                                     inp.train_target, inp.val_target, inp.active, seed=0)
                    rows.append(dict(checkpoint=name, patches=patches, scheme=s, reference="patch16_global_only",
                                     residual_local_gain=float("nan"), global_mse=m16["global_mse"]))
                del net
                print("done", name, flush=True)
            del inp
    write_csv(args.out / "patch_mean_comparison.csv", rows)


if __name__ == "__main__":
    main()
