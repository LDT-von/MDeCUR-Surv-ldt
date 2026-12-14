"""Matched vs all-28 mismatched local inputs for a fixed per-pathway predictor.

For pathway k the ridge predictor is fitted on [G_ref, R_k] with the same
fit-patient 5-fold CV grid as diag_metrics, then applied unchanged to validation
patients with [G_ref, R_k] (matched) and [G_ref, R_j] for every j != k.
The predictor is never refitted on the swapped input.
"""
import argparse
from pathlib import Path

import torch

from replay_common import add_replay_args, check_inputs, inputs, inventory, restore, setup, write_csv
from diag_metrics import GRID, _folds, _pick, _predict
from intervention_core import attention_of
from intervention_experiment import encode_cached, project_dev, valid_mask


def ridge_pathway(g, gv, d, dv, y_fit):
    """Return [K, N_val] matched predictions and [K, 28, N_val] swapped ones."""
    folds = _folds(len(g), 0)
    k = d.size(1)
    matched, swapped = [], []
    for i in range(k):
        x = torch.cat([g, d[:, i]], -1)[None]
        xv = torch.cat([gv, dv[:, i]], -1)[None]
        y = y_fit[:, i:i + 1].T.unsqueeze(-1)          # [1, N_fit, 1]
        lam = _pick(x, y, folds)
        pred, = _predict(x, y, xv)
        matched.append(pred[0].reshape(-1))
        # Stack on the pathway axis first so the flattened result is
        # [28 pathways x N_val] in (other pathway, patient) order.
        others = torch.stack([torch.cat([gv, dv[:, j]], -1) for j in range(k) if j != i], 0)
        swapped.append(_predict(x, y, others)[0][lam].reshape(len(others), -1))
    return torch.stack(matched), torch.stack(swapped)


def boot(a, b, n_boot=2000, seed=137):
    d = (b - a).mean()
    g = torch.Generator().manual_seed(seed)
    ix = torch.randint(a.size(1), (n_boot, a.size(1)), generator=g)
    stats = (b[:, ix] - a[:, ix]).mean(1)
    return dict(estimate=float(d), lo=float(torch.quantile(stats, .025)),
                hi=float(torch.quantile(stats, .975)), n_boot=n_boot, seed=seed)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--scheme", default="A")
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
                av = attention_of(c["val"]["tokens"], c["val"]["queries"], valid, args.scheme)
                af = attention_of(c["fit"]["tokens"], c["fit"]["queries"], validf, args.scheme)
                pv, _ = project_dev(c["val"]["tokens"], av, net.model.dense_path, args.device)
                pf, _ = project_dev(c["fit"]["tokens"], af, net.model.dense_path, args.device)
                g, gv = pf.mean(1).double(), pv.mean(1).double()
                d, dv = pf - g[:, None], pv - gv[:, None]
                matched, swapped = ridge_pathway(g, gv, d.double(), dv.double(),
                                                 inp.train_target.double())
                t = inp.val_target.double().T                    # [K, N_val]
                err_m = (matched - t).square()
                err_s = (swapped - t[:, None]).square().mean(1)   # mean over 28 mismatches
                rows.append(dict(checkpoint=name, patches=patches, scheme=args.scheme,
                                 matched_mse=float(err_m.mean()),
                                 mismatched_mse=float(err_s.mean()),
                                 **boot(err_m, err_s)))
                del net
                print("done", name, flush=True)
            del inp
    write_csv(args.out / "pathway_level_intervention.csv", rows)


if __name__ == "__main__":
    main()
