"""Fail closed on any screen mismatch, then diagnose verified frozen representations."""
import argparse
from pathlib import Path
from statistics import median

import torch

from bootstrap_intervals import intervals
from diag_metrics import diagnose_detailed
from replay_common import (add_replay_args, check_inputs, environment, inputs, inventory,
                           read_csv, read_json, require, restore, setup, sha, verify,
                           write_csv, write_json)


def gate(out):
    from synthetic_controls import summarize
    checks = read_json(out / "synthetic_summary.json")
    rows = read_csv(out / "synthetic_controls.csv")
    for row in rows:
        for key in ("original_valid", "corrected_valid", "truth"):
            require(row[key] in ("True", "False"), "Invalid boolean control")
            row[key] = row[key] == "True"
        row["seed"] = int(row["seed"])
        for key in row.keys() - {"case", "seed", "truth", "original_valid", "corrected_valid"}:
            row[key] = float(row[key])
    actual = summarize(rows)
    require(checks["passed"] and actual["passed"] and checks["checks"] == actual["checks"]
            and checks["noise_n"] == actual["noise_n"] >= 20, "Synthetic acceptance gate failed")


def replay_all(args, plan, states):
    """Hold small CPU projections only. All original endpoints must pass first."""
    snapshots = []
    with inputs(args, plan) as get:
        for patches in sorted({k[0] for k in states}):
            inp = get(patches)
            check_inputs(inp, plan)
            for key in sorted(states):
                if key[0] != patches:
                    continue
                path, _, expected = states[key]
                name = path.parent.name
                net = restore(key, states[key], inp, plan)
                raw, batch = verify(net, inp, expected, name)
                print(f"Verified {name} C={raw['c_index']:.6f} NLL={raw['nll']:.6f} "
                      f"local={raw['local_gain']:+.6f}", flush=True)
                snapshots.append((name, key, raw, batch))
                del net
            del inp
    return snapshots


def classify(rows):
    for row in rows:
        if not row["active"]:
            continue
        peers = [other for other in rows if other["pathway"] == row["pathway"] and other["active"]]
        gain = row["residual_gain_k"]
        same = sum(1 for other in peers if other["residual_gain_k"] * gain > 0)
        row["stable_across_budgets"] = same >= 3
        row["same_sign_checkpoints"] = same
        row["positive_checkpoints"] = sum(other["residual_gain_k"] > 0 for other in peers)
        row["active_checkpoints"] = len(peers)
        row["mixed_sign"] = any(other["residual_gain_k"] * gain < 0 for other in peers)


def per_pathway(name, diag, lambdas):
    threshold = median(diag["per_pathway_residual_var"][diag["per_pathway_residual_var"].isfinite()].tolist())
    for i, (a, b, r2, var) in enumerate(zip(*(diag[key].tolist() for key in
            ("per_pathway_mse0", "per_pathway_mse2", "per_pathway_linear_explain",
             "per_pathway_residual_var")), strict=True)):
        active = bool(torch.isfinite(diag["per_pathway_mse0"][i]))
        yield dict(checkpoint=name, pathway=i, active=active, mse0=a, mse2=b, residual_gain_k=a-b,
                   linear_explain_k=r2, residual_var_k=var, positive_gain=active and a > b,
                   largely_global=active and r2 > .9, noise_flag=active and var > threshold and a <= b,
                   stable_across_budgets=False, same_sign_checkpoints=0, positive_checkpoints=0,
                   active_checkpoints=0, mixed_sign=False,
                   **{f"lam{j}": float(lam[i]) if active else None for j, lam in enumerate(lambdas)})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--probe-seed", type=int, default=0)
    parser.add_argument("--bootstrap-seed", type=int, default=137)
    parser.add_argument("--n-boot", type=int, default=2000)
    add_replay_args(parser)
    args = parser.parse_args(argv)
    out = args.out.resolve()
    root = setup(args)
    require(args.n_boot >= 2000, "At least 2000 bootstrap draws required")
    for folder in (args.screen, args.data, root):
        require(not out.is_relative_to(folder.resolve()), "Keep outputs separate from original files")
    require(not (out / "replay_verified.json").exists(), "Replay already complete, use a fresh directory")
    gate(out)
    plan, states, missing = inventory(args)
    stamp = dict(plan=sha(args.screen / "screen_plan.json"),
                 states={r[0].parent.name: r[1] for r in states.values()},
                 curves=sha(args.screen / "curves.csv"), probe_seed=args.probe_seed)
    snapshots = replay_all(args, plan, states)
    require(stamp["plan"] == sha(args.screen / "screen_plan.json")
            and stamp["curves"] == sha(args.screen / "curves.csv"), "Screen changed during replay")
    rows, details, checks, boot = [], [], [], []
    for name, key, raw, batch in snapshots:
        p, w, e = key
        metrics, losses, extra, lambdas = diagnose_detailed(*batch, seed=args.probe_seed)
        current = intervals(name, losses, n_boot=args.n_boot, seed=args.bootstrap_seed)
        require(all(abs(item["estimate"] - metrics[item["metric"]]) < 1e-10 for item in current),
                "Bootstrap point estimator differs")
        boot.extend(current)
        record = dict(checkpoint=name, patches=p, warmup_epochs=w, epochs=e)
        checks.append(dict(**record, state_sha256=stamp["states"][name], stage=2,
                           independent_checkpoint=True, has_stage1_weights=False, replay_verified=True,
                           replayable_endpoint=f"stage2_epoch{e}"))
        for k in ("local_gain", "pathway_gain", "patient_gain", "matched_skill", "matched_mse", "pooled_mse"):
            raw["orig_" + k] = raw.pop(k)
        raw.pop("low_variance_fraction")
        rows.append(dict(**record, **raw, **extra, **{k: v for k, v in metrics.items()
                                                     if not torch.is_tensor(v)}))
        details.extend(per_pathway(name, metrics, lambdas))
    classify(details)
    write_csv(out / "checkpoint_inventory.csv", checks)
    write_csv(out / "original_vs_corrected_metrics.csv", rows)
    write_csv(out / "pathway_level_analysis.csv", details)
    write_json(out / "missing_endpoints.json", dict(stage1_saved=False, stage2_unsaved=missing))
    # Export only aggregate quantiles, not identifiable row-level errors.
    write_json(out / "bootstrap_fixed.json", boot)
    stamp["bootstrap_sha256"] = sha(out / "bootstrap_fixed.json")
    code = Path(__file__).resolve().parent
    write_json(out / "code_sha256.json", {p.name: sha(p) for p in sorted(code.glob("*.py"))})
    with (out / "environment.txt").open("x", encoding="utf8") as f:
        for k, value in environment(root, args.device).items():
            print(k, value, sep="=", file=f)
    write_json(out / "replay_verified.json", stamp)
    print(f"Verified {len(checks)} states. {len(missing)} stage-two endpoints have no weights.")


if __name__ == "__main__":
    main()
