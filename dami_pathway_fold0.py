"""Run the paired A/B/C/D pathology pathway experiment on one BLCA development fold."""
import argparse
import csv
import json
from pathlib import Path
import platform
from statistics import mean
import tempfile

import numpy as np
import sksurv
import torch

import comparison_fold0 as comparison
from comparison_routed import digest, json_hash
from dami_pathway_data import load
from dami_pathway_model import PathwaySurvival, VARIANTS, QUERY_SCALE
from dami_pathway_training import warmup, validate, diagnose, PATHWAY_WEIGHT
from dami_stage_reference import StageReference
from dense_routed_baseline import ROUTED_LOSS_WEIGHTS
from dense_routed_layers import PATH_ATTENTION_WINDOW


EXTRA = ("dami_pathway_fold0", "dami_pathway_data", "dami_pathway_model", "dami_pathway_training",
         "dami_pathway_metrics", "dami_pathway_occlusion", "dami_pair_warmup", "dami_joint_private",
         "dami_private_interactions", "dami_source_routing", "dami_predictive_routing",
         "dami_predictive_training", "dami_transfer_warmup", "dami_stage_reference", "evaluate_dami_roles")


def sources():
    return dict(comparison.sources(), **{s: digest(Path(__file__).with_name(s + ".py")) for s in EXTRA})


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "survival-reference", "genes", "pathways", "reference-run", "input-plan"):
        p.add_argument("--" + key, type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seeds", type=int, nargs="+", default=[3, 17, 42])
    p.add_argument("--patches", type=int, default=512)
    p.add_argument("--warmup-epochs", type=int, default=2)
    p.add_argument("--epochs", type=int, default=5, help="Stage two only")
    flags = p.add_mutually_exclusive_group()
    flags.add_argument("--resume", action="store_true", help="Skip intact jobs, restart interrupted jobs")
    flags.add_argument("--verify", action="store_true", help="Replay both endpoints of all jobs without fitting")
    flags.add_argument("--check-inputs", action="store_true", help="Read and validate development inputs only")
    args = p.parse_args(argv)
    if min(args.warmup_epochs, args.epochs, args.patches) < 1 or args.patches % PATH_ATTENTION_WINDOW:
        p.error("Positive epochs and a positive multiple of 64 patches required")
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0 or max(args.seeds) > 2**31 - 1:
        p.error("Use unique nonnegative 32-bit seeds")
    if torch.device(args.device).type not in ("cpu", "cuda"):
        p.error("Select cpu or cuda")
    if torch.device(args.device).type == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable. Select --device cpu explicitly for CPU checks")
    return args


def write(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def make_plan(args, inp, code):
    return dict(protocol="dami_pathway_blca_fold0_v1", inputs=inp.meta, splits=inp.signature,
                fit=inp.size, active=inp.active.tolist(), model_kwargs=inp.kw,
                source_sha256=code, device=args.device, versions=dict(python=platform.python_version(),
                torch=str(torch.__version__), numpy=np.__version__, sksurv=sksurv.__version__),
                settings=dict(fold=0, endpoint="DSS", time_unit="months", patches=args.patches,
                              seeds=args.seeds, warmup_epochs=args.warmup_epochs, epochs=args.epochs,
                              reserve_seed=3, reserved=8, selection="prespecified_last", synergy=False,
                              variants=list(VARIANTS), dynamic=["B", "D"], supervised=["C", "D"],
                              query_scale=QUERY_SCALE, stage1_expression_weight=PATHWAY_WEIGHT,
                              margin_weights=[.05, .05], lr=.0005, weight_decay=.0005, alpha=.5,
                              batch=20, minimum=17, auxiliary=ROUTED_LOSS_WEIGHTS))


def replay(path, args, inp, seed, arm, stage, token):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if (ck["key"] != [token, seed, arm, stage] or ck["net"]["variant"] != arm
            or ck["net"]["model_kwargs"] != inp.kw):
        raise RuntimeError("Checkpoint belongs to a different run")
    net = PathwaySurvival.restore(ck["net"], args.device)
    return validate(net, inp)


def check_scores(previous, current):
    for key in ("c_index", "nll"):
        if not np.isclose(previous[key], current[key], atol=1e-6, rtol=1e-6):
            raise RuntimeError(f"Checkpoint replay differs on {key}")


def train_job(folder, args, inp, seed, arm, token):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    net = PathwaySurvival(inp.kw, arm).to(args.device)
    net.model.rna_noise_mask.copy_(inp.mask)
    net.calibrate(inp.refs)
    history, endpoints = [], {}
    alignment = None
    for stage, epochs in enumerate((args.warmup_epochs, args.epochs), 1):
        opt = net.optimizer()
        for epoch in range(epochs):
            batches = inp.batches(generator)
            aug = seed * 1000 + len(history) + 1
            if stage == 1:
                log = warmup(net, opt, inp, batches, aug, epoch, epochs)
            else:
                log = net.train_epoch(opt, (inp.training(ix, aug) for ix in batches))
                log["mean_shift"] = alignment.update(net, inp.named())
            scores = validate(net, inp)
            row = dict(stage=stage, epoch=epoch + 1, validation=scores, training=log,
                       order_sha256=json_hash([ix.tolist() for ix in batches]))
            write(folder / f"stage{stage}_epoch{epoch+1:03}.json", row)
            history.append(row)
            print(f"{arm} seed={seed} stage={stage} epoch={epoch+1}/{epochs} "
                  f"val C={scores['c_index']:.5f} NLL={scores['nll']:.5f}", flush=True)
        path = folder / f"stage{stage}.pt"
        torch.save(dict(key=[token, seed, arm, stage], net=net.checkpoint()), path)
        result = diagnose(net, inp)
        check_scores(scores, result["validation"])
        check_scores(scores, replay(path, args, inp, seed, arm, stage, token))
        endpoints[str(stage)] = result
        if stage == 1:
            alignment = StageReference.capture(net, inp.named())
    if any(not any(g[k] is not None and g[k] > 0 for e in history if e["stage"] == 1
                   for g in e["training"]["gradients"])
           for k, enabled in (("query", net.dynamic), ("readout", net.supervised)) if enabled):
        raise RuntimeError("An enabled pathway branch received no nonzero gradient")
    report = dict(plan_hash=token, seed=seed, variant=arm, endpoints=endpoints,
                  order_sha256=json_hash([row["order_sha256"] for row in history]))
    write(folder / "report.json", report)
    write(folder / "complete.json", {p.name: digest(p) for p in sorted(folder.iterdir())})
    return report


def run_job(args, inp, seed, arm, token):
    dest = args.out / f"seed{seed}_{arm}"
    if dest.exists():
        expected = {"report.json", "stage1.pt", "stage2.pt"}
        for stage, epochs in enumerate([args.warmup_epochs, args.epochs], 1):
            expected.update(f"stage{stage}_epoch{j+1:03}.json" for j in range(epochs))
        hashes = read(dest / "complete.json")
        if set(hashes) != expected or any(digest(dest / f) != hashes[f] for f in expected):
            raise RuntimeError(f"Changed artifacts in {dest}")
        report = read(dest / "report.json")
        if (report["plan_hash"], report["seed"], report["variant"]) != (token, seed, arm):
            raise RuntimeError("Job identity differs")
        if args.verify:
            for stage in (1, 2):
                scores = replay(dest / f"stage{stage}.pt", args, inp, seed, arm, stage, token)
                check_scores(report["endpoints"][str(stage)]["validation"], scores)
        print(f"Checked {dest.name}", flush=True)
        return report
    if args.verify:
        raise RuntimeError(f"Missing completed job {dest.name}")
    # A crash leaves an isolated attempt. Completed directories are never overwritten.
    work = Path(tempfile.mkdtemp(prefix=f".{dest.name}_", dir=args.out))
    result = train_job(work, args, inp, seed, arm, token)
    work.rename(dest)
    return result


def summarize(reports, seeds):
    rows, paired = [], []
    for stage in ("1", "2"):
        for seed in seeds:
            group = {r["variant"]: r for r in reports if r["seed"] == seed}
            if len({r["order_sha256"] for r in group.values()}) != 1:
                raise RuntimeError("Patient order differs across arms")
            values = {}
            for arm in VARIANTS:
                e = group[arm]["endpoints"][stage]
                p = e["probe"]
                values[arm] = dict(**e["validation"], **e["attention"], **e["occlusion"],
                                   **{key: p[key] for key in ("matched_mse", "pooled_mse",
                                                              "local_gain", "pathway_gain", "patient_gain")})
                rows.append(dict(stage=int(stage), seed=seed, variant=arm, **values[arm]))
            for a, b in (("C", "A"), ("B", "A"), ("D", "C"), ("D", "B"), ("D", "A")):
                paired.append(dict(stage=int(stage), seed=seed, contrast=a+"-"+b,
                                   **{k: values[a][k] - values[b][k] for k in values[a]}))
    means = []
    for stage in (1, 2):
        for arm in VARIANTS:
            subset = [r for r in rows if r["variant"] == arm and r["stage"] == stage]
            means.append(dict(stage=stage, variant=arm, **{
                k: mean(r[k] for r in subset) for k in subset[0] if k not in ("stage", "seed", "variant")}))
    return dict(rows=rows, paired=paired, means=means)


def main(argv=None):
    args = parse(argv)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if torch.device(args.device).type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    code = sources()
    inp = load(args)
    plan = make_plan(args, inp, code)
    token = json_hash(plan)
    print(f"BLCA fold 0 | fit={inp.size} reserve=8 val={len(inp.val)} "
          f"active={int(inp.active.sum())}/29 plan={token}", flush=True)
    if args.check_inputs:
        return
    plan_path = args.out / "plan.json"
    if args.resume or args.verify:
        if read(plan_path) != plan:
            raise RuntimeError("Inputs, source or settings differ from the original plan")
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        write(plan_path, plan)
    reports = [run_job(args, inp, seed, arm, token) for seed in args.seeds for arm in VARIANTS]
    if sources() != code or read(plan_path) != plan:
        raise RuntimeError("Source or plan changed during execution")
    summary = dict(plan_hash=token, **summarize(reports, args.seeds))
    target = args.out / "summary.json"
    if target.exists():
        if read(target) != summary:
            raise RuntimeError("Existing summary differs")
    elif args.verify:
        raise RuntimeError("Summary missing")
    else:
        write(target, summary)
    for name in ("rows", "paired", "means"):
        path = args.out / ("summary.csv" if name == "rows" else name + ".csv")
        records = summary[name]
        if not path.exists() and not args.verify:
            with path.open("x", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows(records)
        with path.open(encoding="utf-8", newline="") as f:
            if list(csv.DictReader(f)) != [{k: str(v) for k, v in row.items()} for row in records]:
                raise RuntimeError(f"Results differ from {path}")
    print(f"Verified {len(reports)} jobs | {target}", flush=True)


if __name__ == "__main__":
    main()
