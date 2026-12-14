"""Locked-budget, developmental DAMI comparison. Never load outer validation arrays."""
import argparse
from collections import defaultdict
from copy import copy
import csv
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from dami_conditional_evidence import (MODES, apply_route, crossfit, expression_residual,
                                       heldout_evidence, patch_means)
from dami_conditional_metrics import explain, interval, patient_scores, probe
from dami_conditional_model import (ResidualWarmup, channels, checkpoint, extract,
                                    fit_head, predict)
from dami_conditional_stats import compare
from dami_pathway_model import PathwaySurvival
from dami_pathway_training import warmup
from dami_screen_inputs import screen_inputs
from dami_stage_reference import StageReference
from screen_dami_pathways import source_hashes


def write(path, value):
    with path.open("x", encoding="utf8") as f:
        json.dump(value, f, indent=2, allow_nan=False)


def checked(plan, inp):
    s = plan["settings"]
    if (plan["protocol"] != "dami_pathway_inner_v1" or s["variant"] != "D"
            or (s["seed"], s["split_seed"], s["inner_fraction"]) != (3, 137, .2)
            or (plan["fit"], plan["inner"], plan["inner_events"]) != (236, 59, 19)
            or plan["sources"] != source_hashes()
            or inp.meta != plan["inputs"] or inp.signature != plan["splits"]
            or (inp.size, len(inp.val), int(inp.event.sum())) != (236, 59, 19)):
        raise ValueError("Original screen plan and inner cohort must match exactly")


def anchor(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        hits = [row for row in csv.DictReader(f) if tuple(int(row[k]) for k in
                ("patches", "warmup_epochs", "stage", "epoch")) == (512, 5, 2, 5)]
    if len(hits) != 1:
        raise ValueError("Need exactly one p512_w5_s5 anchor")
    return {k: float(hits[0][k]) for k in ("c_index", "nll")}


def focus(summary, expected):
    actual = summary["arms"]["original_D"]["per_seed"][0]
    diff = {k: abs(actual[k]-v) for k, v in expected.items()}
    ok = all(v <= 1e-5 for v in diff.values())
    candidate = "residual/adaptive"
    refs = ["residual/fixed", "residual/shuffled", "residual/global", "residual/dense",
            "residual/private", "absolute/adaptive", "centered/adaptive", "original_D"]
    comparisons = {row["reference"]: row for row in summary["comparisons"]
                   if row["candidate"] == candidate and row["reference"] in refs}
    effects = summary["mechanism"]
    keys = ["residual/local", "residual/matched", "residual/versus_noise",
            "residual/versus_nonlinear", "residual_minus_centered/local",
            "residual_minus_absolute/local", "original_D/stage2_minus_stage1"]
    keys.extend(candidate+"/excess_"+scale+"_"+side for scale in ("global", "dense")
                for side in ("path", "rna"))
    return dict(scope="exploratory BLCA inner only", anchor_matches=ok, absolute_error=diff,
                candidate=summary["arms"][candidate],
                mechanism={k: effects[k] for k in keys},
                contrasts=[comparisons[k] for k in refs])


def training_targets(inp, subtract_global=True):
    local = copy(inp)
    target = inp.train_target.double().clone()
    if subtract_global:
        # inp.fit is the leading block. Do not duplicate all WSI bags.
        mean = patch_means(inp.x[:inp.size], inp.length[:inp.size])
        target = expression_residual(mean, target)
    target[:, inp.active] -= target[:, inp.active].mean(1, keepdim=True)
    local.train_target = target.float()
    return local


def _orders(inp, seed, w, s):
    stream = torch.Generator().manual_seed(seed)
    order = [list(inp.batches(stream)) for _ in range(w+s)]
    return order[:w], order[w:]


def stage_one(inp, supervised, seed, name, order):
    torch.manual_seed(seed)
    cls = ResidualWarmup if name in ("residual", "centered") else PathwaySurvival
    net = cls(inp.kw, "B" if name == "none" else "D").to(inp.device)
    net.model.rna_noise_mask.copy_(inp.mask)
    net.calibrate(inp.refs)
    opt = net.optimizer()
    data = supervised.get(name, inp)
    history = [warmup(net, opt, data, batch, seed*1000+i+1, i, len(order))
               for i, batch in enumerate(order)]
    return net, history


def original_continuation(net, inp, order, seed, w):
    align = StageReference.capture(net, inp.named())
    opt, history = net.optimizer(), []
    for j, rows in enumerate(order):
        aug = seed*1000+w+j+1
        history.append(net.train_epoch(opt, (inp.training(ix, aug) for ix in rows)))
        align.update(net, inp.named())
    net.eval()
    with torch.no_grad():
        logits = torch.cat([net(*inp.batch(ix))["logits"].cpu() for ix in inp.val.split(20)])
    return logits, history


def _save_replay(path, state, inp, reference):
    torch.save(state, path)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    replay = torch.cat([predict(saved, *inp.batch(ix))["logits"] for ix in inp.val.split(20)])
    torch.testing.assert_close(replay, reference, atol=1e-5, rtol=1e-5)
    return float((replay-reference).abs().max())


def run(inp, out, seeds=(3, 17, 42), w=5, s=5):
    """Called on the locked BLCA inner split or generated fixtures."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    if inp.size < 20 or len(set(seeds)) != len(seeds) or not seeds or min(w, s) < 1:
        raise ValueError("Invalid fit count, seeds, or budget")
    local = dict(residual=training_targets(inp), centered=training_targets(inp, False))
    scores, mechanisms = defaultdict(list), defaultdict(list)
    for seed in seeds:
        first, second = _orders(inp, seed, w, s)
        current = {}
        for name in ("none", "absolute", "centered", "residual"):
            print(f"seed={seed} supervision={name}", flush=True)
            dest = out/f"seed_{seed}_{name}"
            dest.mkdir()
            net, history = stage_one(inp, local, seed, name, first)
            torch.save(net.checkpoint(), dest/"stage1.pt")
            pair, _ = extract(net, inp, inp.fit)
            held, attention = extract(net, inp, inp.val)
            # Pair the complete set of controls at the very same frozen encoder.
            train, deployment = crossfit(pair)
            fitted = {m: fit_head(train[m], inp.y[inp.fit], inp.c[inp.fit], second) for m in MODES}
            validation = {m: apply_route(deployment[m], held, m) for m in MODES}
            gain = heldout_evidence(pair, held)
            report, effects = probe(inp, pair, held, attention)
            current[name] = effects["local"]
            for metric, vec in effects.items():
                mechanisms[name+"/"+metric].append(vec)
            results = dict(warmup=history, expression=report, routes={})
            for mode in MODES:
                route, (head, curve) = validation[mode], fitted[mode]
                with torch.no_grad():
                    logits, parts = head(channels(route))
                    torch.testing.assert_close(head.intercept+parts.sum((1, 2, 3))[:, None], logits)
                key = name+"/"+mode
                scores[key].append(patient_scores(inp, logits))
                summary, credit = explain(route, parts, gain, validation["fixed"]["weight"])
                for k, vec in credit.items():
                    mechanisms[key+"/excess_"+k].append(vec)
                state = checkpoint(net, deployment[mode], mode, head)
                # Replay uses fresh model instances; do not perturb the D continuation RNG.
                with torch.random.fork_rng(devices=[]):
                    error = _save_replay(dest/(mode+".pt"), state, inp, logits)
                results["routes"][mode] = dict(train_nll=curve, replay_error=error, **summary)
            if name == "absolute":
                # Same schedule as the original D screen. It retains end-to-end
                # tuning, unlike the factorial frozen-encoder comparisons.
                logits, trace = original_continuation(net, inp, second, seed, w)
                scores["original_D"].append(patient_scores(inp, logits))
                results["original_continuation"] = trace
                torch.save(net.checkpoint(), dest/"original_stage2.pt")
                full, _ = extract(net, inp, inp.fit)
                held_full, a = extract(net, inp, inp.val)
                results["original_probe"], delta = probe(inp, full, held_full, a)
                mechanisms["original_D/local"].append(delta["local"])
                mechanisms["original_D/stage2_minus_stage1"].append(delta["local"]-effects["local"])
            write(dest/"aggregate.json", results)
        for other in ("none", "absolute", "centered"):
            mechanisms["residual_minus_"+other+"/local"].append(current["residual"]-current[other])
    arrays = {k: tuple(np.stack(t) for t in zip(*v)) for k, v in scores.items()}
    # List reference first so every contrast to residual/adaptive has consistent signs.
    arrays = {"original_D": arrays.pop("original_D"), **arrays}
    summary = compare(arrays, inp.time, inp.event)
    summary.update(seeds=list(seeds), warmup=w, stage2=s, patches=inp.patches,
                   fit=inp.size, mechanism={k: interval(v) for k, v in mechanisms.items()})
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--screen-plan", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error("Choose a fresh output directory")
    if args.dry_run:
        print("BLCA inner only, 512 patches, 3 seeds, 4 warmups x 6 heads + original D, 5+5 epochs")
        return
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    source = args.screen_plan.read_bytes()
    plan = json.loads(source)
    curve_path = args.screen_plan.with_name("curves.csv")
    expected = anchor(curve_path)
    config = SimpleNamespace(device=args.device, split_seed=137, inner_fraction=.2, input_plan=None,
                             manifest=args.data/"manifest.csv", genes=args.data/"genes.txt",
                             survival_reference=args.data/"survival_reference.csv",
                             pathways=args.data/"pathways.gmt")
    with screen_inputs(config) as get:
        inp = get(512)
        checked(plan, inp)
        summary = run(inp, args.out)
    if (args.screen_plan.read_bytes() != source or expected != anchor(curve_path)
            or source_hashes() != plan["sources"]):
        raise RuntimeError("Source plan, baseline or code changed during execution")
    summary["source_plan_sha256"] = hashlib.sha256(source).hexdigest()
    summary["torch"] = str(torch.__version__)
    root = Path(__file__).parent
    sources = [*root.glob("*conditional*.py"), root/"code"/"diag_metrics.py",
               root/"dami_pathway_model.py", root/"dami_pathway_training.py", root/"dami_screen_inputs.py"]
    summary["code_sha256"] = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in sources}
    short = focus(summary, expected)
    write(args.out/"focus.json", short)
    write(args.out/"summary.json", summary)
    if not short["anchor_matches"]:
        raise RuntimeError("Original D seed 3 score deviates from the screen. Diagnose before interpreting.")
    print("Completed. Return aggregate summaries only.", flush=True)


if __name__ == "__main__":
    main()
