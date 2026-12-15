"""Locked large-budget BLCA inner experiment. No outer evaluation or selection."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
from collections import defaultdict
from copy import copy
from dataclasses import asdict
import gc
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint as recompute

from dami_gpu_idle import wait_idle
from run_dami_conditional import (
    PathwaySurvival, ResidualWarmup, StageReference, _save_replay, apply_route,
    channels, checked, checkpoint, compare, crossfit, explain, extract, fit_head,
    heldout_evidence, interval, patient_scores, probe, screen_inputs, training_targets,
    warmup,
)

SOURCE = "b39d2e3613fc92d5c6373886f909ec2a2667496c3f659a8df5f2b83e3f190908"
MODES = ("fixed", "adaptive")
SEEDS = (3,)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def sources():
    root = Path(__file__).resolve().parent
    return {p.relative_to(root).as_posix(): digest(p)
            for p in [*sorted(root.glob("*.py")), root/"code"/"diag_metrics.py"]}


def save(path, obj):
    tmp = path.with_suffix(path.suffix+".tmp")
    if path.suffix == ".json":
        tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf8")
    else:
        torch.save(obj, tmp)
    tmp.replace(path)


def sizes(n, cap):
    # Keep a real full batch where possible. Never merge a short tail above cap.
    count = (n+cap-1)//cap
    if cap < 17 or n < 17*count:
        raise ValueError("Cannot cover cohort with >=17 patients per batch")
    result = []
    for left in reversed(range(count)):
        k = min(cap, n-17*left)
        result.append(k)
        n -= k
    return result


def orders(n, cap, seed, epochs):
    gen = torch.Generator().manual_seed(seed)
    bins = sizes(n, cap)
    return [torch.randperm(n, generator=gen).split(bins) for _ in range(epochs)]


def build(inp, seed, residual, use_checkpoint):
    torch.manual_seed(seed)
    net = (ResidualWarmup if residual else PathwaySurvival)(inp.kw, "D").to(inp.device)
    net.model.rna_noise_mask.copy_(inp.mask)
    if use_checkpoint:
        # Recompute independent encoder activations only. All correlations and
        # losses see the real full batch. Keep dropout RNG across recomputation.
        encode = net.model.encode_batch

        def memory_efficient(x, r, n):
            if not torch.is_grad_enabled() or not net.training:
                return encode(x, r, n)
            return recompute(encode, x, r, n, use_reentrant=False, preserve_rng_state=True)

        net.model.encode_batch = memory_efficient
    return net


def trial(inp, cap, use_checkpoint):
    # Throwaway full warmup step with no validation patients. Reset RNG in build.
    net = build(inp, 3, True, use_checkpoint)
    net.calibrate(inp.refs)
    subset = copy(inp)
    subset.fit = inp.fit[:cap]
    subset.size = cap
    warmup(net, net.optimizer(), subset, [subset.fit], 3001, 0, 55)


def choose(attempt, maximum=60):
    history = []

    def fits(n, ck):
        try:
            attempt(n, ck)
        except torch.cuda.OutOfMemoryError:
            ok = False
        else:
            ok = True
        gc.collect()
        torch.cuda.empty_cache()
        history.append(dict(batch=n, checkpoint=ck, fits=ok))
        print("memory trial", history[-1], flush=True)
        return ok

    for ck in (False, True):
        if fits(maximum, ck):
            return maximum, ck, history
    # For 236 patients, 19 is the smallest feasible cap (13*17 <= 236).
    low, high = 18, maximum
    while high-low > 1:
        mid = (low+high)//2
        if fits(mid, True):
            low = mid
        else:
            high = mid
    if low == 18:
        raise RuntimeError("Cannot fit a feasible batch at 4096 patches")
    return low, True, history


def train(inp, dest, seed, residual, schedule, w, ck, key):
    device = torch.device(inp.device)
    cuda = device.type == "cuda"
    path = dest/"resume.pt"
    net = build(inp, seed, residual, ck)
    history, align = [], None
    if path.exists():
        state = torch.load(path, weights_only=True, map_location="cpu")
        if state["key"] != key:
            raise ValueError("Incompatible resume checkpoint")
        net.load_state_dict(state["model"])
        history = state["history"]
        if state["alignment"]:
            align = StageReference(**state["alignment"])
        opt = net.optimizer()
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["cpu"])
        if cuda:
            torch.cuda.set_rng_state(state["gpu"], device)
        for router in net.partitions:
            router.anchor_strength = state["strength"]
    else:
        net.calibrate(inp.refs)
        opt = net.optimizer()
    for i in range(len(history), len(schedule)):
        start = perf_counter()
        if cuda:
            torch.cuda.reset_peak_memory_stats(device)
        aug = seed*1000+i+1
        if i < w:
            row = warmup(net, opt, inp, schedule[i], aug, i, w)
        else:
            if i == w:
                align = StageReference.capture(net, inp.named())
                opt = net.optimizer()
            row = net.train_epoch(opt, (inp.training(ix, aug) for ix in schedule[i]))
            align.update(net, inp.named())
        if cuda:
            torch.cuda.synchronize(device)
            row["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
            row["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
        row.update(seconds=perf_counter()-start, stage=1 if i < w else 2,
                   epoch=i+1 if i < w else i-w+1, steps=len(schedule[i]))
        history.append(row)
        if i+1 == w:
            save(dest/"stage1.pt", net.checkpoint())
        save(path, dict(key=key, model=net.state_dict(), optimizer=opt.state_dict(),
                        history=history, strength=net.partitions[0].anchor_strength,
                        alignment=asdict(align) if align else None,
                        cpu=torch.get_rng_state(), gpu=torch.cuda.get_rng_state(device) if cuda else None))
        save(dest/"epochs.json", history)
        print(dest.name, i+1, "/", len(schedule), row["loss"]["nll"], flush=True)
    return net.eval(), history

def evaluate(inp, net, dest, residual, second):
    scores, effects = {}, {}
    pair, _ = extract(net, inp, inp.fit)
    held, attention = extract(net, inp, inp.val)
    report, diagnostics = probe(inp, pair, held, attention)
    prefix = "residual" if residual else "original_D"
    effects.update({prefix+"/"+k: v for k, v in diagnostics.items()})
    result = dict(expression=report, routes={})
    if not residual:
        with torch.no_grad():
            logits = torch.cat([net(*inp.batch(ix))["logits"].cpu() for ix in inp.val.split(20)])
        scores[prefix] = patient_scores(inp, logits)
        save(dest/"original_stage2.pt", net.checkpoint())
    else:
        train_routes, deployment = crossfit(pair, modes=MODES)
        validation = {m: apply_route(deployment[m], held, m) for m in MODES}
        gain = heldout_evidence(pair, held)
        for m in MODES:
            head, curve = fit_head(train_routes[m], inp.y[inp.fit], inp.c[inp.fit], second)
            route = validation[m]
            with torch.no_grad():
                logits, parts = head(channels(route))
                torch.testing.assert_close(head.intercept+parts.sum((1, 2, 3))[:, None], logits)
            name = prefix+"/"+m
            scores[name] = patient_scores(inp, logits)
            info, credit = explain(route, parts, gain, validation["fixed"]["weight"])
            for k, vec in credit.items():
                effects[name+"/excess_"+k] = vec
                stat = info["evidence"][k]
                stat["private_mass"] = 1-stat["shared_mass"]
                stat["unit"] = "patient_pathway" if k.startswith("dense") else "patient"
            replay = _save_replay(dest/(m+".pt"), checkpoint(net, deployment[m], m, head), inp, logits)
            result["routes"][m] = dict(train_nll=curve, replay_error=replay, **info)
    save(dest/"aggregate.json", result)
    return scores, effects


def run(inp, out, cap, ck, seeds=SEEDS, w=55, s=55):
    bins = sizes(inp.size, cap)
    scores, effects = defaultdict(list), defaultdict(list)
    local = training_targets(inp)
    for seed in seeds:
        order = orders(inp.size, cap, seed, w+s)
        for residual in (False, True):
            dest = out/("seed_%s_%s" % (seed, "residual" if residual else "original_D"))
            dest.mkdir(exist_ok=True)
            key = (seed, residual, cap, ck, w, s, inp.patches, inp.size)
            cache = dest/"completed.pt"
            if not cache.exists():
                net, _ = train(local if residual else inp, dest, seed, residual,
                               order[:w] if residual else order, w, ck, key)
                sc, ef = evaluate(inp, net, dest, residual, order[w:])
                # Internal per-patient arrays stay on the training host.
                save(cache, dict(key=key, scores={k: tuple(map(torch.as_tensor, v)) for k,v in sc.items()},
                                 effects={k: torch.as_tensor(v) for k,v in ef.items()}))
                del net
                gc.collect()
            data = torch.load(cache, map_location="cpu", weights_only=True)
            if data["key"] != key:
                raise ValueError("Incompatible completed run")
            for k, v in data["scores"].items():
                scores[k].append(tuple(t.numpy() for t in v))
            for k, v in data["effects"].items():
                effects[k].append(v.numpy())
    arrays = {k: tuple(np.stack(t) for t in zip(*v)) for k,v in scores.items()}
    result = compare(arrays, inp.time, inp.event)
    for arm in result["arms"].values():
        for k in ("c_index", "nll"):
            arm[k+"_seed_sd"] = (float(np.std([z[k] for z in arm["per_seed"]], ddof=1))
                                 if len(seeds)>1 else None)
    result.update(seeds=list(seeds), warmup=w, stage2=s, patches=inp.patches,
                  batch_sizes=bins, steps_per_stage=[len(bins)*w, len(bins)*s],
                  fit=inp.size, mechanism={k: interval(v) for k,v in effects.items()},
                  effective_patch_quantiles={k: np.percentile(inp.length[ix].numpy(),
                      [0,25,50,75,100]).tolist() for k,ix in (("fit",inp.fit),("inner",inp.val))},
                  gains="C candidate-reference, NLL reference-candidate. Exploratory inner only.")
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--screen-plan", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args(argv)
    out = args.out
    plan = out/"large_plan.json"
    if args.resume != plan.is_file() or (out.exists() and not args.resume):
        p.error("Specify a new output directory, or --resume with an existing large_plan.json")
    if digest(args.screen_plan) != SOURCE:
        p.error("Expected the original BLCA fold0 screen_plan.json")
    base = json.loads(args.screen_plan.read_bytes())
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    wait_idle(args.device)
    torch.cuda.set_device(args.device)
    config = SimpleNamespace(device=args.device, split_seed=137, inner_fraction=.2, input_plan=None,
                             manifest=args.data/"manifest.csv", genes=args.data/"genes.txt",
                             survival_reference=args.data/"survival_reference.csv",
                             pathways=args.data/"pathways.gmt")
    spec = dict(code=sources(), torch=str(torch.__version__), gpu=torch.cuda.get_device_name(),
                source_plan=SOURCE, seeds=list(SEEDS), patches=4096, warmup=55, stage2=55,
                device=args.device, max_batch=60, checkpoint_format=1)
    with screen_inputs(config) as get:
        inp = get(4096)
        checked(base, inp)
        if args.resume:
            record = json.loads(plan.read_bytes())
            if record["spec"] != spec:
                raise ValueError("Resume requires matching source, hardware and budget")
        else:
            cap, ck, attempts = choose(lambda n, c: trial(inp, n, c))
            record = dict(spec=spec, batch=cap, checkpoint=ck, trials=attempts,
                          batches=sizes(inp.size, cap))
            out.mkdir(parents=True, exist_ok=False)
            save(plan, record)
        summary = run(inp, out, record["batch"], record["checkpoint"])
    if sources() != spec["code"] or digest(args.screen_plan) != SOURCE:
        raise RuntimeError("Code or plan changed during execution")
    summary["large_plan_sha256"] = digest(plan)
    save(out/"summary.json", summary)
    print(json.dumps(summary["arms"], indent=2), flush=True)


if __name__ == "__main__":
    main()
