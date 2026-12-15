"""Single-seed audit and paired stage-two experiment for the 4096-patch original D."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
from contextlib import contextmanager
from dataclasses import asdict
import gc
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import torch

from dami_conditional_metrics import interval, probe
from dami_conditional_model import extract
from dami_conditional_stats import compare
from dami_gpu_idle import wait_idle
from dami_likelihood_audit import (
    archive_audit,
    as_arrays,
    infer,
    load,
    loss_profile,
    patient_scores,
)
from dami_matched_routing import ARMS, fit_policy, install, measurements, restore
from dami_pathway_model import PathwaySurvival
from dami_screen_inputs import screen_inputs
from dami_stage_reference import StageReference
from run_dami_conditional import checked
from run_dami_large import SOURCE, digest, orders, save, sources

# Published 83fb6c1 summary. Used solely to verify the archived input, never to select a model.
PRIOR_PLAN = "ba0c2365362b3781caadc01f753a15a14e1f4b873ba00989546df537d2e71716"
ARCHIVED = dict(c_index=0.622286541244573, nll=2.5016911001343094)
SEED = 3
FIRST = SECOND = 55
PATCHES = 4096
BATCH = 60
PRIMARY = ("global_only", "both")


def continuation(inp, out, stage1, policy, arm, schedule, first, key):
    """The archive does not store the warmup RNG. Reset it identically in all arms."""
    path = out / "resume.pt"
    device = torch.device(inp.device)
    cuda = device.type == "cuda"
    history = []
    if path.exists():
        state = load(path)
        if state["key"] != key or state["arm"] != arm:
            raise ValueError("Resume belongs to another plan or arm")
        net = restore(state, device)
        align = StageReference(**state["alignment"])
        opt = net.optimizer()
        opt.load_state_dict(state["optimizer"])
        history = state["history"]
        torch.set_rng_state(state["cpu"])
        if cuda:
            torch.cuda.set_rng_state(state["gpu"], device)
    else:
        net = install(PathwaySurvival.restore(stage1, device), arm, policy)
        align = StageReference.capture(net, inp.named())
        opt = net.optimizer()
        torch.manual_seed(SEED)
    if len(history) > len(schedule):
        raise ValueError("Invalid checkpoint length")
    for j in range(len(history), len(schedule)):
        start = perf_counter()
        if cuda:
            torch.cuda.reset_peak_memory_stats(device)
        epoch = schedule[j]
        aug = SEED * 1000 + first + j + 1
        row = net.train_epoch(opt, (inp.training(ix, aug) for ix in epoch))
        if row["patients"] != inp.size or len(row["valid_cells"]) != 8:
            raise RuntimeError("Incomplete epoch or missing dual-view losses")
        row["center_shift"] = align.update(net, inp.named())
        if cuda:
            torch.cuda.synchronize(device)
            row["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
        row.update(epoch=j + 1, seconds=perf_counter() - start, steps=len(epoch))
        history.append(row)
        save(
            path,
            dict(
                format="matched_d_v1",
                arm=arm,
                modes=ARMS[arm],
                policy=policy,
                kwargs=net.config,
                model=net.state_dict(),
                optimizer=opt.state_dict(),
                alignment=asdict(align),
                history=history,
                key=key,
                cpu=torch.get_rng_state(),
                gpu=torch.cuda.get_rng_state(device) if cuda else None,
            ),
        )
        print(
            f"{arm} stage 2 {j + 1}/{len(schedule)} train NLL {row['loss']['nll']:.6f}", flush=True
        )
    save(out / "epochs.json", history)
    return net.eval()


def endpoint(inp, net, policy, dest):
    # Last epoch only. Keep all individual logits and paired scores on server.
    fit = infer(net, inp, inp.fit)
    logits, gates = measurements(net, inp, inp.val, policy)
    replay = restore(load(dest / "resume.pt"), inp.device)
    torch.testing.assert_close(infer(replay, inp, inp.val), logits, atol=1e-6, rtol=1e-6)
    train_pair, _ = extract(net, inp, inp.fit)
    validation_pair, attention = extract(net, inp, inp.val)
    _, effects = probe(inp, train_pair, validation_pair, attention)
    stats = dict(
        fit=loss_profile(fit, inp.y[inp.fit], inp.c[inp.fit]),
        inner=loss_profile(logits, inp.y[inp.val], inp.c[inp.val]),
        gate=gates,
        mechanism={k: interval([v]) for k, v in effects.items()},
    )
    return tuple(map(torch.as_tensor, patient_scores(inp, logits))), stats


def run(inp, out, stage1, key, *, batch=BATCH, first=FIRST, second=SECOND):
    if stage1["variant"] != "D" or stage1["model_kwargs"] != inp.kw:
        raise ValueError("Stage one does not match the locked backbone")
    schedule = orders(inp.size, batch, SEED, first + second)[first:]
    base = PathwaySurvival.restore(stage1, inp.device)
    policy = fit_policy(base, inp)
    del base
    scores, reports = {}, {}
    for arm in ARMS:
        dest = out / arm
        dest.mkdir(parents=True, exist_ok=True)
        cache = dest / "completed.pt"
        if not cache.exists():
            net = continuation(inp, dest, stage1, policy, arm, schedule, first, key)
            values, report = endpoint(inp, net, policy, dest)
            save(dest / "aggregate.json", report)
            save(
                cache,
                dict(arm=arm, key=key, values=values, report_hash=digest(dest / "aggregate.json")),
            )
            del net
        saved = load(cache)
        if (
            saved["key"] != key
            or saved["arm"] != arm
            or saved["report_hash"] != digest(dest / "aggregate.json")
        ):
            raise ValueError("Invalid completed arm")
        scores[arm] = saved["values"]
        reports[arm] = json.loads((dest / "aggregate.json").read_bytes())
    result = compare(as_arrays(scores), inp.time, inp.event)
    pairs = {(p["reference"], p["candidate"]): p for p in result["comparisons"]}
    result.update(
        primary=pairs[PRIMARY],
        training_seed=SEED,
        first=first,
        second=second,
        batch_sizes=[len(ix) for ix in schedule[0]],
        patches=inp.patches,
        assigned_counts={
            name: spec["count"].tolist()
            for name, spec in zip(("global", "dense"), policy, strict=True)
        },
        plan_sha256=key,
        profiles=reports,
        scope="Exploratory inner only. D rerun from shared warmup; stage-two RNG reset.",
        convention="C gain candidate-reference. NLL gain reference-candidate. "
        "seed is bootstrap seed. assigned_counts order: WSI, RNA.",
    )
    return result


def plan(args):
    folder = args.previous / "seed_3_original_D"
    if (
        digest(args.screen_plan) != SOURCE
        or digest(args.previous / "large_plan.json") != PRIOR_PLAN
    ):
        raise ValueError("Expected the original screen and 4096 seed-3 plans")
    base = json.loads((args.previous / "large_plan.json").read_bytes())
    if (
        base["batches"] != [60, 60, 60, 56]
        or base["spec"]["seeds"] != [3]
        or base["spec"]["source_plan"] != SOURCE
    ):
        raise ValueError("Unexpected archived run")
    code = sources()
    for name in (
        "cancer_parity.py",
        "dami_pathway_model.py",
        "dami_transfer_warmup.py",
        "dami_predictive_routing.py",
        "dami_predictive_training.py",
        "dami_pathway_data.py",
        "dami_pathway_training.py",
        "dami_conditional_metrics.py",
    ):
        if base["spec"]["code"][name] != code[name]:
            raise ValueError("Archive implementation mismatch: " + name)
    return dict(
        protocol="matched_d_v1",
        seed=SEED,
        arms=list(ARMS),
        primary=list(PRIMARY),
        batch=BATCH,
        patches=PATCHES,
        first=FIRST,
        second=SECOND,
        screen=SOURCE,
        archived_plan=PRIOR_PLAN,
        code=code,
        device=args.device,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        artifacts={
            k: digest(folder / k) for k in ("stage1.pt", "original_stage2.pt", "completed.pt")
        },
    )


@contextmanager
def inputs(args, device):
    config = SimpleNamespace(
        device=device,
        split_seed=137,
        inner_fraction=0.2,
        input_plan=None,
        manifest=args.data / "manifest.csv",
        genes=args.data / "genes.txt",
        survival_reference=args.data / "survival_reference.csv",
        pathways=args.data / "pathways.gmt",
    )
    with screen_inputs(config) as get:
        inp = get(PATCHES)
        checked(json.loads(args.screen_plan.read_bytes()), inp)
        yield inp, config.survival_reference


def audit(args, folder):
    with inputs(args, "cpu") as (inp, ref):
        return archive_audit(inp, folder, ref, ARCHIVED)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("--data", "--screen-plan", "--previous", "--out"):
        parser.add_argument(flag, type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args(argv)
    out = args.out
    manifest = out / "matched_plan.json"
    if (args.resume and not manifest.is_file()) or (not args.resume and out.exists()):
        parser.error("Start in a fresh directory or use --resume with this experiment's plan")
    if any(out.resolve().is_relative_to(p.resolve()) for p in (args.previous, args.data)):
        parser.error("Keep new output outside the data and previous run")
    spec = plan(args)
    if args.resume:
        if json.loads(manifest.read_bytes()) != spec:
            raise ValueError("Different experiment, environment, code or prior artifacts")
    else:
        out.mkdir(parents=True, exist_ok=False)
        save(manifest, spec)
    key = digest(manifest)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    folder = args.previous / "seed_3_original_D"
    record = out / "nll_audit.json"
    if not record.exists():
        print("CPU audit of archived stage 1 and 2, no GPU allocation", flush=True)
        report = audit(args, folder)
        save(record, dict(report, plan_sha256=key))
        gc.collect()
    report = json.loads(record.read_bytes())
    if report["plan_sha256"] != key:
        raise ValueError("NLL audit belongs to another experiment")
    print("Archive CPU replay", report["scores"], report["max_abs_replay_error"], flush=True)
    if args.audit_only or (out / "summary.json").exists():
        return
    # First CUDA use is after the same strict idle check as in the previous run.
    wait_idle(args.device)
    if spec != plan(args) or digest(manifest) != key:
        raise ValueError("Inputs changed while waiting")
    torch.cuda.set_device(args.device)
    with inputs(args, args.device) as (inp, _):
        if not report["replay_matches"]:
            # Floating-point differences around hard thresholds can affect CPU replay.
            checked_gpu = archive_audit(inp, folder, args.data / "survival_reference.csv", ARCHIVED)
            save(out / "nll_audit_gpu.json", dict(checked_gpu, plan_sha256=key))
            if not checked_gpu["replay_matches"]:
                raise ValueError("Archive replay differs on both devices. Inspect NLL reports.")
        result = run(inp, out, load(folder / "stage1.pt"), key)
    if spec != plan(args) or digest(manifest) != key:
        raise ValueError("Code or source changed")
    save(out / "summary.json", result)
    print(json.dumps(result["primary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
