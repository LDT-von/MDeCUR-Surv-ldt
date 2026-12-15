"""Single integrated DAMI-Surv V1. Train one selected model in each of five folds."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
from contextlib import contextmanager
from dataclasses import asdict
import gc
import json
from pathlib import Path
import re
import statistics

import sklearn
import sksurv
import torch

from comparison_routed import digest, json_hash
from dami_gpu_idle import wait_idle
from dami_unified_data import development_folds, fold_inputs
from dami_unified_train import Recipe, save, train_fold


def sources():
    root = Path(__file__).resolve().parent
    files = [*root.glob("*.py"), *root.glob("uni_views/*.py")]
    return {
        p.relative_to(root).as_posix(): digest(p) for p in files if not p.name.startswith("test_")
    }


def cohorts(entries):
    groups = {}
    for entry in entries:
        name, sep, folder = entry.partition("=")
        if (
            not sep
            or not folder
            or not re.fullmatch("[a-zA-Z0-9_-]+", name)
            or name.upper() in groups
        ):
            raise ValueError("Pass each cancer once as --cohort NAME=directory")
        groups[name.upper()] = development_folds(Path(folder))
    return groups


def plan(groups, device, recipe):
    return dict(
        format="dami_unified_v1",
        endpoint="DSS",
        time_unit="months",
        device=device,
        seed=recipe.seed,
        settings=asdict(recipe),
        selection="best inner C - 0.05 * weighted NLL; first tie wins",
        source_sha256=sources(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        sksurv=sksurv.__version__,
        sklearn=sklearn.__version__,
        folds={name: [fold.manifest() for fold in folds] for name, folds in groups.items()},
    )


@contextmanager
def lock(out):
    """Protect resume against simultaneous writers. Linux releases the lock on exit."""
    with (out / ".lock").open("a") as f:
        if os.name == "posix":
            import fcntl

            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError("This output directory already has an active writer") from error
        yield


def configure(device):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if device != "cpu":
        wait_idle(device)
        torch.cuda.set_device(device)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
            torch.backends.cuda.enable_cudnn_sdp(False)


def one_fold(fold, dest, device, recipe, key, expected):
    dest.mkdir(exist_ok=True)
    final = dest / "result.json"
    if expected != fold.manifest():
        raise RuntimeError("Source table changed")
    if final.is_file():
        result = json.loads(final.read_bytes())
        if (
            result["run_sha256"] != key
            or result["weights_sha256"] != digest(dest / "best.pt")
            or result["fold"] != fold.number
        ):
            raise ValueError("Completed fold is inconsistent")
        return result
    with fold_inputs(fold, device, recipe.patches) as inp:
        fold_key = json_hash([key, fold.number, inp.signature, expected])
        record = dest / "input.json"
        binding = dict(plan_sha256=fold_key, inputs=inp.signature)
        if record.exists():
            if json.loads(record.read_bytes()) != binding:
                raise ValueError("Feature values or fold membership changed during resume")
        else:
            save(record, binding)
        print(
            f"{dest.parent.name} {dest.name} fit {inp.size}, stop {len(inp.stop)}, outer {len(inp.val)}",
            flush=True,
        )
        result = train_fold(inp, dest, fold_key, recipe)
    if expected != fold.manifest():
        raise RuntimeError("Source table changed")
    result.update(run_sha256=key, fold=fold.number, weights_sha256=digest(dest / "best.pt"))
    save(final, result)
    print(
        f"{dest.parent.name} {dest.name} selected epoch {result['best_epoch']}, "
        f"C {result['outer']['c_index']:.4f}, NLL {result['outer']['nll']:.4f}",
        flush=True,
    )
    return result


def summarize(rows):
    if [r["fold"] for r in rows] != list(range(5)):
        raise ValueError("Need all five folds")
    stats = {}
    for k in ("c_index", "nll", "extreme_hazard_fraction"):
        values = [r["outer"][k] for r in rows]
        stats[k] = dict(
            mean=statistics.mean(values), fold_sd=statistics.stdev(values), per_fold=values
        )
    return dict(
        patients=sum(r["outer"]["patients"] for r in rows),
        events=sum(r["outer"]["events"] for r in rows),
        best_epochs=[r["best_epoch"] for r in rows],
        **stats,
    )


def run(groups, out, device, resume, recipe=Recipe()):
    manifest = out / "plan.json"
    if resume and not manifest.is_file():
        raise ValueError("--resume requires this version's existing plan")
    if not resume and out.exists():
        raise FileExistsError("Use a new output directory or --resume")
    spec = plan(groups, device, recipe)
    if not resume:
        out.mkdir(parents=True, exist_ok=False)
    with lock(out):
        if resume:
            if json.loads(manifest.read_bytes()) != spec:
                raise ValueError("Source, protocol, device or cohort differs from the stored plan")
        else:
            save(manifest, spec)
        key = digest(manifest)
        if not all(
            (out / c / f"fold_{f.number}" / "result.json").is_file()
            for c, folds in groups.items()
            for f in folds
        ):
            configure(device)
        if plan(groups, device, recipe) != spec or digest(manifest) != key:
            raise RuntimeError("Inputs or training code changed during startup")
        results = {}
        for name, folds in groups.items():
            root = out / name
            root.mkdir(exist_ok=True)
            rows = []
            for fold, expected in zip(folds, spec["folds"][name], strict=True):
                rows.append(
                    one_fold(fold, root / f"fold_{fold.number}", device, recipe, key, expected)
                )
                gc.collect()
            results[name] = dict(split_mode=folds[0].mode, **summarize(rows))
            save(root / "summary.json", results[name])
        if plan(groups, device, recipe) != spec or digest(manifest) != key:
            raise RuntimeError("Training sources changed")
        report = dict(
            format=spec["format"],
            seed=recipe.seed,
            plan_sha256=key,
            scope="Five-fold development only. Equal fold weights. No independent test.",
            cohorts=results,
        )
        save(out / "summary.json", report)
        print(json.dumps(report, indent=2), flush=True)
        return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["DAMI-Surv"], default="DAMI-Surv")
    parser.add_argument("--cohort", action="append", required=True, metavar="NAME=directory")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"(cpu|cuda:[0-9]+)", args.device):
        parser.error("Use cpu or cuda:N")
    return run(cohorts(args.cohort), args.out, args.device, args.resume)


if __name__ == "__main__":
    main()
