"""Quick BLCA fold 0 search using only an inner split of the supplied training rows."""
import argparse
import csv
import json
import os
from pathlib import Path
import platform
import tempfile
import time

if __name__ == "__main__":
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")

import numpy as np
import sksurv
import torch

from comparison_routed import digest, json_hash
from dami_pathway_fold0 import sources, read, write
from dami_screen_inputs import screen_inputs
from dami_screen_training import train_segment


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("input-plan", "manifest", "survival-reference", "genes", "pathways"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--split-seed", type=int, default=137)
    p.add_argument("--inner-fraction", type=float, default=.2)
    p.add_argument("--variant", choices=list("ABCD"), default="D")
    p.add_argument("--patches", type=int, nargs="+", default=[512, 1024, 2048])
    p.add_argument("--warmups", type=int, nargs="+", default=[2, 5, 10, 20])
    p.add_argument("--epochs", type=int, nargs="+", default=[1, 2, 5, 10, 15, 20],
                   help="Stage-two evaluation points, including the short screen")
    p.add_argument("--rung", type=int, default=5, help="Initial stage-two budget")
    p.add_argument("--objective", choices=["pathway", "nll", "cindex"], default="pathway")
    p.add_argument("--keep", type=int, default=1, help="Number promoted after each screen")
    p.add_argument("--full-grid", action="store_true", help="Skip pruning. Still reuse stage-two prefixes")
    p.add_argument("--resume", action="store_true", help="Reuse verified segments from this plan")
    p.add_argument("--dry-run", action="store_true", help="Print search budgets without any data access")
    a = p.parse_args(argv)
    for key in ("patches", "warmups", "epochs"):
        values = getattr(a, key)
        if len(values) != len(set(values)) or min(values) < 1:
            p.error(f"--{key} requires distinct positive integers")
        values.sort()
    if (any(n % 64 for n in a.patches) or min(a.warmups) < 2
            or a.rung not in a.epochs or a.keep < 1):
        p.error("Need patches divisible by 64, warmups >=2, rung in epochs and keep >=1")
    if not (0 < a.inner_fraction < .5 and 0 <= a.split_seed < 2**31 and 0 <= a.seed < 2**31):
        p.error("Invalid split or training seed")
    if not a.dry_run:
        if not a.out:
            p.error("Choose a new --out folder or supply the existing one with --resume")
        if torch.device(a.device).type not in ("cpu", "cuda"):
            p.error("Choose a CPU or CUDA device")
        if torch.device(a.device).type == "cuda" and not torch.cuda.is_available():
            p.error("CUDA is unavailable")
    return a


def budget(a):
    w, last = a.warmups, a.epochs[-1]
    sizes = len(a.patches)
    k = len(w) if a.full_grid else min(a.keep, len(w))
    trials = len(w) + (sizes - 1) * k
    finalists = trials if a.full_grid else min(a.keep, trials)
    upper = sum(w) + (sizes - 1) * sum(w[-k:]) + trials * a.rung + finalists * (last - a.rung)
    return dict(initial_runs=trials, long_runs=finalists if last > a.rung else 0,
                max_train_epochs=upper, full_grid_with_reuse_epochs=sizes * (sum(w) + len(w) * last),
                naive_grid_epochs=sizes * (sum(w) * len(a.epochs) + len(w) * sum(a.epochs)),
                compared_endpoints=trials * sum(e <= a.rung for e in a.epochs)
                + finalists * sum(e > a.rung for e in a.epochs))


def supported(row):
    return all(row[k] is not None and row[k] > 0
               for k in ("local_gain", "pathway_gain", "patient_gain", "matched_skill"))


def candidate(patches, w, first, second):
    return dict(patches=patches, warmup_epochs=w, epochs=second["epoch"],
                both_stages_positive=supported(first) and supported(second),
                min_local_gain=min(first["local_gain"], second["local_gain"]),
                **{"warm_" + k: v for k, v in first.items() if k not in ("stage", "epoch")},
                **{k: v for k, v in second.items() if k not in ("stage", "epoch")})


def rank(row, objective):
    # Higher is better. A negative screen still provides an exploratory lead.
    scores = (row["c_index"], -row["nll"]) if objective == "cindex" else (-row["nll"], row["c_index"])
    if objective == "pathway":
        scores = (row["both_stages_positive"], row["min_local_gain"], *scores)
    return (*scores, -row["patches"], -row["warmup_epochs"], -row["epochs"])


def source_hashes():
    return dict(sources(), **{key: digest(Path(__file__).with_name(key + ".py"))
                              for key in ("dami_screen_inputs", "dami_screen_training",
                                          "screen_dami_pathways")})


def build_plan(a, inp):
    keys = ("patches", "warmups", "epochs", "rung", "seed", "split_seed", "inner_fraction",
            "objective", "keep", "full_grid", "device", "variant")
    return dict(protocol="dami_pathway_inner_v1", settings={k: getattr(a, k) for k in keys},
                inputs=inp.meta, splits=inp.signature, fit=inp.size, inner=len(inp.val),
                inner_events=int(inp.event.sum()), sources=source_hashes(), budget=budget(a),
                torch=str(torch.__version__), numpy=np.__version__, sksurv=sksurv.__version__,
                python=platform.python_version())


def segment(a, inp, w, stop, token, start=None):
    path = a.out / f"p{inp.patches}_w{w}_s{stop}"
    if path.exists():
        if not a.resume:
            raise FileExistsError(path)
        hashes = read(path / "complete.json")
        if (set(hashes) != {"stats.json", "state.pt"}
                or any(hashes[k] != digest(path / k) for k in hashes)):
            raise RuntimeError(f"Changed screen files in {path}")
        stats = read(path / "stats.json")
        if stats["key"] != [token, inp.patches, w, stop]:
            raise RuntimeError("Unexpected trial identity")
        print(f"Reused {path.name}", flush=True)
    else:
        before = time.perf_counter()
        previous = None
        if start is not None:
            old = start / "state.pt"
            if read(start / "complete.json")["state.pt"] != digest(old):
                raise RuntimeError("Changed stage-two prefix checkpoint")
            previous = torch.load(old, weights_only=True, map_location="cpu")
            if previous["epoch"] != a.rung:
                raise RuntimeError("Incorrect stage-two prefix length")
        stats, state = train_segment(a, inp, w, stop, previous)
        stats.update(key=[token, inp.patches, w, stop], seconds=time.perf_counter() - before)
        work = Path(tempfile.mkdtemp(prefix="." + path.name + "_", dir=a.out))
        torch.save(state, work / "state.pt")
        write(work / "stats.json", stats)
        write(work / "complete.json", {f: digest(work / f) for f in ("stats.json", "state.pt")})
        work.rename(path)
    return stats, path


def csv_file(path, rows):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf8", dir=path.parent,
                                     delete=False, newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    Path(f.name).replace(path)


def recommend(a, rows, token, spent):
    ordered = sorted(rows, key=lambda r: rank(r, a.objective), reverse=True)
    best = ordered[0]
    ok = a.objective != "pathway" or best["both_stages_positive"]
    flags = (f"--patches {best['patches']} --warmup-epochs {best['warmup_epochs']} "
             f"--epochs {best['epochs']}")
    result = dict(plan_hash=token, objective=a.objective, compared=len(rows),
                  train_epochs=spent, status="candidate" if ok else "no_positive_pathway_candidate",
                  best=best, best_nll=max(rows, key=lambda r: rank(r, "nll")),
                  best_cindex=max(rows, key=lambda r: rank(r, "cindex")),
                  confirmation_args=flags if ok else None,
                  at_upper_bound=[k for k, cap in (("patches", a.patches[-1]),
                                  ("warmup_epochs", a.warmups[-1]), ("epochs", a.epochs[-1]))
                                  if best[k] == cap])
    csv_file(a.out / "ranking.csv", ordered)
    target = a.out / "recommendation.json"
    if target.exists():
        if read(target) != result:
            raise RuntimeError("Saved recommendation differs from trial records")
    else:
        write(target, result)
    print(result["status"], flags, f"evaluated={len(rows)} epochs={spent}", flush=True)
    return result


def search(a, get):
    code = source_hashes()
    inp = get(a.patches[0])
    plan = build_plan(a, inp)
    plan_path = a.out / "screen_plan.json"
    if a.resume:
        if read(plan_path) != plan:
            raise RuntimeError("Input, split, environment, settings or code changed")
    else:
        a.out.mkdir(parents=True, exist_ok=False)
        write(plan_path, plan)
    token = json_hash(plan)
    print(f"Inner split: fit={inp.size} reserve=8 inner={len(inp.val)} events={plan['inner_events']}",
          flush=True)
    rows, curve, trials = [], [], []
    spent = 0

    def track(p, w, stats, first):
        for r in stats["measurements"]:
            curve.append(dict(patches=p, warmup_epochs=w, **r))
            if r["stage"] == 2:
                rows.append(candidate(p, w, first, r))
        csv_file(a.out / "curves.csv", curve)
        csv_file(a.out / "progress.csv", rows)

    warmups = list(a.warmups)
    for p in a.patches:
        if inp.patches != p:
            del inp
            inp = get(p)
            if inp.signature != plan["splits"] or inp.meta != plan["inputs"]:
                raise RuntimeError("Patient inputs changed across patch budgets")
        for w in warmups:
            stats, folder = segment(a, inp, w, a.rung, token)
            first = next(m for m in stats["measurements"] if m["stage"] == 1 and m["epoch"] == w)
            track(p, w, stats, first)
            spent += w + a.rung
            # Promote on a fixed horizon, never the most favorable early epoch.
            trials.append((rows[-1], first, folder))
        if p == a.patches[0] and not a.full_grid:
            top = sorted(trials, key=lambda t: rank(t[0], a.objective), reverse=True)[:a.keep]
            warmups = [item[0]["warmup_epochs"] for item in top]

    finalists = sorted(trials, key=lambda t: rank(t[0], a.objective), reverse=True)
    if not a.full_grid:
        finalists = finalists[:a.keep]
    if a.epochs[-1] > a.rung:
        for short, first, folder in sorted(finalists, key=lambda t: -t[0]["patches"]):
            p, w = short["patches"], short["warmup_epochs"]
            if inp.patches != p:
                del inp
                inp = get(p)
                if inp.signature != plan["splits"] or inp.meta != plan["inputs"]:
                    raise RuntimeError("Patient inputs changed on continuation")
            stats, _ = segment(a, inp, w, a.epochs[-1], token, start=folder)
            track(p, w, stats, first)
            spent += a.epochs[-1] - a.rung
    if (source_hashes() != code or read(plan_path) != plan
            or len(rows) != budget(a)["compared_endpoints"]):
        raise RuntimeError("Source or plan changed, or search is incomplete")
    return rows, token, spent


def main(argv=None):
    args = parse(argv)
    print(json.dumps(budget(args)), flush=True)
    if args.dry_run:
        return budget(args)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if torch.device(args.device).type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    with screen_inputs(args) as get:
        rows, token, spent = search(args, get)
    # The context validates file hashes after the last training step.
    return recommend(args, rows, token, spent)


if __name__ == "__main__":
    main()
