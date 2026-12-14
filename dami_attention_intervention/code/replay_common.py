"""Shared integrity checks and frozen feature extraction for the BLCA screen."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
from types import SimpleNamespace

import torch

BASE_SHA = "3add857a3a6dc04fdd214859a8ab36be806243cc"
SPEC_SHA = "911ba755f6f67c286a2fe353c678626dcd49c925"
ORIGINAL = Path("/data1/Screen_DAMI_3add857")
SCREEN = Path("/data1/decur_runs/BLCA_screen_20261214_122610")
INPUTS = Path("/data1/decur_runs/BLCA_fold0_screen_inputs_3add857")
EXPECTED = {(512, w, 5) for w in (2, 5, 10, 20)} | {(1024, 5, 5), (2048, 5, 5), (512, 5, 20)}
VERIFY = ("c_index", "nll", "local_gain", "pathway_gain", "patient_gain", "matched_skill")


def add_baseline(path=None):
    local = Path(__file__).resolve().parents[1]
    default = local if (local / "dami_screen_inputs.py").is_file() else ORIGINAL
    root = Path(path or os.environ.get("DAMI_BASE", default)).resolve()
    if not (root / "dami_screen_inputs.py").is_file():
        raise FileNotFoundError("Set DAMI_BASE to the unmodified 3add857 checkout")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(f.read()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, allow_nan=False, indent=2, ensure_ascii=False)
        f.write("\n")


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError(f"No rows for {path}")
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def add_replay_args(parser):
    parser.add_argument("--base", type=Path)
    parser.add_argument("--screen", type=Path, default=SCREEN)
    parser.add_argument("--data", type=Path, default=INPUTS)
    parser.add_argument("--device", default="cuda:0")


def setup(args):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if torch.device(args.device).type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    return add_baseline(args.base)


def environment(root, device):
    import numpy
    import sksurv
    def command(*cmd):
        try:
            return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT, timeout=20).strip()
        except (OSError, subprocess.SubprocessError):
            return "unavailable"
    gpu = torch.device(device).type == "cuda"
    return dict(python=platform.python_version(), torch=str(torch.__version__),
                numpy=numpy.__version__, sksurv=sksurv.__version__, baseline=BASE_SHA,
                checkout=command("git", "-C", str(root), "rev-parse", "HEAD"), spec=SPEC_SHA,
                diagnostics=os.environ.get("DAMI_DIAGNOSTIC_COMMIT", "see code_sha256.json"),
                gpu=torch.cuda.get_device_name(device) if gpu else "CPU",
                nvidia_smi=command("nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                   "--format=csv,noheader") if gpu else "CPU")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def production_contract(plan, keys):
    require(all(k in plan for k in ("protocol", "settings", "inputs", "splits", "fit", "inner",
                                    "inner_events", "budget")), "Incomplete screen plan")
    s = plan["settings"]
    require(plan["protocol"] == "dami_pathway_inner_v1" and s["variant"] == "D"
            and s["seed"] == 3 and s["split_seed"] == 137 and s["inner_fraction"] == .2
            and (plan["fit"], plan["inner"], plan["inner_events"]) == (236, 59, 19)
            and plan["inputs"]["patients"] == {"train": 244, "val": 59}
            and len(plan["inputs"]["pathway_indices"]) == 29 and set(keys) == EXPECTED
            and plan["budget"]["compared_endpoints"] == 21,
            "Expected the 236/8/59 BLCA inner split and the seven 3add857 D checkpoints")


def inventory(args, *, contract=production_contract):
    from comparison_routed import json_hash
    from screen_dami_pathways import source_hashes
    root = args.screen
    plan = read_json(root / "screen_plan.json")
    token = json_hash(plan)
    require(source_hashes() == plan["sources"], "Baseline sources differ from screen plan")
    endpoints = {}
    for row in read_csv(root / "curves.csv"):
        if int(row["stage"]) == 2:
            key = tuple(int(row[k]) for k in ("patches", "warmup_epochs", "epoch"))
            require(key not in endpoints, "Duplicate stage-two curve point")
            endpoints[key] = row
    states = {}
    for path in sorted(root.glob("p*_w*_s*/state.pt")):
        folder = path.parent
        m = re.fullmatch(r"p(\d+)_w(\d+)_s(\d+)", folder.name)
        require(m is not None, "Invalid screen segment directory")
        key = tuple(map(int, m.groups()))
        hashes = read_json(folder / "complete.json")
        require(set(hashes) == {"stats.json", "state.pt"} and
                all(sha(folder / name) == value for name, value in hashes.items()),
                f"{folder.name} failed file verification")
        stats = read_json(folder / "stats.json")
        row = stats["measurements"][-1]
        require(stats["key"] == [token, *key] and row["stage"] == 2 and row["epoch"] == key[2]
                and key not in states and key in endpoints, f"Incorrect endpoint {folder.name}")
        for field in VERIFY:
            require(abs(float(row[field]) - float(endpoints[key][field])) <= 1e-10,
                    f"{folder.name} curve and statistics disagree on {field}")
        states[key] = (path, hashes["state.pt"], endpoints[key])
    contract(plan, states.keys())
    require(len(endpoints) == plan["budget"]["compared_endpoints"], "Missing curve points")
    return plan, states, sorted(endpoints.keys() - states.keys())


def inputs(args, plan):
    from dami_screen_inputs import screen_inputs
    config = SimpleNamespace(device=args.device, split_seed=plan["settings"]["split_seed"],
                             inner_fraction=plan["settings"]["inner_fraction"], input_plan=None,
                             manifest=args.data / "manifest.csv",
                             survival_reference=args.data / "survival_reference.csv",
                             genes=args.data / "genes.txt", pathways=args.data / "pathways.gmt")
    return screen_inputs(config)


def check_inputs(inp, plan):
    require(inp.signature == plan["splits"] and inp.meta == plan["inputs"]
            and len(inp.val) == plan["inner"] and int(inp.event.sum()) == plan["inner_events"]
            and inp.size == plan["fit"], "Inner input fingerprints, identities or labels changed")


def restore(key, record, inp, plan):
    from dami_pathway_model import PathwaySurvival
    path, checksum, _ = record
    require(sha(path) == checksum, "State changed after inventory")
    state = torch.load(path, map_location="cpu", weights_only=True)
    p, w, e = key
    require(state["settings"] == [p, w, plan["settings"]["seed"]] and state["epoch"] == e
            and state["net"]["model_kwargs"] == inp.kw
            and state["net"]["variant"] == plan["settings"]["variant"], "Incompatible state")
    return PathwaySurvival.restore(state["net"], inp.device).eval()


@torch.no_grad()
def features(net, inp, *, attention=False):
    """Do not pool across patients. Include exactly the reference view."""
    from collections import defaultdict
    fields = defaultdict(list)
    for ix in inp.val.split(20):
        x, r, n = inp.batch(ix)
        if attention:
            enc = net.model.encode_batch(x, r, n)
            fields["queries"].append(enc["queries"][:, 0].detach().cpu())
            fields["probes"].append(enc["probes"].detach().cpu())
        else:
            logits, parts, enc = net.model(x, r, n)
            fields["logits"].append(logits.detach().cpu())
            for name, part in zip(("global", "dense"), parts):
                for side, route in zip(("path", "rna"), part["routes"]):
                    mask = route["emergency"].any(-1).float().mean(-1)
                    fields[f"{name}_{side}_guard"].append(mask.cpu())
        fields["attention"].append(enc["attention"][:, 0].cpu())
        fields["length"].append(n.cpu())
        fields["p"].append(enc["p"][:, 0].cpu())
    return {name: torch.cat(vals) for name, vals in fields.items()}


@torch.no_grad()
def verify(net, inp, expected, tag):
    from dami_pathway_metrics import pathway_metrics, attention_metrics
    from dami_pathway_training import score
    fit = torch.cat([net.model.encode_batch(x, r, n)["p"][:, 0].cpu() for x, r, n in inp.refs()])
    val = features(net, inp)
    raw = pathway_metrics(fit, val["p"], inp.train_target, inp.val_target, inp.active)
    raw.pop("per_pathway")
    raw.update(score(inp, val["logits"]))
    raw.update(attention_metrics(val["attention"], val["length"], val["p"]))
    raw.update({k: float(v.mean()) for k, v in val.items() if k.endswith("_guard")})
    for name in (*VERIFY, "low_variance_fraction", "mean_pairwise_overlap", "effective_patch_fraction",
                 "global_path_guard", "dense_path_guard"):
        if name in VERIFY or name in expected:
            require(math.isfinite(raw[name]) and abs(float(expected[name]) - raw[name]) <= 1e-5,
                    f"{tag}: replay mismatch for {name}, stopping")
    return raw, (fit, val["p"], inp.train_target, inp.val_target, inp.active)


def iter_attention(args):
    setup(args)
    from dami_pathway_model import PathwaySurvival
    stamp = read_json(args.out / "replay_verified.json")
    plan, states, _ = inventory(args)
    require(stamp["plan"] == sha(args.screen / "screen_plan.json")
            and stamp["states"] == {r[0].parent.name: r[1] for r in states.values()}
            and stamp["curves"] == sha(args.screen / "curves.csv"), "Changed replay files")
    with inputs(args, plan) as get:
        for p in sorted({k[0] for k in states}):
            inp = get(p)
            check_inputs(inp, plan)
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(0)
                net = PathwaySurvival(inp.kw, plan["settings"]["variant"]).to(args.device).eval()
            yield f"random_p{p}", p, net.model.pathway_queries.detach().cpu(), features(net, inp, attention=True)
            for key in sorted(states):
                if key[0] != p:
                    continue
                net = restore(key, states[key], inp, plan)
                tag = states[key][0].parent.name
                yield tag, p, net.model.pathway_queries.detach().cpu(), features(net, inp, attention=True)
            del inp, net
