"""Short inner-validation trials following the DAMI-Surv pathway training schedule."""
from dataclasses import asdict
import math

import torch

from dami_pathway_metrics import pathway_metrics, attention_metrics
from dami_pathway_model import PathwaySurvival
from dami_pathway_training import warmup, score, validate
from dami_stage_reference import StageReference


@torch.no_grad()
def measure(net, inp):
    """One pass per split. No occlusion sweeps, permutation tests or refitting the model."""
    net.eval()
    fit = torch.cat([net.model.encode_batch(x, r, n)["p"][:, 0].cpu() for x, r, n in inp.refs()])
    val, logits, weights = [], [], []
    forced = []
    for ix in inp.val.split(20):
        pred, parts, enc = net.model(*inp.batch(ix))
        logits.append(pred.cpu())
        val.append(enc["p"][:, 0].cpu())
        weights.append(enc["attention"][:, 0].cpu())
        forced.append(torch.stack([part["routes"][0]["emergency"].any(-1).float().mean(-1)
                                   for part in parts], -1).cpu())
    dense = torch.cat(val)
    probe = pathway_metrics(fit, dense, inp.train_target, inp.val_target, inp.active)
    att = attention_metrics(torch.cat(weights), inp.length[inp.val], dense)
    guard = torch.cat(forced).mean(0)
    return dict(**score(inp, torch.cat(logits)), **att, global_path_guard=float(guard[0]),
                dense_path_guard=float(guard[1]),
                **{k: probe[k] for k in ("local_gain", "pathway_gain", "patient_gain",
                                         "matched_skill", "matched_mse", "pooled_mse")})


def train_segment(args, inp, w, stop, previous=None):
    """Train through the short screen or extend it with the exact AdamW and RNG state."""
    device = torch.device(args.device)
    gpu = device.type == "cuda"
    stream = torch.Generator()
    measurements, history = [], []

    def record(stage, epoch, log, probe):
        metrics = measure(net, inp) if probe else validate(net, inp)
        if not all(v is None or math.isfinite(v) for v in metrics.values()):
            raise FloatingPointError("Invalid inner validation metric")
        if probe:
            measurements.append(dict(stage=stage, epoch=epoch, **metrics))
        history.append(dict(stage=stage, epoch=epoch, **metrics, train_nll=log["loss"]["nll"],
                            expression=log["loss"].get("expression"),
                            valid_cells=log["valid_cells"]))
        if probe:
            print(f"P={inp.patches} W={w} stage={stage} epoch={epoch} "
                  f"local={metrics['local_gain']:+.5f} path={metrics['pathway_gain']:+.5f} "
                  f"C={metrics['c_index']:.4f} NLL={metrics['nll']:.4f}", flush=True)

    if previous is None:
        torch.manual_seed(args.seed)
        stream.manual_seed(args.seed)
        net = PathwaySurvival(inp.kw, args.variant).to(device)
        net.model.rna_noise_mask.copy_(inp.mask)
        net.calibrate(inp.refs)
        opt = net.optimizer()
        for epoch in range(w):
            order = inp.batches(stream)
            log = warmup(net, opt, inp, order, args.seed * 1000 + epoch + 1, epoch, w)
            record(1, epoch + 1, log, epoch + 1 == w or epoch == 0 or (epoch + 1) % 5 == 0)
        align = StageReference.capture(net, inp.named())
        opt = net.optimizer()
        start = 0
    else:
        start = previous["epoch"]
        if (start >= stop or previous["net"]["variant"] != args.variant
                or previous["net"]["model_kwargs"] != inp.kw
                or previous["settings"] != [inp.patches, w, args.seed]):
            raise ValueError("Wrong continuation checkpoint")
        net = PathwaySurvival.restore(previous["net"], device)
        opt = net.optimizer()
        opt.load_state_dict(previous["optimizer"])
        align = StageReference(**previous["reference"])
        stream.set_state(previous["stream"])
        torch.set_rng_state(previous["cpu_rng"])
        if gpu:
            torch.cuda.set_rng_state(previous["gpu_rng"], device)

    for epoch in range(start, stop):
        order = inp.batches(stream)
        aug = args.seed * 1000 + w + epoch + 1
        log = net.train_epoch(opt, (inp.training(ix, aug) for ix in order))
        align.update(net, inp.named())
        record(2, epoch + 1, log, epoch + 1 in args.epochs)
    state = dict(net=net.checkpoint(), optimizer=opt.state_dict(), reference=asdict(align),
                 stream=stream.get_state(), cpu_rng=torch.get_rng_state(),
                 gpu_rng=torch.cuda.get_rng_state(device) if gpu else None, epoch=stop,
                 settings=[inp.patches, w, args.seed])
    return dict(measurements=measurements, history=history), state
