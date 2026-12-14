"""Patient-paired intervals for frozen probe scores. Never resample pathways."""
import argparse
import math
from pathlib import Path

import torch

from replay_common import read_json, require, sha, write_csv


def intervals(checkpoint, losses, n_boot=2000, seed=137):
    """Return only aggregate percentiles. No patient-level cache is written."""
    require(n_boot >= 2000, "At least 2000 draws required")
    shape = losses["m0"].shape
    require(len(shape) == 2 and min(shape) > 0 and shape[0] >= 2, "Expected [patients, pathways]")
    for v in losses.values():
        require(v.shape == shape and v.isfinite().all() and (v >= 0).all(), "Invalid loss matrix")
    n = shape[0]
    rng = torch.Generator().manual_seed(seed)
    ix = torch.randint(n, (n_boot, n), generator=rng)
    counts = torch.zeros(n_boot, n, dtype=torch.float64)
    counts.scatter_add_(1, ix, torch.ones_like(ix, dtype=counts.dtype))
    # Same multiplicities for all pathways, all models and all checkpoints.
    weights = torch.cat([torch.ones(1, n, dtype=counts.dtype), counts]) / n
    res = {k: weights @ v.double().cpu() for k, v in losses.items()}
    require((res["mean"] > 0).all(), "Undefined skill on bootstrap draw with zero denominator")
    metrics = dict(original_local_gain=res["m0"] - res["m1"],
                   residual_local_gain=res["m0"] - res["m2"],
                   residual_pathway_gain=res["m3"] - res["m2"],
                   residual_patient_gain=res["shift"] - res["m2"],
                   matched_skill=1 - res["m2"] / res["mean"])
    rows = []
    for name, values in metrics.items():
        stat = values.mean(1)
        lo, hi = torch.quantile(stat[1:], torch.tensor([.025, .975], dtype=stat.dtype))
        rows.append(dict(checkpoint=checkpoint, metric=name, estimate=float(stat[0]),
                         lo=float(lo), hi=float(hi), n_boot=n_boot, seed=seed))
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    out = p.parse_args(argv).out
    stamp = read_json(out / "replay_verified.json")
    path = out / "bootstrap_fixed.json"
    require(sha(path) == stamp["bootstrap_sha256"], "Inconsistent bootstrap snapshot")
    rows = read_json(path)
    require(len(rows) == 5 * len(stamp["states"]) and
            all(r["checkpoint"] in stamp["states"] and r["n_boot"] >= 2000
                and all(math.isfinite(r[k]) for k in ("lo", "hi", "estimate")) for r in rows),
            "Invalid interval summary")
    write_csv(out / "bootstrap_summary.csv", rows)
    print(f"Exported {len(rows)} paired intervals from frozen scores")


if __name__ == "__main__":
    main()
