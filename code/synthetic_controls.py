"""Known-answer controls for frozen DAMI pathway diagnostics.

Only CPU float64 random inputs are used here. Each seed shares its underlying
global features and standard normal noise across A-F. We standardize targets
using only their fit rows, as in the expression screening experiment.
"""
import argparse
import math
from pathlib import Path
from statistics import mean, stdev

import torch


N_FIT, N_VAL, K, D = 236, 59, 29, 8
SEEDS = (3, 17, 42)
EXTRA_NOISE_SEEDS = tuple(range(1000, 1020))
CASES = "ABCDEF"
TOL = 0.01
SCALARS = (
    "original_local_gain", "residual_local_gain", "residual_pathway_gain",
    "residual_patient_gain", "noise_control_gain", "nonlinear_global_mse",
    "global_mse", "nonlinear_skill", "matched_skill", "linear_explain",
    "residual_variance", "residual_effective_rank", "low_variance_fraction",
    "lam0", "lam1", "lam2",
)
OLD_KEYS = ("local_gain", "pathway_gain", "patient_gain", "matched_skill")
NEW_KEYS = ("residual_local_gain", "residual_pathway_gain", "residual_patient_gain",
            "matched_skill")


def _split(p, y):
    y = (y - y[:N_FIT].mean(0)) / y[:N_FIT].std(0, correction=0)
    return p[:N_FIT], p[N_FIT:], y[:N_FIT], y[N_FIT:], torch.ones(K, dtype=torch.bool)


def generate(case, seed):
    """Return fit/validation projections and targets followed by the active mask."""
    n = N_FIT + N_VAL
    rng = torch.Generator(device="cpu").manual_seed(seed)
    options = dict(generator=rng, dtype=torch.float64, device="cpu")
    g = torch.randn(n, D, **options)
    y = torch.randn(n, K, **options)
    if case == "A":
        p = g[:, None].expand(-1, K, -1).clone()
    elif case == "B":
        scales = .6 + .8 * torch.rand(K, **options)
        p = g[:, None] * (scales / scales.mean())[None, :, None]
    elif case in ("C", "D"):
        if case == "C":
            transform = torch.eye(D, dtype=g.dtype) + .3 * torch.randn(K, D, D, **options)
            bias = .5 * torch.randn(K, D, **options)
            p = torch.einsum("nd,kcd->nkc", g, transform) + bias
        else:
            u = torch.rand(K, **options)
            p = torch.tanh(g[:, None] * (1 + u[None, :, None]))
        p = p - p.mean(1, keepdim=True) + g[:, None]
    elif case in ("E", "F"):
        local = .5 * torch.randn(n, K, D, **options)
        p = g[:, None] + local
        if case == "F":
            w = torch.randn(D, K, **options)
            h = .8 * torch.randn(K, D, **options)
            y = .5 * (g @ w) + (local * h).sum(-1) + .2 * y
    else:
        raise ValueError("Expected a case in A-F")
    return _split(p, y)


def scale_signal(seed):
    """Extra negative control. A predictive whole image is the only source.

    Unlike A-E, Y depends on G. Scaling the same vector allows the legacy
    standardized ridge to spread its penalty across duplicate regressors.
    Keep these rows separate from the six prespecified controls.
    """
    n = N_FIT + N_VAL
    options = dict(generator=torch.Generator().manual_seed(seed), dtype=torch.float64,
                   device="cpu")
    g = torch.randn(n, 1, D, **options)
    w = torch.randn(D, K, **options) / math.sqrt(D)
    y = g[:, 0] @ w + .6 * torch.randn(n, K, **options)
    scales = torch.tensor([.9] * 14 + [1.1] * 14 + [1.], dtype=g.dtype)
    return _split(g * scales[None, :, None], y)


def evaluate(case, seed, batch, legacy, diagnose):
    old = legacy(*batch)
    new = diagnose(*batch, seed=seed)
    if not all(math.isfinite(old[k]) for k in OLD_KEYS) or not all(
            math.isfinite(new[k]) for k in SCALARS):
        raise ValueError(f"Nonfinite synthetic diagnostic for {case}, seed {seed}")
    return dict(case=case, seed=seed, truth=case == "F",
                original_valid=all(old[k] > 0 for k in OLD_KEYS),
                corrected_valid=all(new[k] > 0 for k in NEW_KEYS),
                **{"orig_" + k: old[k] for k in OLD_KEYS},
                **{k: new[k] for k in SCALARS})


def summarize(rows):
    """Use strict positive gain for noise frequency and report the joint gate too."""
    by_key = {(r["case"], r["seed"]): r for r in rows}
    expected = {(c, s) for c in CASES for s in SEEDS} | {("E", s) for s in EXTRA_NOISE_SEEDS}
    if set(by_key) != expected or len(rows) != len(expected):
        raise ValueError("Missing, duplicate or unexpected synthetic controls")
    noise = [r for r in rows if r["case"] == "E"]
    gains = [r["residual_local_gain"] for r in noise]
    fp = mean(x > 0 for x in gains)
    joint = mean(r["corrected_valid"] for r in noise)

    def small(case, key):
        return all(abs(by_key[case, seed][key]) < TOL for seed in SEEDS)

    f = [by_key["F", seed]["residual_local_gain"] for seed in SEEDS]
    d = [by_key["D", seed]["residual_local_gain"] for seed in SEEDS]
    checks = {
        "A_identical": small("A", "residual_local_gain") and small("A", "original_local_gain"),
        "B_scale": small("B", "residual_local_gain") and small("B", "residual_pathway_gain"),
        "C_affine": small("C", "residual_local_gain") and small("C", "residual_pathway_gain"),
        "D_nonlinear": all(abs(a) < TOL or abs(a) < .5 * b for a, b in zip(d, f)),
        "E_noise": mean(gains) <= 0 and fp < .1 and joint < .1,
        "F_signal": min(f) > 0 and sum(x > TOL for x in f) > len(f) / 2,
    }
    return dict(passed=all(checks.values()), checks=checks, seeds=list(SEEDS),
                tolerance=TOL, d_relative_bound=.5, noise_n=len(gains),
                noise_mean=mean(gains), noise_std=stdev(gains),
                noise_false_positive_rate=fp, noise_joint_false_positive_rate=joint,
                noise_legacy_joint_rate=mean(r["original_valid"] for r in noise),
                original_positive_rate_by_case={c: mean(r["original_valid"] for r in rows
                                                       if r["case"] == c) for c in CASES},
                corrected_positive_rate_by_case={c: mean(r["corrected_valid"] for r in rows
                                                        if r["case"] == c) for c in CASES})


def run(out):
    from replay_common import add_baseline, write_csv, write_json
    add_baseline()
    from dami_pathway_metrics import pathway_metrics
    from diag_metrics import diagnose

    out.mkdir(exist_ok=True, parents=True)
    paths = [out / name for name in ("synthetic_controls.csv", "synthetic_scale_signal.csv",
                                     "synthetic_summary.json")]
    if any(path.exists() for path in paths):
        raise FileExistsError("Synthetic outputs already exist. Choose a fresh output directory.")
    rows = []
    for case in CASES:
        seeds = SEEDS + EXTRA_NOISE_SEEDS if case == "E" else SEEDS
        for seed in seeds:
            rows.append(evaluate(case, seed, generate(case, seed), pathway_metrics, diagnose))
        print(f"Case {case} completed for {len(seeds)} seeds", flush=True)
    additional = [evaluate("scale_signal", s, scale_signal(s), pathway_metrics, diagnose)
                  for s in SEEDS]
    result = summarize(rows)
    result["extra_scale_signal"] = dict(
        legacy_joint_rate=mean(r["original_valid"] for r in additional),
        corrected_joint_rate=mean(r["corrected_valid"] for r in additional))
    write_csv(paths[0], rows)
    write_csv(paths[1], additional)
    write_json(paths[2], result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    result = run(args.out)
    print(result, flush=True)
    if not result["passed"]:
        raise SystemExit("Synthetic checks failed. Review synthetic_summary.json before any replay.")


if __name__ == "__main__":
    main()
