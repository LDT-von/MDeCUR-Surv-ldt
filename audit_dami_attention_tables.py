"""Recompute descriptive checks from the eight aggregate DAMI attention CSVs."""

import argparse
import csv
import json
import math
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import fmean


EPS = 1e-10  # Ignore floating-point residue from exactly uniform attention.
GAIN = "residual_local_gain"
EFF = "effective_patch_fraction"


def read_table(root, stem, keys=("checkpoint", "scheme")):
    rows = {}
    with (root / (stem + ".csv")).open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, strict=True)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError(f"{stem}: missing or duplicate headers")
        for row in reader:
            key = tuple(row[k] for k in keys)
            if None in row or not all(key) or key in rows:
                raise ValueError(f"{stem}: invalid or duplicate key {key}")
            for name, value in row.items():
                if name in keys or name in ("pre_cosine", "post_cosine"):
                    continue
                row[name] = float(value)
                if not math.isfinite(row[name]):
                    if row.get("reference") == "patch16_global_only" and name == GAIN and math.isnan(row[name]):
                        continue  # No 16-dimensional local probe was defined.
                    raise ValueError(f"{stem}: nonfinite {name} at {key}")
            rows[key] = row
    if not rows:
        raise ValueError(f"{stem}: empty table")
    return rows


def check_keys(name, table, expected):
    if set(table) != expected:
        raise ValueError(f"{name}: key mismatch {sorted(set(table) ^ expected)[:4]}")


def compare_report(path, summary, stats, checkpoints):
    """Check the published random-control table, allowing four-decimal rounding."""
    labels = {"A": "A", "×4": "B4", "×16": "B16", "余弦 .20": "FC20",
              "余弦 .05": "FC05", "均匀": "I"}
    reported = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) == 5 and cells[0] in labels:
            reported[labels[cells[0]]] = tuple(map(float, cells[1:]))
    if set(reported) != set(labels.values()):
        raise ValueError("Could not identify the published random-control table")
    tol = 0.00005 + EPS
    return {
        "learned_column_matches_single_checkpoints": [
            c for c in checkpoints if all(abs(summary[c, s][GAIN] - values[0]) <= tol
                                        for s, values in reported.items())],
        "learned_column_disagrees_with_mean": [
            s for s, v in reported.items() if abs(stats[s][GAIN] - v[0]) > tol],
        "random_column_disagrees_with_mean": [
            s for s, v in reported.items() if abs(stats[s]["random_gain"] - v[1]) > tol],
        "reported_delta_sign_reversed": [
            s for s, v in reported.items() if v[3] * stats[s]["learned_minus_random"] < -EPS],
    }


def audit(root, report=None):
    summary = read_table(root, "attention_intervention_summary")
    fixed = read_table(root, "fixed_global_comparison")
    paired = read_table(root, "paired_bootstrap")
    proj = read_table(root, "pre_post_projection_comparison")
    mismatch = read_table(root, "pathway_level_intervention")
    logits = read_table(root, "attention_logits_statistics", ("checkpoint",))
    patch = read_table(root, "patch_mean_comparison", ("checkpoint", "scheme", "reference"))
    rand = read_table(root, "random_query_controls", ("checkpoint", "matched_to", "seed"))
    checkpoints = sorted({c for c, s in summary})
    schemes = sorted({s for c, s in summary})
    seeds = sorted({z for c, s, z in rand})
    grid = set(product(checkpoints, schemes))
    if not {"A", "I"} <= set(schemes):
        raise ValueError("Missing original or uniform control")
    for name, rows in (("summary", summary), ("fixed", fixed), ("paired", paired), ("projection", proj)):
        check_keys(name, rows, grid)
    check_keys("patch", patch, set(product(checkpoints, schemes, ["patch8", "patch16_global_only"])))
    check_keys("random", rand, set(product(checkpoints, schemes, seeds)))
    check_keys("mismatch", mismatch, set(product(checkpoints, ["A"])))
    for table in (summary, fixed, paired, proj, mismatch, patch, rand):
        for key, row in table.items():
            if row["patches"] != summary[key[0], "A"]["patches"]:
                raise ValueError(f"Inconsistent patch count at {key}")
    for key, row in summary.items():
        if (abs(row[GAIN] - fixed[key]["variant_residual_local_gain"]) > EPS
                or abs(row[GAIN] - proj[key]["post_local_gain"]) > EPS
                or abs(row["nonlinear_global_mse"] - row["mse2"] - row["gain_vs_nonlinear_global"]) > EPS
                or paired[key]["diff_lo"] > paired[key]["diff_hi"]):
            raise ValueError(f"Inconsistent gain or interval at {key}")
    for key, row in mismatch.items():
        if abs(row["mismatched_mse"] - row["matched_mse"] - row["estimate"]) > EPS or row["lo"] > row["hi"]:
            raise ValueError(f"Inconsistent mismatch estimate or interval at {key}")

    stats = {}
    for s in schemes:
        keys = [(c, s) for c in checkpoints]
        means = {name: fmean(summary[k][name] for k in keys) for name in
                 (GAIN, EFF, "mean_pairwise_overlap", "normalized_entropy", "residual_pathway_gain", "matched_skill")}
        # Average seeds within each checkpoint, then pair checkpoints one to one.
        controls = {k: fmean(rand[k + (z,)][GAIN] for z in seeds) for k in keys}
        deltas = [summary[k][GAIN] - controls[k] for k in keys]
        stats[s] = {
            **means,
            "fixed_gain": fmean(fixed[k]["fixed_residual_local_gain"] for k in keys),
            "centered_gain": fmean(fixed[k]["centered_residual_local_gain"] for k in keys),
            "patch8_gain": fmean(patch[k + ("patch8",)][GAIN] for k in keys),
            "pre_projection_gain": fmean(proj[k]["pre_local_gain"] for k in keys),
            "random_gain": fmean(controls.values()),
            "learned_minus_random": fmean(deltas),
            "wins": sum(d > EPS for d in deltas),
            "losses": sum(d < -EPS for d in deltas),
            "max_abs_effective_fraction_gap": max(
                abs(summary[k][EFF] - rand[k + (z,)][EFF]) for k in keys for z in seeds),
        }

    def max_diff_error(field, sign=1):
        return max(abs(paired[c, s]["diff_estimate"] -
                       sign * (summary[c, "A"][field] - summary[c, s][field])) for c, s in grid)

    nonuniform = [(c, s) for c, s in grid if s != "I"]
    result = {
        "scope": "Descriptive checkpoint comparisons on shared patients; no patient-level inference.",
        "checkpoints": checkpoints, "seeds_per_control": len(seeds), "schemes": stats,
        "nonuniform_rows": len(nonuniform),
        "positive_variant_gain_by_checkpoint": Counter(c for c, s in nonuniform if summary[c, s][GAIN] > EPS),
        "logits": {
            "constant_columns_including_initialization": sorted(
                col for col in next(iter(logits.values())) if len({r[col] for r in logits.values()}) == 1),
            "patch_count_discrepancies": {
                c: {"summary": summary[c, "A"]["patches"], "logits": logits[c,]["patches"]}
                for c in checkpoints if summary[c, "A"]["patches"] != logits[c,]["patches"]},
        },
        "paired_bootstrap_max_abs_error": {
            "mse2_A_minus_scheme": max_diff_error("mse2"),
            "gain_A_minus_scheme": max_diff_error(GAIN),
            "gain_scheme_minus_A": max_diff_error(GAIN, -1),
        },
        "mismatch": {
            "rows": len(mismatch), "schemes": sorted({s for c, s in mismatch}),
            "has_pathway_column": any("pathway" in col for col in next(iter(mismatch.values()))),
            "positive_estimates": sum(r["estimate"] > EPS for r in mismatch.values()),
            "intervals_cover_zero": sum(r["lo"] <= 0 <= r["hi"] for r in mismatch.values()),
        },
    }
    if report:
        result["report_random_table"] = compare_report(report, summary, stats, checkpoints)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Directory containing the aggregate CSVs")
    parser.add_argument("--report", type=Path, help="Also check the Chinese Markdown report's random table")
    args = parser.parse_args()
    try:
        print(json.dumps(audit(args.results, args.report), indent=2, sort_keys=True, allow_nan=False))
    except (OSError, KeyError, ValueError, TypeError, csv.Error) as exc:
        parser.error(str(exc))
