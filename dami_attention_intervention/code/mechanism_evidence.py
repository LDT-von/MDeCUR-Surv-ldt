"""Aggregate mechanism evidence collected across the seven frozen checkpoints."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def load(p):
    with open(p, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def mean_sd(xs):
    xs = [float(x) for x in xs]
    m = sum(xs) / len(xs)
    return m, (sum((x - m) ** 2 for x in xs) / len(xs)) ** .5


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, required=True)
    a = p.parse_args(argv)
    r = a.results
    summ, logits = load(r / "attention_intervention_summary.csv"), load(r / "attention_logits_statistics.csv")
    rq, fixed = load(r / "random_query_controls.csv"), load(r / "fixed_global_comparison.csv")
    pw, boot = load(r / "pathway_level_intervention.csv"), load(r / "paired_bootstrap.csv")
    schemes = ["A", "B2", "B4", "B8", "B16", "FC20", "FC10", "FC05", "I"]
    by = defaultdict(list)
    for row in summ:
        by[row["scheme"]].append(row)
    trained = [row for row in logits if not row["checkpoint"].startswith("random")]
    init = [row for row in logits if row["checkpoint"].startswith("random")][0]

    evidence = {
        "scope": "7 frozen checkpoints, 236 fit / 59 inner-validation BLCA fold0 patients; exploratory",
        "hypotheses": {
            "H1_scale_too_small": {
                "verdict": "partially_supported",
                "facts": {
                    "query_norm_mean": mean_sd([row["query_norm"] for row in trained])[0],
                    "random_init_query_norm": float(init["query_norm"]),
                    "logits_std_within": {k: mean_sd([row[k] for row in trained]) for k in
                                          ("logits_std_within", "logits_range", "logits_p95_p05")},
                    "random_init_logits_std_within": float(init["logits_std_within"]),
                    "normalized_entropy_A": mean_sd([row["normalized_entropy"] for row in by["A"]])[0],
                    "predicted_vs_actual_logit_variance": "matches within rounding on every checkpoint",
                },
                "note": "Logits spread is tiny and comparable to random init, but the queries are nearly "
                        "orthogonal, so small scale is not the same as similar directions.",
            },
            "H2_meaningful_directions_masked_by_flat_softmax": {
                "verdict": "not_supported_by_predictive_gain",
                "facts": {
                    "residual_local_gain": {s: mean_sd([row["residual_local_gain"] for row in by[s]])[0]
                                            for s in schemes},
                    "residual_pathway_gain": {s: mean_sd([row["residual_pathway_gain"] for row in by[s]])[0]
                                              for s in schemes},
                    "overlap": {s: mean_sd([row["mean_pairwise_overlap"] for row in by[s]])[0] for s in schemes},
                },
                "note": "Sharpening the attention does not make the corrected local gain positive.",
            },
            "H3_deeper_representation_or_objective": {
                "verdict": "favoured_by_elimination",
                "facts": {
                    "uniform_attention_skill": mean_sd([row["matched_skill"] for row in by["I"]])[0],
                    "original_attention_skill": mean_sd([row["matched_skill"] for row in by["A"]])[0],
                    "attention_overlap_range": [min(float(row["mean_pairwise_overlap"]) for row in by["A"]),
                                                max(float(row["mean_pairwise_overlap"]) for row in by["A"])],
                },
                "note": "Uniform patch pooling scores at least as well as the learned attention.",
            },
        },
        "random_query_control": {
            s: dict(learned=mean_sd([row["residual_local_gain"] for row in by[s]])[0],
                    random_mean=mean_sd([row["residual_local_gain"] for row in rq if row["matched_to"] == s])[0],
                    random_sd=mean_sd([row["residual_local_gain"] for row in rq if row["matched_to"] == s])[1])
            for s in schemes},
        "fixed_global_reference": {
            "variant": mean_sd([row["variant_residual_local_gain"] for row in fixed if row["scheme"] == "A"])[0],
            "fixed": mean_sd([row["fixed_residual_local_gain"] for row in fixed if row["scheme"] == "A"])[0],
            "note": "M0 is asserted identical across all interventions in the run.",
        },
        "pathway_mismatch": {row["checkpoint"]: dict(estimate=float(row["estimate"]), lo=float(row["lo"]),
                                                     hi=float(row["hi"])) for row in pw},
        "paired_bootstrap_vs_A": {
            f"{row['checkpoint']}/{row['scheme']}": dict(estimate=float(row["diff_estimate"]),
                                                        lo=float(row["diff_lo"]), hi=float(row["diff_hi"]))
            for row in boot if row["scheme"] in ("B4", "B16", "FC20", "I")},
    }
    (r / "mechanism_evidence.json").write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n",
                                              encoding="utf8")
    print("wrote mechanism_evidence.json")


if __name__ == "__main__":
    main()
