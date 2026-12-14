"""Aggregate-only figures from the intervention result tables."""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

ORDER = ["A", "B2", "B4", "B8", "B16", "FC20", "FC10", "FC05", "I"]
LABEL = {"A": "orig", "B2": "x2", "B4": "x4", "B8": "x8", "B16": "x16",
         "FC20": "cos .20", "FC10": "cos .10", "FC05": "cos .05", "I": "uniform"}


def num(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return float("nan")


def load(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--figures", type=Path, required=True)
    a = p.parse_args(argv)
    r, fig = a.results, a.figures
    fig.mkdir(parents=True, exist_ok=True)
    summ = load(r / "attention_intervention_summary.csv")
    logits = load(r / "attention_logits_statistics.csv")
    pp = load(r / "pre_post_projection_comparison.csv")
    rq = load(r / "random_query_controls.csv")
    pw = load(r / "pathway_level_intervention.csv")
    cps = []
    for row in summ:
        if row["checkpoint"] not in cps:
            cps.append(row["checkpoint"])

    def avg(table, field, key="scheme", group=None):
        out = defaultdict(list)
        for row in table:
            if group is not None and row.get(key) not in group:
                continue
            out[row[key]].append(num(row[field]))
        return {k: (sum(v) / len(v), (sum((x - sum(v) / len(v)) ** 2 for x in v) / len(v)) ** .5)
                for k, v in out.items()}

    def series(table, field):
        return [avg(table, field)[s][0] for s in ORDER]

    # Fig 1: logits SD vs attention entropy.
    fig1, ax = plt.subplots()
    ent = {row["checkpoint"]: num(row["normalized_entropy"]) for row in summ if row["scheme"] == "A"}
    for row in logits:
        if row["checkpoint"] in ent:
            ax.scatter(num(row["logits_std_within"]), ent[row["checkpoint"]], label=row["checkpoint"])
    ax.set_xlabel("logits SD within patient/pathway")
    ax.set_ylabel("normalized attention entropy (scheme A)")
    ax.set_title("Fig 1  logits spread vs attention entropy")
    ax.legend(fontsize=6)
    fig1.tight_layout(); fig1.savefig(fig / "fig1_logit_std_vs_entropy.png", dpi=150)

    for name, field, title in (("fig2_scale_vs_overlap.png", "mean_pairwise_overlap", "Fig 2  scale vs pathway overlap"),
                              ("fig3_scale_vs_effective.png", "effective_patch_fraction", "Fig 3  scale vs effective patch fraction"),
                              ("fig4_scale_vs_residual_local_gain.png", "residual_local_gain", "Fig 4  scale vs corrected local gain")):
        f, ax = plt.subplots()
        vals = avg(summ, field)
        ax.errorbar(range(len(ORDER)), [vals[s][0] for s in ORDER], yerr=[vals[s][1] for s in ORDER],
                    marker="o", capsize=3)
        ax.set_xticks(range(len(ORDER)), [LABEL[s] for s in ORDER])
        ax.axhline(0, color="gray", lw=.8)
        ax.set_title(title + " (mean +- SD over 7 checkpoints)")
        f.tight_layout(); f.savefig(fig / name, dpi=150)

    # Fig 5: learned vs matched random queries.
    f, ax = plt.subplots()
    learned = {row["scheme"]: num(row["residual_local_gain"]) for row in summ}
    rqm = defaultdict(list)
    for row in rq:
        rqm[row["matched_to"]].append(num(row["residual_local_gain"]))
    xs = range(len(ORDER))
    ax.bar([x - .2 for x in xs], [learned[s] for s in ORDER], .4, label="learned")
    ax.bar([x + .2 for x in xs], [sum(rqm[s]) / len(rqm[s]) for s in ORDER], .4, label="matched random")
    ax.errorbar([x + .2 for x in xs], [sum(rqm[s]) / len(rqm[s]) for s in ORDER],
                yerr=[(sum((v - sum(rqm[s]) / len(rqm[s])) ** 2 for v in rqm[s]) / len(rqm[s])) ** .5
                      for s in ORDER], fmt="none", ecolor="black", capsize=3)
    ax.set_xticks(list(xs), [LABEL[s] for s in ORDER])
    ax.axhline(0, color="gray", lw=.8)
    ax.set_ylabel("residual local gain")
    ax.set_title("Fig 5  learned vs concentration-matched random queries")
    ax.legend(fontsize=7)
    f.tight_layout(); f.savefig(fig / "fig5_learned_vs_random.png", dpi=150)

    # Fig 6: pre vs post projection.
    f, ax = plt.subplots()
    for s in ORDER:
        pre = [num(row["pre_local_gain"]) for row in pp if row["scheme"] == s]
        post = [num(row["post_local_gain"]) for row in pp if row["scheme"] == s]
        ax.scatter(pre, post, s=14, label=LABEL[s])
    lim = [-.09, .05]
    ax.plot(lim, lim, color="gray", lw=.8)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("pre-projection local gain"); ax.set_ylabel("post-projection local gain")
    ax.set_title("Fig 6  predictive gain before vs after dense_path")
    ax.legend(fontsize=6)
    f.tight_layout(); f.savefig(fig / "fig6_pre_vs_post_projection.png", dpi=150)

    # Fig 7: 29-pathway local gain heatmap (matched - mismatched per pathway).
    f, ax = plt.subplots(figsize=(6, 3))
    names = [row["checkpoint"] for row in pw]
    mat = torch.zeros(len(names), 29)
    for i, row in enumerate(pw):
        mat[i] = float("nan")
    # The mismatch table stores aggregates per checkpoint; show aggregates.
    ax.barh(range(len(names)), [num(row["estimate"]) for row in pw])
    ax.set_yticks(range(len(names)), names, fontsize=6)
    ax.set_xlabel("matched - mismatched MSE (pathway mean)")
    ax.set_title("Fig 7  pathway-level matched vs mismatched input")
    f.tight_layout(); f.savefig(fig / "fig7_pathway_gain.png", dpi=150)

    # Fig 8: geometry separation vs true predictive gain.
    f, ax = plt.subplots()
    for row in summ:
        ax.scatter(1 - num(row["mean_pairwise_overlap"]), num(row["residual_local_gain"]),
                   s=12, label=row["scheme"] if row["checkpoint"] == cps[0] else None)
    ax.axhline(0, color="gray", lw=.8)
    ax.set_xlabel("1 - mean pairwise overlap (geometry separation)")
    ax.set_ylabel("residual local gain")
    ax.set_title("Fig 8  geometry separation vs predictive gain")
    ax.legend(fontsize=6)
    f.tight_layout(); f.savefig(fig / "fig8_geometry_vs_gain.png", dpi=150)
    plt.close("all")
    print("figures written")


if __name__ == "__main__":
    main()
