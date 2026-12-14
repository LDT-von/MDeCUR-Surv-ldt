"""Six aggregate diagnostics. Only read summary CSVs, never checkpoints or patient arrays."""
import argparse
import csv
from io import BytesIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np


INK, DIM, RULE = "#162F48", "#455B70", "#DBE3E9"
BLUE, ORANGE, TEAL = "#3663A3", "#BF5A21", "#00736B"
MODELS = (("orig_local_gain", "Original · fixed penalty", BLUE, "o"),
          ("original_local_gain", "Raw deviation · fit CV", ORANGE, "s"),
          ("residual_local_gain", "Residual · fit CV", TEAL, "D"))
BUDGETS = ("patches", "warmup_epochs", "epochs")
ORDER = "Rows list patch count / stage 1 epochs / stage 2 epochs."


def read_rows(directory, name):
    path = directory / (name + ".csv")
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"Empty input {path.name}")
    return rows


def indexed(rows, *keys):
    result = {tuple(row[k] for k in keys): row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"Repeated values for {keys}")
    return result


def number(row, key):
    x = float(row[key])
    if not np.isfinite(x):
        raise ValueError(f"Invalid aggregate {key}")
    return x


def budget(r):
    return tuple(int(r[k]) for k in BUDGETS)


def label(r):
    return " / ".join(map(str, budget(r)))


def canvas(title, subtitle, width=10, height=5.8):
    fig = plt.figure(figsize=(width, height))
    fig.text(.035, 1 - .21/height, title, fontsize=16, fontweight="bold", va="top")
    fig.text(.035, 1 - .56/height, subtitle, fontsize=10, color=DIM, va="top")
    return fig


def key(fig, markers):
    handles = [Line2D([], [], color=c, marker=m, ls="none", markersize=7, label=name)
               for name, c, m in markers]
    fig.legend(handles=handles, ncol=len(handles), loc="upper left", frameon=False,
               borderaxespad=0, borderpad=0, handletextpad=.25, columnspacing=1.8,
               bbox_to_anchor=(.03, 1 - .88/fig.get_figheight()), fontsize=9.5)


def rows_axis(fig, checkpoints, bottom=.14):
    ax = fig.add_subplot()
    fig.subplots_adjust(left=.18, right=.96, top=1 - 1.23/fig.get_figheight(), bottom=bottom)
    ax.set_yticks(range(len(checkpoints)), [label(r) for r in checkpoints])
    ax.set_ylim(len(checkpoints) - .5, -.5)
    for i in range(0, len(checkpoints), 2):
        ax.axhspan(i - .5, i + .5, color="#F3F7FA", zorder=-2)
    ax.grid(axis="x")
    return ax


def gain_plot(data, intervals):
    title = "Do pathway features add predictive information?"
    note = " Whiskers show 95% paired bootstrap intervals for fixed CV probes." if intervals else ""
    fig = canvas(title, ORDER, height=max(4.2, 2.5 + .53 * len(data)))
    key(fig, [m[1:] for m in MODELS])
    ax = rows_axis(fig, data, bottom=1.06/fig.get_figheight())
    ax.axvline(0, color=DIM, lw=1.1)
    for j, (metric, _, color, marker) in enumerate(MODELS):
        y = np.arange(len(data)) + .24 * (j - 1)
        for row, pos in zip(data, y):
            if intervals and j:
                ci = intervals[row["checkpoint"], metric]
                value = number(row, metric)
                if not np.isclose(number(ci, "estimate"), value, atol=1e-6):
                    raise ValueError(f"Bootstrap estimate differs for {metric}")
                ax.plot([number(ci, "lo"), number(ci, "hi")], [pos, pos],
                        lw=1.6, color=color, alpha=.85, marker="|")
        ax.scatter([number(r, metric) for r in data], y, c=color, marker=marker,
                   edgecolors="white", s=46, linewidths=.7, zorder=3)
    ax.set_xlabel("Reduction in validation MSE relative to each whole-slide baseline", labelpad=8)
    fig.text(.035, .21/fig.get_figheight(), "Positive values favor local features." + note,
             fontsize=9, color=DIM)
    return fig


def heatmap(data, matrix):
    fig = canvas("Local gain by pathway after linear adjustment", ORDER, width=11,
                 height=max(4.5, 2.7 + .47 * len(data)))
    ax = fig.add_subplot()
    fig.subplots_adjust(left=.15, right=.97, top=1 - .96/fig.get_figheight(),
                        bottom=1.64/fig.get_figheight())
    cmap = LinearSegmentedColormap.from_list("gain", ["#A73818", "#FFFAF6", "#006963"], N=257)
    cmap.set_bad("#C8D2DE")
    scale = float(np.nanmax(np.abs(matrix))) or 1.
    im = ax.imshow(matrix, cmap=cmap, aspect="auto", interpolation="none", vmin=-scale, vmax=scale)
    ax.set_yticks(range(len(data)), [label(r) for r in data])
    ax.set_xticks(range(matrix.shape[1]))
    ax.tick_params(axis="x", labelsize=8.5)
    ax.set_xlabel("Pathway index (zero-based)", labelpad=6)
    for x in np.arange(.5, matrix.shape[1] - 1):
        ax.axvline(x, color="white", lw=.55)
    for y in np.arange(.5, len(data) - 1):
        ax.axhline(y, color="white", lw=.8)
    cax = fig.add_axes([.24, .68/fig.get_figheight(), .58, .15/fig.get_figheight()])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=np.linspace(-scale, scale, 5))
    missing = "    ·    Grey cells indicate inactive pathways" if np.isnan(matrix).any() else ""
    cb.set_label("MSE reduction from adding residuals" + missing, labelpad=6)
    cb.outline.set_visible(False)
    return fig


def attention_plot(data, rows):
    lookup = indexed(rows, "checkpoint", "metric")
    names = {r["checkpoint"]: label(r) for r in data}
    ids = list(names) + sorted({r["checkpoint"] for r in rows if r["checkpoint"].startswith("random_")},
                               key=lambda k: int(lookup[k, "mean_pairwise_overlap"]["patches"]))
    fig = canvas("Shared attention and effective patch coverage",
                 "High overlap can reflect either uniform attention or a common focus on a few patches.",
                 width=11, height=max(5.4, 2 + .39 * len(ids)))
    key(fig, [("Trained model", BLUE, "o"), ("Random initialization", ORANGE, "D")])
    ax = fig.add_axes([.09, .17, .43, .83 - 1.35/fig.get_figheight()])
    table = fig.add_axes([.59, .14, .38, .86 - 1.26/fig.get_figheight()])
    table.axis("off")
    table.set(xlim=(0, 1), ylim=(len(ids) + .6, -1.05))
    for pos, heading, ha in ((.06, "P / W / S", "left"), (.70, "Overlap", "right"),
                              (.99, "Effective", "right")):
        table.text(pos, -.68, heading, ha=ha, weight="bold", color=DIM, fontsize=9)
    for i, ck in enumerate(ids):
        r = lookup[ck, "mean_pairwise_overlap"]
        y = number(r, "value")
        x = number(lookup[ck, "effective_patch_fraction"], "value")
        color, symbol = (BLUE, "o") if ck in names else (ORANGE, "D")
        ax.scatter(x, y, marker=symbol, color=color, s=65, edgecolor="white", alpha=.86)
        table.axhline(i - .45, color=RULE, lw=.8)
        table.scatter(.02, i, marker=symbol, color=color, s=25)
        table.text(.06, i, names.get(ck, f"{r['patches']} / random"), va="center", fontsize=9)
        for pos, value in ((.70, y), (.99, x)):
            table.text(pos, i, f"{value:.2%}", va="center", ha="right", fontsize=9)
    ax.grid()
    ax.set_xlabel("Effective fraction of valid patches", labelpad=8)
    ax.set_ylabel("Pairwise attention overlap", labelpad=8)
    for axis, limits, setter in ((ax.xaxis, ax.get_xlim(), ax.set_xlim),
                                 (ax.yaxis, ax.get_ylim(), ax.set_ylim)):
        setter(max(0., limits[0]), min(1., limits[1]))
        axis.set_major_locator(MaxNLocator(nbins=5))
        axis.set_major_formatter(PercentFormatter(xmax=1))
    fig.text(.59, .085, "P / W / S = patches / stage 1 epochs / stage 2 epochs",
             color=DIM, fontsize=8.8)
    return fig


def budget_plot(data):
    fig = canvas("Controlled comparisons across training budgets",
                 "Each column varies one setting. Lines link comparable endpoints from the saved models.",
                 width=11.8, height=7.6)
    axes = fig.subplots(3, 3, sharex="col", sharey="row")
    fig.subplots_adjust(left=.12, right=.97, top=.79, bottom=.115, hspace=.25, wspace=.13)
    labels = ["Patches", "Stage 1 epochs", "Stage 2 epochs"]
    metrics = (("residual_local_gain", "Residual local gain", TEAL),
               ("residual_pathway_gain", "Pathway swap penalty", BLUE),
               ("low_variance_fraction", "Low variance fraction", ORANGE))
    for j, title in enumerate(labels):
        groups = {}
        for r in data:
            fixed = tuple(v for i, v in enumerate(budget(r)) if i != j)
            groups.setdefault(fixed, []).append(r)
        group = max(groups.values(), key=len)
        fixed = "  ·  ".join(f"{labels[i]} {v}" for i, v in enumerate(budget(group[0])) if i != j)
        axes[0, j].set_title(fixed if len(group) > 1 else "No matched contrast", fontsize=9.5, pad=10)
        axes[-1, j].set_xlabel(title, labelpad=7)
        x = [budget(r)[j] for r in group]
        axes[-1, j].set_xticks(x)
        for i, (k, name, color) in enumerate(metrics):
            ax = axes[i, j]
            if not j:
                ax.set_ylabel(name, fontsize=9.5)
            ax.grid(axis="y")
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            if i == 2:
                ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
                ax.set_ylim(-.03, 1.03)
            else:
                ax.axhline(0, color=DIM, lw=.8, ls="--")
            ax.plot(x, [number(r, k) for r in group], marker="o", color=color,
                    lw=1.8, markersize=6, markeredgecolor="white")
            ax.margins(x=.1, y=.13)
    return fig


def explain_plot(data, values):
    fig = canvas("How much pathway variation does the whole slide explain?",
                 "Fit patients only. Each dot summarizes one pathway across its projected coordinates.",
                 height=max(4.1, 2.4 + .54 * len(data)))
    key(fig, [("Individual pathways", BLUE, "o"), ("Model mean", INK, "D")])
    ax = rows_axis(fig, data, bottom=.81/fig.get_figheight())
    jitter = np.random.default_rng(7).uniform(-.23, .23, values.shape)
    for i, (row, r2) in enumerate(zip(data, values)):
        ax.scatter(r2, i + jitter[i], color=BLUE, s=18, alpha=.6, linewidths=0)
        ax.scatter(number(row, "linear_explain"), i, marker="D", color=INK, s=50,
                   edgecolor="white", linewidth=.8)
    ax.axvline(.9, color=ORANGE, ls="--", lw=1.1)
    ax.set_xlabel("Linear fit $R^2$ for the pathway deviation      ·      dashed line at 0.90", labelpad=7)
    ax.set_xlim(min(-.01, ax.get_xlim()[0]), 1.01)
    return fig


def synthetic_plot(rows):
    fig = canvas("Recovery of known synthetic controls",
                 "Small dots show individual runs. Large markers show means. Panels use separate scales.",
                 width=11, height=5.2)
    key(fig, [m[1:] for m in MODELS])
    axes = fig.subplots(1, 2, gridspec_kw={"width_ratios": [5, 1]})
    fig.subplots_adjust(left=.093, right=.975, wspace=.21, top=.74, bottom=.17)
    names = {"A": "Identical", "B": "Scaled", "C": "Affine", "D": "Nonlinear",
             "E": "Noise", "F": "Local signal"}
    for ax, cases in zip(axes, ("ABCDE", "F")):
        ax.grid(axis="y")
        ax.axhline(0, color=DIM, lw=1.1)
        ax.set_xlim(-.54, len(cases) - .46)
        ax.set_xticks(range(len(cases)), [f"{c}\n{names[c]}" for c in cases])
        ax.tick_params(axis="x", pad=8)
        for i, c in enumerate(cases):
            group = [r for r in rows if r["case"] == c]
            if not group:
                raise ValueError(f"Missing synthetic case {c}")
            for j, (k, _, color, marker) in enumerate(MODELS):
                vals = [number(r, k) for r in group]
                x = i + (j - 1) * .24
                ax.scatter(x + np.linspace(-.056, .056, len(vals)), vals,
                           s=18, facecolor=color, alpha=.45, linewidths=0)
                ax.scatter(x, np.mean(vals), marker=marker, color=color, s=56,
                           edgecolor="white", lw=.8, zorder=3)
    axes[0].set_ylabel("Reduction in validation MSE", labelpad=8)
    return fig


def make_figures(results, out):
    results, out = Path(results), Path(out)
    data = sorted(read_rows(results, "original_vs_corrected_metrics"), key=budget)
    indexed(data, "checkpoint")
    rows = read_rows(results, "pathway_level_analysis")
    paths = sorted({int(row["pathway"]) for row in rows})
    lookup = indexed(rows, "checkpoint", "pathway")
    if paths != list(range(len(paths))):
        raise ValueError("Pathways must use contiguous zero-based indices")
    def matrix(k):
        a = np.array([[float(lookup[r["checkpoint"], str(j)][k] or "nan") for j in paths]
                      for r in data])
        if np.isinf(a).any() or not np.isfinite(a).any():
            raise ValueError(f"Invalid pathway summary {k}")
        return a
    ci = (indexed(read_rows(results, "bootstrap_summary"), "checkpoint", "metric")
          if (results / "bootstrap_summary.csv").is_file() else {})
    plots = [("original_vs_corrected", gain_plot, (data, ci)),
             ("pathway_residual_heatmap", heatmap, (data, matrix("residual_gain_k"))),
             ("overlap_vs_effective", attention_plot, (data, read_rows(results, "attention_diagnostics"))),
             ("budget_curves", budget_plot, (data,)),
             ("linear_explain", explain_plot, (data, matrix("linear_explain_k"))),
             ("synthetic_controls", synthetic_plot, (read_rows(results, "synthetic_controls"),))]
    out.mkdir(parents=True, exist_ok=True)
    if any((out / f"fig_{name}.png").exists() for name, *_ in plots):
        raise FileExistsError("Figure files exist. Choose a fresh --out directory.")
    rendered = {}
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "axes.axisbelow": True,
                         "grid.color": RULE, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": RULE, "text.color": INK, "axes.labelcolor": INK,
                         "axes.titlecolor": DIM, "xtick.color": DIM, "ytick.color": DIM,
                         "xtick.major.size": 0, "ytick.major.size": 0}):
        for name, draw, args in plots:
            fig = draw(*args)
            try:
                buf = BytesIO()
                fig.savefig(buf, format="png", dpi=180, facecolor="white")
                rendered[name] = buf.getvalue()
            finally:
                plt.close(fig)
    # Validate all panels before publishing the set. Never replace an earlier figure.
    for name, image in rendered.items():
        with (out / f"fig_{name}.png").open("xb") as f:
            f.write(image)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--results", type=Path, help="Defaults to the results folder beside --out")
    args = parser.parse_args()
    make_figures(args.results or args.out.parent / "results", args.out)
