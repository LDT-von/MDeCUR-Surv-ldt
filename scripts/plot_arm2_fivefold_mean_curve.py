#!/usr/bin/env python3
"""Draw the arm-2 five-fold mean score curve with the fold dispersion.

The script only reads ``summary_curves.csv``, which the summariser wrote from
the ten ``report.json`` files of the arm-2 five-fold run.  It never touches the
outer test split and never trains anything.

For every epoch the script draws the mean across the five folds and a band of
one standard deviation around it, so the reader can see the fold dispersion and
not only the mean.  The band is the dispersion across folds, not a confidence
interval, and the two variants share the same folds.

The epoch the protocol actually selects, the final one, is marked on every
curve so the reader can tell how far the best looking epoch sits from the
selected one.

Usage::

    python scripts/plot_arm2_fivefold_mean_curve.py \
        --curves /data1/decur_runs/MULTICANCER_ARM2_RU_AUX_FIVEFOLD/summary_curves.csv \
        --out results/arm2_ru_aux_fivefold_curves_20261204/arm2_fivefold_mean_curve.png
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
import statistics

import matplotlib
matplotlib.use('Agg')
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
import numpy

STYLE = {
    'routed_ru_aux': {
        'label': 'adaptive decomposition',
        'colour': '#1f77b4',
        'linestyle': '-',
        'fill': '#1f77b4',
    },
    'routed_ru_aux_fixed_decomposition': {
        'label': 'fixed decomposition',
        'colour': '#d62728',
        'linestyle': '--',
        'fill': '#d62728',
    },
}


def read_curves(path):
    rows = defaultdict(lambda: defaultdict(dict))
    with Path(path).open(encoding='utf-8', newline='') as handle:
        for row in csv.DictReader(handle):
            rows[int(row['fold'])][row['arm']][int(row['epoch'])] = (
                float(row['Harrell_C']), float(row['NLL']))
    if not rows:
        raise SystemExit(f'No curves in {path}')
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--curves', required=True, help='summary_curves.csv of the arm-2 run')
    parser.add_argument('--out', required=True, help='Output PNG path')
    args = parser.parse_args()

    rows = read_curves(args.curves)
    folds = sorted(rows)

    figure = Figure(figsize=(11, 6.2), dpi=140)
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 2)

    for arm, style in STYLE.items():
        arms = [f for f in folds if arm in rows[f]]
        epochs = sorted(set.intersection(*[set(rows[f][arm]) for f in arms]))
        for index, (column, label) in enumerate(((0, 'Harrell C'), (1, 'NLL'))):
            axis = axes[index]
            per_fold = [[rows[f][arm][e][column] for e in epochs] for f in arms]
            # One value per epoch, aggregated across the folds.
            means = [statistics.fmean(fold_values[index] for fold_values in per_fold)
                     for index in range(len(epochs))]
            deviations = [statistics.stdev([fold_values[index] for fold_values in per_fold])
                          if len(arms) > 1 else 0.0 for index in range(len(epochs))]
            lower = [m - d for m, d in zip(means, deviations)]
            upper = [m + d for m, d in zip(means, deviations)]
            axis.fill_between(numpy.asarray(epochs), numpy.array(lower), numpy.array(upper),
                              color=style['fill'], alpha=0.14, linewidth=0)
            axis.plot(epochs, means, color=style['colour'], linestyle=style['linestyle'],
                      linewidth=2.0, label=style['label'])
            # Mark the epoch the protocol selects, the final one.
            final = epochs[-1]
            axis.plot([final], [means[-1]], marker='o', markersize=8,
                      color=style['colour'], markerfacecolor='none', markeredgewidth=2.0)
            # Mark the best looking epoch of the mean curve.
            if column == 0:
                best = max(range(len(means)), key=lambda i: means[i])
                axis.plot([epochs[best]], [means[best]], marker='*', markersize=13,
                          color=style['colour'], markeredgecolor='white',
                          markeredgewidth=0.6, zorder=5)
            axis.set_title(f'{label}: mean over {len(arms)} folds (band = 1 sd across folds)')
            axis.set_xlabel('epoch')
            axis.set_ylabel(label)
            axis.grid(True, alpha=0.3, linewidth=0.6)
            axis.legend(frameon=False, fontsize=9)
            axis.xaxis.set_major_locator(MaxNLocator(integer=True))

    figure.suptitle('Arm 2 (routed_ru_aux), BLCA five folds: adaptive vs fixed decomposition\n'
                     'circle = prespecified final epoch (the selected one),  '
                     'star = best epoch of the mean curve', fontsize=11)
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out)
    print(f'wrote {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
