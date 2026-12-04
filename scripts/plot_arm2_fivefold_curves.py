#!/usr/bin/env python3
"""Draw the arm-2 five-fold score curves for the two decomposition variants.

The script only reads ``summary_curves.csv``, which the summariser wrote from
the ten ``report.json`` files of the arm-2 five-fold run.  It never touches the
outer test split and never trains anything.

Two panels per fold: the Harrell C and the NLL against the epoch.  The two
variants are drawn on the same axes, and the preselected final epoch is marked
so the reader can see how far the best looking epoch sits from the epoch the
protocol actually selects.

Usage::

    python scripts/plot_arm2_fivefold_curves.py \
        --curves /data1/decur_runs/MULTICANCER_ARM2_RU_AUX_FIVEFOLD/summary_curves.csv \
        --out results/arm2_ru_aux_fivefold_curves_20261204
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

# The style follows the existing arm plots so the figures read the same way.
STYLE = {
    'routed_ru_aux': {
        'label': 'adaptive decomposition',
        'colour': '#1f77b4',
        'linestyle': '-',
    },
    'routed_ru_aux_fixed_decomposition': {
        'label': 'fixed decomposition',
        'colour': '#d62728',
        'linestyle': '--',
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
    parser.add_argument('--out', required=True, help='Output directory')
    args = parser.parse_args()

    rows = read_curves(args.curves)
    folds = sorted(rows)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # One figure per fold with the C and the NLL side by side.
    for fold in folds:
        figure = Figure(figsize=(12, 4.6), dpi=140)
        FigureCanvasAgg(figure)
        axes = figure.subplots(1, 2)
        for arm, style in STYLE.items():
            curve = rows[fold].get(arm)
            if not curve:
                continue
            epochs = sorted(curve)
            c_values = [curve[e][0] for e in epochs]
            nll_values = [curve[e][1] for e in epochs]
            axes[0].plot(epochs, c_values, color=style['colour'], linestyle=style['linestyle'],
                         linewidth=1.6, label=style['label'])
            axes[1].plot(epochs, nll_values, color=style['colour'], linestyle=style['linestyle'],
                         linewidth=1.6, label=style['label'])
            # The protocol selects the final epoch, not the best looking one.
            final = epochs[-1]
            axes[0].plot([final], [curve[final][0]], marker='o', markersize=6,
                         color=style['colour'], markerfacecolor='none', markeredgewidth=1.6)
            axes[1].plot([final], [curve[final][1]], marker='o', markersize=6,
                         color=style['colour'], markerfacecolor='none', markeredgewidth=1.6)
        axes[0].set_title(f'BLCA fold{fold}: Harrell C')
        axes[0].set_xlabel('epoch')
        axes[0].set_ylabel('Harrell C')
        axes[1].set_title(f'BLCA fold{fold}: NLL')
        axes[1].set_xlabel('epoch')
        axes[1].set_ylabel('NLL')
        for axis in axes:
            axis.grid(True, alpha=0.3, linewidth=0.6)
            axis.legend(frameon=False, fontsize=9)
            axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        figure.tight_layout()
        path = out / f'arm2_fivefold_fold{fold}.png'
        figure.savefig(path)
        print(f'wrote {path}')

    # One figure with every fold, to read the spread and the pairing at once.
    figure = Figure(figsize=(12, 8.4), dpi=140)
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 2)
    for arm, style in STYLE.items():
        for index, metric in enumerate(('Harrell_C', 'NLL')):
            axis = axes[index // 2][index % 2]
            for fold in folds:
                curve = rows[fold].get(arm)
                if not curve:
                    continue
                epochs = sorted(curve)
                values = [curve[e][0 if metric == 'Harrell_C' else 1] for e in epochs]
                axis.plot(epochs, values, color=style['colour'], linestyle=style['linestyle'],
                          linewidth=1.4, alpha=0.85, label=f'{style["label"]} fold{fold}')
    for index, metric in enumerate(('Harrell_C', 'NLL')):
        axis = axes[index // 2][index % 2]
        axis.set_title(f'All five folds: {metric}')
        axis.set_xlabel('epoch')
        axis.set_ylabel(metric)
        axis.grid(True, alpha=0.3, linewidth=0.6)
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.legend(frameon=False, fontsize=7, ncol=2)
    figure.tight_layout()
    path = out / 'arm2_fivefold_all_folds.png'
    figure.savefig(path)
    print(f'wrote {path}')

    # The mean across folds against the epoch, which is the paired view.
    figure = Figure(figsize=(12, 4.6), dpi=140)
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 2)
    for arm, style in STYLE.items():
        epochs = sorted(set.intersection(*[set(rows[f][arm]) for f in folds
                                           if arm in rows[f]]))
        for index, metric in enumerate(('Harrell_C', 'NLL')):
            column = 0 if metric == 'Harrell_C' else 1
            values = [sum(rows[f][arm][e][column] for f in folds) / len(folds) for e in epochs]
            axes[column].plot(epochs, values, color=style['colour'],
                              linestyle=style['linestyle'], linewidth=1.8, label=style['label'])
    axes[0].set_title('Mean over the five folds: Harrell C')
    axes[0].set_ylabel('Harrell C')
    axes[1].set_title('Mean over the five folds: NLL')
    axes[1].set_ylabel('NLL')
    for axis in axes:
        axis.set_xlabel('epoch')
        axis.grid(True, alpha=0.3, linewidth=0.6)
        axis.legend(frameon=False, fontsize=9)
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    figure.tight_layout()
    path = out / 'arm2_fivefold_mean_curve.png'
    figure.savefig(path)
    print(f'wrote {path}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
