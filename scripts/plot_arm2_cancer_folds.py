#!/usr/bin/env python3
"""Draw the per fold score curves of one cancer for the main method.

The main method is ``routed_ru_aux``: a stage-0 warmup followed by 35
supervised continuation epochs with the eight stage-0 auxiliary losses.  The
script draws one small panel per fold, so a reader can see every fold on its
own instead of averaged into a single curve.

A fold that is still training is drawn from its log: the validation lines are
read one by one and a fold that has not finished yet is marked as unfinished,
because its last epoch is not the preselected epoch.  A finished fold is
drawn from its report, and the preselected final epoch is marked so the
reader can see how far the best looking epoch sits from the epoch the
protocol actually selects.

The script only reads the run directory.  It never trains anything, never
writes into a run directory and never touches the outer test split.

Usage::

    python scripts/plot_arm2_cancer_folds.py --cancer kirc \
        --out /data1/decur_runs/MULTICANCER_ARM2_RU_AUX_FIVEFOLD/figures
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

MAIN_ARM = 'routed_ru_aux'
EPOCH_BUDGET = 35
COLOURS = ['#1f77b4', '#d62728', '#2ca02c', '#9467bd', '#ff7f0e']


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return None


def curve_from_log(path):
    """Read the validation curve of a running fold from its log."""
    curve = []
    try:
        text = Path(path).read_text(encoding='utf-8', errors='replace')
    except OSError:
        return curve
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith('{'):
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if record.get('stage') != 'supervised_validation':
            continue
        if record.get('epoch') is None or record.get('Harrell_C') is None:
            continue
        curve.append((record['epoch'], record['Harrell_C'], record.get('NLL')))
    return curve


def fold_curve(root, cancer, fold):
    """Return the curve of one fold and whether the fold is finished."""
    directory = root / f'{cancer}_fold{fold}'
    if not directory.is_dir():
        return None, False, None
    report = read_json(directory / MAIN_ARM / 'report.json')
    if report is not None:
        curve = [(c.get('epoch'), c.get('Harrell_C'), c.get('NLL'))
                 for c in (report.get('validation_curve') or [])]
        curve = [c for c in curve if c[0] is not None and c[1] is not None]
        last = report.get('last_validation') or {}
        return curve, True, {'last_C': last.get('c_index'), 'last_NLL': last.get('validation_nll')}
    curve = curve_from_log(directory / f'{MAIN_ARM}.log')
    return (curve, False, None) if curve else (None, False, None)


def draw(root, cancer, out_dir):
    folds = []
    for fold in range(5):
        curve, done, extra = fold_curve(root, cancer, fold)
        if curve:
            folds.append((fold, curve, done, extra))
    if not folds:
        print(f'No {cancer} curve found under {root}', file=sys.stderr)
        return None

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    n = len(folds)
    fig = Figure(figsize=(3.6 * n, 3.6), dpi=130)
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, n, squeeze=False)
    axes = axes[0]

    for ax, (fold, curve, done, extra) in zip(axes, folds):
        epochs = [c[0] for c in curve]
        cs = [c[1] for c in curve]
        nlls = [c[2] for c in curve if c[2] is not None]
        colour = COLOURS[fold % len(COLOURS)]

        ax.plot(epochs, cs, '-o', color=colour, markersize=3, linewidth=1.4,
                label='Harrell C')
        ax.set_xlabel('epoch')
        ax.set_ylabel('Harrell C' if fold == 0 else '')
        ax.grid(alpha=.3)
        ax.set_xticks([1, 10, 20, 30, EPOCH_BUDGET])
        ax.set_xlim(0, EPOCH_BUDGET + 1)
        best_epoch = epochs[cs.index(max(cs))]
        ax.axvline(best_epoch, color=colour, linestyle=':', linewidth=1, alpha=.8)
        title = f'{cancer.upper()} fold {fold}'
        if done:
            title += f'\nlast epoch C = {extra["last_C"]:.4f}'
        else:
            title += f'\nrunning, epoch {epochs[-1]}/{EPOCH_BUDGET}'
        ax.set_title(title, fontsize=9)
        ax.legend(loc='lower left', fontsize=7)

        twin = ax.twinx()
        if nlls:
            twin.plot(epochs[:len(nlls)], nlls, '-s', color='#888888', markersize=2,
                      linewidth=1.0, alpha=.8, label='NLL')
            twin.set_ylabel('NLL' if fold == n - 1 else '', color='#666666')
            twin.tick_params(axis='y', colors='#666666', labelsize=7)
            twin.spines['right'].set_color('#999999')
        ax.text(0.03, 0.96, f'best C = {max(cs):.4f} @ epoch {best_epoch}',
                transform=ax.transAxes, fontsize=7, va='top', color=colour)

    fig.suptitle(f'{cancer.upper()} five-fold validation curves, '
                 f'{MAIN_ARM} (adaptive decomposition, {EPOCH_BUDGET} epochs)', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = out_dir / f'arm2_ru_aux_{cancer}_folds.png'
    fig.savefig(out)
    print(f'wrote {out}')
    for fold, curve, done, extra in folds:
        epochs = [c[0] for c in curve]
        cs = [c[1] for c in curve]
        best = max(cs)
        mark = 'done' if done else 'running'
        print(f'  fold{fold}: {mark:7s} epoch {epochs[-1]:2d}  last C {cs[-1]:.6f}  '
              f'best C {best:.6f} @ epoch {epochs[cs.index(best)]}')
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default='/data1/decur_runs/MULTICANCER_ARM2_RU_AUX_FIVEFOLD')
    parser.add_argument('--cancer', required=True)
    parser.add_argument('--out', default='/data1/decur_runs/MULTICANCER_ARM2_RU_AUX_FIVEFOLD/figures')
    args = parser.parse_args()
    draw(Path(args.root), args.cancer, args.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
