#!/usr/bin/env python3
"""Draw the development-validation score curves of the BLCA fold0 arms.

Arms 1-5 are the training-route arms archived in
``results/routed_five_arm_curves_fold0_20261130.json`` (30 continuation
epochs).  Arms 6-14 are the MIIB read-out and interaction arms archived in
``results/blca_fold0_arms6_14_35e_20261202/summary_curves.csv`` (35 epochs).

The script only reads those two published artifacts.  It never touches the
outer test split and never trains anything.  Every number it draws is a
development-validation score on the same 77 fold0 validation patients.

Usage::

    # every arm
    python scripts/plot_all_arms_curves.py --out results/all_arms_curves_20261203

    # a subset, e.g. arms 4 to 14
    python scripts/plot_all_arms_curves.py --arms 4-14 \
        --out results/arms4_14_curves_20261203
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parent.parent
FIVE_ARM_ARCHIVE = ROOT / 'results' / 'routed_five_arm_curves_fold0_20261130.json'
ARMS6_14_CURVES = ROOT / 'results' / 'blca_fold0_arms6_14_35e_20261202' / 'summary_curves.csv'

# Arm number -> (model id, label, colour, line style, group)
ARM_STYLE = {
    1: ('routed_ru_nll', '1 R/U + NLL', '#0072B2', '-', 'route'),
    2: ('routed_ru_aux', '2 R/U + 8 aux', '#D55E00', '--', 'route'),
    3: ('routed_s_nll', '3 S-NLL', '#009E73', '-.', 'route'),
    4: ('routed_s_miib', '4 S-MIIB', '#882255', ':', 'route'),
    5: ('miib_full_query', '5 MIIB full-query', '#5C35A5', (0, (4, 2, 1, 2)), 'route'),
    6: ('miib_fusion_cls', '6 Fusion CLS', '#0072B2', '-', 'readout'),
    7: ('miib_synergy_cls', '7 Synergy CLS', '#009E73', '-.', 'readout'),
    8: ('miib_fusion_plus_synergy_cls', '8 Both CLS', '#9467BD', '-', 'readout'),
    9: ('routed_ru_plus_miib_synergy_cls', '9 Stage-0 R/U + S', '#999933', '--', 'readout'),
    10: ('routed_ru_aux_miib_interaction', '10 Frozen S + adapters', '#333333', '-', 'interaction'),
    11: ('routed_ru_aux_miib_trainable_s', '11 Trainable S', '#D55E00', '-', 'interaction'),
    12: ('routed_ru_aux_miib_trainable_s_cut_aux', '12 Cut cross-side aux grads', '#CC79A7', '--', 'interaction'),
    13: ('routed_ru_aux_miib_trainable_s_no_miib_loss', '13 No MIIB S loss', '#E69F00', '-.', 'interaction'),
    14: ('routed_ru_aux_miib_trainable_s_additive', '14 Additive readout', '#56B4E9', ':', 'interaction'),
}

GROUP_TITLE = {
    'route': 'training-route arms (30 continuation epochs)',
    'readout': 'MIIB frozen read-out arms (35 epochs)',
    'interaction': 'R/U + MIIB interaction arms (35 epochs)',
}


def parse_arms(text):
    """Parse ``4-14`` / ``4,5,9`` into a sorted list of arm numbers."""
    arms = set()
    for part in text.split(','):
        part = part.strip()
        if not part:
            continue
        if '-' in part[1:]:
            low, high = part.split('-', 1)
            arms.update(range(int(low), int(high) + 1))
        else:
            arms.add(int(part))
    unknown = sorted(arm for arm in arms if arm not in ARM_STYLE)
    if unknown:
        raise ValueError(f'Unknown arm numbers: {unknown}')
    return sorted(arms)


def read_five_arm_archive(path):
    """Arms 1-5: 30 continuation epochs each."""
    archive = json.loads(path.read_text(encoding='utf-8'))
    curves = {}
    for record in archive['arms']:
        model = record['model']
        points = [(int(p['epoch']), float(p['Harrell_C']), float(p['NLL']))
                  for p in record['validation_curve']]
        curves[model] = sorted(points)
    return curves, archive


def read_arms6_14(path):
    """Arms 6-14: 35 epochs each."""
    curves = {}
    with path.open(encoding='utf-8', newline='') as handle:
        for row in csv.DictReader(handle):
            curves.setdefault(row['model'], []).append(
                (int(row['epoch']), float(row['Harrell_C']), float(row['NLL'])))
    return {model: sorted(points) for model, points in curves.items()}


def collect(five_arm_path, arms6_14_path, arms):
    curves, archive = read_five_arm_archive(five_arm_path)
    curves.update(read_arms6_14(arms6_14_path))
    missing = [str(arm) for arm in arms if ARM_STYLE[arm][0] not in curves]
    if missing:
        raise ValueError(f'Missing curves for arms: {missing}')
    return curves, archive


def _panel(ax, curves, arms, metric, label, note):
    for arm in arms:
        model, text, color, style, _group = ARM_STYLE[arm]
        points = curves[model]
        epochs = [p[0] for p in points]
        values = [p[metric] for p in points]
        ax.plot(epochs, values, label=text, color=color, linestyle=style, linewidth=1.8)
        best = (max(values) if metric == 1 else min(values))
        index = values.index(best)
        ax.plot([epochs[index]], [values[index]], marker='o', markerfacecolor='white',
                markeredgecolor=color, markersize=6, zorder=5)
    ax.set(xlabel='Supervised training epoch (within the arm)', ylabel=label)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=8, integer=True))
    ax.grid(axis='y', alpha=.25)
    if note:
        ax.text(.012, .965, note, transform=ax.transAxes, va='top', ha='left',
                fontsize=8, color='#444444')


def _split_arms(arms, columns=2):
    """Split the requested arms into at most two readable halves."""
    if len(arms) <= 6:
        return [arms]
    half = (len(arms) + columns - 1) // columns
    return [arms[:half], arms[half:]]


def figure_all(curves, path, arms):
    fig = Figure(figsize=(15, 8.4), dpi=150)
    canvas = FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2, sharex=True)
    _panel(axes[0][0], curves, arms, 1, 'Harrell C-index (higher is better)',
           'filled marker = each arm\'s own extremum')
    _panel(axes[0][1], curves, arms, 2, 'Patientwise NLL (lower is better)',
           'filled marker = each arm\'s own extremum')
    # The two lower panels split the arms so that the curves do not share one
    # crowded pair of axes.  Both panels keep the same x range.
    halves = _split_arms(arms)
    _panel(axes[1][0], curves, halves[0], 1, 'Harrell C-index (higher is better)', None)
    _panel(axes[1][1], curves, halves[-1], 1, 'Harrell C-index (higher is better)', None)
    for ax in axes[1]:
        ax.set_xlim(.5, 35.5)
    axes[1][0].legend(loc='lower left', fontsize=8, frameon=False, ncol=2)
    axes[1][1].legend(loc='lower left', fontsize=8, frameon=False, ncol=2)
    axes[0][0].legend(loc='lower left', fontsize=8, frameon=False, ncol=2)
    axes[0][1].legend(loc='upper left', fontsize=8, frameon=False, ncol=2)
    span = f'arms {arms[0]}-{arms[-1]}' if len(arms) > 2 else 'arms ' + ','.join(map(str, arms))
    fig.suptitle(f'BLCA fold 0 development validation - {span} '
                 '(arms 1-5: 30 epochs, arms 6-14: 35 epochs)')
    fig.tight_layout(rect=(0, 0, 1, .955))
    canvas.print_png(str(path))
    fig.savefig(str(path.with_suffix('.svg')))
    return path


def figure_split(curves, path, arms):
    """One figure per group, so the curve shapes stay readable."""
    written = []
    groups = []
    for group, title in GROUP_TITLE.items():
        members = [arm for arm in arms if ARM_STYLE[arm][4] == group]
        if members:
            groups.append((group, title, members))
    for index, (group, title, members) in enumerate(groups, 1):
        fig = Figure(figsize=(11, 4.6), dpi=150)
        canvas = FigureCanvasAgg(fig)
        axes = fig.subplots(1, 2, sharex=True)
        _panel(axes[0], curves, members, 1, 'Harrell C-index (higher is better)', None)
        _panel(axes[1], curves, members, 2, 'Patientwise NLL (lower is better)', None)
        axes[0].legend(loc='best', fontsize=8, frameon=False)
        axes[1].legend(loc='best', fontsize=8, frameon=False)
        fig.suptitle(f'BLCA fold 0 development validation - {title}')
        fig.tight_layout(rect=(0, 0, 1, .93))
        target = path.with_name(f'{path.stem}_group{index}_{group}.png')
        canvas.print_png(str(target))
        written.append(target)
    return written


def figure_last(curves, path, arms):
    """Last-epoch comparison across the requested arms."""
    rows = []
    for arm in arms:
        model = ARM_STYLE[arm][0]
        points = curves[model]
        epoch, c, nll = points[-1]
        rows.append((arm, model, epoch, c, nll))
    fig = Figure(figsize=(max(9, 0.75 * len(rows)), 4.8), dpi=150)
    canvas = FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2)
    labels = [f'{arm}' for arm, *_rest in rows]
    colors = [ARM_STYLE[arm][2] for arm, *_rest in rows]
    axes[0].bar(labels, [row[3] for row in rows], color=colors)
    axes[0].set(ylabel='Harrell C-index (higher is better)',
                title='Last-epoch Harrell C-index')
    axes[1].bar(labels, [row[4] for row in rows], color=colors)
    axes[1].set(ylabel='Patientwise NLL (lower is better)',
                title='Last-epoch patientwise NLL')
    for ax, values in zip(axes, ([row[3] for row in rows], [row[4] for row in rows])):
        ax.set_xlabel('Arm number')
        ax.grid(axis='y', alpha=.25)
        ax.set_ylim(min(values) - 0.05 * (max(values) - min(values) + 1e-9),
                    max(values) + 0.12 * (max(values) - min(values) + 1e-9))
        for index, value in enumerate(values):
            ax.text(index, value, f'{value:.3f}', ha='center',
                    va='bottom' if ax is axes[0] else 'top', fontsize=7)
    fig.suptitle('BLCA fold 0 development validation - last epoch of every arm '
                 '(1-5 at epoch 30, 6-14 at epoch 35)')
    fig.tight_layout(rect=(0, 0, 1, .93))
    canvas.print_png(str(path))
    return path


def write_curve_csv(curves, path, arms):
    with path.open('x', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle, lineterminator='\n')
        writer.writerow(('arm', 'model', 'label', 'group', 'epoch', 'Harrell_C', 'NLL'))
        for arm in arms:
            model, text, _color, _style, group = ARM_STYLE[arm]
            for epoch, c, nll in curves[model]:
                writer.writerow((arm, model, text, group, epoch, repr(c), repr(nll)))


def write_summary_csv(curves, path, arms):
    with path.open('x', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle, lineterminator='\n')
        writer.writerow(('arm', 'model', 'label', 'group', 'epochs', 'last_epoch',
                         'last_Harrell_C', 'last_NLL', 'best_Harrell_C', 'best_C_epoch',
                         'best_NLL', 'best_NLL_epoch'))
        for arm in arms:
            model, text, _color, _style, group = ARM_STYLE[arm]
            points = curves[model]
            epoch, c, nll = points[-1]
            best_c = max(points, key=lambda p: (p[1], -p[0]))
            best_nll = min(points, key=lambda p: (p[2], p[0]))
            writer.writerow((arm, model, text, group, len(points), epoch, repr(c), repr(nll),
                             repr(best_c[1]), best_c[0], repr(best_nll[2]), best_nll[0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--five-arm-archive', type=Path, default=FIVE_ARM_ARCHIVE)
    parser.add_argument('--arms6-14-curves', type=Path, default=ARMS6_14_CURVES)
    parser.add_argument('--arms', default='1-14',
                        help='Arm numbers to draw, e.g. "4-14" or "4,5,9" (default 1-14)')
    parser.add_argument('--out', type=Path, default=ROOT / 'results' / 'all_arms_curves_20261203')
    args = parser.parse_args()
    arms = parse_arms(args.arms)
    curves, archive = collect(args.five_arm_archive, args.arms6_14_curves, arms)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    curve_csv = out / 'all_arms_curves.csv'
    summary_csv = out / 'all_arms_last_epoch.csv'
    for path in (curve_csv, summary_csv):
        if path.exists():
            path.unlink()
    write_curve_csv(curves, curve_csv, arms)
    write_summary_csv(curves, summary_csv, arms)
    figure_all(curves, out / 'all_arms_curves.png', arms)
    for path in figure_split(curves, out / 'all_arms_curves.png', arms):
        print(f'wrote {path}')
    figure_last(curves, out / 'all_arms_last_epoch.png', arms)
    print(f'wrote {out / "all_arms_curves.png"}')
    print(f'wrote {out / "all_arms_last_epoch.png"}')
    print(f'wrote {curve_csv}')
    print(f'wrote {summary_csv}')
    print(f'archive plan_sha256 = {archive["plan_sha256"]}')
    for arm in arms:
        model = ARM_STYLE[arm][0]
        points = curves[model]
        epoch, c, nll = points[-1]
        print(f'  arm {arm:>2} {ARM_STYLE[arm][1]:<28} epochs={len(points):>2} '
              f'last(ep{epoch}) C={c:.6f} NLL={nll:.6f}')


if __name__ == '__main__':
    main()
