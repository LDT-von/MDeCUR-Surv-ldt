"""Per-epoch development-validation curves for the BLCA fold0 comparison."""
import csv
import filecmp
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory


_ARMS = {
    'routed_ru_nll': ('R/U + NLL', '#0072B2', '-'),
    'routed_ru_aux': ('R/U + 8 auxiliary losses', '#D55E00', '--'),
    'routed_s_nll': ('S-NLL', '#009E73', '-.'),
    'routed_s_miib': ('S-MIIB', '#882255', ':'),
    'miib_full_query': ('MIIB-full-query', '#5C35A5', (0, (4, 2, 1, 2, 1, 2))),
    # The fixed decomposition variant of the second arm.  It is drawn with its
    # own colour and style, so it is never confused with the adaptive arm.
    'routed_ru_aux_fixed_decomposition': ('R/U + 8 aux, fixed decomposition',
                                          '#8B4513', (0, (5, 1, 1, 1, 1))),
}
# The historic five arm set, and the four routed arms without the independent
# MIIB arm.  The fixed decomposition variant is not part of either set: it is
# only compared when the plan names it explicitly.
_DEFAULT_ARMS = ('routed_ru_nll', 'routed_ru_aux', 'routed_s_nll', 'routed_s_miib',
                 'miib_full_query')
_ROUTED_ARMS = tuple(arm for arm in _DEFAULT_ARMS if arm != 'miib_full_query')


def summarize_curves(records, epochs, *, include_miib=True, arms=None):
    """Validate the trajectories and select paired metrics at each extremum."""
    if arms is None:
        arms = _DEFAULT_ARMS if include_miib else _ROUTED_ARMS
    else:
        arms = tuple(arms)
    if sorted(r['model_id'] for r in records) != sorted(arms):
        raise ValueError(f'Validation curves require exactly the {len(arms)} planned comparison arms')
    if type(epochs) is not int or epochs < 1:
        raise ValueError('Invalid number of curve epochs')
    curves, peaks = {}, {}
    for report in records:
        arm = report['model_id']
        trajectory = report.get('validation_curve')
        if not isinstance(trajectory, list) or len(trajectory) != epochs:
            raise ValueError(f'{arm}: incomplete validation curve')
        rows = []
        for epoch, point in enumerate(trajectory, 1):
            if (not isinstance(point, dict) or type(point.get('epoch')) is not int
                    or point['epoch'] != epoch):
                raise ValueError(f'{arm}: expected validation epoch {epoch}')
            c, nll = point.get('Harrell_C'), point.get('NLL')
            if (type(c) not in (int, float) or not 0 <= c <= 1
                    or type(nll) not in (int, float) or not math.isfinite(nll) or nll < 0):
                raise ValueError(f'{arm}: invalid validation metrics at epoch {epoch}')
            rows.append(dict(epoch=epoch, Harrell_C=c, NLL=nll))
        last = report['last_validation']
        if rows[-1]['Harrell_C'] != last['c_index'] or rows[-1]['NLL'] != last['validation_nll']:
            raise ValueError(f'{arm}: validation curve endpoint differs from the last-epoch result')
        curves[arm] = rows
        # max/min return the first exact tie in the already verified epoch order.
        peaks[arm] = dict(highest_C=max(rows, key=lambda r: r['Harrell_C']),
                          lowest_NLL=min(rows, key=lambda r: r['NLL']), last=rows[-1])
    return dict(curves=curves, peaks=peaks,
                selection_note='Exploratory development-validation extrema. Both metrics in each '
                               'record come from the selected epoch. Exact ties use the earliest epoch. '
                               'The primary comparison uses the prespecified final epoch.')


def _write_plot(path, curves, peaks):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    fig = Figure(figsize=(11, 4.4), dpi=150)
    canvas = FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2, sharex=True)
    panels = (('Harrell_C', 'highest_C', 'Harrell C-index (higher is better)'),
              ('NLL', 'lowest_NLL', 'Patientwise NLL (lower is better)'))
    for ax, (metric, selection, label) in zip(axes, panels):
        for arm in (arm for arm in _ARMS if arm in curves):
            name, color, style = _ARMS[arm]
            points = curves[arm]
            ax.plot([p['epoch'] for p in points], [p[metric] for p in points],
                    label=name, color=color, linestyle=style, linewidth=1.8)
            best = peaks[arm][selection]
            ax.plot(best['epoch'], best[metric], marker='o', markerfacecolor='white',
                    markeredgecolor=color, markersize=6)
        ax.set(xlabel='Supervised training epoch', ylabel=label)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
        ax.grid(axis='y', alpha=.25)
    fig.suptitle('BLCA fold0 development validation')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=len(curves), frameon=False)
    fig.tight_layout(rect=(0, .09, 1, 1))
    canvas.print_png(str(path))


def write_curve_outputs(summary_path, curve_summary):
    """Publish the long-format CSV and plot, preserving existing files on a retry."""
    summary_path = Path(summary_path)
    stem = summary_path.stem + '_curves'
    curves, peaks = curve_summary['curves'], curve_summary['peaks']
    with TemporaryDirectory(dir=summary_path.parent) as tmp:
        csv_path = Path(tmp) / (stem + '.csv')
        png_path = Path(tmp) / (stem + '.png')
        with csv_path.open('w', encoding='utf-8', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=('model', 'epoch', 'Harrell_C', 'NLL'))
            writer.writeheader()
            for arm in (arm for arm in _ARMS if arm in curves):
                writer.writerows(dict(model=arm, **point) for point in curves[arm])
        _write_plot(png_path, curves, peaks)
        for staged in (csv_path, png_path):
            dest = summary_path.parent / staged.name
            if dest.exists() and not filecmp.cmp(staged, dest, shallow=False):
                raise FileExistsError(dest)
        for staged in (csv_path, png_path):
            dest = summary_path.parent / staged.name
            try:
                os.link(staged, dest)
            except FileExistsError:
                if not filecmp.cmp(staged, dest, shallow=False):
                    raise
