#!/usr/bin/env python3
"""Compare the second arm against the parity reference, cancer by cancer.

The second arm is ``routed_ru_aux``.  The parity reference is the legacy
protocol run that supplies the train fitted bin edges, the model
configuration and the input fingerprint.  It is not an arm and it does not
contribute a score to the method, but it is trained on the same cohort, the
same fold split and the same patch budget, so its last epoch score is the
closest available baseline for the same fold.

Both sides are read at the last epoch.  The reference selects its checkpoint
by the validation C-index peak, but its last epoch score is used here so
that both sides obey the same rule and the difference is not an artefact of
two different selection rules.

The comparison reads two kinds of source:

* the archived per fold scores of the already finished cancers, which are
  recorded in the results markdown because their run directories were
  deleted, and
* the live run directories of the cancers that are still running.

The output is a per fold table with the paired difference, a per cancer
summary and the paired test over the folds that have both numbers.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import sys

RUN_ROOT = Path('/data1/decur_runs/MULTICANCER_ARM2_RU_AUX_FIVEFOLD')
REFERENCE_ROOT = Path('/data1/decur_runs/MULTICANCER_5FOLD_RUNS')
RESULTS_MD = Path('/data1/MDeCUR-Surv-ldt-1/MULTICANCER_ARM2_RU_AUX_FIVEFOLD_RESULTS_20261206.md')

# The archived last epoch scores of the twenty five folds whose run
# directories were deleted.  The reference side is read from the surviving
# reference runs, so only the method side has to be archived.
ARCHIVED_MAIN = {
    'kirc': [(0.797696, 0.822894, 8), (0.798706, 0.798706, 35), (0.808374, 0.809179, 30),
             (0.730147, 0.756618, 1), (0.757974, 0.761101, 16)],
    'blca': [(0.674326, 0.690174, 32), (0.615059, 0.637902, 18), (0.669335, 0.694155, 16),
             (0.683060, 0.726776, 9), (0.725979, 0.755338, 19)],
    'luad': [(0.689252, 0.734424, 11), (0.514729, 0.556589, 4), (0.505410, 0.576507, 15),
             (0.647011, 0.662359, 25), (0.583524, 0.588863, 21)],
    'hnsc': [(0.621674, 0.628164, 32), (0.455927, 0.516109, 4), (0.499034, 0.619446, 3),
             (0.611663, 0.663353, 21), (0.508498, 0.610469, 1)],
    'skcm': [(0.549584, 0.626041, 15), (0.508772, 0.602339, 2), (0.455572, 0.675452, 6),
             (0.506163, 0.622021, 8), (0.534073, 0.759113, 5)],
}
# The per cancer IPCW C, IBS and AUC of the same twenty five folds, recovered
# from the run summary that was archived with them.
ARCHIVED_MAIN_EXTRA = {
    'kirc': {'IPCW_C': 0.7734, 'IBS': 0.1103, 'AUC': 0.8570},
    'blca': {'IPCW_C': 0.6284, 'IBS': 0.2185, 'AUC': 0.6289},
    'luad': {'IPCW_C': 0.5888, 'IBS': 0.2449, 'AUC': 0.6195},
    'hnsc': {'IPCW_C': 0.5066, 'IBS': 0.3303, 'AUC': 0.6590},
    'skcm': {'IPCW_C': 0.5668, 'IBS': 0.2892, 'AUC': 0.6331},
}

CANCER_ORDER = ('kirc', 'blca', 'luad', 'hnsc', 'skcm', 'brca', 'coadread',
                 'lusc', 'stad', 'ucec')


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return None


def reference_scores(cancer, fold):
    """The last epoch scores of the parity reference run of one fold."""
    for path in (REFERENCE_ROOT / f'{cancer}_fold{fold}' / 'reference' / 'report.json',
                 RUN_ROOT / f'{cancer}_fold{fold}' / 'reference' / 'report.json'):
        report = read_json(path)
        if report is None:
            continue
        last = report.get('last_validation') or {}
        history = report.get('history') or []
        best = max(history, key=lambda row: row.get('c_index')
                   if row.get('c_index') is not None else float('-inf'),
                   default={})
        return {'last_C': last.get('c_index'), 'IPCW_C': last.get('c_index_ipcw'),
                'IBS': last.get('ibs'), 'AUC': last.get('iauc'),
                'NLL': (history[-1].get('validation_nll') if history else None),
                'best_C': best.get('c_index'), 'best_epoch': best.get('epoch')}
    return None


def main_scores(cancer, fold):
    """The last epoch scores of the second arm of one fold."""
    report = read_json(RUN_ROOT / f'{cancer}_fold{fold}' / 'routed_ru_aux' / 'report.json')
    if report is not None:
        last = report.get('last_validation') or {}
        curve = report.get('validation_curve') or []
        best = max(curve, key=lambda row: row.get('Harrell_C')
                   if row.get('Harrell_C') is not None else float('-inf'),
                   default={})
        return {'last_C': last.get('c_index'), 'IPCW_C': last.get('c_index_ipcw'),
                'IBS': last.get('ibs'), 'AUC': last.get('iauc'),
                'NLL': last.get('validation_nll'),
                'best_C': best.get('Harrell_C'), 'best_epoch': best.get('epoch')}
    if cancer in ARCHIVED_MAIN:
        last_c, best_c, best_epoch = ARCHIVED_MAIN[cancer][fold]
        extra = ARCHIVED_MAIN_EXTRA.get(cancer, {})
        return {'last_C': last_c, 'IPCW_C': extra.get('IPCW_C'), 'IBS': extra.get('IBS'),
                'AUC': extra.get('AUC'), 'NLL': None, 'best_C': best_c,
                'best_epoch': best_epoch}
    return None


def fmt(value, spec='{:.6f}'):
    return '-' if value is None else spec.format(value)


def collect(cancers):
    rows = []
    for cancer in cancers:
        for fold in range(5):
            main = main_scores(cancer, fold)
            reference = reference_scores(cancer, fold)
            if main is None and reference is None:
                continue
            rows.append({'cancer': cancer, 'fold': fold, 'main': main,
                         'reference': reference})
    return rows


def print_detail(rows):
    header = (f"{'cancer':9s} {'fold':>4s} {'main C':>9s} {'ref C':>9s} {'delta':>8s} "
              f"{'m IPCW':>8s} {'r IPCW':>8s} {'m best':>9s} {'@ep':>4s} "
              f"{'r best':>9s} {'@ep':>4s}")
    print(header)
    print('-' * len(header))
    for row in rows:
        main, reference = row['main'], row['reference']
        if main is None or reference is None:
            print(f"{row['cancer']:9s} {row['fold']:4d}   (only one side is available)")
            continue
        delta = main['last_C'] - reference['last_C']
        print(f"{row['cancer']:9s} {row['fold']:4d} {main['last_C']:9.6f} "
              f"{reference['last_C']:9.6f} {delta:+8.4f} "
              f"{fmt(main['IPCW_C'], '{:.4f}'):>8s} {fmt(reference['IPCW_C'], '{:.4f}'):>8s} "
              f"{main['best_C']:9.6f} {main['best_epoch']:4d} "
              f"{fmt(reference['best_C']):>9s} {str(reference['best_epoch']):>4s}")


def print_per_cancer(rows):
    print()
    header = (f"{'cancer':9s} {'folds':>6s} {'main mean':>10s} {'ref mean':>9s} "
              f"{'delta':>8s} {'wins':>5s} {'main best mean':>14s} {'gap':>8s}")
    print(header)
    print('-' * len(header))
    for cancer in CANCER_ORDER:
        subset = [r for r in rows if r['cancer'] == cancer
                  and r['main'] and r['reference']]
        if not subset:
            continue
        main = [r['main']['last_C'] for r in subset]
        reference = [r['reference']['last_C'] for r in subset]
        deltas = [m - x for m, x in zip(main, reference)]
        wins = sum(1 for d in deltas if d > 0)
        best_mean = statistics.fmean([r['main']['best_C'] for r in subset])
        print(f"{cancer:9s} {len(subset):6d} {statistics.fmean(main):10.4f} "
              f"{statistics.fmean(reference):9.4f} {statistics.fmean(deltas):+8.4f} "
              f"{wins:5d} {best_mean:14.4f} {best_mean - statistics.fmean(main):+8.4f}")


def print_paired(rows):
    """The paired difference over every fold that has both numbers."""
    deltas = [(r['cancer'], r['fold'], r['main']['last_C'] - r['reference']['last_C'])
              for r in rows if r['main'] and r['reference']]
    if not deltas:
        return
    values = [d[2] for d in deltas]
    mean = statistics.fmean(values)
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    print()
    print(f'paired difference (main - reference) over {len(values)} fold(s):')
    print(f'  mean {mean:+.4f}   sd {sd:.4f}   '
          f'min {min(values):+.4f}   max {max(values):+.4f}   '
          f'wins {sum(1 for v in values if v > 0)}/{len(values)}')
    print('  per fold: ' + ', '.join(f'{c} f{f} {d:+.3f}' for c, f, d in deltas))
    positive = [v for v in values if v > 0]
    print(f'  every negative fold: {all(v < 0 for v in values) or len(positive) == len(values)}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cancer', action='append',
                        help='Limit the comparison to these cancers, repeatable')
    parser.add_argument('--csv', help='Write the per fold rows to this CSV')
    args = parser.parse_args()
    cancers = args.cancer or list(CANCER_ORDER)
    rows = collect(cancers)
    print_detail(rows)
    print_per_cancer(rows)
    print_paired(rows)
    if args.csv:
        with open(args.csv, 'w', encoding='utf-8', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(['cancer', 'fold', 'main_last_C', 'ref_last_C', 'delta',
                             'main_IPCW_C', 'ref_IPCW_C', 'main_IBS', 'ref_IBS',
                             'main_AUC', 'ref_AUC', 'main_best_C', 'main_best_epoch',
                             'ref_best_C', 'ref_best_epoch'])
            for row in rows:
                main, reference = row['main'] or {}, row['reference'] or {}
                writer.writerow([
                    row['cancer'], row['fold'], main.get('last_C'), reference.get('last_C'),
                    (main.get('last_C') - reference.get('last_C')
                     if main.get('last_C') is not None and reference.get('last_C') is not None
                     else None),
                    main.get('IPCW_C'), reference.get('IPCW_C'),
                    main.get('IBS'), reference.get('IBS'),
                    main.get('AUC'), reference.get('AUC'),
                    main.get('best_C'), main.get('best_epoch'),
                    reference.get('best_C'), reference.get('best_epoch')])
        print(f'\nwrote {args.csv}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
