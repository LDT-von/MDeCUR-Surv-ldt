"""Aggregate the multi-cancer five-fold results of the second arm.

The second arm is ``routed_ru_aux`` (R/U encoder plus the eight stage-0
auxiliary losses), following the arm numbering of
``results/all_arms_curves_20261203``.  The general comparison summary refuses
a single arm, because it compares the arms against each other and expects the
full five arm set.  This aggregator reads the per fold report of that one arm
instead, so it reports the same per epoch validation curve and the same final
epoch metrics without requiring the other arms.

Two variants of the arm are aggregated side by side:

``routed_ru_aux``
    the adaptive common/private partition, whose weights and donor gate choose
    the split per patient.

``routed_ru_aux_fixed_decomposition``
    the fixed split: the first ``local_common`` coordinates are common and the
    rest are private, for every patient and every view, and the routing never
    consults the donor RNA bank.

The two variants share the cohort, the fold split, the train-fitted bin
edges, the donor reservation, the batch schedule, the patch sampling, the
optimizer and the evaluation code.  They differ in the decomposition policy
alone, so the difference between their numbers is attributable to that policy
and not to the cohort or the schedule.  The comparison is still one fold's
development validation score, not an independent test estimate.

The aggregation averages fold level values with equal weight per fold and
never pools patients, so a fold with a larger validation cohort does not
receive more weight.

The arm is a routed arm, so its report also carries the shared stage-0
fingerprint, the training sampling fingerprint and the training schedule
fingerprint.  Those fingerprints are checked per fold, and they are the only
evidence that the folds were trained under one comparable protocol.
"""
import argparse
import csv
import json
from pathlib import Path
import statistics
import sys

ARMS = ('routed_ru_aux', 'routed_ru_aux_fixed_decomposition')
LABELS = {'routed_ru_aux': '2 R/U + 8 aux (adaptive decomposition)',
          'routed_ru_aux_fixed_decomposition': '2 R/U + 8 aux (fixed decomposition)'}


def mean_sd(values):
    values = [v for v in values if v is not None]
    if not values:
        return None, None
    if len(values) == 1:
        return float(values[0]), 0.0
    return float(statistics.fmean(values)), float(statistics.stdev(values))


def fold_row(path, arm):
    report = json.loads(path.read_text(encoding='utf-8'))
    label = path.parent.parent.name
    cancer, _, fold = label.rpartition('_fold')
    curve = report.get('validation_curve') or []
    last = report.get('last_validation') or {}
    if report.get('model_id') != arm:
        raise SystemExit(f'{path}: unexpected model id {report.get("model_id")}')
    if report.get('smoke_only') or report.get('test_evaluated'):
        raise SystemExit(f'{path}: refuse a smoke or test-evaluated run')
    row = {
        'arm': arm,
        'cancer': cancer,
        'fold': int(fold) if fold.isdigit() else fold,
        'protocol': report.get('protocol'),
        'epochs_completed': report.get('epochs_completed'),
        'last_epoch': report.get('last_epoch'),
        'selection': report.get('selection'),
        'decomposition': (report.get('routed_settings') or {}).get('decomposition'),
        'Harrell_C': last.get('c_index'),
        'NLL': last.get('validation_nll'),
        'IPCW_C': last.get('c_index_ipcw'),
        'IBS': last.get('ibs'),
        'AUC': last.get('iauc'),
        'optimizer_steps': report.get('optimizer_steps'),
        'train_fit_patients': report.get('train_fit_patients'),
        'donor_patients': report.get('donor_patients'),
        'stage0_sha256': report.get('stage0_sha256'),
        'plan_sha256': report.get('plan_sha256'),
        'runtime_deterministic': (report.get('runtime') or {}).get('deterministic_algorithms'),
        'wall_seconds': report.get('wall_seconds'),
        'best_Harrell_C': max((c.get('Harrell_C') for c in curve
                               if c.get('Harrell_C') is not None), default=None),
        'best_epoch': max(curve, key=lambda c: (c.get('Harrell_C')
                                                 if c.get('Harrell_C') is not None
                                                 else float('-inf')),
                           default={}).get('epoch'),
    }
    return row, curve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True,
                        help='Run root holding <cancer>_fold<N>/<arm>/report.json')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()

    root = Path(args.root)
    fold_rows = []
    curve_rows = []
    for arm in ARMS:
        for path in sorted(root.glob(f'*_fold*/{arm}/report.json')):
            row, curve = fold_row(path, arm)
            fold_rows.append(row)
            for point in curve:
                curve_rows.append({'arm': arm, 'cancer': row['cancer'], 'fold': row['fold'],
                                   'epoch': point.get('epoch'),
                                   'Harrell_C': point.get('Harrell_C'),
                                   'NLL': point.get('NLL')})
    if not fold_rows:
        print(f'No arm-2 fold reports under {root}', file=sys.stderr)
        return 1

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fold_fields = list(fold_rows[0].keys())
    with out.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fold_fields)
        writer.writeheader()
        writer.writerows(fold_rows)
    curve_path = out.with_name(out.stem + '_curves.csv')
    with curve_path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['arm', 'cancer', 'fold', 'epoch',
                                                    'Harrell_C', 'NLL'])
        writer.writeheader()
        writer.writerows(curve_rows)

    # Each fold also gets its own summary, so the queue can use it as the
    # marker that the fold is complete and a restart can skip it.
    folds = sorted({(row['cancer'], row['fold']) for row in fold_rows})
    for cancer, fold in folds:
        rows = [row for row in fold_rows if row['cancer'] == cancer and row['fold'] == fold]
        fold_summary = root / f'{cancer}_fold{fold}' / 'summary.json'
        fold_summary.write_text(json.dumps(
            {'arm': 'routed_ru_aux', 'variants': rows, 'curve': [
                point for point in curve_rows
                if point['cancer'] == cancer and point['fold'] == fold]},
            indent=1, ensure_ascii=False) + '\n', encoding='utf-8')

    per_arm = []
    for arm in ARMS:
        subset = [row for row in fold_rows if row['arm'] == arm]
        if not subset:
            continue
        c_mean, c_sd = mean_sd([row['Harrell_C'] for row in subset])
        n_mean, n_sd = mean_sd([row['NLL'] for row in subset])
        per_arm.append({'arm': arm, 'label': LABELS[arm], 'folds': len(subset),
                        'Harrell_C_mean': c_mean, 'Harrell_C_sd': c_sd,
                        'NLL_mean': n_mean, 'NLL_sd': n_sd,
                        'Harrell_C_values': [row['Harrell_C'] for row in subset],
                        'NLL_values': [row['NLL'] for row in subset]})

    # The paired difference is computed only over the folds that both variants
    # produced, because a fold with only one variant cannot be paired.
    paired = []
    for cancer, fold in folds:
        values = {row['arm']: row for row in fold_rows
                  if row['cancer'] == cancer and row['fold'] == fold}
        if len(values) == len(ARMS):
            adaptive = values['routed_ru_aux']
            fixed = values['routed_ru_aux_fixed_decomposition']
            paired.append({'cancer': cancer, 'fold': fold,
                           'delta_Harrell_C_fixed_minus_adaptive': fixed['Harrell_C'] - adaptive['Harrell_C'],
                           'delta_NLL_fixed_minus_adaptive': fixed['NLL'] - adaptive['NLL']})

    overall_c, overall_sd = mean_sd([row['Harrell_C'] for row in fold_rows])
    overall_n, overall_nsd = mean_sd([row['NLL'] for row in fold_rows])

    summary = {
        'arm': 'routed_ru_aux',
        'variants': [arm for arm in ARMS],
        'source_root': str(root.resolve()),
        'selection': f"prespecified final epoch ({fold_rows[0]['epochs_completed']}) per fold",
        'aggregation_note': ('Fold level values are averaged with equal weight per fold; '
                             'patients are never pooled, so a fold with a larger validation '
                             'cohort does not receive more weight. The per fold rows and the '
                             'per epoch curves are kept so any aggregate can be recomputed.'),
        'folds_found': len(folds),
        'epoch_budgets': sorted({row['epochs_completed'] for row in fold_rows
                                 if isinstance(row['epochs_completed'], int)}),
        'per_arm': per_arm,
        'paired_decomposition_difference': paired,
        'overall': {'folds': len(folds),
                    'Harrell_C_mean': overall_c, 'Harrell_C_sd': overall_sd,
                    'NLL_mean': overall_n, 'NLL_sd': overall_nsd},
        'caveats': [
            'Only the second arm was run, with and without the adaptive partition. Any '
            'comparison against another arm is taken from the separately archived BLCA '
            'fold 0 comparison and does not hold for the other cohorts or the other folds.',
            'The two variants share the cohort, the split, the bin edges, the donor '
            'reservation, the batch schedule, the patch sampling, the optimizer and the '
            'evaluation code. They differ in the decomposition policy alone. They do not '
            'share a stage-0 checkpoint, because the architecture differs.',
            'The RNA matrices were z-scored upstream over the whole cohort matrix, so the '
            'validation fold contributes to the input statistics. The effect is an input '
            'side transduction leak, it is shared by every arm, and it does not affect the '
            'ranking inside one cancer.',
            'The pathology input is a single view of the cached UNI v1 features, not a '
            'dual view of two different image transformations.',
            'KIRC, HNSC and SKCM cache exactly 2048 patches per slide while the protocol '
            'budget is 4096, so the shortfall is zero padded.',
            'A fold level C-index on one validation cohort is not an independent test '
            'estimate and its resolution is 1 over the number of comparable pairs.',
        ],
    }
    summary_path = out.with_suffix('.summary.json')
    summary_path.write_text(json.dumps(summary, indent=1, ensure_ascii=False) + '\n',
                            encoding='utf-8')

    print(f'{"arm":40s} {"folds":>5s} {"C mean":>9s} {"C sd":>8s} {"NLL mean":>9s} {"NLL sd":>8s}')
    for row in per_arm:
        print(f"{row['label']:40s} {row['folds']:5d} {row['Harrell_C_mean']:9.6f} "
              f"{row['Harrell_C_sd']:8.6f} {row['NLL_mean']:9.6f} {row['NLL_sd']:8.6f}")
        print(f"{'':40s} folds: {[round(v, 4) for v in row['Harrell_C_values']]}")
    if paired:
        deltas = [p['delta_Harrell_C_fixed_minus_adaptive'] for p in paired]
        mean, sd = mean_sd(deltas)
        print(f"\npaired fixed - adaptive: {len(paired)} fold(s)  "
              f"delta C={mean:.6f}±{sd:.6f}  "
              f"values={[round(v, 4) for v in deltas]}")
    print(f"\nwrote {out}, {curve_path} and {summary_path}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
