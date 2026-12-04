"""Aggregate the nested outer-test results of the routed arm over the folds.

The headline number is the **equal-weight mean of the five outer test Harrell
C values**, with the between-fold standard deviation.  The folds are never
merged into a patient pool, so a fold with more patients does not get more
weight.

The script reads only the artifacts that the runs produced.
"""
import argparse
import csv
import json
from pathlib import Path
import statistics

ARM = 'routed_ru_aux'


def load_folds(root, expected_epochs):
    rows = []
    for fold_dir in sorted(Path(root).glob('*_fold*')):
        run = fold_dir/'run'
        report_path = run/ARM/'report.json'
        selection_path = run/'selection.json'
        if not report_path.is_file() or not selection_path.is_file():
            continue
        report = json.loads(report_path.read_text(encoding='utf-8'))
        selection = json.loads(selection_path.read_text(encoding='utf-8'))
        if report.get('epochs_completed') != expected_epochs or report.get('smoke_only'):
            continue
        outer = report.get('outer_test_partition') or {}
        inner = report.get('inner_val_selected_checkpoint_metrics') or {}
        counts = report.get('partition_counts') or {}
        events = report.get('partition_events') or {}
        rows.append({
            'fold': fold_dir.name.rsplit('_fold', 1)[-1],
            'inner_train_patients': counts.get('train'),
            'inner_val_patients': counts.get('val'),
            'outer_test_patients': counts.get('test'),
            'inner_train_events': events.get('train'),
            'inner_val_events': events.get('val'),
            'outer_test_events': events.get('test'),
            'donor_patients': report.get('donor_patients'),
            'train_fit_patients': report.get('train_fit_patients'),
            'optimizer_steps': report.get('optimizer_steps'),
            'selected_epoch': selection.get('selected_epoch'),
            'inner_val_harrell_c': selection.get('inner_val_harrell_c_at_selected_epoch'),
            'inner_val_nll': selection.get('inner_val_nll_at_selected_epoch'),
            'inner_val_harrell_c_max': selection.get('inner_val_harrell_c_maximum'),
            'inner_val_harrell_c_last': selection.get('inner_val_harrell_c_last_epoch'),
            'outer_test_harrell_c': outer.get('harrell_c'),
            'outer_test_ipcw_c': outer.get('c_index_ipcw'),
            'outer_test_nll': outer.get('nll_from_logits'),
            'outer_test_brier': outer.get('brier'),
            'outer_test_ibs': outer.get('ibs'),
            'outer_test_iauc': outer.get('iauc'),
            'outer_test_comparable_pairs': outer.get('comparable_pairs'),
            'selected_checkpoint_sha256': selection.get('selected_checkpoint_sha256'),
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True)
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--expected-epochs', type=int, default=35)
    args = parser.parse_args()

    rows = load_folds(args.root, args.expected_epochs)
    if not rows:
        raise SystemExit('No completed nested fold was found under the root')
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    with (out/'summary.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    def mean_sd(key):
        values = [float(row[key]) for row in rows if row.get(key) is not None]
        if len(values) != len(rows):
            return None, None, values
        return statistics.fmean(values), (statistics.stdev(values) if len(values) > 1 else 0.0), values

    summary = {
        'arm': ARM,
        'protocol': 'blca_nested_outer_test_routed_ru_aux_v1',
        'selection_rule': 'maximum inner_val Harrell C, earliest exact tie',
        'folds': len(rows),
        'headline': {
            'outer_test_harrell_c_mean': mean_sd('outer_test_harrell_c')[0],
            'outer_test_harrell_c_sd': mean_sd('outer_test_harrell_c')[1],
            'outer_test_harrell_c_values': mean_sd('outer_test_harrell_c')[2],
            'inner_val_harrell_c_mean': mean_sd('inner_val_harrell_c')[0],
            'inner_val_harrell_c_sd': mean_sd('inner_val_harrell_c')[1],
            'outer_test_ipcw_c_mean': mean_sd('outer_test_ipcw_c')[0],
            'outer_test_ipcw_c_sd': mean_sd('outer_test_ipcw_c')[1],
            'outer_test_nll_mean': mean_sd('outer_test_nll')[0],
            'outer_test_nll_sd': mean_sd('outer_test_nll')[1],
            'outer_test_ibs_mean': mean_sd('outer_test_ibs')[0],
            'outer_test_ibs_sd': mean_sd('outer_test_ibs')[1],
            'outer_test_iauc_mean': mean_sd('outer_test_iauc')[0],
            'outer_test_iauc_sd': mean_sd('outer_test_iauc')[1],
        },
        'rows': rows,
        'aggregation_note': ('The headline is the equal-weight mean of the five fold '
                             'level outer test Harrell C values. The folds are never '
                             'merged into a patient pool, so a fold with more patients '
                             'does not receive more weight. The standard deviation is '
                             'the between-fold dispersion of those five values, not a '
                             'standard error.'),
    }
    (out/'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                    encoding='utf-8')
    print(json.dumps(summary['headline'], indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
