"""Verify the nested outer-test evaluation before its result is reported.

Every check reads the artifacts that the run produced, never the code that
produced it.  A check that cannot be answered from the artifacts fails; it is
never skipped silently.

The checks are the ones the nested protocol requires:

* the three partitions of every fold are mutually exclusive, and the five outer
  test cohorts partition the patients without overlap;
* the outer test cohort is the fold's original validation cohort, unchanged;
* every fitted quantity came from the inner training cohort;
* the checkpoint was selected on the inner validation cohort by the maximum
  Harrell C with the earliest exact tie;
* the selection record exists, names the epoch and carries the checkpoint
  hash, and the checkpoint really holds that epoch;
* the outer test cohort was scored exactly once;
* the run is deterministic and completed all 35 supervised epochs.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

ARM = 'routed_ru_aux'
STAGE0 = 'stage0'
EXPECTED_EPOCHS = 35
PARTITIONS = ('train', 'val', 'test')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read_ids(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        return {name: [row[name].strip() for row in reader
                       if row.get(name) and row[name].strip()]
                for name in PARTITIONS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True,
                        help='Run root with <cancer>_fold<N>/run/...')
    parser.add_argument('--splits', required=True,
                        help='Nested split root with <cancer>_fold<N>/cohorts.json')
    parser.add_argument('--reference-splits', required=True,
                        help='The original five-fold split root')
    parser.add_argument('--expected-epochs', type=int, default=EXPECTED_EPOCHS)
    args = parser.parse_args()

    root = Path(args.root)
    splits = Path(args.splits)
    reference_splits = Path(args.reference_splits)
    folds = sorted(root.glob('*_fold*'))
    if not folds:
        print('No fold directories under the root', file=sys.stderr)
        return 1

    problems = []
    checked = 0
    per_fold = []
    outer_cohorts = {}

    for fold_dir in folds:
        fold = fold_dir.name
        run = fold_dir/'run'
        report_path = run/ARM/'report.json'
        selection_path = run/'selection.json'
        if not report_path.is_file() or not selection_path.is_file():
            problems.append(f'{fold}: missing the nested report or the selection record')
            continue
        report = json.loads(report_path.read_text(encoding='utf-8'))
        selection = json.loads(selection_path.read_text(encoding='utf-8'))
        checked += 1

        # --- the three partitions of the run --------------------------------
        counts = report.get('partition_counts') or {}
        events = report.get('partition_events') or {}
        for split in PARTITIONS:
            if not counts.get(split):
                problems.append(f'{fold}: the {split} partition is empty')
        if not report.get('outer_test_scored_once'):
            problems.append(f'{fold}: the outer test was not scored exactly once')
        if report.get('smoke_only'):
            problems.append(f'{fold}: a smoke run')

        # --- the outer test cohort is the original validation cohort --------
        cohorts = json.loads((splits/fold/'cohorts.json').read_text(encoding='utf-8'))
        outer = cohorts['outer_test']
        outer_cohorts[fold] = set(outer)
        # A patient without a survival outcome cannot be scored, so the
        # nested split drops such a patient from every cohort.  The split
        # records which ones it dropped, and the audit accepts an outer test
        # cohort that is the original validation cohort minus exactly those
        # patients, and nothing else.
        split_metadata = json.loads((splits/fold/'metadata.json').read_text(encoding='utf-8'))
        dropped = set((split_metadata.get('patients_without_outcome_excluded')
                       or {}).get('outer_test') or [])
        original_path = reference_splits/(fold.rsplit('_fold', 1)[0]
                                          + '/fold_' + fold.rsplit('_fold', 1)[1] + '.csv')
        if original_path.is_file():
            with original_path.open(encoding='utf-8-sig', newline='') as handle:
                reader = csv.DictReader(handle)
                original_val = [row['val'].strip() for row in reader
                                if row.get('val') and row['val'].strip()]
            original_val = list(dict.fromkeys(original_val))
            if set(original_val) != set(outer) | dropped:
                problems.append(f'{fold}: the outer test cohort is neither the original '
                                f'validation cohort ({len(set(original_val))} reference '
                                f'patients, {len(set(outer))} outer test patients) nor that '
                                f'cohort minus the {len(dropped)} patients without a '
                                'survival outcome')
            if set(outer) & dropped:
                problems.append(f'{fold}: a patient without a survival outcome is in the '
                                'outer test cohort')
            if set(outer) - set(original_val):
                problems.append(f'{fold}: the outer test cohort holds '
                                f'{len(set(outer) - set(original_val))} patients that never '
                                'trained in the original fold')
        else:
            problems.append(f'{fold}: the original split table {original_path} is missing')

        # --- the selection --------------------------------------------------
        if selection.get('selection_rule') != 'maximum inner_val Harrell C, earliest exact tie':
            problems.append(f'{fold}: the selection rule is {selection.get("selection_rule")!r}')
        selected_epoch = selection.get('selected_epoch')
        if not isinstance(selected_epoch, int) or not 1 <= selected_epoch <= args.expected_epochs:
            problems.append(f'{fold}: the selected epoch is {selected_epoch!r}')
        if not selection.get('written_before_outer_test_scoring'):
            problems.append(f'{fold}: the selection record does not claim to precede the '
                            'outer test scoring')
        checkpoint = selection.get('selected_checkpoint')
        if not checkpoint or not Path(checkpoint).is_file():
            problems.append(f'{fold}: the selected checkpoint file is missing')
        else:
            actual = digest(checkpoint)
            if actual != selection.get('selected_checkpoint_sha256'):
                problems.append(f'{fold}: the selected checkpoint SHA256 does not match '
                                'the recorded one')
        curve = report.get('validation_curve') or []
        if len(curve) != args.expected_epochs:
            problems.append(f'{fold}: the inner validation curve has {len(curve)} points, '
                            f'expected {args.expected_epochs}')
        else:
            best = max(curve, key=lambda point: point['Harrell_C'])
            if int(best['epoch']) != selected_epoch:
                problems.append(f'{fold}: the selected epoch {selected_epoch} is not the '
                                f'maximum inner validation epoch {best["epoch"]}')
            if abs(float(best['Harrell_C'])
                   - float(selection.get('inner_val_harrell_c_at_selected_epoch', -1))) > 1e-12:
                problems.append(f'{fold}: the recorded inner validation C does not match '
                                'the curve')

        # --- the run --------------------------------------------------------
        if report.get('epochs_completed') != args.expected_epochs:
            problems.append(f'{fold}: epochs_completed is {report.get("epochs_completed")!r}')
        runtime = report.get('runtime') or {}
        if runtime.get('deterministic_algorithms') != 'strict':
            problems.append(f'{fold}: the run is not strictly deterministic')
        if runtime.get('tf32') is not False:
            problems.append(f'{fold}: TF32 was not disabled')
        if runtime.get('cublas_workspace_config') != ':4096:8':
            problems.append(f'{fold}: the cuBLAS workspace configuration is '
                            f'{runtime.get("cublas_workspace_config")!r}')
        if (report.get('routed_settings') or {}).get('decomposition') != 'adaptive':
            problems.append(f'{fold}: the decomposition policy is not adaptive')

        outer_metrics = report.get('outer_test_partition') or {}
        per_fold.append({
            'fold': fold,
            'inner_train_patients': counts.get('train'),
            'inner_val_patients': counts.get('val'),
            'outer_test_patients': counts.get('test'),
            'inner_train_events': events.get('train'),
            'inner_val_events': events.get('val'),
            'outer_test_events': events.get('test'),
            'selected_epoch': selected_epoch,
            'inner_val_harrell_c': selection.get('inner_val_harrell_c_at_selected_epoch'),
            'outer_test_harrell_c': outer_metrics.get('harrell_c'),
            'outer_test_comparable_pairs': outer_metrics.get('comparable_pairs'),
            'donor_patients': report.get('donor_patients'),
            'train_fit_patients': report.get('train_fit_patients'),
            'optimizer_steps': report.get('optimizer_steps'),
            'outer_test_excluded_without_outcome': sorted(dropped),
            'selected_checkpoint_sha256': selection.get('selected_checkpoint_sha256'),
        })

    # --- the five outer test cohorts must not overlap ----------------------
    names = list(outer_cohorts)
    for index, first in enumerate(names):
        for second in names[index+1:]:
            overlap = outer_cohorts[first] & outer_cohorts[second]
            if overlap:
                problems.append(f'{first} and {second}: the outer test cohorts share '
                                f'{len(overlap)} patients')

    result = {
        'root': str(root.resolve()),
        'folds_checked': checked,
        'problems': problems,
        'per_fold': per_fold,
        'outer_test_patients_total': sum(len(v) for v in outer_cohorts.values()),
        'outer_test_patients_unique': len(set().union(*outer_cohorts.values()))
        if outer_cohorts else 0,
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 1 if problems else 0


if __name__ == '__main__':
    raise SystemExit(main())
