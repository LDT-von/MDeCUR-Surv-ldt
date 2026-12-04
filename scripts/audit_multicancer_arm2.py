"""Verify the arm-2 five-fold run before it is reported.

Every check reads the artifacts that the run produced, never the code that
produced them.  A check that cannot be answered from the artifacts fails; it is
never skipped silently.

The checks are the ones the protocol requires:

* the decomposition policy is the one the arm name fixes, and the checkpoint
  really carries the matching architecture flag;
* the two variants of one fold share every training fingerprint except the
  stage-0 fingerprint, which must differ because the architecture differs;
* the runs are deterministic and complete, and they selected the prespecified
  final epoch rather than the best looking epoch.
"""
import argparse
import json
from pathlib import Path
import sys

ADAPTIVE = 'routed_ru_aux'
FIXED = 'routed_ru_aux_fixed_decomposition'
ARMS = (ADAPTIVE, FIXED)
EXPECTED_DECOMPOSITION = {ADAPTIVE: 'adaptive', FIXED: 'fixed'}
EXPECTED_ADAPTIVE_FLAG = {ADAPTIVE: True, FIXED: False}

# The fingerprints that must be identical inside one fold.  They cover the
# cohort, the split, the train fitted bin edges, the donor reservation, the
# batch schedule, the patch sampling and the optimizer budget.
SHARED_FINGERPRINTS = ('training_schedule_sha256', 'training_sampling_sha256',
                        'optimizer_steps', 'train_fit_patients', 'donor_patients',
                        'donor_ids_sha256', 'train_fit_ids_sha256', 'batch_sizes',
                        'protocol', 'settings')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, help='Run root with <cancer>_fold<N>/<arm>/report.json')
    args = parser.parse_args()
    root = Path(args.root)
    folds = sorted(root.glob('*_fold*'))
    if not folds:
        print('No fold directories under the root', file=sys.stderr)
        return 1

    problems = []
    checked = 0
    per_fold = []

    for fold_dir in folds:
        fold = fold_dir.name
        reports = {}
        for arm in ARMS:
            path = fold_dir / arm / 'report.json'
            if not path.is_file():
                problems.append(f'{fold}: missing {arm}/report.json')
                continue
            reports[arm] = json.loads(path.read_text(encoding='utf-8'))
        if len(reports) != len(ARMS):
            continue
        checked += 1
        row = {'fold': fold}

        for arm, report in reports.items():
            tag = f'{fold}/{arm}'
            if report.get('model_id') != arm:
                problems.append(f'{tag}: model id is {report.get("model_id")!r}')
            decomposition = (report.get('routed_settings') or {}).get('decomposition')
            if decomposition != EXPECTED_DECOMPOSITION[arm]:
                problems.append(f'{tag}: decomposition is {decomposition!r}, '
                                f'expected {EXPECTED_DECOMPOSITION[arm]!r}')
            if report.get('epochs_completed') != 35:
                problems.append(f'{tag}: epochs_completed is {report.get("epochs_completed")!r}')
            if report.get('selection') != 'prespecified_last':
                problems.append(f'{tag}: selection is {report.get("selection")!r}')
            if report.get('smoke_only'):
                problems.append(f'{tag}: a smoke run')
            if report.get('test_evaluated'):
                problems.append(f'{tag}: the outer test was evaluated')
            runtime = report.get('runtime') or {}
            if runtime.get('deterministic_algorithms') != 'strict':
                problems.append(f'{tag}: deterministic_algorithms is '
                                f'{runtime.get("deterministic_algorithms")!r}')
            if runtime.get('tf32') is not False:
                problems.append(f'{tag}: TF32 is {runtime.get("tf32")!r}')
            if runtime.get('cublas_workspace_config') != ':4096:8':
                problems.append(f'{tag}: cuBLAS workspace is '
                                f'{runtime.get("cublas_workspace_config")!r}')
            if not report.get('stage0_sha256'):
                problems.append(f'{tag}: no stage-0 fingerprint')
            curve = report.get('validation_curve') or []
            if len(curve) != 35:
                problems.append(f'{tag}: the validation curve has {len(curve)} points')

            # The architecture flag lives in the stage-0 checkpoint, because the
            # stage-0 is the artifact that fixes the architecture.
            stage0 = fold_dir / f'stage0_{EXPECTED_DECOMPOSITION[arm]}' / 'checkpoint.pt'
            if not stage0.is_file():
                problems.append(f'{tag}: the stage-0 checkpoint is missing')
            else:
                import torch
                data = torch.load(stage0, map_location='cpu', weights_only=False)
                flag = (data.get('model_kwargs') or {}).get('adaptive_partition')
                if flag is not EXPECTED_ADAPTIVE_FLAG[arm]:
                    problems.append(f'{tag}: the checkpoint adaptive_partition is {flag!r}, '
                                    f'expected {EXPECTED_ADAPTIVE_FLAG[arm]!r}')
                row[f'{EXPECTED_DECOMPOSITION[arm]}_checkpoint_adaptive_partition'] = flag

        adaptive, fixed = reports[ADAPTIVE], reports[FIXED]
        for key in SHARED_FINGERPRINTS:
            if adaptive.get(key) != fixed.get(key):
                problems.append(f'{fold}: {key} differs between the two variants '
                                f'({adaptive.get(key)!r} vs {fixed.get(key)!r})')
        if adaptive.get('stage0_sha256') == fixed.get('stage0_sha256'):
            problems.append(f'{fold}: the two variants share a stage-0 checkpoint')

        # The decomposition is the only intended difference between the two
        # plans of one fold.  Everything else in the routed settings must match.
        a_settings = {k: v for k, v in (adaptive.get('routed_settings') or {}).items()
                      if k != 'decomposition'}
        f_settings = {k: v for k, v in (fixed.get('routed_settings') or {}).items()
                      if k != 'decomposition'}
        if a_settings != f_settings:
            problems.append(f'{fold}: the routed settings differ beyond the decomposition policy')

        row['adaptive_C'] = (adaptive.get('last_validation') or {}).get('c_index')
        row['fixed_C'] = (fixed.get('last_validation') or {}).get('c_index')
        row['delta_C_fixed_minus_adaptive'] = row['fixed_C'] - row['adaptive_C']
        row['stage0_adaptive_sha256'] = adaptive.get('stage0_sha256')
        row['stage0_fixed_sha256'] = fixed.get('stage0_sha256')
        per_fold.append(row)

    print(f'checked {checked} fold(s)')
    for row in per_fold:
        print(f"  {row['fold']}: adaptive C={row['adaptive_C']:.6f} "
              f"fixed C={row['fixed_C']:.6f} "
              f"delta={row['delta_C_fixed_minus_adaptive']:+.6f} "
              f"stage0 differ={row['stage0_adaptive_sha256'] != row['stage0_fixed_sha256']}")
    if problems:
        print(f'\n{len(problems)} problem(s):')
        for problem in problems:
            print(f'  - {problem}')
        return 1
    print('\nall checks passed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
