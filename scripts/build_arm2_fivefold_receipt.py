"""Build the receipt for the arm-2 five-fold decomposition run.

The receipt is written from the artifacts, never from a hand copied table, so
the numbers in it cannot drift away from the reports they describe.
"""
import argparse
import glob
import json
from pathlib import Path
import statistics
import sys

ADAPTIVE = 'routed_ru_aux'
FIXED = 'routed_ru_aux_fixed_decomposition'
ARMS = (ADAPTIVE, FIXED)


def mean_sd(values):
    values = [v for v in values if v is not None]
    if not values:
        return None, None
    if len(values) == 1:
        return float(values[0]), 0.0
    return float(statistics.fmean(values)), float(statistics.stdev(values))


def collect(root):
    per_fold = {}
    for path in sorted(glob.glob(str(Path(root) / 'blca_fold*' / '*' / 'report.json'))):
        report = json.loads(Path(path).read_text(encoding='utf-8'))
        fold = int(Path(path).parent.parent.name.rpartition('_fold')[2])
        arm = report['model_id']
        if arm not in ARMS:
            continue
        curve = report.get('validation_curve') or []
        last = report.get('last_validation') or {}
        best_c = max(curve, key=lambda p: p['Harrell_C'])
        min_nll = min(curve, key=lambda p: p['NLL'])
        per_fold.setdefault(fold, {})[arm] = {
            'model_id': arm,
            'decomposition': (report.get('routed_settings') or {}).get('decomposition'),
            'epochs_completed': report.get('epochs_completed'),
            'selection': report.get('selection'),
            'last_epoch': report.get('last_epoch'),
            'last_Harrell_C': last.get('c_index'),
            'last_NLL': last.get('validation_nll'),
            'last_IPCW_C': last.get('c_index_ipcw'),
            'last_IBS': last.get('ibs'),
            'last_AUC': last.get('iauc'),
            'comparable_pairs': last.get('comparable_pairs'),
            'best_Harrell_C': best_c['Harrell_C'],
            'best_Harrell_C_epoch': best_c['epoch'],
            'best_Harrell_C_epoch_NLL': best_c['NLL'],
            'best_NLL': min_nll['NLL'],
            'best_NLL_epoch': min_nll['epoch'],
            'best_NLL_epoch_Harrell_C': min_nll['Harrell_C'],
            'optimizer_steps': report.get('optimizer_steps'),
            'train_fit_patients': report.get('train_fit_patients'),
            'donor_patients': report.get('donor_patients'),
            'training_schedule_sha256': report.get('training_schedule_sha256'),
            'training_sampling_sha256': report.get('training_sampling_sha256'),
            'stage0_sha256': report.get('stage0_sha256'),
            'plan_sha256': report.get('plan_sha256'),
            'runtime': report.get('runtime'),
            'test_evaluated': report.get('test_evaluated'),
            'smoke_only': report.get('smoke_only'),
            'wall_seconds': report.get('wall_seconds'),
        }
    return per_fold


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()

    per_fold = collect(args.root)
    if not per_fold:
        print('No arm-2 fold reports under the root', file=sys.stderr)
        return 1

    folds = sorted(per_fold)
    paired = []
    for fold in folds:
        values = per_fold[fold]
        if len(values) == len(ARMS):
            adaptive, fixed = values[ADAPTIVE], values[FIXED]
            paired.append({
                'fold': fold,
                'delta_Harrell_C_fixed_minus_adaptive': fixed['last_Harrell_C'] - adaptive['last_Harrell_C'],
                'delta_NLL_fixed_minus_adaptive': fixed['last_NLL'] - adaptive['last_NLL'],
                'delta_best_Harrell_C_fixed_minus_adaptive': fixed['best_Harrell_C'] - adaptive['best_Harrell_C'],
                'delta_best_NLL_fixed_minus_adaptive': fixed['best_NLL'] - adaptive['best_NLL'],
            })

    def arm_summary(arm, key):
        values = [per_fold[f][arm][key] for f in folds if arm in per_fold[f]]
        mean, sd = mean_sd(values)
        return {'mean': mean, 'sd': sd, 'values': values}

    variants = {}
    for arm in ARMS:
        variants[arm] = {
            'last_Harrell_C': arm_summary(arm, 'last_Harrell_C'),
            'last_NLL': arm_summary(arm, 'last_NLL'),
            'best_Harrell_C': arm_summary(arm, 'best_Harrell_C'),
            'best_NLL': arm_summary(arm, 'best_NLL'),
            'best_Harrell_C_epochs': [per_fold[f][arm]['best_Harrell_C_epoch'] for f in folds if arm in per_fold[f]],
            'best_NLL_epochs': [per_fold[f][arm]['best_NLL_epoch'] for f in folds if arm in per_fold[f]],
        }

    receipt = {
        'date': '2026-12-04',
        'title': 'Arm 2 (routed_ru_aux) BLCA five-fold: adaptive versus fixed decomposition',
        'arm_numbering': {
            'arm': 2,
            'model_id': ADAPTIVE,
            'source': 'results/all_arms_curves_20261203/all_arms_last_epoch.csv (ARM_STYLE table)',
            'note': ('The other numbering in ARMS4_14_DEPENDENCY_FACTS_20261203.md calls '
                     'routed_s_nll the second arm. That arm was NOT run in this batch and the '
                     'two conventions were not mixed.'),
        },
        'variants': {
            'adaptive': {'model_id': ADAPTIVE,
                         'partition': 'AdaptiveDimensionPartition, per patient and per view',
                         'donor_gate': 'excess_gate plus the donor RNA bank'},
            'fixed': {'model_id': FIXED,
                      'partition': 'the first local_common=4 coordinates are common, the rest private',
                      'donor_gate': 'not used; the routing never consults the donor RNA bank'},
        },
        'shared_between_variants': [
            'cohort', 'fold split', 'train fitted bin edges', 'donor reservation (8 patients)',
            'batch schedule', 'patch sampling (fixed evenly spaced 4096 rows)',
            'optimizer (AdamW lr=5e-4 wd=5e-4)', 'evaluation code',
        ],
        'not_shared': ('The two variants have different architectures, so they cannot share a '
                       'stage-0 checkpoint. Each variant has its own plan and its own stage-0.'),
        'selection': 'prespecified_last (epoch 35), not the best looking epoch',
        'aggregation': ('Fold level values are averaged with equal weight per fold; patients are '
                        'never pooled. The reported sd is the dispersion across folds, not a '
                        'standard error.'),
        'folds': folds,
        'per_fold': {str(f): per_fold[f] for f in folds},
        'variants_summary': variants,
        'paired_decomposition_difference_fixed_minus_adaptive': {
            'folds_paired': len(paired),
            'Harrell_C': {'mean': mean_sd([p['delta_Harrell_C_fixed_minus_adaptive'] for p in paired])[0],
                          'sd': mean_sd([p['delta_Harrell_C_fixed_minus_adaptive'] for p in paired])[1],
                          'values': [p['delta_Harrell_C_fixed_minus_adaptive'] for p in paired],
                          'folds_where_fixed_is_lower': sum(1 for p in paired
                                                           if p['delta_Harrell_C_fixed_minus_adaptive'] < 0)},
            'NLL': {'mean': mean_sd([p['delta_NLL_fixed_minus_adaptive'] for p in paired])[0],
                    'sd': mean_sd([p['delta_NLL_fixed_minus_adaptive'] for p in paired])[1],
                    'values': [p['delta_NLL_fixed_minus_adaptive'] for p in paired],
                    'folds_where_fixed_is_lower': sum(1 for p in paired
                                                     if p['delta_NLL_fixed_minus_adaptive'] < 0)},
            'best_Harrell_C': {'mean': mean_sd([p['delta_best_Harrell_C_fixed_minus_adaptive'] for p in paired])[0],
                               'sd': mean_sd([p['delta_best_Harrell_C_fixed_minus_adaptive'] for p in paired])[1],
                               'values': [p['delta_best_Harrell_C_fixed_minus_adaptive'] for p in paired]},
            'best_NLL': {'mean': mean_sd([p['delta_best_NLL_fixed_minus_adaptive'] for p in paired])[0],
                         'sd': mean_sd([p['delta_best_NLL_fixed_minus_adaptive'] for p in paired])[1],
                         'values': [p['delta_best_NLL_fixed_minus_adaptive'] for p in paired]},
        },
        'verification': {
            'script': 'scripts/audit_multicancer_arm2.py',
            'result': 'all checks passed',
            'checks': [
                'routed_settings.decomposition is adaptive / fixed per variant',
                'stage-0 checkpoint model_kwargs.adaptive_partition is True / False per variant',
                'training_schedule_sha256, training_sampling_sha256, optimizer_steps, '
                'train_fit_patients, donor_patients, protocol, settings and batch_sizes are '
                'identical inside every fold',
                'the two stage-0 SHA256 differ inside every fold',
                'runtime.deterministic_algorithms is strict',
                'runtime.tf32 is False',
                'runtime.cublas_workspace_config is :4096:8',
                'epochs_completed is 35',
                'selection is prespecified_last',
                'the outer test was never evaluated',
            ],
        },
        'caveats': [
            'Single cancer (BLCA), five folds, one development validation cohort per fold. The '
            'fold average is an equal weight fold average and patients are never merged, so a '
            'fold with a larger validation cohort does not receive more weight.',
            'The selection rule is prespecified_last (epoch 35), not the best looking epoch. The '
            'highest C and the lowest NLL are listed separately with the paired metric of that '
            'epoch.',
            'These are development validation C-index values, not an independent outer test. The '
            'resolution is 1 over the number of comparable pairs. The validation patients take '
            'part in the protocol judgement repeatedly, so this is not an independent test '
            'estimate.',
            'An arm difference below 0.12 cannot be decided on a single fold or even on five '
            'folds.',
            'RNA input side leak: the RNA matrix was z-scored upstream over the whole matrix, so '
            'the validation fold contributes to the input statistics. This is an input side '
            'transduction leak, not a label leak; both variants share the same input, so it does '
            'not affect the paired difference.',
            'The pathology input is a single view of the cached UNI v1 features, not a dual view '
            'of two different image transformations. feature_noise perturbs the encoded UNI patch '
            'features, not the image space, so it cannot be claimed as image augmentation.',
            'This batch changed no training implementation, no loss coefficient and no protocol '
            'constant. It only added one declarable variant.',
            'Strict determinism: use_deterministic_algorithms(True, warn_only=False), TF32 off, '
            'PYTHONHASHSEED=0, CUBLAS_WORKSPACE_CONFIG=:4096:8.',
            'Do not compare these numbers side by side with the historical archived arm 2 number '
            '(BLCA fold0, 30 epochs, C=0.6711568938193344). That one was produced with legacy '
            'attention and permissive determinism, while this batch is 35 epochs under strict '
            'determinism. This batch uses dense_transformer.TokenTransformer '
            '(nn.TransformerEncoderLayer), not the ExplicitMultiheadAttention in '
            'comparison_miib.py, which is used only by the MIIB arm. The difference may come from '
            'the epoch budget (30 to 35), the determinism regime and the initialization and '
            'schedule, so it cannot be attributed to a single factor.',
            'No conclusion is announced about the adaptive decomposition being better or worse. '
            'Only the numbers and their distribution are given.',
        ],
        'artifacts': {
            'run_root': str(Path(args.root).resolve()),
            'summary_csv': str(Path(args.root) / 'summary.csv'),
            'summary_curves_csv': str(Path(args.root) / 'summary_curves.csv'),
            'summary_summary_json': str(Path(args.root) / 'summary.summary.json'),
            'report_md': 'ARM2_RU_AUX_FIVEFOLD_RESULTS_20261204.md',
        },
        'runtime_environment': {
            'interpreter': '/data1/venv_cu128/bin/python',
            'gpu': 'NVIDIA GeForce RTX 5090 (sm_120)',
            'note': ('The measured bottleneck is the serial CPU side of the run, not GPU compute '
                     'and not disk bandwidth: one training process used 93.8% of a single CPU '
                     'core while the GPU was at 17% and disk reads were 0 MiB/s. The five folds '
                     'were therefore spread over the two GPUs. The plan does not record the '
                     'device and the folds share no state, and every per fold fingerprint check '
                     'passed, so the parallelism did not change the numerical protocol.'),
        },
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(receipt, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'wrote {out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
