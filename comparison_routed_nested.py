"""Nested outer-test evaluation of the routed R/U + auxiliary arm on BLCA.

Why this module exists
-----------------------
The five-fold development protocol scores a model on the **development
validation cohort** and reports either the last epoch or the maximum over the
validation epochs.  The maximum carries a selection bias, because the same
patients decide which epoch is reported and are then scored on it.

This module runs the same arm under a **nested** protocol:

* the fold's original validation cohort becomes the **outer test** cohort;
* the fold's original training cohort is divided into an **inner training**
  and an **inner validation** cohort;
* every fitted quantity -- the survival bins, the RNA scaler, the donor RNA
  bank, the batch schedule and the patch sampling -- comes from the inner
  training cohort;
* the checkpoint is selected on the **inner validation** cohort, by the
  maximum Harrell C with the earliest exact tie;
* the outer test cohort is then scored **exactly once**, with the checkpoint
  already fixed.

Nothing about the outer test cohort enters a fitted quantity, the training or
the selection.  The selection record -- the chosen epoch, the inner validation
Harrell C and the checkpoint SHA-256 -- is written **before** the outer test
cohort is opened.

What is reused
--------------
The training machinery is the arm-2 implementation itself
(``comparison_routed.run_routed``): the same model, the same eight auxiliary
losses, the same stage-0 warmup, the same 35-epoch continuation budget, the
same optimizer and the same evaluation code.  The three partitions keep the
repository split names ``train`` / ``val`` / ``test``, so the routed arm reads
``train`` as the inner training cohort and ``val`` as the inner validation
cohort without any change to the training code.  The outer test partition is
read only by this module.

The RNA input is fitted inside the fold.  ``scripts/build_outer_test_manifest.py``
keeps the fully observed genes and re-standardises every gene on the inner
training rows only, which is exactly equivalent to standardising the raw
expression values on the inner training rows (the per-gene upstream
standardisation is an affine map, and per-gene standardisation commutes with
a positive affine map).  The constant-imputed genes are dropped rather than
re-standardised, because their imputed block is not an observation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch

from cancer_parity import (_json_float, discretize_labels, discrete_nll, discrete_survival,
                           dct_risk, dct_bin_edges, parity_metrics)
from cancer_parity_audit import audit_parity_metrics
from cancer_parity_bag import BudgetedPatientBag
from cancer_pathway import read_pathway_mapping
from cancer_rna import fit_rna_scaler, transform_rna
from cancer_stream_data import load_stream_manifest, stream_cohort_fingerprint
from comparison_protocol import read_outer_test_reference
from comparison_routed import (ROUTED_SETTINGS, ROUTED_MODELS, run_routed)
from comparison_miib import MIIB_SETTINGS

NESTED_PROTOCOL = 'blca_fold{fold}_nested_outer_test_routed_ru_aux_v1'
NESTED_SELECTION = 'maximum inner_val Harrell C, earliest exact tie'
ARM = 'routed_ru_aux'
STAGE0_MODEL = 'routed_stage0'
N_BINS = 4
PARTITIONS = ('train', 'val', 'test')
PARTITION_ROLE = {'train': 'inner_train (fitted)',
                  'val': 'inner_val (model selection only)',
                  'test': 'outer_test (scored once, never fitted or selected)'}

# The code that produces this protocol.  The plan records the hash of every
# module, so a run refuses to start when the source no longer matches the plan.
SOURCE_MODULES = ('comparison_routed_nested', 'comparison_routed', 'comparison_routed_curves',
                  'comparison_fold0', 'comparison_protocol', 'comparison_miib',
                  'dense_routed_runner', 'dense_routed_baseline', 'dense_routed_synergy',
                  'dense_transformer', 'dense_pairing', 'dense_cohort_routing',
                  'dense_adaptive_three_features', 'dense_three_features', 'dense_three_score',
                  'dense_three_training', 'dense_adaptive_three_training', 'cancer_parity',
                  'cancer_parity_audit', 'cancer_parity_bag', 'cancer_pathway',
                  'cancer_pathway_stream', 'cancer_model', 'cancer_rna', 'cancer_metrics',
                  'cancer_stream_data', 'cancer_single_view', 'cancer_stream', 'decur_losses',
                  'cancer_dense_model', 'cancer_dense_tokens', 'parity_checkpoint_controls')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False).encode('utf-8')).hexdigest()


def write_new(path, data):
    with Path(path).open('x', encoding='utf-8') as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')


def _edge_value(value):
    """The inverse of ``cancer_parity._json_float`` for one bin edge."""
    if isinstance(value, str):
        if value == 'Infinity':
            return np.inf
        if value == '-Infinity':
            return -np.inf
        if value == 'NaN':
            return float('nan')
        return float(value)
    return float(value)


def source_hashes():
    return {name: digest(importlib.import_module(name).__file__) for name in SOURCE_MODULES}


def runtime_versions():
    return {'python': platform.python_version(), 'torch': str(torch.__version__),
            'numpy': np.__version__, 'sksurv': importlib.import_module('sksurv').__version__}


def hash_seed_state():
    """The actual hash-randomization state of this interpreter.

    ``PYTHONHASHSEED`` is only read when the interpreter starts, so the
    environment variable only says what the value was *intended* to be.  The
    patch sampler is seeded through a SHA-256 digest and therefore does not
    depend on the hash state, but the state is recorded so that a report never
    claims a determinism it did not have.
    """
    return {'python_hash_seed_env': os.environ.get('PYTHONHASHSEED'),
            'hash_randomization_active': bool(sys.flags.hash_randomization),
            'sampler_depends_on_python_hash': False}


def close_bags(cohort):
    for split in PARTITIONS:
        for bag in cohort[split]['bags']:
            if hasattr(bag, 'close'):
                bag.close()


# ----------------------------------------------------------------- the plan
def make_nested_plan(fold, manifest, survival_reference, genes_path, gmt_path,
                     nested_metadata, device='cuda', epochs=35, cohort=None):
    """Freeze every input, code hash and protocol constant of one fold.

    The plan is built from the three-way manifest, so the inner training
    cohort is the ``train`` partition and the inner validation cohort is the
    ``val`` partition of that manifest.  The survival bins are fitted on the
    inner training rows only.

    A caller that already loaded the cohort may pass it in, so the cohort is
    read once instead of twice.
    """
    owned = cohort is None
    if owned:
        cohort = load_stream_manifest(manifest, path_views='single_view', include_test=True)
    try:
        raw_reference = read_outer_test_reference(survival_reference)
        expected = {p for split in PARTITIONS for p in cohort[split]['ids']}
        if set(raw_reference) != expected:
            raise ValueError('Survival reference IDs differ from the manifest cohort')
        for split in PARTITIONS:
            for index, identity in enumerate(cohort[split]['ids']):
                row = raw_reference[identity]
                if row[0] != split:
                    raise ValueError('Survival reference split differs from the manifest')
                if (row[2] != float(cohort[split]['event'][index])
                        or not np.isclose(row[1], float(cohort[split]['time'][index]),
                                         rtol=2e-7, atol=2e-6)):
                    raise ValueError('Survival reference labels differ from the manifest')
        # The bins are fitted on the inner training rows only.  The inner
        # validation and outer test rows contribute to no fitted quantity.
        train_time = np.array([raw_reference[p][1] for p in cohort['train']['ids']])
        train_event = np.array([raw_reference[p][2] for p in cohort['train']['ids']])
        edges = dct_bin_edges(train_time, train_event, N_BINS)
        rna_dim = cohort['train']['rna'].shape[1]
        pathway = read_pathway_mapping(genes_path, gmt_path, rna_dim, min_genes=1)
        path_dim = cohort['train']['bags'][0].feature_dim
        file_hashes = {str(Path(manifest).resolve()): digest(manifest),
                       str(Path(survival_reference).resolve()): digest(survival_reference),
                       str(Path(genes_path).resolve()): digest(genes_path),
                       str(Path(gmt_path).resolve()): digest(gmt_path)}
        settings = {
            'fold': fold, 'endpoint': 'DSS', 'time_unit': 'months', 'seed': 3,
            'epochs': int(epochs), 'init_seed': 3, 'patient_batch_size': 20,
            'num_patches': 4096, 'patch_chunk_size': 4096, 'n_bins': N_BINS,
            'alpha_surv': .5, 'lr': 5e-4, 'weight_decay': 5e-4,
            'scheduler': 'CosineAnnealingLR(T_max=30)', 'rna_scale_policy': 'none',
            'selection': NESTED_SELECTION, 'loss_version': 'patientwise_clamped_discrete_v1',
            'minimum_batch_size': 17,
            'metric_convention': 'legacy scoring plus separately labelled finite-edge audit',
        }
        routed_settings = {**ROUTED_SETTINGS, 'selection': NESTED_SELECTION,
                           'decomposition': 'adaptive'}
        return {
            'protocol': NESTED_PROTOCOL.format(fold=fold),
            'fold': fold,
            'settings': settings,
            'routed_settings': routed_settings,
            'routed_validation_curves': True,
            'routed_models': list(ROUTED_MODELS),
            'miib_settings': MIIB_SETTINGS,
            'inputs': {
                'file_sha256': file_hashes,
                'cohort_input_sha256': stream_cohort_fingerprint(cohort, 'single_view'),
                'bin_edges': [_json_float(x) for x in edges],
                'bin_edges_note': 'outer edges are +/-inf by construction',
                'bin_edges_fit_scope': 'inner_train uncensored times only',
                'patients': {split: len(cohort[split]['ids']) for split in PARTITIONS},
                'events': {split: int(cohort[split]['event'].sum()) for split in PARTITIONS},
                'order_sha256': {split: json_hash(list(cohort[split]['ids']))
                                 for split in PARTITIONS},
                'double_labels_sha256': {
                    split: json_hash([np.array([raw_reference[p][1]
                                                for p in cohort[split]['ids']]).tolist(),
                                      np.array([raw_reference[p][2]
                                                for p in cohort[split]['ids']]).tolist()])
                    for split in PARTITIONS},
                'path_dim': path_dim, 'rna_dim': rna_dim,
                'native_model_kwargs': {
                    'path_dim': path_dim, 'rna_dim': rna_dim,
                    'pathway_indices': [item['indices'] for item in pathway['pathways']],
                    'hidden': 16, 'common': 8, 'local_dim': 8, 'local_common': 4,
                    'bins': N_BINS, 'interaction_strength': .2, 'match_temperature': .2},
                'pathway_mapping': {
                    'gene_sha256': pathway['gene_sha256'],
                    'pathway_sha256': pathway['pathway_sha256'],
                    'pathway_count': len(pathway['pathways']),
                    'skipped_pathway_count': len(pathway['skipped_pathways']),
                    'minimum_matched_genes': pathway['minimum_matched_genes']},
                'partition_roles': PARTITION_ROLE,
                'fit_boundary': {
                    'bin_edges': 'inner_train uncensored times only',
                    'rna_scaler': 'inner_train rows only',
                    'donor_rna_bank': 'inner_train patients only',
                    'inner_val': 'model selection only; never fitted',
                    'outer_test': 'scored once after the checkpoint is fixed; never fitted'},
            },
            'source_sha256': source_hashes(),
            'hash_seed_state': hash_seed_state(),
            'versions': runtime_versions(),
            'device_requested': device,
            'manifest': str(Path(manifest).resolve()),
            'survival_reference': str(Path(survival_reference).resolve()),
            'genes': str(Path(genes_path).resolve()),
            'gmt': str(Path(gmt_path).resolve()),
            'scope': ('one nested fold of the BLCA five-fold schedule: fit on the inner '
                      'training cohort, select on the inner validation cohort, score the '
                      'outer test cohort exactly once'),
            'nested': {
                'protocol_role': ('inner_train is fitted, inner_val selects the checkpoint, '
                                  'outer_test is scored exactly once after the checkpoint is '
                                  'fixed'),
                'arm': ARM, 'decomposition': 'adaptive',
                'selection_rule': NESTED_SELECTION,
                'outer_test_scored_once': True,
                'outer_test_never_fitted': True,
                **nested_metadata,
            },
        }
    finally:
        if owned:
            close_bags(cohort)


# ------------------------------------------------------------------- running
def evaluate_outer(logits, labels, reference, edges, split):
    """Score one held-out partition with the shared metric call.

    The censoring reference is always the **inner training** partition, so the
    number never depends on the held-out rows themselves.
    """
    if split not in ('val', 'test'):
        raise ValueError('Only the inner validation and outer test partitions are scored')
    survival = discrete_survival(logits).numpy()
    train_time, train_event = reference['train']
    test_time, test_event = reference[split]
    result = parity_metrics(train_time, train_event, test_time, test_event, survival, edges)
    result['finite_edge_audit'] = audit_parity_metrics(
        train_time, train_event, test_time, test_event, survival, edges)
    # The logit NLL uses the same likelihood the training objective uses, so it
    # is directly comparable with the inner validation NLL.
    result['nll_from_logits'] = float(discrete_nll(
        logits, torch.as_tensor(labels), torch.as_tensor(1-test_event), alpha=.5))
    if result['c_index'] is None:
        raise ValueError(f'No defined Harrell C on the {split} partition; keep the error')
    return result, survival


def save_predictions(path, ids, survival):
    with Path(path).open('x', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(['patient_id', 'risk']+[f'survival_bin_{k}' for k in range(N_BINS)])
        writer.writerows([p, float(r), *map(float, s)]
                          for p, r, s in zip(ids, dct_risk(survival), survival))


def run_nested(plan_path, plan_sha256, out, device='cuda', smoke=False):
    """Train the arm on one fold, select on inner validation, score outer test once."""
    from dense_routed_runner import replay_routed

    destination = Path(out)
    if destination.exists():
        raise FileExistsError(destination)
    if digest(plan_path) != plan_sha256:
        raise ValueError('Plan SHA mismatch')
    plan = json.loads(Path(plan_path).read_text(encoding='utf-8'))
    # The cohort is read once and reused: rebuilding the plan and running the
    # arm both need it, and reading the patient bags twice doubles the cost of
    # every fold for no benefit.
    cohort = load_stream_manifest(plan['manifest'], path_views='single_view', include_test=True)
    # The plan is rebuilt from the inputs and the code before anything is
    # trained, so a plan that no longer matches its inputs or its source is
    # refused instead of producing a number.
    rebuilt = make_nested_plan(plan['fold'], plan['manifest'], plan['survival_reference'],
                                plan['genes'], plan['gmt'],
                                {key: value for key, value in plan['nested'].items()
                                 if key not in ('protocol_role', 'arm', 'decomposition',
                                                'selection_rule', 'outer_test_scored_once',
                                                'outer_test_never_fitted')},
                                plan.get('device_requested', device), plan['settings']['epochs'],
                                cohort=cohort)
    if rebuilt != plan:
        raise ValueError('Plan no longer matches the inputs, code, protocol or runtime')

    started = time.perf_counter()
    device = torch.device(device)
    if device.type == 'cuda':
        torch.zeros(1, device=device)
        torch.cuda.synchronize(device)
    torch.manual_seed(plan['settings'].get('init_seed', 3))
    # warn_only=False is required: with warn_only=True PyTorch keeps the
    # non deterministic kernels, whose reduction order follows the thread
    # schedule.
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    runtime = {'device': str(device),
               'cuda_name': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
               'cublas_workspace_config': os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
               'deterministic_algorithms': 'strict', 'tf32': False}

    destination.mkdir(parents=True, exist_ok=False)
    try:
        raw_reference = read_outer_test_reference(plan['survival_reference'])
        # ``run_routed`` and the shared metric call both expect the reference as
        # ``{split: (times, events)}``, while the reader returns one row per
        # patient.  The conversion happens here, once, and the identity of
        # every partition is checked against the manifest.
        reference = {}
        for split in PARTITIONS:
            rows = []
            for index, identity in enumerate(cohort[split]['ids']):
                row = raw_reference[identity]
                if row[0] != split:
                    raise ValueError('Survival reference split differs from the manifest')
                if (row[2] != float(cohort[split]['event'][index])
                        or not np.isclose(row[1], float(cohort[split]['time'][index]),
                                         rtol=2e-7, atol=2e-6)):
                    raise ValueError('Survival reference labels differ from the manifest')
                rows.append((row[1], row[2]))
            reference[split] = (np.array([r[0] for r in rows], dtype=float),
                                np.array([r[1] for r in rows], dtype=float))
        edges = np.array([_edge_value(x) for x in plan['inputs']['bin_edges']], dtype=float)
        # The routed arm indexes the labels with a tensor of patient rows and
        # moves them to the device, so the labels are torch tensors.
        labels = {split: torch.from_numpy(discretize_labels(reference[split][0], edges))
                  for split in PARTITIONS}
        bags = {split: [BudgetedPatientBag(bag, plan['settings']['num_patches'],
                                            'train' if split == 'train' else 'eval',
                                            plan['settings']['seed'])
                        for bag in cohort[split]['bags']]
                for split in PARTITIONS}
        minimum = plan['settings']['minimum_batch_size']

        def check_inputs():
            _verify_inputs(cohort, plan, plan_path, plan_sha256)

        # --- stage 0: the shared R/U warmup and teacher --------------------
        stage0_dir = destination/'stage0'
        stage0_dir.mkdir()
        run_routed(plan, plan_sha256, STAGE0_MODEL, stage0_dir, device, runtime, smoke,
                   None, None, cohort, bags, labels, reference, edges, minimum, check_inputs)
        stage0 = stage0_dir/'checkpoint.pt'
        stage0_sha = digest(stage0)

        # --- the supervised continuation -----------------------------------
        arm_dir = destination/ARM
        arm_dir.mkdir()
        run_routed(plan, plan_sha256, ARM, arm_dir, device, runtime, smoke,
                   stage0, stage0_sha, cohort, bags, labels, reference, edges, minimum,
                   check_inputs)
        report = json.loads((arm_dir/'report.json').read_text(encoding='utf-8'))

        # --- the selection record, written before the outer test is opened --
        curve = report.get('validation_curve') or []
        if len(curve) != report['epochs_completed']:
            raise RuntimeError('The inner validation curve is incomplete')
        best = max(curve, key=lambda point: point['Harrell_C'])
        # ``max`` returns the first maximal element, so an exact tie resolves
        # to the earliest epoch.
        selected_epoch = int(best['epoch'])
        selected_checkpoint = arm_dir/'checkpoint_best_c.pt'
        if not selected_checkpoint.is_file():
            raise RuntimeError('The selected checkpoint was not written')
        payload = torch.load(selected_checkpoint, map_location='cpu', weights_only=True)
        if int(payload['epoch']) != selected_epoch:
            raise RuntimeError('The selected checkpoint does not match the selected epoch')
        selected_sha = digest(selected_checkpoint)
        selection = {
            'arm': ARM,
            'selection_rule': NESTED_SELECTION,
            'selected_epoch': selected_epoch,
            'selected_checkpoint': str(selected_checkpoint.resolve()),
            'selected_checkpoint_sha256': selected_sha,
            'inner_val_harrell_c_at_selected_epoch': float(best['Harrell_C']),
            'inner_val_nll_at_selected_epoch': float(best['NLL']),
            'inner_val_curve_points': len(curve),
            'inner_val_harrell_c_maximum': float(max(p['Harrell_C'] for p in curve)),
            'inner_val_harrell_c_last_epoch': float(curve[-1]['Harrell_C']),
            'tie_resolution': 'earliest exact tie',
            'written_before_outer_test_scoring': True,
            'stage0_sha256': stage0_sha,
            'plan_sha256': plan_sha256,
        }
        write_new(destination/'selection.json', selection)

        # --- the single outer test scoring ----------------------------------
        scaler = {'rna_mean': payload['rna_mean'], 'rna_scale': payload['rna_scale'],
                  'rna_mask': payload['rna_mask']}
        test_logits = replay_routed(payload, bags['test'],
                                    transform_rna(cohort['test']['rna'], scaler),
                                    device)['logits']
        outer_metrics, outer_survival = evaluate_outer(test_logits, labels['test'], reference,
                                                       edges, 'test')
        save_predictions(destination/'outer_test_predictions.csv',
                         cohort['test']['ids'], outer_survival)
        # The inner validation predictions of the selected checkpoint are kept
        # next to the outer test predictions, so both can be audited.
        val_logits = replay_routed(payload, bags['val'],
                                   transform_rna(cohort['val']['rna'], scaler), device)['logits']
        val_metrics, val_survival = evaluate_outer(val_logits, labels['val'], reference,
                                                    edges, 'val')
        save_predictions(destination/'inner_val_predictions_selected.csv',
                         cohort['val']['ids'], val_survival)

        nested_report = {
            **report,
            'protocol': plan['protocol'],
            'selection': selection,
            'outer_test_evaluated': True,
            'test_evaluated': True,
            'outer_test_used': True,
            'outer_test_scored_once': True,
            'outer_test_partition': {
                'patients': len(cohort['test']['ids']),
                'events': int(cohort['test']['event'].sum()),
                'comparable_pairs': outer_metrics.get('comparable_pairs'),
                'harrell_c': outer_metrics['c_index'],
                'c_index_ipcw': outer_metrics['c_index_ipcw'],
                'nll_from_logits': outer_metrics['nll_from_logits'],
                'brier': outer_metrics['brier'],
                'ibs': outer_metrics['ibs'],
                'iauc': outer_metrics['iauc'],
                'metric_times': outer_metrics['metric_times'],
                'errors': outer_metrics['errors'],
                'finite_edge_audit': outer_metrics['finite_edge_audit'],
                'patient_ids_sha256': json_hash(list(cohort['test']['ids'])),
            },
            'inner_val_selected_checkpoint_metrics': {
                'harrell_c': val_metrics['c_index'],
                'c_index_ipcw': val_metrics['c_index_ipcw'],
                'nll_from_logits': val_metrics['nll_from_logits'],
                'comparable_pairs': val_metrics.get('comparable_pairs'),
            },
            'partition_counts': {split: len(cohort[split]['ids']) for split in PARTITIONS},
            'partition_events': {split: int(cohort[split]['event'].sum())
                                 for split in PARTITIONS},
            'nested_wall_seconds': time.perf_counter()-started,
            'nested_note': ('The outer test cohort is the fold original validation '
                            'cohort, unchanged. It is scored once with the checkpoint '
                            'already fixed by the inner validation cohort.'),
        }
        # The report of the run is completed with the outer test result, so one
        # file carries the whole result of the fold.
        (arm_dir/'report.json').write_text(
            json.dumps(nested_report, ensure_ascii=False, indent=2, allow_nan=False)+'\n',
            encoding='utf-8')
        write_new(destination/'nested_report.json', nested_report)
        return nested_report
    finally:
        close_bags(cohort)


def _verify_inputs(cohort, plan, plan_path, plan_sha256):
    """Refuse to publish a result whose inputs, code or plan changed."""
    for split in PARTITIONS:
        for bag in cohort[split]['bags']:
            bag.assert_unchanged()
    for path, expected in plan['inputs']['file_sha256'].items():
        if digest(path) != expected:
            raise RuntimeError('An input file changed during the run')
    if source_hashes() != plan['source_sha256']:
        raise RuntimeError('The source code changed during the run')
    if digest(plan_path) != plan_sha256:
        raise RuntimeError('The plan changed during the run')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    p = sub.add_parser('plan')
    p.add_argument('--fold', type=int, required=True)
    p.add_argument('--manifest', required=True)
    p.add_argument('--survival-reference', required=True)
    p.add_argument('--genes', required=True)
    p.add_argument('--gmt', required=True)
    p.add_argument('--nested-metadata', required=True,
                   help='JSON file with the nested split metadata')
    p.add_argument('--epochs', type=int, default=35)
    p.add_argument('--device', default='cuda')
    p.add_argument('--out', required=True)
    p = sub.add_parser('run')
    p.add_argument('--plan', required=True)
    p.add_argument('--plan-sha256', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if Path(args.out).exists():
        raise FileExistsError(args.out)
    if args.action == 'plan':
        metadata = json.loads(Path(args.nested_metadata).read_text(encoding='utf-8'))
        write_new(args.out, make_nested_plan(args.fold, args.manifest,
                                             args.survival_reference, args.genes, args.gmt,
                                             metadata, args.device, args.epochs))
    else:
        run_nested(args.plan, args.plan_sha256, args.out, args.device, args.smoke)
    print(json.dumps({'action': args.action, 'out': args.out}), flush=True)


if __name__ == '__main__':
    main()
