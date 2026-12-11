"""Locked BLCA fold 0 planning and training for DAMI-Surv."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys

import numpy as np
import sksurv
import torch

from cancer_parity import _json_float, dct_bin_edges, discretize_labels, DISCRETE_NLL_VERSION
from cancer_parity_bag import BudgetedPatientBag
from cancer_pathway import read_pathway_mapping
from cancer_stream_data import load_stream_manifest, stream_cohort_fingerprint
from comparison_routed import (ROUTED_ARM, ROUTED_STAGE0, ROUTED_SETTINGS, digest,
                               json_hash, run_routed, write_new)
from dense_routed_baseline import DAMI_SURV_NAME


MODELS = (ROUTED_STAGE0, ROUTED_ARM)
PROTOCOL = 'blca_fold0_adaptive_ru_patientwise_v1'
SETTINGS = dict(fold=0, endpoint='DSS', time_unit='months', seed=3, epochs=100,
                patient_batch_size=20, num_patches=4096, patch_chunk_size=4096,
                n_bins=4, alpha_surv=.5, lr=5e-4, weight_decay=5e-4,
                scheduler='none', rna_scale_policy='none', selection='prespecified_last',
                loss_version=DISCRETE_NLL_VERSION,
                metric_convention='legacy scoring plus separately labelled finite-edge audit')
ROUTED_CURVE_EPOCHS = (40, 50)
SOURCE_MODULES = ('comparison_fold0', 'comparison_routed', 'dense_routed_baseline',
                  'dense_routed_runner', 'dense_routed_layers', 'cancer_parity',
                  'cancer_parity_audit', 'cancer_parity_bag', 'cancer_pathway', 'cancer_rna',
                  'cancer_metrics', 'cancer_stream_data', 'cancer_single_view',
                  'uni_views.__init__', 'uni_views.core')


def sources():
    root = Path(__file__).resolve().parent
    return {name: digest(root.joinpath(*name.split('.')).with_suffix('.py')) for name in SOURCE_MODULES}


def read_reference(path, cohort):
    values = {}
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        if not {'patient_id', 'split', 'time', 'event'}.issubset(reader.fieldnames or []):
            raise ValueError('Survival reference missing required columns')
        for row in reader:
            identity, split = row['patient_id'].strip(), row['split'].strip()
            if not identity or identity in values or split not in ('train', 'val'):
                raise ValueError('Survival reference requires unique train/val identities, no test')
            t, e = float(row['time']), float(row['event'])
            if not math.isfinite(t) or t < 0 or e not in (0., 1.):
                raise ValueError('Invalid double-precision survival reference')
            values[identity] = (split, t, e)
    expected = {p for data in cohort.values() for p in data['ids']}
    if set(values) != expected:
        raise ValueError('Survival reference IDs differ from the complete train/val cohort')
    result = {}
    for split, data in cohort.items():
        rows = [values[p] for p in data['ids']]
        if any(r[0] != split for r in rows):
            raise ValueError('Survival reference split differs from manifest')
        t, e = np.array([r[1] for r in rows]), np.array([r[2] for r in rows])
        if (not np.array_equal(e, data['event'].numpy())
                or not np.allclose(t, data['time'].numpy(), atol=2e-6, rtol=2e-7)):
            raise ValueError('Double survival reference labels differ from manifest')
        result[split] = (t, e)
    return result


def read_legacy_report(reference_run, manifest):
    report = json.loads((Path(reference_run) / 'report.json').read_text(encoding='utf-8'))
    if (report.get('endpoint') != 'DSS' or report.get('time_unit') != 'months'
            or report.get('n_bins') != 4 or report.get('alpha_surv') != .5
            or report.get('num_patches') != 4096 or report['config']['seed'] != 3
            or report['config']['epochs'] != 30 or len(report['history']) != 30
            or any(report['effective_loss_weights'].values())
            or report['config']['rna_scale_policy'] != 'none'):
        raise ValueError('Reference must be the completed 30-epoch seed3 DSS parity aux-off run')
    if report['manifest_sha256'] != digest(manifest):
        raise ValueError('Manifest differs from completed reference run')
    return report


def load_inputs(manifest, survival_reference, *, reference_run=None, genes=None, pathways=None):
    with Path(manifest).open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        required = {'patient_id', 'split', 'wsi_pt', 'rna_npy', 'time', 'event'}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError('Manifest missing required columns')
        rows = list(reader)
    if any(row['split'].strip().lower() not in ('train', 'val') for row in rows):
        raise ValueError('Expected explicit train/val-only manifest; test rejected BEFORE input I/O')
    rna_files = sorted({str((Path(manifest).resolve().parent/r['rna_npy']).resolve()) for r in rows})
    if reference_run is None:
        legacy = None
        source_paths = [genes, pathways]
    else:
        legacy = read_legacy_report(reference_run, manifest)
        source_paths = [Path(reference_run) / name for name in ('report.json', 'checkpoint.pt')]
    file_hashes = {str(Path(path).resolve()): digest(path) for path in
                   [manifest, survival_reference, *source_paths, *rna_files]}
    cohort = load_stream_manifest(manifest, 'single_view', include_test=False)
    try:
        fingerprint = stream_cohort_fingerprint(cohort, 'single_view')
        reference = read_reference(survival_reference, cohort)
        edges = dct_bin_edges(*reference['train'], SETTINGS['n_bins'])
        rna_dim = cohort['train']['rna'].shape[1]
        patients = {split: len(data['ids']) for split, data in cohort.items()}
        events = {split: int(data['event'].sum()) for split, data in cohort.items()}
        bin_edges = [_json_float(x) for x in edges]
        if legacy is None:
            mapping = read_pathway_mapping(genes, pathways, rna_dim, min_genes=1)
            pathway_indices = [row['indices'] for row in mapping['pathways']]
            minimum = ROUTED_SETTINGS['hidden'] + 1
            reference_role = 'Ordered RNA genes and GMT define the pathway mapping.'
        else:
            if fingerprint != legacy['cohort_input_sha256']:
                raise ValueError('Patient inputs differ from completed parity reference')
            if any(patients[split] != legacy['patients'][split] or events[split] != legacy['events'][split]
                   for split in cohort):
                raise ValueError('Patient/event counts differ from parity reference')
            if bin_edges != legacy['bin_edges']:
                raise ValueError('Train-fitted bin edges differ from parity reference')
            dimensions = legacy['model_kwargs']
            pathway_indices = dimensions['pathway_indices']
            # Reproduce the minimum-batch and merged-tail schedule of the archived run.
            widths = (dimensions['hidden'], dimensions['local_dim'])
            if any(type(width) is not int or width < 1 for width in widths):
                raise ValueError('Invalid archived dimensions for the minimum batch size')
            minimum = max(widths) + 1
            reference_role = 'Legacy run supplies input identity and pathway mapping.'
        if minimum > SETTINGS['patient_batch_size']:
            raise ValueError('The batch budget is smaller than the minimum batch size')
        metadata = dict(file_sha256=file_hashes, cohort_input_sha256=fingerprint, bin_edges=bin_edges,
                        patients=patients, events=events, order_sha256={
                            split: json_hash(data['ids']) for split, data in cohort.items()},
                        double_labels_sha256={
                            split: json_hash([t.tolist(), e.tolist()]) for split, (t, e) in reference.items()},
                        path_dim=cohort['train']['bags'][0].feature_dim, rna_dim=rna_dim,
                        pathway_indices=pathway_indices, minimum_fit_batch_size=minimum,
                        reference_role=reference_role)
        return cohort, reference, edges, metadata
    except BaseException:
        close(cohort)
        raise


def close(cohort):
    for data in cohort.values():
        for bag in data['bags']:
            if hasattr(bag, 'close'):
                bag.close()


def hash_seed_state():
    """The **actual** hash-randomization state of this interpreter.

    ``PYTHONHASHSEED`` is only read when the interpreter starts, so checking
    ``os.environ`` at runtime only says what the value was *intended* to be;
    ``sys.flags.hash_randomization`` says whether it actually took effect.
    The patch sampler is now seeded through a SHA-256 digest and therefore
    does not depend on the hash state at all, but the state is still recorded
    so that a report never claims a determinism it did not have.
    """
    return {'python_hash_seed_env': os.environ.get('PYTHONHASHSEED'),
            'hash_randomization_active': bool(sys.flags.hash_randomization),
            'sampler_depends_on_python_hash': False}


def make_plan(manifest, survival_reference, reference_run=None, *, genes=None, pathways=None,
              routed_validation_curves=False, routed_epochs=None, routed_ru_only=True):
    if not routed_ru_only:
        raise ValueError('The only supported plan is adaptive dual-scale R/U')
    if reference_run is not None and genes is None and pathways is None:
        pathway_source = {'reference_run': str(Path(reference_run).resolve())}
    elif reference_run is None and genes is not None and pathways is not None:
        pathway_source = {'genes': str(Path(genes).resolve()), 'pathways': str(Path(pathways).resolve())}
    else:
        raise ValueError('Specify --genes with --pathways, or provide --reference-run')
    settings = dict(SETTINGS)
    if routed_epochs is not None:
        allowed_epochs = (30, settings['epochs'])
        if routed_validation_curves:
            allowed_epochs += ROUTED_CURVE_EPOCHS
        if routed_epochs not in allowed_epochs:
            raise ValueError('Use 30 or 100 continuation epochs, or 40 or 50 with --routed-validation-curves')
        settings['epochs'] = routed_epochs
    cohort, _, _, metadata = load_inputs(manifest, survival_reference, **pathway_source)
    try:
        return {'protocol': PROTOCOL, 'settings': settings, 'available_models': list(MODELS),
                'routed_settings': ROUTED_SETTINGS, 'routed_ru_only': True,
                'routed_validation_curves': routed_validation_curves, 'routed_models': [ROUTED_ARM],
                'inputs': metadata,
                'source_sha256': sources(), 'hash_seed_state': hash_seed_state(),
                'versions': {'python': platform.python_version(), 'torch': str(torch.__version__),
                             'numpy': np.__version__, 'sksurv': sksurv.__version__},
                'scope': 'one supplied BLCA fold 0 with development validation',
                'manifest': str(Path(manifest).resolve()),
                'survival_reference': str(Path(survival_reference).resolve()),
                **pathway_source}
    finally:
        close(cohort)


def run_model(plan_path, plan_sha256, model_id, out, device='cpu', smoke=False, *,
              stage0=None, stage0_sha256=None):
    if model_id == DAMI_SURV_NAME:
        model_id = ROUTED_ARM
    if model_id not in MODELS:
        raise ValueError(f'Expected {ROUTED_STAGE0}, {DAMI_SURV_NAME} or {ROUTED_ARM}')
    if model_id == ROUTED_ARM:
        if not (stage0 and stage0_sha256):
            raise ValueError(f'{DAMI_SURV_NAME} requires --stage0 and --stage0-sha256')
    elif stage0 is not None or stage0_sha256 is not None:
        raise ValueError(f'Only {DAMI_SURV_NAME} accepts a stage-0 checkpoint')
    destination = Path(out)
    if destination.exists():
        raise FileExistsError(destination)
    payload = Path(plan_path).read_bytes()
    if hashlib.sha256(payload).hexdigest() != plan_sha256:
        raise ValueError('Plan SHA mismatch')
    plan = json.loads(payload)
    if plan.get('protocol') != PROTOCOL or plan.get('routed_ru_only') is not True:
        raise ValueError('Generate a new adaptive R/U plan with this runner')
    pathway_source = {name: plan[name] for name in ('reference_run', 'genes', 'pathways') if name in plan}
    actual = make_plan(plan['manifest'], plan['survival_reference'], **pathway_source,
                       routed_validation_curves=plan['routed_validation_curves'],
                       routed_epochs=plan['settings']['epochs'])
    if actual != plan:
        raise ValueError('Plan no longer matches inputs/source/runtime/sampling settings')
    cohort, reference, edges, metadata = load_inputs(plan['manifest'], plan['survival_reference'], **pathway_source)
    try:
        if metadata != plan['inputs']:
            raise ValueError('Inputs changed between plan verification and training load')
        destination.mkdir(parents=True, exist_ok=False)
        device = torch.device(device)
        if device.type == 'cuda':
            torch.zeros(1, device=device)
            torch.cuda.synchronize(device)
        settings = plan['settings']
        torch.manual_seed(settings['seed'])
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        runtime = {'device': str(device),
                   'cuda_name': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
                   'cublas_workspace_config': os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
                   'deterministic_algorithms': 'warn_only', 'tf32': False}
        bags = {s: [BudgetedPatientBag(b, settings['num_patches'],
                                      'train' if s == 'train' else 'eval', settings['seed'])
                    for b in data['bags']] for s, data in cohort.items()}
        labels = {s: torch.from_numpy(discretize_labels(t, edges)) for s, (t, _) in reference.items()}
        def check_inputs():
            verify_run_inputs(cohort, plan, plan_path, plan_sha256)

        return run_routed(plan, plan_sha256, model_id, destination, device, runtime, smoke,
                          stage0, stage0_sha256, cohort, bags, labels, reference, edges,
                          metadata['minimum_fit_batch_size'],
                          check_inputs)
    finally:
        close(cohort)


def verify_run_inputs(cohort, plan, plan_path, plan_sha256):
    for data in cohort.values():
        for bag in data['bags']:
            bag.assert_unchanged()
    if (any(digest(p) != h for p, h in plan['inputs']['file_sha256'].items())
            or sources() != plan['source_sha256'] or digest(plan_path) != plan_sha256):
        raise RuntimeError('Input, code or plan changed during run; refuse to publish R/U output')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    plan = sub.add_parser('plan', help='Lock the BLCA fold 0 inputs and DAMI-Surv settings')
    plan.add_argument('--manifest', required=True)
    plan.add_argument('--survival-reference', required=True)
    source = plan.add_mutually_exclusive_group(required=True)
    source.add_argument('--genes', help='Ordered RNA gene names, one per line')
    source.add_argument('--reference-run', help='Archived parity input contract')
    plan.add_argument('--pathways', help='Pathway GMT file required with --genes')
    plan.add_argument('--routed-validation-curves', action='store_true',
                      help='Record development validation after each continuation epoch')
    plan.add_argument('--routed-ru-only', action='store_true', help=argparse.SUPPRESS)
    plan.add_argument('--routed-epochs', type=int, choices=(30, *ROUTED_CURVE_EPOCHS, SETTINGS['epochs']),
                      help=f'Prespecified continuation epochs (default: {SETTINGS["epochs"]})')
    plan.add_argument('--out', required=True)
    run = sub.add_parser('run', help='Warm up or continue DAMI-Surv')
    run.add_argument('--plan', required=True)
    run.add_argument('--plan-sha256', required=True)
    run.add_argument('--model', choices=(*MODELS, DAMI_SURV_NAME), required=True,
                     help=f'{DAMI_SURV_NAME} starts continuation and uses the run ID {ROUTED_ARM}')
    run.add_argument('--out', required=True)
    run.add_argument('--device', default='cpu')
    run.add_argument('--smoke', action='store_true', help='One-epoch engineering check')
    run.add_argument('--stage0', help='routed_stage0 checkpoint.pt')
    run.add_argument('--stage0-sha256', help='Expected SHA256 of the stage-0 checkpoint')
    args = parser.parse_args()
    if Path(args.out).exists():
        raise FileExistsError(args.out)
    if args.action == 'plan':
        if (args.genes is None) != (args.pathways is None):
            plan.error('Specify --genes and --pathways together')
        write_new(args.out, make_plan(args.manifest, args.survival_reference, args.reference_run,
                                      genes=args.genes, pathways=args.pathways,
                                      routed_validation_curves=args.routed_validation_curves,
                                      routed_epochs=args.routed_epochs))
    else:
        run_model(args.plan, args.plan_sha256, args.model, args.out, args.device, args.smoke,
                  stage0=args.stage0, stage0_sha256=args.stage0_sha256)
    print(json.dumps({'action': args.action, 'out': args.out}), flush=True)


if __name__ == '__main__':
    main()
