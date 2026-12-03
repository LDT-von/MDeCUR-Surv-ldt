"""Locked one-fold BLCA parity comparison; best and LAST EPOCH, never five-fold.

Uses the published legacy parity scoring unchanged, including its short metric
grid conventions. New architectures are explicitly labelled adaptations.
"""
import argparse
import csv
from dataclasses import asdict
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import platform
import re
import sys
import time

import numpy as np
import torch

from cancer_parity import (_json_float, dct_bin_edges, discretize_labels, discrete_nll,
                           discrete_survival, dct_risk, parity_metrics, DISCRETE_NLL_VERSION)
from comparison_camr_official import COX_PARTIAL_LIKELIHOOD_VERSION
from cancer_parity_bag import BudgetedPatientBag
from cancer_pathway_stream import (PathwayConfig, pathway_stream_forward, patient_batches,
                                   minimum_batch_size, validate_config, effective_weights)
from cancer_dense_model import (DensePathwaySurvival, DensePathwayConfig, DENSE_LOSS_NAMES,
                                dense_pathway_objective, dense_weights, disable_all_auxiliary,
                                require_full_auxiliary)
from cancer_rna import fit_rna_scaler, transform_rna
from cancer_stream_data import load_stream_manifest, stream_cohort_fingerprint
from comparison_routed import (ARM_DECOMPOSITION, DECOMPOSITIONS, ROUTED_FIXED_DECOMPOSITION,
                                ROUTED_FIXED_MODELS, ROUTED_MODELS, ROUTED_STAGE0, ROUTED_SETTINGS,
                                run_routed, routed_summary)
from comparison_routed_curves import write_curve_outputs
from comparison_miib import MIIB_MODEL, MIIB_SETTINGS


DEFAULT_MODEL = 'mdecur_full_dense'
MODELS = (DEFAULT_MODEL, 'mdecur_dense_aux_off', 'camr_2m', 'camr_2m_official',
          'morphid', 'morphid_no_interaction')
DENSE_MODELS = (DEFAULT_MODEL, 'mdecur_dense_aux_off')
MORPHID_MODELS = ('morphid', 'morphid_no_interaction')
CAMR_MODELS = ('camr_2m', 'camr_2m_official')
CAMR_OFFICIAL_MODELS = ('camr_2m_official',)
UNAVAILABLE = {'murrenet': 'Verified author implementation not available; no placeholder model.',
               'mohd': 'Verified author implementation and hierarchical input contract not available.'}
PROTOCOL = 'blca_fold0_full_dense_patientwise_v3'


def cohort_protocol(report, cohort):
    """Build the protocol identifier for the cohort actually being compared.

    The reference report records the split it was trained on, for example
    ``5fold/blca/fold_0 (legacy_val)``.  The cancer and the fold are taken
    from that string so the identifier cannot silently claim BLCA fold 0
    while another cohort is being run.  A reference that does not name a
    recognisable split keeps the historical BLCA identifier, which is the
    only cohort the constant was ever written for.
    """
    split = str((report.get('protocol') or {}).get('split') or '')
    match = re.search(r'5fold/([A-Za-z0-9_]+)/fold_(\d+)', split)
    if not match:
        return PROTOCOL
    cancer, fold = match.group(1), match.group(2)
    return f'{cancer}_fold{fold}_full_dense_patientwise_v3'


def cohort_identity(report, cohort):
    """Return the cancer and fold of the compared cohort, when it is known."""
    split = str((report.get('protocol') or {}).get('split') or '')
    match = re.search(r'5fold/([A-Za-z0-9_]+)/fold_(\d+)', split)
    if not match:
        return None, None
    return match.group(1), int(match.group(2))

SETTINGS = dict(fold=0, endpoint='DSS', time_unit='months', seed=3, epochs=30,
                init_seed=3,
                patient_batch_size=20, num_patches=4096, patch_chunk_size=4096,
                n_bins=4, alpha_surv=.5, lr=5e-4, weight_decay=5e-4,
                scheduler='CosineAnnealingLR(T_max=30)', rna_scale_policy='none',
                selection='maximum validation Harrell C, earliest exact tie',
                default_model=DEFAULT_MODEL,
                loss_version=DISCRETE_NLL_VERSION,
                metric_convention='legacy scoring plus separately labelled finite-edge audit',
                batching='same epoch order and merged tail for all arms; minimum B=hidden+1',
                morphid_fit_scope='training fold only; morphology bank, probes and head never see validation or test patients',
                morphid_trainable_scope='survival head only; frozen morphology and probes receive no outcome gradient',
                camr_official_arm='sigmoid bounded scalar Cox head with a continuous partial likelihood and a time-based risk set',
                camr_official_evaluation='Breslow baseline cumulative hazard fitted on the training fold, then a proportional-hazards projection onto the protocol bins',
                camr_official_risk_set='batch risk set; the partial likelihood uses only the patients inside the batch')
SOURCE_MODULES = ('comparison_fold0', 'comparison_camr', 'comparison_camr_official',
                  'cancer_parity', 'cancer_parity_bag',
                  'cancer_pathway', 'cancer_pathway_stream', 'cancer_model', 'cancer_rna',
                  'cancer_metrics', 'cancer_stream_data', 'cancer_single_view', 'cancer_stream', 'decur_losses',
                  'cancer_dense_model', 'cancer_dense_tokens', 'cancer_parity_audit',
                  'comparison_morphid', 'cancer_morphid_model', 'morphid_probe',
                  'comparison_routed', 'comparison_routed_curves', 'comparison_miib', 'dense_routed_runner', 'dense_routed_baseline',
                  'dense_routed_synergy',
                  'dense_transformer', 'dense_pairing', 'dense_cohort_routing', 'dense_three_score',
                  'dense_three_features', 'dense_three_training', 'dense_adaptive_three_features',
                  'dense_adaptive_three_training', 'parity_checkpoint_controls')


def full_config(kwargs):
    dimensions = {key: kwargs[key] for key in ('hidden', 'common', 'local_dim', 'local_common',
                                              'interaction_strength', 'match_temperature')}
    cfg = DensePathwayConfig(**dimensions, epochs=30, patience=31, lr=5e-4, weight_decay=5e-4,
                             seed=3, rna_scale_policy='none')
    require_full_auxiliary(cfg)
    return cfg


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


def sources():
    return {name: digest(importlib.import_module(name).__file__) for name in SOURCE_MODULES}


def read_reference(path, cohort):
    values = {}
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        for row in csv.DictReader(handle):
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


def load_inputs(manifest, survival_reference, reference_run):
    with Path(manifest).open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle))
    if any(r['split'].strip().lower() not in ('train', 'val') for r in rows):
        raise ValueError('Expected explicit train/val-only manifest; test rejected BEFORE input I/O')
    report_path = Path(reference_run)/'report.json'
    ckpt_path = Path(reference_run)/'checkpoint.pt'
    report = json.loads(report_path.read_text(encoding='utf-8'))
    if (report.get('endpoint') != 'DSS' or report.get('time_unit') != 'months'
            or report.get('n_bins') != 4 or report.get('alpha_surv') != .5
            or report.get('num_patches') != 4096 or report['config']['seed'] != 3
            or report['config']['epochs'] != 30 or len(report['history']) != 30
            or any(report['effective_loss_weights'].values())
            or report['config']['rna_scale_policy'] != 'none'):
        raise ValueError('Reference must be the completed 30-epoch seed3 DSS parity aux-off run')
    if report['manifest_sha256'] != digest(manifest):
        raise ValueError('Manifest differs from completed reference run')
    rna_files = sorted({str((Path(manifest).resolve().parent/r['rna_npy']).resolve()) for r in rows})
    file_hashes = {str(Path(p).resolve()): digest(p) for p in
                   [manifest, survival_reference, report_path, ckpt_path]+rna_files}
    cohort = load_stream_manifest(manifest, 'single_view', include_test=False)
    try:
        fingerprint = stream_cohort_fingerprint(cohort, 'single_view')
        if fingerprint != report['cohort_input_sha256']:
            raise ValueError('Patient inputs differ from completed parity reference')
        for split, data in cohort.items():
            if (len(data['ids']) != report['patients'][split]
                    or int(data['event'].sum()) != report['events'][split]):
                raise ValueError('Patient/event counts differ from parity reference')
        reference = read_reference(survival_reference, cohort)
        edges = dct_bin_edges(*reference['train'], 4)
        if [_json_float(x) for x in edges] != report['bin_edges']:
            raise ValueError('Train-fitted bin edges differ from parity reference')
        return cohort, reference, edges, report, file_hashes
    except BaseException:
        close(cohort)
        raise


def close(cohort):
    for data in cohort.values():
        for bag in data['bags']:
            if hasattr(bag, 'close'):
                bag.close()


def input_metadata(cohort, reference, edges, report, file_hashes):
    return {'file_sha256': file_hashes, 'cohort_input_sha256': report['cohort_input_sha256'],
            'bin_edges': [_json_float(x) for x in edges],
            'patients': {s: len(d['ids']) for s, d in cohort.items()},
            'events': {s: int(d['event'].sum()) for s, d in cohort.items()},
            'order_sha256': {s: json_hash(d['ids']) for s, d in cohort.items()},
            'double_labels_sha256': {s: json_hash([t.tolist(), e.tolist()]) for s, (t, e) in reference.items()},
            'path_dim': cohort['train']['bags'][0].feature_dim, 'rna_dim': cohort['train']['rna'].shape[1],
            'native_model_kwargs': report['model_kwargs'],
            'reference_role': 'Legacy run supplies input identity only; weights and scores are not reused.',
            'prior_sealed_patient_overlap': 'Not established by manifest without historical ID intersection; do not infer sealed status.'}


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


def make_plan(manifest, survival_reference, reference_run, *, routed_validation_curves=False,
              init_seed=None, epochs=None, decomposition='adaptive'):
    cohort, reference, edges, report, file_hashes = load_inputs(manifest, survival_reference, reference_run)
    try:
        cancer, fold = cohort_identity(report, cohort)
        settings = {**SETTINGS, 'fold': fold if fold is not None else SETTINGS['fold']}
        if init_seed is not None:
            # The initialization seed is a separate, recorded quantity.  The
            # protocol seed stays fixed, so the donor reservation, the batch
            # order and the patch sampling are unchanged and only the random
            # initialization of the model differs.  That is what makes two
            # runs with different initialization seeds comparable.
            settings['init_seed'] = int(init_seed)
        if epochs is not None:
            # The supervised epoch budget belongs to the plan, not to the
            # runner, because the runner refuses to override it.  The self
            # supervised budget is separate and stays in MIIB_SETTINGS.
            if type(epochs) is not int or epochs < 1:
                raise ValueError('The epoch budget must be a positive integer')
            settings['epochs'] = int(epochs)
        if decomposition not in DECOMPOSITIONS:
            raise ValueError(f'Unknown decomposition policy: {decomposition}')
        routed_settings = {**ROUTED_SETTINGS, 'decomposition': decomposition}
        return {'protocol': cohort_protocol(report, cohort),
                'cohort': {'cancer': cancer, 'fold': fold,
                           'reference_split': str((report.get('protocol') or {}).get('split') or '')},
                'settings': settings,
                'available_models': list(MODELS),
                'routed_settings': routed_settings,
                'routed_validation_curves': routed_validation_curves,
                'routed_models': ([*ROUTED_MODELS, MIIB_MODEL] if decomposition == 'adaptive'
                                  else [ROUTED_FIXED_DECOMPOSITION, MIIB_MODEL]),
                'miib_settings': MIIB_SETTINGS,
                'full_model_config': asdict(full_config(report['model_kwargs'])),
                'unavailable_models': UNAVAILABLE, 'inputs': input_metadata(cohort, reference, edges, report, file_hashes),
                'source_sha256': sources(),
                'hash_seed_state': hash_seed_state(),
                'versions': {'python': platform.python_version(), 'torch': str(torch.__version__),
                             'numpy': np.__version__, 'sksurv': importlib.import_module('sksurv').__version__},
                'scope': 'one supplied legacy fold0 only; best/last EPOCH, not an independent test',
                'reference_run': str(Path(reference_run).resolve()),
                'manifest': str(Path(manifest).resolve()),
                'survival_reference': str(Path(survival_reference).resolve())}
    finally:
        close(cohort)


def materialize(bags, indices, device):
    result = []
    for i in indices:
        bag = bags[i]
        arrays = [bag.read_block(block, ('features_reference',))[0] for block in bag.blocks(4096)]
        patches = torch.cat(arrays)
        if patches.shape != (4096, bag.feature_dim):
            raise ValueError('Expected complete 4096-row budget including explicit zero padding')
        result.append(patches.to(device))
    return result


def clone_state(model):
    """Clone a state dict, keeping only tensor entries.

    Some models carry non-tensor extras in their state dict, so the generic
    tensor-only clone used by the other arms would fail on them.
    """
    result = {}
    for name, value in model.state_dict().items():
        result[name] = value.detach().cpu().clone() if isinstance(value, torch.Tensor) else value
    return result


def forward(model_id, model, bags, rna, indices, device):
    if model_id in DENSE_MODELS:
        output = pathway_stream_forward(model, [bags[i] for i in indices], rna.to(device),
                                        chunk_size=4096, view_source='feature_noise', checkpoint_chunks=True)
        return {'logits': output['log_rates']}
    if model_id in MORPHID_MODELS:
        # MorphID reads the streaming bag directly and keeps its frozen
        # components on CPU, so the RNA is passed without a device move.
        output = model.predict([bags[i] for i in indices], rna, _patient_ids(bags, indices))
        return {'logits': output['logits'].detach().cpu()}
    return model(materialize(bags, indices, device), rna.to(device))


def _patient_ids(bags, indices):
    """Identity of the selected bags, used to refuse reused fitting patients."""
    return [str(getattr(bags[i], 'patient_id', i)) for i in indices]


def camr_official_logits(model, bags, normalized, indices, device, edges,
                         baseline_holder):
    """Discrete hazard logits for the CAMR official arm.

    The arm emits one bounded Cox risk per patient.  The shared metric code
    needs a ``[patients, bins]`` survival matrix, so the risk is projected
    through a proportional-hazards construction whose baseline is fitted on
    the **training fold** only.

    The baseline needs training-fold risks, which are computed once per epoch
    from the training bags and cached in ``baseline_holder``.  The cache is
    rebuilt whenever the model changes, so it can never serve a stale risk.
    """
    from comparison_camr_official import cox_discrete_logits
    with torch.no_grad():
        output = model(materialize(bags, indices, device), normalized[indices].to(device))
        risk = output['risk'].detach().cpu()
    baseline = baseline_holder.get('levels')
    if baseline is None:
        raise RuntimeError('The CAMR official baseline has not been fitted for this epoch')
    return cox_discrete_logits(risk, baseline)


def camr_official_baseline(model, train_bags, train_normalized, reference, edges, device,
                           chunk_size=SETTINGS['patient_batch_size']):
    """Fit the Breslow baseline cumulative hazard on the training fold.

    The training-fold risks are recomputed from the current model, so the
    baseline always matches the weights that produced it.  Only training-fold
    outcomes enter the estimator.

    The risks are collected in patient chunks of the protocol batch size, so
    the full training fold is never materialised on the device at once.
    """
    from comparison_camr_official import fit_brewslow_baseline
    model.eval()
    risks = []
    with torch.no_grad():
        for start in range(0, len(train_bags), chunk_size):
            indices = list(range(start, min(start+chunk_size, len(train_bags))))
            output = model(materialize(train_bags, indices, device),
                           train_normalized[indices].to(device))
            risks.append(output['risk'].detach().cpu().numpy().astype(np.float64))
    risk = np.concatenate(risks) if risks else np.zeros(0, dtype=np.float64)
    time, event = reference['train']
    # The four protocol columns are the three finite internal bin edges plus
    # the largest observed training time, which anchors the open-ended last
    # bin.  Every time is strictly increasing by construction.
    column_times = np.array([float(edges[1]), float(edges[2]), float(edges[3]),
                              float(np.max(time))], dtype=np.float64)
    if not np.all(np.diff(column_times) > 0):
        raise ValueError('The CAMR official column times must be strictly increasing')
    return fit_brewslow_baseline(time, event, risk, column_times)


def evaluate(model_id, model, data, bags, normalized, labels, reference, edges, device,
             baseline_holder=None):
    model.eval()
    logits = []
    with torch.no_grad():
        for i in range(len(bags)):
            if model_id in CAMR_OFFICIAL_MODELS:
                logits.append(camr_official_logits(model, bags, normalized, [i], device,
                                                   edges, baseline_holder))
            else:
                output = forward(model_id, model, bags, normalized[i:i+1], [i], device)
                logits.append(output['logits'].detach().cpu())
    logits = torch.cat(logits)
    return evaluate_logits(logits, labels, reference, edges)


def evaluate_logits(logits, labels, reference, edges):
    survival = discrete_survival(logits).numpy()
    result = parity_metrics(*reference['train'], *reference['val'], survival, edges)
    from cancer_parity_audit import audit_parity_metrics
    result['finite_edge_audit'] = audit_parity_metrics(*reference['train'], *reference['val'], survival, edges)
    result['validation_nll'] = float(discrete_nll(logits, labels, torch.tensor(1-reference['val'][1]), alpha=.5))
    if result['c_index'] is None:
        raise ValueError('No defined validation Harrell C; keep errors, do not select a substitute metric')
    return result, survival


def save_predictions(path, ids, survival):
    with Path(path).open('x', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(['patient_id', 'risk']+[f'survival_bin_{k}' for k in range(4)])
        writer.writerows([p, float(r), *map(float, s)] for p, r, s in zip(ids, dct_risk(survival), survival))


def _plan_decomposition(plan_path):
    """Read the decomposition policy from a plan without trusting its contents."""
    try:
        plan = json.loads(Path(plan_path).read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return None
    return (plan.get('routed_settings') or {}).get('decomposition', 'adaptive')


def run_model(plan_path, plan_sha256, model_id, out, device='cpu', smoke=False, epochs=None, *,
              stage0=None, stage0_sha256=None):
    routed = model_id in ROUTED_MODELS + ROUTED_FIXED_MODELS + (ROUTED_STAGE0, MIIB_MODEL)
    if model_id not in MODELS and not routed:
        raise ValueError(UNAVAILABLE.get(model_id, 'Unknown model; no implicit substitute'))
    # The decomposition policy is a plan property and the arm name fixes it.
    # The check runs before the stage-0 requirement, so a mismatched plan is
    # reported as a policy mismatch rather than as a missing checkpoint.
    expected_decomposition = ARM_DECOMPOSITION.get(model_id)
    if expected_decomposition is not None:
        plan_decomposition = _plan_decomposition(plan_path)
        if plan_decomposition != expected_decomposition:
            raise ValueError(f'The plan decomposition {plan_decomposition!r} does not '
                             f'match the arm {model_id!r}, which requires {expected_decomposition!r}')
    if model_id in ROUTED_MODELS + ROUTED_FIXED_MODELS:
        if not (stage0 and stage0_sha256):
            raise ValueError('A routed arm requires --stage0 and --stage0-sha256')
    elif stage0 is not None or stage0_sha256 is not None:
        raise ValueError('Only routed arms accept a shared stage-0 checkpoint')
    if routed and epochs is not None:
        raise ValueError('Routed epochs are fixed by the plan; use --smoke for one-epoch checks')
    destination = Path(out)
    if destination.exists():
        raise FileExistsError(destination)
    if digest(plan_path) != plan_sha256:
        raise ValueError('Plan SHA mismatch')
    plan = json.loads(Path(plan_path).read_text(encoding='utf-8'))
    # Rebuild and compare ALL inputs, code, settings and RNG signature before training.
    curve_mode = plan.get('routed_validation_curves', False)
    if curve_mode and not routed:
        raise ValueError('The validation-curve plan accepts stage-0, the four routed arms and independent MIIB')
    actual = make_plan(plan['manifest'], plan['survival_reference'], plan['reference_run'],
                       routed_validation_curves=curve_mode,
                       init_seed=plan['settings'].get('init_seed'),
                       epochs=plan['settings'].get('epochs'),
                       decomposition=plan['routed_settings'].get('decomposition', 'adaptive'))
    if actual != plan:
        raise ValueError('Plan no longer matches inputs/source/runtime/sampling settings')
    cohort, reference, edges, original_report, hashes = load_inputs(
        plan['manifest'], plan['survival_reference'], plan['reference_run'])
    started = time.perf_counter()
    try:
        if input_metadata(cohort, reference, edges, original_report, hashes) != plan['inputs']:
            raise ValueError('Inputs changed between plan verification and training load')
        destination.mkdir(parents=True, exist_ok=False)  # Atomically reserve this run, including failures.
        device = torch.device(device)
        if device.type == 'cuda':
            torch.zeros(1, device=device)
            torch.cuda.synchronize(device)
        # The initialization seed is recorded in the plan and is the only
        # quantity that differs between two runs that are meant to differ in
        # their initialization.  The protocol seed stays fixed.
        torch.manual_seed(plan['settings'].get('init_seed', SETTINGS['init_seed']))
        # warn_only=False is required, not optional: with warn_only=True PyTorch
        # keeps the non deterministic Flash Attention backward kernel
        # (flash_bwd_dq_dk_dv_loop_seqk_parallel_kernel), whose reduction order
        # follows the thread schedule. The forward output and the loss stay bit
        # identical while the attention gradient diverges by ~1e-6, which over
        # the training budget moves the validation concordance by ~0.11.
        # See MIIB_ATTENTION_NONDETERMINISM_20261201.md.
        torch.use_deterministic_algorithms(True, warn_only=False)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        runtime = {'device': str(device), 'cuda_name': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
                   'cublas_workspace_config': os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
                   'deterministic_algorithms': 'strict', 'tf32': False}
        bags = {s: [BudgetedPatientBag(b, SETTINGS['num_patches'],
                                      'train' if s == 'train' else 'eval', SETTINGS['seed'])
                    for b in d['bags']] for s, d in cohort.items()}
        labels = {s: torch.from_numpy(discretize_labels(t, edges)) for s, (t, _) in reference.items()}
        cfg = full_config(original_report['model_kwargs'])
        minimum = validate_config(cfg, 'feature_noise', SETTINGS['patient_batch_size'], SETTINGS['patch_chunk_size'])
        if routed:
            def check_inputs():
                verify_run_inputs(cohort, plan, plan_path, plan_sha256)

            return run_routed(plan, plan_sha256, model_id, destination, device, runtime, smoke,
                              stage0, stage0_sha256, cohort, bags, labels, reference, edges, minimum,
                              check_inputs)
        scaler = fit_rna_scaler(cohort['train']['rna'], 'none')
        normalized = {s: transform_rna(d['rna'], scaler) for s, d in cohort.items()}
        # A common schedule, including tail merging, is used even for aux-off/CAMR.
        patient_batches(torch.arange(len(bags['train'])), SETTINGS['patient_batch_size'], minimum)
        if model_id in DENSE_MODELS:
            model = DensePathwaySurvival(**original_report['model_kwargs']).to(device)
            if model_id == 'mdecur_dense_aux_off':
                cfg = disable_all_auxiliary(cfg)
            else:
                require_full_auxiliary(cfg)
            metadata = {**model.adaptation_metadata(),
                        'auxiliary_weights': {**effective_weights(cfg), **dense_weights(cfg, 5)},
                        'auxiliary_config': asdict(cfg),
                        'ablation': model_id == 'mdecur_dense_aux_off'}
            main_parameters = list(model.parameters())
            d_optimizer = None
        elif model_id in MORPHID_MODELS:
            from comparison_morphid import MorphIDArm
            model = MorphIDArm(plan['inputs']['path_dim'], plan['inputs']['rna_dim'], bins=4,
                               interaction=(model_id == 'morphid'))
            # The frozen fit sees the training fold only.  It is done before
            # any outcome is used, so no validation or test patient can enter
            # the morphology bank, the probe folds or the head.
            model.fit_frozen(bags['train'], normalized['train'], cohort['train']['ids'])
            metadata = {**model.adaptation_metadata(),
                        'arm': model_id,
                        'frozen_fit_scope': 'training fold only',
                        'cluster_count_selected_with_outcomes': False}
            main_parameters = model.head_parameters()
            d_optimizer = None
        else:
            if model_id in CAMR_OFFICIAL_MODELS:
                from comparison_camr_official import CAMR2MOfficial
                model = CAMR2MOfficial(plan['inputs']['path_dim'], plan['inputs']['rna_dim'],
                                       bins=4).to(device)
            else:
                from comparison_camr import CAMR2M
                model = CAMR2M(plan['inputs']['path_dim'], plan['inputs']['rna_dim'], bins=4).to(device)
            metadata = model.adaptation_metadata()
            main_parameters = list(model.main_parameters())
            d_optimizer = torch.optim.AdamW(model.discriminator_parameters(), lr=5e-4, weight_decay=5e-4)
        optimizer = torch.optim.AdamW(main_parameters, lr=5e-4, weight_decay=5e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)
        d_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(d_optimizer, T_max=30) if d_optimizer else None
        generator = torch.Generator().manual_seed(3)
        history, best, best_survival, best_metrics, best_epoch = [], None, None, None, None
        sample_hash = hashlib.sha256()
        schedule_hash = hashlib.sha256()
        total_optimizer_steps = total_discriminator_steps = 0
        count_epochs = 1 if smoke else int(epochs or SETTINGS['epochs'])
        for epoch in range(1, count_epochs+1):
            model.train()
            for bag in bags['train']:
                bag.resample(3000+epoch)
                sample_hash.update(json_hash(bag._rows).encode())
            order = torch.randperm(len(bags['train']), generator=generator)
            batches = patient_batches(order, SETTINGS['patient_batch_size'], minimum)
            schedule_hash.update(json_hash([epoch, [b.tolist() for b in batches]]).encode())
            losses, n, batch_stats, gradient_records = {}, 0, [], []
            epoch_optimizer_steps = epoch_discriminator_steps = 0
            for number, selected in enumerate(batches):
                indices = selected.tolist()
                if model_id in DENSE_MODELS:
                    batch = {'bags': [bags['train'][i] for i in indices],
                             'rna': normalized['train'][selected].to(device),
                             'time': cohort['train']['time'][selected].to(device),
                             'event': cohort['train']['event'][selected].to(device),
                             'rna_mask': scaler['rna_mask'], 'label': labels['train'][selected].to(device),
                             'censorship': torch.tensor(1-reference['train'][1][indices], device=device)}
                    def likelihood(logits, current):
                        return discrete_nll(logits, current['label'], current['censorship'], alpha=.5)
                    loss, stats, components = dense_pathway_objective(
                        model, batch, cfg, 4096, 3_000_000+epoch*1000+number, epoch,
                        survival_loss=likelihood, return_components=True)
                    batch_stats.append(stats)
                    if model_id == DEFAULT_MODEL:
                        required = set(effective_weights(cfg)) | set(DENSE_LOSS_NAMES)
                        if stats['common_skipped'] or not required.issubset(components):
                            raise FloatingPointError('Full-model auxiliary missing/skipped; refuse silent disabling')
                elif model_id in MORPHID_MODELS:
                    # The head consumes cached patient-level out-of-fold
                    # features.  The batch composition and the optimizer step
                    # count stay identical to the other arms so that the
                    # summary's schedule and step guards compare like with like.
                    # The frozen components are float64 CPU buffers by design,
                    # so the labels stay on the CPU with them.
                    logits, _ = model.head_logits(indices)
                    survival_loss = discrete_nll(logits, labels['train'][selected],
                                                 torch.tensor(1-reference['train'][1][indices]), alpha=.5)
                    components = {'survival': survival_loss}
                    loss = survival_loss
                else:
                    output = forward(model_id, model, bags['train'], normalized['train'][selected], indices, device)
                    if model_id in CAMR_OFFICIAL_MODELS:
                        # The official arm is trained with the upstream survival
                        # contract: a continuous Cox partial likelihood with a
                        # time-based risk set.  The batch risk set is a stated
                        # limitation, not a silent choice.
                        from comparison_camr_official import cox_partial_likelihood
                        batch_time = torch.as_tensor(reference['train'][0][indices],
                                                     dtype=torch.float32, device=device)
                        batch_event = torch.as_tensor(reference['train'][1][indices],
                                                      dtype=torch.float32, device=device)
                        survival_loss = cox_partial_likelihood(output['risk'], batch_time, batch_event)
                    else:
                        survival_loss = discrete_nll(output['logits'], labels['train'][selected].to(device),
                                                     torch.tensor(1-reference['train'][1][indices], device=device), alpha=.5)
                    components = {'survival': survival_loss}
                    loss = survival_loss
                if d_optimizer:
                    d_optimizer.zero_grad(set_to_none=True)
                    d_loss = model.discriminator_loss(output)
                    if not torch.isfinite(d_loss):
                        raise FloatingPointError('Nonfinite discriminator objective')
                    d_loss.backward()  # Encoders detached inside the discriminator loss.
                    if any(p.grad is not None and not torch.isfinite(p.grad).all()
                           for p in model.discriminator_parameters()):
                        raise FloatingPointError('Nonfinite discriminator gradient')
                    d_optimizer.step()
                    epoch_discriminator_steps += 1
                    d_optimizer.zero_grad(set_to_none=True)
                    auxiliary = model.auxiliary_losses(output)
                    components.update(auxiliary)
                    loss = survival_loss+.6*auxiliary['adversarial']+.8*auxiliary['reconstruction']+.05*auxiliary['orthogonality']
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite training objective')
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in main_parameters):
                    raise FloatingPointError('Nonfinite parameter gradient')
                if model_id in DENSE_MODELS:
                    gradient_records.append({name: math.sqrt(sum(float(p.grad.detach().double().square().sum())
                        for p in module.parameters() if p.grad is not None)) for name, module in
                        (('local_path_projector', model.local_path_projector),
                         ('local_rna_projector', model.local_rna_projector),
                         ('decomposition_head', model.decomposition_head),
                         ('token_cooperation', model.token_cooperation))})
                optimizer.step()
                epoch_optimizer_steps += 1
                for name, value in components.items():
                    losses[name] = losses.get(name, 0.)+len(indices)*float(value.detach())
                n += len(indices)
            total_optimizer_steps += epoch_optimizer_steps
            total_discriminator_steps += epoch_discriminator_steps
            scheduler.step()
            if d_scheduler:
                d_scheduler.step()
            baseline_holder = None
            if model_id in CAMR_OFFICIAL_MODELS:
                # The Breslow baseline is refitted from the current weights on
                # the training fold, so the evaluation projection can never
                # serve a stale risk.
                model.eval()
                levels = camr_official_baseline(model, bags['train'], normalized['train'],
                                                reference, edges, device)
                baseline_holder = {'levels': levels}
            metrics, survival = evaluate(model_id, model, cohort['val'], bags['val'], normalized['val'],
                                          labels['val'], reference, edges, device, baseline_holder)
            history.append({'epoch': epoch, 'train_terms': {k: v/n for k, v in losses.items()},
                            'patient_batches': [len(x) for x in batches],
                            'patient_order_sha256': json_hash(order.tolist()),
                            'optimizer_steps': epoch_optimizer_steps,
                            'discriminator_optimizer_steps': epoch_discriminator_steps,
                            'auxiliary_batches': batch_stats, 'gradient_norms': gradient_records,
                            'learning_rate_after_step': scheduler.get_last_lr()[0], **metrics})
            print(json.dumps({'model': model_id, **history[-1]}, allow_nan=False), flush=True)
            if best_metrics is None or metrics['c_index'] > best_metrics['c_index']:
                best = clone_state(model)
                best_metrics, best_survival, best_epoch = metrics, survival.copy(), epoch
        last_state = clone_state(model)
        if model_id in MORPHID_MODELS:
            # The frozen morphology and probes must be byte-identical to the
            # state that was fitted before any outcome was used.
            model.check_frozen_unchanged()
            metadata = {**metadata, 'probe_diagnostics': model.probe_diagnostics(),
                        'frozen_state_unchanged_after_training': True}
        verify_run_inputs(cohort, plan, plan_path, plan_sha256)
        common = {'model_id': model_id, 'metadata': metadata, 'plan_sha256': plan_sha256,
                  'loss_version': DISCRETE_NLL_VERSION,
                  'training_loss_version': (COX_PARTIAL_LIKELIHOOD_VERSION
                                            if model_id in CAMR_OFFICIAL_MODELS
                                            else DISCRETE_NLL_VERSION),
                  'runtime': runtime,
                  'settings': plan['settings'], 'bin_edges': plan['inputs']['bin_edges'],
                  'native_model_kwargs': original_report['model_kwargs']
                  if model_id not in CAMR_MODELS + MORPHID_MODELS else None,
                  'rna_dim': plan['inputs']['rna_dim'], 'path_dim': plan['inputs']['path_dim']}
        for label, state, epoch in (('best', best, best_epoch), ('last', last_state, count_epochs)):
            torch.save({**common, 'model_state': state, 'epoch': epoch}, destination/f'checkpoint_{label}.pt')
        save_predictions(destination/'val_predictions_best.csv', cohort['val']['ids'], best_survival)
        save_predictions(destination/'val_predictions_last.csv', cohort['val']['ids'], survival)
        result = {**common, 'protocol': plan['protocol'],
                  'cohort': plan.get('cohort'),
                  'smoke_only': smoke, 'test_evaluated': False,
                  'patients': plan['inputs']['patients'], 'events': plan['inputs']['events'],
                  'source_sha256': plan['source_sha256'], 'epochs_completed': count_epochs,
                  'training_sampling_sha256': sample_hash.hexdigest(), 'best_epoch': best_epoch,
                  'training_schedule_sha256': schedule_hash.hexdigest(),
                  'optimizer_steps': total_optimizer_steps,
                  'discriminator_optimizer_steps': total_discriminator_steps,
                  'last_epoch': count_epochs, 'best_validation': best_metrics, 'last_validation': metrics,
                  'parameters': sum(p.numel() for p in model.parameters()), 'history': history,
                  'wall_seconds': time.perf_counter()-started,
                  'limits': ['Legacy validation selects epoch; no independent test or claimed significance.',
                             'Best and last refer to epochs of ONE fold, not additional folds.',
                             'Legacy metric-column/time mapping is intentionally preserved; IAUC scope must be labelled.',
                             'Adapted methods are not original-paper result reproductions.']}
        write_new(destination/'report.json', result)
        return result
    finally:
        close(cohort)


def verify_run_inputs(cohort, plan, plan_path, plan_sha256):
    for data in cohort.values():
        for bag in data['bags']:
            bag.assert_unchanged()
    if (any(digest(p) != h for p, h in plan['inputs']['file_sha256'].items())
            or sources() != plan['source_sha256'] or digest(plan_path) != plan_sha256):
        raise RuntimeError('Input, code or plan changed during run; refuse to publish comparison output')


def summarize(run_dirs, out):
    records = [json.loads((Path(d)/'report.json').read_text(encoding='utf-8')) for d in run_dirs]
    if not records or len({r['plan_sha256'] for r in records}) != 1:
        raise ValueError('Every compared model must use exactly the same input/protocol plan')
    # Every arm of one fold shares a single plan, so the protocol identifier
    # is taken from the records themselves and must be identical across them.
    # A fixed constant would reject any cohort other than the historical BLCA
    # fold 0, but a merely self-consistent identifier would also accept a
    # damaged or invented one, so the value is checked against the set of
    # identifiers this protocol layer can legitimately produce.
    protocols = {r.get('protocol') for r in records}
    if len(protocols) != 1:
        raise ValueError('Every compared model must use exactly the same protocol identifier')
    protocol = protocols.pop()
    if not isinstance(protocol, str) or not re.fullmatch(
            r'[a-z0-9]+_fold\d+_full_dense_patientwise_v3', protocol):
        raise ValueError('Refuse missing or different protocol/loss versions; current patientwise V3 reports required')
    if any(r.get('loss_version') != DISCRETE_NLL_VERSION
           or not isinstance(r.get('settings'), dict)
           or r['settings'].get('loss_version') != DISCRETE_NLL_VERSION for r in records):
        raise ValueError('Refuse missing or different protocol/loss versions; current patientwise V3 reports required')
    if any(r['model_id'] in ROUTED_MODELS + ROUTED_FIXED_MODELS + (MIIB_MODEL,) for r in records):
        # The routed arms take their epoch budget from the plan, so the
        # summary reads it back from the reports instead of assuming the
        # default.  All records must agree, otherwise they are not one fold.
        budgets = {r.get('epochs_completed') for r in records}
        if len(budgets) != 1 or not isinstance(budgets.pop(), int):
            raise ValueError('Every compared routed arm must report the same epoch budget')
        result = routed_summary(records, records[0]['epochs_completed'])
        if 'epoch_validation' in result:
            if Path(out).exists():
                raise FileExistsError(out)
            write_curve_outputs(out, result['epoch_validation'])
        write_new(out, result)
        return result
    if (any(r['smoke_only'] or r['epochs_completed'] != 30 or r['test_evaluated'] for r in records)
            or any(r['model_id'] not in MODELS or r['last_epoch'] != 30
                   or not 1 <= r['best_epoch'] <= 30 for r in records)
            or len({r['model_id'] for r in records}) != len(records)
            or len({r['training_sampling_sha256'] for r in records}) != 1
            or any(not r.get('training_schedule_sha256') for r in records)
            or len({r['training_schedule_sha256'] for r in records}) != 1
            or any(type(r.get('optimizer_steps')) is not int or r['optimizer_steps'] < 1 for r in records)
            or len({r['optimizer_steps'] for r in records}) != 1
            or len({json_hash(r.get('runtime')) for r in records}) != 1):
        raise ValueError('Refuse incomplete/smoke/test/duplicate/different-sampling runs')
    rows = []
    for record in records:
        for mode in ('best', 'last'):
            m = record[f'{mode}_validation']
            rows.append({'model': record['model_id'], 'selection': mode,
                         'epoch': record[f'{mode}_epoch'], 'Harrell_C': m['c_index'],
                         'IPCW_C': m['c_index_ipcw'], 'NLL': m['validation_nll'],
                         'Brier': m['brier'], 'IBS_legacy_grid': m['ibs'],
                         'AUC_legacy_times': m['iauc'], 'metric_times': m['metric_times'], 'errors': m['errors'],
                         'training_loss_version': record.get('training_loss_version'),
                         'finite_edge_audit': m.get('finite_edge_audit')})
    result = {'protocol': records[0].get('protocol'), 'cohort': records[0].get('cohort'),
              'plan_sha256': records[0]['plan_sha256'], 'rows': rows,
              'main_method_present': any(r['model_id'] == DEFAULT_MODEL for r in records),
              'Harrell_C_rankings': {mode: [r['model'] for r in sorted(
                  [x for x in rows if x['selection'] == mode], key=lambda x: -x['Harrell_C'])]
                  for mode in ('best', 'last')},
              'unavailable_models': UNAVAILABLE,
              'metric_directions': {'Harrell_C': 'higher', 'IPCW_C': 'higher', 'AUC_legacy_times': 'higher',
                                    'NLL': 'lower', 'Brier': 'lower', 'IBS_legacy_grid': 'lower'},
              'training_loss_versions': {r['model_id']: r.get('training_loss_version') for r in records},
              'arm_comparability_note': (
                  'Every arm shares the plan, the patch sampling, the batch schedule, the '
                  'optimizer step count and the evaluation code. The arms do NOT share a '
                  'training objective: camr_2m_official is trained with a continuous Cox '
                  'partial likelihood, every other arm with the patientwise discrete NLL. '
                  'Its reported NLL/Brier/IBS come from a Breslow proportional-hazards '
                  'projection of the Cox risk onto the protocol bins, so those columns are '
                  'comparable as calibration of each model under the shared metric, not as '
                  'the value of each training objective.'),
              'limits': 'Point estimates on one validation-selected fold, no significance or overall superiority claim.'}
    write_new(out, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    p = sub.add_parser('plan')
    p.add_argument('--manifest', required=True)
    p.add_argument('--survival-reference', required=True)
    p.add_argument('--reference-run', required=True)
    p.add_argument('--routed-validation-curves', action='store_true',
                   help='Validate all five comparison arms after each supervised training epoch')
    p.add_argument('--init-seed', type=int, default=None,
                   help='Random initialization seed recorded in the plan; the protocol seed '
                        'and therefore the cohort, the batch order and the patch sampling '
                        'stay fixed. Defaults to the protocol seed.')
    p.add_argument('--epochs', type=int, default=None,
                   help='Supervised epoch budget recorded in the plan. The runner refuses to '
                        'override it, so the budget is locked here and travels with the plan.')
    p.add_argument('--decomposition', choices=DECOMPOSITIONS, default='adaptive',
                   help='Common/private decomposition policy recorded in the plan. "adaptive" '
                        'lets the partition weights and the donor gate choose the split per '
                        'patient, "fixed" assigns the first local_common coordinates to the '
                        'common part for every patient and never consults the donor bank.')
    p.add_argument('--out', required=True)
    p = sub.add_parser('run')
    p.add_argument('--plan', required=True)
    p.add_argument('--plan-sha256', required=True)
    p.add_argument('--model', choices=MODELS+ROUTED_MODELS+ROUTED_FIXED_MODELS+(ROUTED_STAGE0, MIIB_MODEL)+tuple(UNAVAILABLE), default=DEFAULT_MODEL,
                   help='Full auxiliary+dense model by default; aux-off names are explicit ablations')
    p.add_argument('--out', required=True)
    p.add_argument('--device', default='cpu')
    p.add_argument('--smoke', action='store_true', help='One-epoch engineering check; excluded from comparison')
    p.add_argument('--epochs', type=int, default=None,
                   help='Override the protocol epoch count; the summary refuses runs that differ')
    p.add_argument('--stage0', help='Shared routed_stage0 checkpoint.pt')
    p.add_argument('--stage0-sha256', help='Expected SHA256 of that stage-0 file')
    p = sub.add_parser('summary')
    p.add_argument('--runs', nargs='+', required=True)
    p.add_argument('--out', required=True)
    a = parser.parse_args()
    if Path(a.out).exists():
        raise FileExistsError(a.out)
    if a.action == 'plan':
        write_new(a.out, make_plan(a.manifest, a.survival_reference, a.reference_run,
                                   routed_validation_curves=a.routed_validation_curves,
                                   init_seed=a.init_seed,
                                   epochs=a.epochs,
                                   decomposition=a.decomposition))
    elif a.action == 'run':
        run_model(a.plan, a.plan_sha256, a.model, a.out, a.device, a.smoke, a.epochs,
                  stage0=a.stage0, stage0_sha256=a.stage0_sha256)
    else:
        summarize(a.runs, a.out)
    print(json.dumps({'action': a.action, 'out': a.out}), flush=True)


if __name__ == '__main__':
    main()
