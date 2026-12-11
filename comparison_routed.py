"""Warmup and continuation for DAMI-Surv."""
import csv
import hashlib
import io
import json
from pathlib import Path
import time

import torch

from cancer_parity import dct_risk, discrete_nll, discrete_survival, parity_metrics
from cancer_parity_audit import audit_parity_metrics
from cancer_parity_bag import BudgetedPatientBag, patient_batches
from cancer_rna import fit_rna_scaler, transform_rna
from dense_routed_baseline import DAMI_SURV_NAME, ROUTED_LOSS_WEIGHTS, DAMISurv, baseline_objective
from dense_routed_runner import _encode, _state_digest, replay_routed, reserve_routed_reference


ROUTED_STAGE0 = 'routed_stage0'
ROUTED_ARM = 'routed_ru_aux'
INPUT_CONTROL_VERSION = 'parity_input_zero_v1'
ROUTED_SETTINGS = dict(ru_epochs=100, donors=8, hidden=16, path_views='feature_noise',
                       ru_auxiliary_weights=dict(ROUTED_LOSS_WEIGHTS),
                       selection='prespecified_last',
                       continuation_aux_view_seed='seed * 1000 + ru_warmup_epochs + epoch',
                       scheduler='none; fresh constant-rate AdamW for each training stage',
                       continuation_patch_policy='fixed evenly spaced evaluation rows')
PATH_VIEW_NOTE = 'The two augmented views perturb encoded UNI patch features.'
RU_OBJECTIVE_NOTE = 'Warmup and continuation both use patientwise NLL plus eight auxiliary losses.'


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
    serialized = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
    with Path(path).open('x', encoding='utf-8') as handle:
        handle.write(serialized + '\n')


def evaluate_logits(logits, labels, reference, edges):
    survival = discrete_survival(logits).numpy()
    result = parity_metrics(*reference['train'], *reference['val'], survival, edges)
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


def fit_baseline(model, rows_for_epoch, train, settings, likelihood, *, warmup=False,
                 epoch_offset=0, after_epoch=None):
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings['lr'],
                                  weight_decay=settings['weight_decay'])
    model.train()
    device = next(model.parameters()).device
    chunk = settings['patch_chunk_size']
    history, gradient_parameters = [], set()
    for epoch, batches in enumerate(rows_for_epoch, 1):
        seed = settings['seed'] * 1000 + epoch_offset + epoch
        if warmup:
            for bag in train['bags']:
                bag.resample(seed)
        nll_sum = 0.
        auxiliary_sums = dict.fromkeys(ROUTED_LOSS_WEIGHTS, 0.)
        for indices in batches:
            batch = {key: train[key][indices].to(device) for key in ('rna', 'label', 'censorship')}
            batch['bags'] = [train['bags'][i] for i in indices.tolist()]
            optimizer.zero_grad(set_to_none=True)
            loss, stats = baseline_objective(model, batch, chunk, seed, likelihood)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite routed R/U loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True)
            gradient_parameters.update(name for name, param in model.named_parameters()
                                       if param.grad is not None)
            optimizer.step()
            nll_sum += len(indices) * stats['terms']['nll']
            for name in auxiliary_sums:
                auxiliary_sums[name] += len(indices) * stats['terms'][name]
        row = dict(epoch=epoch, nll=nll_sum / len(train['rna']), batches=len(batches),
                   auxiliary_view_seed=seed,
                   auxiliary_terms={name: total / len(train['rna']) for name, total in auxiliary_sums.items()})
        history.append(row)
        if after_epoch is not None:
            after_epoch(epoch)
        print(json.dumps({'stage': 'ru_warmup' if warmup else 'ru_continuation', **row}), flush=True)
    model.zero_grad(set_to_none=True)
    model.eval()
    parameters = dict(model.named_parameters())
    scalars = sum(parameters[name].numel() for name in gradient_parameters)
    return history, sorted(gradient_parameters), scalars


def run_routed(plan, plan_sha, arm, destination, device, runtime, smoke, stage0, stage0_sha,
               cohort, bags, labels, reference, edges, minimum, check_inputs):
    started = time.perf_counter()
    settings, routed = plan['settings'], plan['routed_settings']
    seed, size, chunk = (settings[k] for k in ('seed', 'patient_batch_size', 'patch_chunk_size'))
    count = 1 if smoke else settings['epochs']
    ru_epochs = 1 if smoke else routed['ru_epochs']
    fit, (donors, donor_ids) = reserve_routed_reference(cohort['train'], routed['donors'], minimum, seed)
    fit_ids = set(fit['ids'])
    fit_rows = torch.tensor([i for i, identity in enumerate(cohort['train']['ids']) if identity in fit_ids])
    scaler = fit_rna_scaler(fit['rna'], settings['rna_scale_policy'])
    val_rna = transform_rna(cohort['val']['rna'], scaler)
    train = dict(rna=transform_rna(fit['rna'], scaler), label=labels['train'][fit_rows],
                 censorship=torch.as_tensor(1 - reference['train'][1])[fit_rows],
                 bags=[bags['train'][i] for i in fit_rows.tolist()])

    def schedule(epochs):
        generator = torch.Generator().manual_seed(seed)
        return [patient_batches(torch.randperm(len(fit_rows), generator=generator), size, minimum)
                for _ in range(epochs)]

    def likelihood(logits, batch):
        return discrete_nll(logits, batch['label'], batch['censorship'], settings['alpha_surv'])

    fixed = [BudgetedPatientBag(bag, settings['num_patches'], 'eval', seed) for bag in fit['bags']]
    continuation = schedule(count)
    batch_sizes = [[len(indices) for indices in batches] for batches in continuation]
    contract = dict(plan_sha256=plan_sha, runtime=runtime, smoke_only=smoke, ru_warmup_epochs=ru_epochs,
                    train_fit_patients=len(fit_rows), donor_patients=len(donor_ids),
                    train_fit_ids_sha256=json_hash(fit['ids']), donor_ids_sha256=json_hash(donor_ids),
                    training_sampling_sha256=json_hash([bag._rows for bag in fixed]),
                    training_schedule_sha256=json_hash([[indices.tolist() for indices in batches]
                                                        for batches in continuation]),
                    batch_sizes=batch_sizes)
    model_kwargs = dict(path_dim=plan['inputs']['path_dim'], rna_dim=plan['inputs']['rna_dim'],
                        pathway_indices=plan['inputs']['pathway_indices'],
                        bins=settings['n_bins'], hidden=routed['hidden'], local_dim=8, local_common=4,
                        pairing_reference_size=len(donor_ids), path_views=routed['path_views'])
    replay = dict(**scaler, method_name=DAMI_SURV_NAME, architecture='RoutedDenseSurvival', model_kwargs=model_kwargs,
                  encoding_batch_size=size, patch_chunk_size=chunk, num_patches=settings['num_patches'],
                  selection=routed['selection'], bin_edges=plan['inputs']['bin_edges'],
                  alpha_surv=settings['alpha_surv'], endpoint=settings['endpoint'],
                  time_unit=settings['time_unit'],
                  controls=dict(input_control_version=INPUT_CONTROL_VERSION, frozen_modality='none'),
                  loss_version=settings['loss_version'])
    baseline = DAMISurv(**model_kwargs).to(device)

    def validation_metrics(logits):
        return evaluate_logits(logits, labels['val'], reference, edges)

    def score(checkpoint):
        logits = replay_routed(checkpoint, bags['val'], val_rna, device)['logits']
        return validation_metrics(logits)

    if arm == ROUTED_STAGE0:
        baseline.rna_noise_mask.copy_(scaler['rna_mask'])
        baseline.set_reference(transform_rna(donors, scaler), donor_ids)
        history, parameters, scalars = fit_baseline(
            baseline, schedule(ru_epochs), train, settings, likelihood, warmup=True)
        checkpoint = dict(**replay, model_state=baseline.state_dict(), arm='ru', epoch=ru_epochs)
        metrics, survival = score(checkpoint)
        check_inputs()
        path = destination / 'checkpoint.pt'
        torch.save(dict(**checkpoint, contract=contract, ru_warmup_validation=metrics), path)
        save_predictions(destination / 'val_predictions_ru_warmup.csv', cohort['val']['ids'], survival)
        result = dict(**contract, method_name=DAMI_SURV_NAME, model_id=arm, stage0_sha256=digest(path),
                      ru_warmup_validation=metrics, ru_warmup_history=history,
                      ru_warmup_parameters=parameters, ru_warmup_updated_parameter_tensors=len(parameters),
                      ru_warmup_updated_scalar_parameters=scalars,
                      path_view_note=PATH_VIEW_NOTE, ru_objective_note=RU_OBJECTIVE_NOTE)
        write_new(destination / 'stage0.json', result)
        return result

    stage0 = Path(stage0).resolve()
    payload = stage0.read_bytes()
    if hashlib.sha256(payload).hexdigest() != stage0_sha:
        raise ValueError('Stage-0 SHA256 mismatch')
    warmup = torch.load(io.BytesIO(payload), map_location='cpu', weights_only=True)
    if (warmup['arm'] != 'ru' or warmup['contract'] != contract or warmup['epoch'] != ru_epochs
            or warmup['model_kwargs'] != model_kwargs):
        raise ValueError('Stage-0 checkpoint differs from this plan, runtime, cohort or schedule')
    baseline.load_state_dict(warmup['model_state'], strict=True)
    baseline_hash = _state_digest(baseline)

    def checkpoint_at(epoch):
        return dict(**replay, model_state=baseline.state_dict(), arm='ru',
                    epoch=epoch, plan_sha256=plan_sha, stage0_sha256=stage0_sha)

    curve_mode = plan['routed_validation_curves']
    curve = []
    best_c, lowest_nll = -float('inf'), float('inf')
    last_score = None

    @torch.no_grad()
    def observe(epoch):
        nonlocal best_c, lowest_nll, last_score
        baseline_training = baseline.training
        baseline.eval()
        try:
            with torch.random.fork_rng(devices=[device] if device.type == 'cuda' else []):
                logits = _encode(baseline, bags['val'], val_rna, chunk, size)['baseline']
        finally:
            baseline.train(baseline_training)
        last_score = validation_metrics(logits)
        metrics, _ = last_score
        c, nll = metrics['c_index'], metrics['validation_nll']
        row = dict(epoch=epoch, Harrell_C=c, NLL=nll)
        curve.append(row)
        for improved, name in ((c > best_c, 'best_c'), (nll < lowest_nll, 'min_nll')):
            if improved:
                path = destination / f'checkpoint_{name}.pt'
                temporary = path.with_suffix('.tmp')
                torch.save(dict(**checkpoint_at(epoch), validation_point=row), temporary)
                temporary.replace(path)
        best_c, lowest_nll = max(best_c, c), min(lowest_nll, nll)
        print(json.dumps(dict(stage='supervised_validation', model=arm, method_name=DAMI_SURV_NAME, **row)), flush=True)

    train['bags'] = fixed
    history, parameters, scalars = fit_baseline(baseline, continuation, train, settings, likelihood,
                                                epoch_offset=ru_epochs,
                                                after_epoch=observe if curve_mode else None)
    if [row['batches'] for row in history] != [len(batches) for batches in continuation]:
        raise RuntimeError('R/U did not consume the locked optimizer-step budget')
    checkpoint = checkpoint_at(count)
    if curve_mode:
        if len(curve) != count or curve[-1]['epoch'] != count:
            raise RuntimeError('Missing supervised validation epochs')
        metrics, survival = last_score
    else:
        metrics, survival = score(checkpoint)
    check_inputs()
    if digest(stage0) != stage0_sha:
        raise ValueError('Stage-0 checkpoint changed during training')
    torch.save(checkpoint, destination / 'checkpoint_last.pt')
    save_predictions(destination / 'val_predictions_last.csv', cohort['val']['ids'], survival)
    result = dict(**contract, protocol=plan['protocol'], settings=settings, routed_settings=routed,
                  loss_version=settings['loss_version'], test_evaluated=False,
                  comparison_models=plan['routed_models'], selection=routed['selection'],
                  epochs_completed=count, last_epoch=count, patients=plan['inputs']['patients'],
                  events=plan['inputs']['events'], method_name=DAMI_SURV_NAME, model_id=arm, last_validation=metrics,
                  stage0_path=str(stage0), stage0_sha256=stage0_sha, start_ru_state_sha256=baseline_hash,
                  optimizer_steps=sum(map(len, continuation)), training_objective='patientwise NLL + 8 auxiliary losses',
                  gradient_parameter_names=parameters, updated_parameter_tensors=len(parameters),
                  updated_scalar_parameters=scalars, ru_warmup_validation=warmup['ru_warmup_validation'],
                  history=history, wall_seconds=time.perf_counter() - started)
    if curve_mode:
        result.update(routed_validation_curves=True, validation_curve=curve)
    write_new(destination / 'report.json', result)
    return result
