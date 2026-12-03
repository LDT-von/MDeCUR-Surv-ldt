"""Matched continuation of routed R/U and frozen-head students on comparison_fold0."""
import hashlib
import io
import json
from pathlib import Path
import time

import torch

from cancer_parity import discrete_nll
from cancer_parity_bag import BudgetedPatientBag
from cancer_pathway_stream import patient_batches
from cancer_rna import fit_rna_scaler, transform_rna
from comparison_miib import MIIB_MODEL, MIIB_SETTINGS, fit_miib
from comparison_routed_curves import summarize_curves
from dense_routed_baseline import ROUTED_LOSS_WEIGHTS, RoutedBaseline, baseline_objective
from dense_routed_runner import _encode, _prediction, _state_digest, replay_routed, reserve_routed_reference
from dense_routed_synergy import DEFAULT_SYNERGY_WEIGHTS, RoutedSynergy, fit_routed_head
from parity_checkpoint_controls import INPUT_CONTROL_VERSION


ROUTED_STAGE0 = 'routed_stage0'
ROUTED_MODELS = ('routed_ru_nll', 'routed_s_nll', 'routed_s_miib', 'routed_ru_aux')
# The fixed decomposition variant of the second arm.  It is the same routed
# arm with the adaptive common/private partition replaced by the fixed split:
# the first ``local_common`` coordinates are common and the rest are private,
# for every patient and every view.  The donor gate is not computed, so the
# routing never consults the donor RNA bank.
ROUTED_FIXED_DECOMPOSITION = 'routed_ru_aux_fixed_decomposition'
ROUTED_FIXED_MODELS = (ROUTED_FIXED_DECOMPOSITION,)
# The decomposition policy is a property of the arm, and it is recorded in the
# plan so a run can never silently train the wrong variant.  Every routed arm
# that trains the R/U encoder uses the adaptive partition; the fixed variant
# is the second arm with the partition replaced by the fixed split.
ARM_DECOMPOSITION = {'routed_ru_nll': 'adaptive', 'routed_ru_aux': 'adaptive',
                     'routed_s_nll': 'adaptive', 'routed_s_miib': 'adaptive',
                     ROUTED_FIXED_DECOMPOSITION: 'fixed'}
DECOMPOSITIONS = ('adaptive', 'fixed')
ROUTED_SETTINGS = dict(ru_epochs=5, teacher_epochs=5, donors=8, beta=.2, hidden=16,
                       path_views='feature_noise', miib_weights=list(DEFAULT_SYNERGY_WEIGHTS),
                       ru_auxiliary_weights=dict(ROUTED_LOSS_WEIGHTS),
                       selection='prespecified_last',
                       continuation_aux_view_seed='seed * 1000 + ru_warmup_epochs + epoch',
                       scheduler='none; fresh constant-rate AdamW for each training stage',
                       continuation_patch_policy='fixed evenly spaced evaluation rows for all four arms',
                       decomposition='adaptive')
PATH_VIEW_NOTE = 'feature_noise perturbs encoded UNI patch features. No image-space D4 views are used.'
RU_OBJECTIVE_NOTE = ('Shared R/U initialization uses patientwise NLL plus eight auxiliary losses. '
                     'R/U + auxiliary keeps that objective, while R/U NLL uses NLL alone. '
                     'Both continuations use a fresh AdamW optimizer.')


def fit_baseline(model, rows_for_epoch, train, settings, likelihood, *, auxiliary, warmup=False,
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
        auxiliary_sums = dict.fromkeys(ROUTED_LOSS_WEIGHTS, 0.) if auxiliary else {}
        for ix in batches:
            batch = {key: train[key][ix].to(device) for key in ('rna', 'label', 'censorship')}
            batch['bags'] = [train['bags'][i] for i in ix.tolist()]
            optimizer.zero_grad(set_to_none=True)
            if auxiliary:
                loss, stats = baseline_objective(model, batch, chunk, seed, likelihood)
                nll = stats['terms']['nll']
                for name in auxiliary_sums:
                    auxiliary_sums[name] += len(ix) * stats['terms'][name]
            else:
                logits = model(batch['bags'], batch['rna'], chunk)['baseline']
                loss = likelihood(logits, batch)
                nll = loss.detach().item()
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite routed R/U loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True)
            gradient_parameters.update(name for name, p in model.named_parameters() if p.grad is not None)
            optimizer.step()
            nll_sum += nll * len(ix)
        row = dict(epoch=epoch, nll=nll_sum / len(train['rna']), batches=len(batches))
        if auxiliary:
            row['auxiliary_view_seed'] = seed
            row['auxiliary_terms'] = {name: total / len(train['rna']) for name, total in auxiliary_sums.items()}
        history.append(row)
        if after_epoch is not None:
            after_epoch(epoch)
        print(json.dumps({'stage': 'ru_warmup' if warmup else 'ru_continuation', **row}), flush=True)
    model.zero_grad(set_to_none=True)
    model.eval()
    # The number of updated parameter TENSORS and the number of updated scalar
    # parameters are different quantities and are reported separately.
    updated = dict(model.named_parameters())
    gradient_scalars = sum(updated[name].numel() for name in gradient_parameters)
    return history, sorted(gradient_parameters), gradient_scalars


def run_routed(plan, plan_sha, arm, destination, device, runtime, smoke, stage0, stage0_sha,
               cohort, bags, labels, reference, edges, minimum, check_inputs):
    from comparison_fold0 import digest, evaluate_logits, json_hash, save_predictions, write_new

    started = time.perf_counter()
    settings, routed = plan['settings'], plan['routed_settings']
    # The decomposition policy is a plan property and the arm name fixes it.
    # A mismatch is refused, so a run can never train the adaptive partition
    # under the name of the fixed variant, or the other way round.
    expected_decomposition = ARM_DECOMPOSITION.get(arm)
    if expected_decomposition is None:
        if arm != ROUTED_STAGE0 and arm != MIIB_MODEL:
            raise ValueError(f'Unknown routed arm: {arm}')
        expected_decomposition = routed.get('decomposition', 'adaptive')
    if routed.get('decomposition', 'adaptive') != expected_decomposition:
        raise ValueError(f'The plan decomposition {routed.get("decomposition")!r} does not '
                         f'match the arm {arm!r}, which requires {expected_decomposition!r}')
    adaptive_partition = expected_decomposition == 'adaptive'
    seed, size, chunk = (settings[k] for k in ('seed', 'patient_batch_size', 'patch_chunk_size'))
    count = 1 if smoke else settings['epochs']
    ru_epochs = 1 if smoke else routed['ru_epochs']
    teacher_epochs = 1 if smoke else routed['teacher_epochs']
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

    # The frozen students cache features once. R/U sees the identical patch rows
    # for every continuation step, whilst retaining gradients through its encoder.
    fixed = [BudgetedPatientBag(bag, settings['num_patches'], 'eval', seed) for bag in fit['bags']]
    continuation = schedule(count)
    contract = dict(plan_sha256=plan_sha, runtime=runtime, smoke_only=smoke,
                    train_fit_patients=len(fit_rows), donor_patients=len(donor_ids),
                    train_fit_ids_sha256=json_hash(fit['ids']), donor_ids_sha256=json_hash(donor_ids),
                    training_sampling_sha256=json_hash([bag._rows for bag in fixed]),
                    training_schedule_sha256=json_hash([[ix.tolist() for ix in batch]
                                                        for batch in continuation]),
                    batch_sizes=[[len(ix) for ix in batch] for batch in continuation])
    comparison = dict(**contract, protocol=plan['protocol'], settings=settings,
                      routed_settings=routed, loss_version=settings['loss_version'], test_evaluated=False,
                      comparison_models=plan['routed_models'], selection=routed['selection'],
                      epochs_completed=count, last_epoch=count,
                      patients=plan['inputs']['patients'], events=plan['inputs']['events'])
    curve_mode = plan.get('routed_validation_curves', False)
    curve = []
    if curve_mode:
        comparison.update(routed_validation_curves=True, validation_curve=curve)
    best_c, lowest_nll = -float('inf'), float('inf')
    last_score = None

    def record_validation(epoch, logits, checkpoint_at):
        nonlocal last_score, best_c, lowest_nll
        last_score = evaluate_logits(logits, labels['val'], reference, edges)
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
        print(json.dumps(dict(stage='supervised_validation', model=arm, **row)), flush=True)

    def curve_end():
        if len(curve) != count or curve[-1]['epoch'] != count:
            raise RuntimeError('Missing supervised validation epochs')
        return last_score

    if arm == MIIB_MODEL:
        def miib_checkpoint(epoch, state):
            return dict(**scaler, **state, plan_sha256=plan_sha, epoch=epoch,
                        num_patches=settings['num_patches'], patch_chunk_size=chunk,
                        bin_edges=plan['inputs']['bin_edges'])

        def observe_probe(epoch, logits, checkpoint_state):
            record_validation(epoch, logits, lambda k: miib_checkpoint(k, checkpoint_state()))

        train['bags'] = fixed
        logits, state, history, ssl, parameters, scalars = fit_miib(
            plan, train, bags['val'], val_rna, continuation, device, likelihood,
            after_epoch=observe_probe if curve_mode else None)
        expected_batches = [len(batches) for batches in continuation]
        if ([row['batches'] for row in history] != expected_batches
                or [row['batches'] for row in ssl['history']] != expected_batches[:ssl['epochs']]
                or ssl['epochs'] != (1 if smoke else plan['miib_settings']['ssl_epochs'])):
            raise RuntimeError('MIIB did not consume the locked SSL or survival optimizer-step budget')
        metrics, survival = curve_end() if curve_mode else evaluate_logits(logits, labels['val'], reference, edges)
        check_inputs()
        torch.save(miib_checkpoint(count, state), destination / 'checkpoint_last.pt')
        save_predictions(destination / 'val_predictions_last.csv', cohort['val']['ids'], survival)
        result = dict(**comparison, model_id=arm, miib_settings=plan['miib_settings'], last_validation=metrics,
                      stage0_sha256=None, ssl_pretrain=ssl, optimizer_steps=sum(expected_batches),
                      training_objective='Full MIIB self-supervision then frozen-fusion patientwise NLL probe with L2',
                      gradient_parameter_names=parameters, updated_parameter_tensors=len(parameters),
                      updated_scalar_parameters=scalars, history=history, wall_seconds=time.perf_counter() - started)
        write_new(destination / 'report.json', result)
        return result

    contract.update(ru_warmup_epochs=ru_epochs, teacher_epochs=teacher_epochs)
    frozen_seed = seed * 1000 + ru_epochs + 1

    def fit_head(head, baseline, batches, epochs, stage, **kwargs):
        encoded = _encode(baseline, fixed, train['rna'], chunk, size, frozen_seed)
        encoded.update(label=train['label'], censorship=train['censorship'])

        def batches_for_epoch(epoch):
            for ix in batches[epoch - 1]:
                yield {key: encoded[key][ix] for key in ('baseline', 'path', 'rna', 'label', 'censorship')}

        return fit_routed_head(head, batches_for_epoch, epochs=epochs, lr=settings['lr'],
                               weight_decay=settings['weight_decay'], survival_loss=likelihood,
                               stage=stage, **kwargs)

    model_kwargs = dict(path_dim=plan['inputs']['path_dim'], rna_dim=plan['inputs']['rna_dim'],
                        pathway_indices=plan['inputs']['native_model_kwargs']['pathway_indices'],
                        bins=settings['n_bins'], hidden=routed['hidden'], local_dim=8, local_common=4,
                        pairing_reference_size=len(donor_ids), path_views=routed['path_views'],
                        adaptive_partition=adaptive_partition)
    student_kwargs = dict(hidden=routed['hidden'], bins=settings['n_bins'], beta=routed['beta'])
    replay = dict(**scaler, architecture='RoutedDenseSurvival', model_kwargs=model_kwargs,
                  student_kwargs=student_kwargs, encoding_batch_size=size, patch_chunk_size=chunk,
                  num_patches=settings['num_patches'], selection=routed['selection'],
                  bin_edges=plan['inputs']['bin_edges'], alpha_surv=settings['alpha_surv'],
                  endpoint=settings['endpoint'], time_unit=settings['time_unit'],
                  controls=dict(input_control_version=INPUT_CONTROL_VERSION, frozen_modality='none'),
                  loss_version=settings['loss_version'])
    baseline = RoutedBaseline(**model_kwargs).to(device)

    def score(checkpoint):
        logits = replay_routed(checkpoint, bags['val'], val_rna, device)['logits']
        return evaluate_logits(logits, labels['val'], reference, edges)

    if arm == ROUTED_STAGE0:
        baseline.rna_noise_mask.copy_(scaler['rna_mask'])
        baseline.set_reference(transform_rna(donors, scaler), donor_ids)
        ru_history, ru_parameters, ru_scalars = fit_baseline(
            baseline, schedule(ru_epochs), train, settings, likelihood, auxiliary=True, warmup=True)
        baseline.requires_grad_(False)
        torch.manual_seed(seed + 1)
        teacher = RoutedSynergy(**student_kwargs).to(device)
        teacher.initialize_from_fusion(baseline.fusion)
        teacher_started = time.perf_counter()
        teacher_history = fit_head(teacher, baseline, schedule(teacher_epochs), teacher_epochs, 'teacher')
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        teacher_info = dict(epochs=teacher_epochs, optimizer_steps=sum(row['batches'] for row in teacher_history),
                            wall_seconds_including_frozen_encoding=time.perf_counter() - teacher_started,
                            trainable_parameters=[name for name, _ in teacher.named_parameters()],
                            history=teacher_history)
        torch.manual_seed(seed + 2)
        student = RoutedSynergy(**student_kwargs)
        checkpoint = dict(**replay, model_state=baseline.state_dict(), arm='ru', epoch=ru_epochs)
        warmup_metrics, warmup_survival = score(checkpoint)
        check_inputs()
        path = destination / 'checkpoint.pt'
        torch.save(dict(**checkpoint, contract=contract, teacher_state=teacher.state_dict(),
                        student_init_state=student.state_dict(), teacher=teacher_info,
                        ru_warmup_validation=warmup_metrics), path)
        save_predictions(destination / 'val_predictions_ru_warmup.csv', cohort['val']['ids'], warmup_survival)
        result = dict(**contract, model_id=arm, stage0_sha256=digest(path), teacher=teacher_info,
                      ru_warmup_validation=warmup_metrics, ru_warmup_history=ru_history,
                      ru_warmup_parameters=ru_parameters, ru_warmup_updated_parameter_tensors=len(ru_parameters),
                      ru_warmup_updated_scalar_parameters=ru_scalars,
                      path_view_note=PATH_VIEW_NOTE, ru_objective_note=RU_OBJECTIVE_NOTE)
        write_new(destination / 'stage0.json', result)
        return result

    stage0 = Path(stage0).resolve()
    payload = stage0.read_bytes()
    if hashlib.sha256(payload).hexdigest() != stage0_sha:
        raise ValueError('Shared stage-0 SHA256 mismatch')
    shared = torch.load(io.BytesIO(payload), map_location='cpu', weights_only=True)
    if (shared['contract'] != contract or shared['epoch'] != ru_epochs
            or shared['model_kwargs'] != model_kwargs or shared['student_kwargs'] != student_kwargs):
        raise ValueError('Shared stage-0 checkpoint differs from this plan, runtime, cohort or schedule')
    baseline.load_state_dict(shared['model_state'], strict=True)
    baseline_hash = _state_digest(baseline)
    head = None
    cached_validation = None

    def checkpoint_at(epoch):
        return dict(**replay, model_state=baseline.state_dict(),
                    student_state=head.state_dict() if head is not None else None,
                    arm=arm.removeprefix('routed_') if head is not None else 'ru',
                    epoch=epoch, plan_sha256=plan_sha, stage0_sha256=stage0_sha)

    @torch.no_grad()
    def observe(epoch):
        nonlocal cached_validation
        baseline_training = baseline.training
        head_training = head.training if head is not None else False
        baseline.eval()
        if head is not None:
            head.eval()
        try:
            with torch.random.fork_rng(devices=[device] if device.type == 'cuda' else []):
                views = cached_validation
                if views is None:
                    views = _encode(baseline, bags['val'], val_rna, chunk, size)
                    if head is not None:  # The two students keep R/U fixed.
                        cached_validation = views
                logits = _prediction(views, head, device, size)['logits']
        finally:
            baseline.train(baseline_training)
            if head is not None:
                head.train(head_training)
        record_validation(epoch, logits, checkpoint_at)

    after_epoch = observe if curve_mode else None
    train['bags'] = fixed
    if arm in ('routed_ru_nll', 'routed_ru_aux') or arm in ROUTED_FIXED_MODELS:
        auxiliary = arm in ('routed_ru_aux', ROUTED_FIXED_DECOMPOSITION)
        history, parameters, scalars = fit_baseline(baseline, continuation, train, settings, likelihood,
                                                    auxiliary=auxiliary, epoch_offset=ru_epochs,
                                                    after_epoch=after_epoch)
        objective = 'patientwise NLL + 8 auxiliary losses' if auxiliary else 'patientwise NLL'
    else:
        baseline.requires_grad_(False).eval()
        head = RoutedSynergy(**student_kwargs).to(device)
        head.load_state_dict(shared['student_init_state'], strict=True)
        miib = arm == 'routed_s_miib'
        teacher = None
        if miib:
            teacher = RoutedSynergy(**student_kwargs).to(device)
            teacher.load_state_dict(shared['teacher_state'], strict=True)
            teacher.requires_grad_(False).eval()
        teacher_hash = _state_digest(teacher) if teacher is not None else None
        history = fit_head(head, baseline, continuation, count, 'student', teacher=teacher,
                           weights=routed['miib_weights'] if miib else (0., 0., 0.), after_epoch=after_epoch)
        if (_state_digest(baseline) != baseline_hash
                or (teacher is not None and _state_digest(teacher) != teacher_hash)):
            raise RuntimeError('Frozen R/U or teacher state changed during student training')
        parameters = [f'student.{name}' for name, _ in head.named_parameters()]
        scalars = sum(p.numel() for p in head.parameters())
        objective = 'patientwise NLL + MIIB' if miib else 'patientwise NLL'
    if [row['batches'] for row in history] != [len(b) for b in continuation]:
        raise RuntimeError('Routed arm did not consume the locked optimizer-step budget')
    checkpoint = checkpoint_at(count)
    metrics, survival = curve_end() if curve_mode else score(checkpoint)
    check_inputs()
    if digest(stage0) != stage0_sha:
        raise ValueError('Shared stage-0 checkpoint changed during training')
    torch.save(checkpoint, destination / 'checkpoint_last.pt')
    save_predictions(destination / 'val_predictions_last.csv', cohort['val']['ids'], survival)
    result = dict(**comparison, model_id=arm, ru_warmup_epochs=ru_epochs, teacher_epochs=teacher_epochs,
                  last_validation=metrics,
                  stage0_path=str(stage0), stage0_sha256=stage0_sha, start_ru_state_sha256=baseline_hash,
                  optimizer_steps=sum(row['batches'] for row in history), training_objective=objective,
                  gradient_parameter_names=parameters, updated_parameter_tensors=len(parameters),
                  updated_scalar_parameters=scalars,
                  teacher=shared['teacher'],
                  ru_warmup_validation=shared['ru_warmup_validation'],
                  history=history, wall_seconds=time.perf_counter() - started)
    write_new(destination / 'report.json', result)
    return result


def routed_summary(records, epochs):
    from comparison_fold0 import digest, json_hash

    curve_mode = any(r.get('routed_validation_curves') for r in records)
    # The arm set is the one the plan recorded.  A plan with the fixed
    # decomposition names the fixed variant instead of the adaptive arm, so
    # the summary never mixes the two conventions.
    planned = records[0].get('comparison_models')
    arms = tuple(planned) if planned else (*ROUTED_MODELS, MIIB_MODEL)
    historical_curves = curve_mode and all(r.get('comparison_models') == list(ROUTED_MODELS) for r in records)
    five_arm = not historical_curves and any('comparison_models' in r for r in records)
    if curve_mode and any(r.get('routed_validation_curves') is not True or
                          r.get('comparison_models') != list(arms) for r in records):
        raise ValueError('All reports must use the same validation-curve plan')
    if (sorted(r['model_id'] for r in records) != sorted(arms)
            or (five_arm and any(r.get('comparison_models') != list(arms) for r in records))):
        count = 'five' if five_arm else 'four'
        raise ValueError(f'Routed summary requires exactly the {count} comparison arms')
    # The routed settings are compared with themselves across the arms of one
    # fold, because the decomposition policy is a plan property and differs
    # between the adaptive and the fixed plan.
    expected_settings = records[0].get('routed_settings')
    if any(r['smoke_only'] or r['test_evaluated'] or r['epochs_completed'] != epochs
           or r['last_epoch'] != epochs or r.get('selection') != expected_settings['selection']
           or r.get('routed_settings') != expected_settings
           or type(r.get('optimizer_steps')) is not int or r['optimizer_steps'] < 1 for r in records):
        raise ValueError('Refuse incomplete, smoke, test or differently selected routed runs')
    for key in ('plan_sha256', 'training_sampling_sha256', 'training_schedule_sha256', 'optimizer_steps',
                'runtime', 'train_fit_ids_sha256', 'donor_ids_sha256', 'batch_sizes'):
        if any(not r.get(key) for r in records) or len({json_hash(r[key]) for r in records}) != 1:
            raise ValueError(f'Comparison arms must share {key}')
    routed_records = [r for r in records if r['model_id'] in ROUTED_MODELS + ROUTED_FIXED_MODELS]
    if any(r.get('ru_warmup_epochs') != expected_settings['ru_epochs']
           or r.get('teacher_epochs') != expected_settings['teacher_epochs'] for r in routed_records):
        raise ValueError('Incomplete routed initialization')
    for key in ('stage0_sha256', 'start_ru_state_sha256', 'teacher', 'ru_warmup_validation'):
        if any(not r.get(key) for r in routed_records) or len({json_hash(r[key]) for r in routed_records}) != 1:
            raise ValueError(f'Routed arms must share {key}')
    expected = routed_records[0]['stage0_sha256']
    if any(digest(path) != expected for path in {r['stage0_path'] for r in routed_records}):
        raise ValueError('Shared stage-0 checkpoint no longer matches its reported SHA256')
    by_arm = {r['model_id']: r for r in records}
    independent = {}
    if curve_mode:
        independent['epoch_validation'] = summarize_curves(records, epochs, include_miib=five_arm,
                                                           arms=arms)
    if five_arm:
        miib = by_arm[MIIB_MODEL]
        ssl = miib.get('ssl_pretrain', {})
        if (miib.get('miib_settings') != MIIB_SETTINGS or miib.get('stage0_sha256') is not None
                or ssl.get('epochs') != MIIB_SETTINGS['ssl_epochs']
                or ssl.get('optimizer_steps') != miib['optimizer_steps']):
            raise ValueError('Invalid independent MIIB SSL budget or initialization')
        scores = miib['last_validation']
        independent['standalone_miib_comparisons'] = [
            dict(model=MIIB_MODEL, reference=arm,
                 delta_Harrell_C=scores['c_index'] - by_arm[arm]['last_validation']['c_index'],
                 delta_validation_nll=scores['validation_nll'] - by_arm[arm]['last_validation']['validation_nll'])
            for arm in ('routed_ru_aux', 'routed_s_miib') if arm in by_arm]
        independent['standalone_miib_note'] = (
            'Shares model-fit patients, fixed patch rows, survival updates and evaluation. Uses all RNA '
            'columns, no R/U checkpoint, and an additional unsupervised MIIB pretraining stage. '
            'These comparisons estimate differences between complete training pipelines.')
    def value_of(arm, key):
        report = by_arm.get(arm)
        if report is None:
            return None
        return report['last_validation'][key]
    ru_c = value_of('routed_ru_nll', 'c_index')
    ru_aux_c = value_of('routed_ru_aux', 'c_index')
    miib_c = value_of('routed_s_miib', 'c_index')
    s_nll_c = value_of('routed_s_nll', 'c_index')
    miib_nll = value_of('routed_s_miib', 'validation_nll')
    s_nll_nll = value_of('routed_s_nll', 'validation_nll')
    rows = []
    for arm in arms:
        report = by_arm[arm]
        m = report['last_validation']
        rows.append(dict(model=arm, selection=report['selection'], epoch=epochs, Harrell_C=m['c_index'],
                         NLL=m['validation_nll'],
                         delta_Harrell_C_vs_RU=None if ru_c is None else m['c_index'] - ru_c,
                         delta_Harrell_C_vs_RU_aux=None if ru_aux_c is None else m['c_index'] - ru_aux_c,
                         optimizer_steps=report['optimizer_steps'], training_objective=report['training_objective'],
                         gradient_parameter_names=report['gradient_parameter_names'],
                         updated_parameter_tensors=report['updated_parameter_tensors'],
                         updated_scalar_parameters=report['updated_scalar_parameters'],
                         IPCW_C=m['c_index_ipcw'], Brier=m['brier'], IBS_legacy_grid=m['ibs'],
                         AUC_legacy_times=m['iauc'], metric_times=m['metric_times'], errors=m['errors'],
                         finite_edge_audit=m['finite_edge_audit']))
        if arm == MIIB_MODEL:
            rows[-1]['ssl_pretrain'] = report['ssl_pretrain']
    first = routed_records[0]
    return dict(**independent, protocol=first['protocol'], plan_sha256=first['plan_sha256'], stage0_sha256=expected,
                training_sampling_sha256=first['training_sampling_sha256'],
                training_schedule_sha256=first['training_schedule_sha256'],
                runtime=first['runtime'], patients=first['patients'], train_fit_patients=first['train_fit_patients'],
                donor_patients=first['donor_patients'], rows=rows, teacher=first['teacher'],
                ru_warmup_validation=first['ru_warmup_validation'],
                selection=expected_settings['selection'],
                path_view_note=PATH_VIEW_NOTE, ru_objective_note=RU_OBJECTIVE_NOTE,
                primary_comparison=None if miib_c is None or ru_aux_c is None else dict(
                    model='routed_s_miib', reference='routed_ru_aux',
                    delta_Harrell_C=miib_c - ru_aux_c,
                    delta_validation_nll=miib_nll
                    - by_arm['routed_ru_aux']['last_validation']['validation_nll'],
                    note='Equal continuation steps. The freezing strategy differs here: '
                                             'S-MIIB keeps the R/U encoder frozen and learns only the '
                                             'synergy head, whereas routed_ru_aux keeps training the R/U '
                                             'encoder with the eight stage-0 auxiliary losses and the NLL. '
                                             'The teacher adds a shared extra cost that is reported '
                                             'separately and is not part of this difference.'),
                direct_student_comparison=None if miib_c is None or s_nll_c is None else dict(
                    model='routed_s_miib', reference='routed_s_nll',
                    delta_Harrell_C=miib_c - s_nll_c,
                    delta_validation_nll=miib_nll - s_nll_nll,
                    shared_start='identical frozen R/U checkpoint, identical '
                                                            'synergy head architecture and identical '
                                                            'student initialization',
                    note='S-MIIB and S-NLL use the same synergy head architecture, '
                                                    'the same student initialization and the same frozen R/U. '
                                                    'S-MIIB adds teacher alignment, HSIC and entropy on top '
                                                    'of the NLL. This direct contrast measures the combined '
                                                    'increment of those three objectives and cannot separate '
                                                    'the contribution of any single one.'),
                patch_policy=expected_settings['continuation_patch_policy'],
                scope='Single previously inspected development validation split. '
                      'The comparison estimates the routed training package at matched continuation steps. '
                      'The teacher is a shared additional cost. S-NLL has zero MIIB weights and does not query the teacher. '
                      'The R/U arms differ from the stage-0 objective: routed_ru_nll continues with the '
                      'patientwise NLL alone, whereas routed_ru_aux keeps the eight stage-0 auxiliary '
                      'weights. The two are reported as separate continuations of the same starting point. '
                      'direct_student_comparison isolates the three MIIB objectives only, because the two '
                      'students share the head architecture, the initialization and the frozen R/U. '
                      'primary_comparison additionally contrasts a frozen encoder with a trained one.')
