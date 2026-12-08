#!/usr/bin/env python3
"""Audit the survival predictions of one fold at three points of the protocol.

The audit puts three states of the same fold side by side:

``stage0``
    the predictions the stage-0 warmup produced, read from the run directory
    of the stage-0 model,
``main``
    the last epoch of the second arm, and
``reference``
    the last epoch of the parity reference run.

The survival columns are read with the reference semantics.  The stored
``survival_bin_k`` is the cumulative survival at the end of bin ``k``, so
the unconditional event probability of bin ``k`` is ``S_{k-1} - S_k`` with
``S_{-1} = 1``, and the conditional hazard of bin ``k`` is
``1 - S_k / S_{k-1}``.  Reading the column as if it were the event
probability of the bin would invert the meaning of every number.

Two properties decide whether the predictions still separate the patients:

* the spread of the risk score, reported as the interquartile range and as
  the number of patients whose hazard is zero in every bin, and
* the separation of the patients who had an event from the patients who
  were censored, measured with the local Harrell C and with the correlation
  between the risk score and the event indicator.

The correlation is a descriptive clue only.  It ignores the event time and
it ignores the censoring, so it is reported next to the concordance and
never instead of it.

The audit reads the existing reports and CSV files.  It never loads a
checkpoint and it never writes into a run directory.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

RUN_ROOT = Path('/data1/decur_runs/MULTICANCER_ARM2_RU_AUX_FIVEFOLD')
REFERENCE_ROOT = Path('/data1/decur_runs/MULTICANCER_5FOLD_RUNS')
INPUT_ROOT = Path('/data1/decur_runs/MULTICANCER_5FOLD_INPUTS')


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return None


def read_csv(path):
    try:
        with Path(path).open(encoding='utf-8', newline='') as handle:
            return list(csv.DictReader(handle))
    except OSError:
        return []


def survival_matrix(rows):
    """The stored cumulative survival, as a patient by bin matrix."""
    if not rows:
        return np.zeros((0, 0))
    bins = 0
    for row in rows:
        bins = max(bins, sum(1 for key in row if key.startswith('survival_bin_')))
    matrix = np.full((len(rows), bins), np.nan)
    for index, row in enumerate(rows):
        for b in range(bins):
            key = f'survival_bin_{b}'
            if key in row and row[key] != '':
                matrix[index, b] = float(row[key])
    return matrix


def event_probabilities(survival):
    """The unconditional event probability of every bin, per patient.

    ``S_{-1} = 1``, so the event probability of bin ``k`` is ``S_{k-1} - S_k``.
    """
    if survival.size == 0:
        return survival
    previous = np.concatenate([np.ones((survival.shape[0], 1)), survival[:, :-1]], axis=1)
    return previous - survival


def conditional_hazards(survival):
    """The conditional hazard of every bin, per patient.

    A flat segment of equal neighbouring survival values is a hazard of zero.
    The floating point rounding of the stored values can also produce such a
    segment, so the result is a statement about the stored predictions and
    not about the exact internal float.
    """
    if survival.size == 0:
        return survival
    previous = np.concatenate([np.ones((survival.shape[0], 1)), survival[:, :-1]], axis=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = np.where(previous > 0, survival / previous, np.nan)
    return 1.0 - ratio


def local_harrell(risk, time, event):
    """The Harrell C of the risk score against the observed outcome.

    The implementation is the one the run reports use, so the number here
    can be compared with the number in the report.
    """
    if len(risk) < 2:
        return float('nan')
    concordant = discordant = tied = 0
    for i in range(len(risk)):
        if event[i] != 1:
            continue
        for j in range(len(risk)):
            if i == j or time[j] >= time[i]:
                continue
            if risk[i] > risk[j]:
                concordant += 1
            elif risk[i] < risk[j]:
                discordant += 1
            else:
                tied += 1
    total = concordant + discordant + tied
    if total == 0:
        return float('nan')
    return (concordant + 0.5 * tied) / total


def load_outcome(cancer, fold):
    """The observed time and event of every validation patient."""
    rows = read_csv(INPUT_ROOT / f'{cancer}_fold{fold}' / 'survival_reference.csv')
    return {row['patient_id']: (float(row['time']), float(row['event']))
            for row in rows if row.get('split') == 'val'}


def describe(cancer, fold, label, csv_path):
    """Summarise one set of survival predictions."""
    rows = read_csv(csv_path)
    if not rows:
        return None
    outcome = load_outcome(cancer, fold)
    survival = survival_matrix(rows)
    risk = np.array([float(row['risk']) for row in rows])
    hazards = conditional_hazards(survival)
    events = np.array([outcome.get(row['patient_id'], (np.nan, np.nan))[1] for row in rows])
    times = np.array([outcome.get(row['patient_id'], (np.nan, np.nan))[0] for row in rows])
    known = ~np.isnan(events)

    quartiles = np.percentile(risk, [25, 50, 75])
    flat = np.nanmean(hazards, axis=1) <= 1e-9
    summary = {
        'label': label,
        'patients': len(rows),
        'patients_with_outcome': int(known.sum()),
        'risk_min': float(risk.min()),
        'risk_max': float(risk.max()),
        'risk_iqr': float(quartiles[2] - quartiles[0]),
        'risk_span': float(risk.max() - risk.min()),
        'patients_flat_hazard': int(flat.sum()),
        'patients_flat_hazard_fraction': float(flat.mean()),
        'mean_hazard_per_bin': [float(x) for x in np.nanmean(hazards, axis=0)],
        'mean_event_probability_per_bin': [float(x) for x in
                                           np.nanmean(event_probabilities(survival), axis=0)],
        'mean_cumulative_survival': float(np.nanmean(survival[:, -1])) if survival.shape[1] else None,
    }
    if known.sum() >= 2:
        summary['local_harrell_c'] = float(local_harrell(risk[known], times[known], events[known]))
        summary['corr_risk_event'] = float(np.corrcoef(risk[known], events[known])[0, 1])
        summary['mean_risk_event'] = float(risk[known & (events == 1)].mean())
        summary['mean_risk_censored'] = float(risk[known & (events == 0)].mean())
    return summary


def report_metrics(cancer, fold):
    """The reported metrics of the stage-0, main and reference runs."""
    out = {}
    stage0 = read_json(RUN_ROOT / f'{cancer}_fold{fold}' / 'stage0_adaptive' / 'stage0.json')
    if stage0:
        validation = stage0.get('ru_warmup_validation') or {}
        out['stage0'] = {key: validation.get(key) for key in
                          ('c_index', 'c_index_ipcw', 'validation_nll', 'ibs', 'iauc')}
    main = read_json(RUN_ROOT / f'{cancer}_fold{fold}' / 'routed_ru_aux' / 'report.json')
    if main:
        last = main.get('last_validation') or {}
        out['main'] = {key: last.get(key) for key in
                       ('c_index', 'c_index_ipcw', 'validation_nll', 'ibs', 'iauc')}
    for path in (REFERENCE_ROOT / f'{cancer}_fold{fold}' / 'reference' / 'report.json',
                 RUN_ROOT / f'{cancer}_fold{fold}' / 'reference' / 'report.json'):
        reference = read_json(path)
        if reference:
            last = reference.get('last_validation') or {}
            out['reference'] = {key: last.get(key) for key in
                                ('c_index', 'c_index_ipcw', 'validation_nll', 'ibs', 'iauc')}
            break
    return out


def state_checks(cancer, fold):
    """The identity checks that make the comparison trustworthy."""
    checks = {}
    stage0_dir = RUN_ROOT / f'{cancer}_fold{fold}' / 'stage0_adaptive'
    main = read_json(RUN_ROOT / f'{cancer}_fold{fold}' / 'routed_ru_aux' / 'report.json')
    stage0 = read_json(stage0_dir / 'stage0.json')
    if main and stage0:
        checks['stage0_sha256_matches'] = (main.get('stage0_sha256')
                                            == stage0.get('stage0_sha256'))
        checks['plan_sha256_matches'] = (main.get('plan_sha256') == stage0.get('plan_sha256'))
    stage0_rows = read_csv(stage0_dir / 'val_predictions_ru_warmup.csv')
    main_rows = read_csv(RUN_ROOT / f'{cancer}_fold{fold}' / 'routed_ru_aux'
                          / 'val_predictions_last.csv')
    if stage0_rows and main_rows:
        stage0_ids = [row['patient_id'] for row in stage0_rows]
        main_ids = [row['patient_id'] for row in main_rows]
        checks['same_validation_patients'] = (set(stage0_ids) == set(main_ids))
        checks['stage0_patients'] = len(stage0_ids)
        checks['main_patients'] = len(main_ids)
    outcome = load_outcome(cancer, fold)
    if main_rows:
        checks['main_patients_all_in_outcome'] = all(
            row['patient_id'] in outcome for row in main_rows)
    return checks


def print_fold(cancer, fold):
    print(f'--- {cancer} fold{fold}')
    metrics = report_metrics(cancer, fold)
    checks = state_checks(cancer, fold)
    print('   checks: ' + ', '.join(f'{k}={v}' for k, v in checks.items()))
    header = (f"   {'state':10s} {'Harrell':>9s} {'IPCW':>9s} {'NLL':>8s} {'IBS':>7s} "
              f"{'AUC':>7s} | {'risk IQR':>9s} {'span':>7s} {'flat':>5s} "
              f"{'local C':>9s} {'corr(ev)':>9s}")
    print(header)
    states = [
        ('stage0', RUN_ROOT / f'{cancer}_fold{fold}' / 'stage0_adaptive'
         / 'val_predictions_ru_warmup.csv'),
        ('main', RUN_ROOT / f'{cancer}_fold{fold}' / 'routed_ru_aux'
         / 'val_predictions_last.csv'),
    ]
    reference_csv = None
    for base in (REFERENCE_ROOT / f'{cancer}_fold{fold}' / 'reference',
                 RUN_ROOT / f'{cancer}_fold{fold}' / 'reference'):
        candidate = base / 'val_predictions_last.csv'
        if candidate.is_file():
            reference_csv = candidate
            break
    if reference_csv:
        states.append(('reference', reference_csv))

    for label, path in states:
        summary = describe(cancer, fold, label, path)
        reported = metrics.get(label) or {}
        if summary is None:
            print(f'   {label:10s} (no predictions)')
            continue
        local = summary.get('local_harrell_c')
        corr = summary.get('corr_risk_event')
        print(f"   {label:10s} {reported.get('c_index') if reported.get('c_index') is not None else float('nan'):9.4f} "
              f"{(reported.get('c_index_ipcw') or float('nan')):9.4f} "
              f"{(reported.get('validation_nll') or float('nan')):8.4f} "
              f"{(reported.get('ibs') if reported.get('ibs') is not None else float('nan')):7.4f} "
              f"{(reported.get('iauc') if reported.get('iauc') is not None else float('nan')):7.4f} | "
              f"{summary['risk_iqr']:9.4f} {summary['risk_span']:7.4f} "
              f"{summary['patients_flat_hazard']:5d} "
              f"{(local if local == local else float('nan')):9.4f} "
              f"{(corr if corr == corr else float('nan')):+9.4f}")
    return metrics, checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fold', action='append', required=True,
                        help='A fold directory name such as brca_fold0, repeatable')
    parser.add_argument('--out', help='Write the audit as JSON to this path')
    args = parser.parse_args()

    report = {}
    for name in args.fold:
        cancer, _, fold = name.rpartition('_fold')
        fold = int(fold)
        metrics, checks = print_fold(cancer, fold)
        predictions = {}
        for label, path in (
                ('stage0', RUN_ROOT / f'{cancer}_fold{fold}' / 'stage0_adaptive'
                 / 'val_predictions_ru_warmup.csv'),
                ('main', RUN_ROOT / f'{cancer}_fold{fold}' / 'routed_ru_aux'
                 / 'val_predictions_last.csv')):
            summary = describe(cancer, fold, label, path)
            if summary:
                predictions[label] = summary
        for base in (REFERENCE_ROOT / f'{cancer}_fold{fold}' / 'reference',
                     RUN_ROOT / f'{cancer}_fold{fold}' / 'reference'):
            candidate = base / 'val_predictions_last.csv'
            if candidate.is_file():
                summary = describe(cancer, fold, 'reference', candidate)
                if summary:
                    predictions['reference'] = summary
                break
        report[name] = {'metrics': metrics, 'checks': checks, 'predictions': predictions}

    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1, ensure_ascii=False) + '\n',
                                  encoding='utf-8')
        print(f'\nwrote {args.out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
