#!/usr/bin/env python3
"""Compare the second arm against the NLL-only continuation control.

The question is narrow: the second arm adds the eight auxiliary losses to the
patientwise NLL during the 35 epoch continuation, and its validation
concordance degrades while its validation NLL rises.  Does the NLL-only
continuation degrade the same way?

The two arms of one fold share the plan, the stage-0 checkpoint, the R/U
initial weights, the patch sampling, the batch schedule and the number of
optimizer steps, so a paired comparison isolates the training objective.

The comparison is made at the final epoch of each arm, which is the epoch the
protocol scores.  For each arm it reports:

* the reported Harrell C and IPCW C,
* the reported validation NLL,
* the interquartile range of the risk score, and
* the fraction of patients whose conditional hazard is zero in every bin.

The last two are read from the validation predictions.  The stored
``survival_bin_k`` is the cumulative survival at the end of bin ``k``, so the
conditional hazard of bin ``k`` is ``1 - S_k / S_{k-1}`` with ``S_{-1} = 1``.
The near-zero hazard fraction uses one shared threshold for both arms, so the
two numbers are comparable and not an artefact of two different cutoffs.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

RUN_ROOT = Path('/data1/decur_runs/MULTICANCER_ARM2_RU_AUX_FIVEFOLD')
ARMS = ('routed_ru_aux', 'routed_ru_nll')
LABELS = {'routed_ru_aux': '2 R/U + 8 aux', 'routed_ru_nll': '1 R/U + NLL only'}

# The near-zero hazard threshold.  A conditional hazard at or below this value
# is reported as zero.  The same threshold is used for every arm of every fold.
FLAT_HAZARD_EPSILON = 1e-6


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


def hazard_matrix(rows):
    """The conditional hazard of every bin, per patient.

    The stored survival column is the cumulative survival at the end of the
    bin, so the hazard of bin ``k`` is ``1 - S_k / S_{k-1}`` and ``S_{-1}`` is
    one.  Equal neighbouring survival values give a hazard of zero, and the
    floating point rounding of the stored values can produce such a segment.
    """
    if not rows:
        return np.zeros((0, 0))
    bins = 0
    for row in rows:
        bins = max(bins, sum(1 for key in row if key.startswith('survival_bin_')))
    survival = np.full((len(rows), bins), np.nan)
    for index, row in enumerate(rows):
        for b in range(bins):
            key = f'survival_bin_{b}'
            if key in row and row[key] != '':
                survival[index, b] = float(row[key])
    previous = np.concatenate([np.ones((survival.shape[0], 1)), survival[:, :-1]], axis=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = np.where(previous > 0, survival / previous, np.nan)
    return 1.0 - ratio


def arm_state(run, arm):
    """The reported metrics and the prediction statistics of one arm."""
    directory = run / arm
    report = read_json(directory / 'report.json')
    if report is None:
        return None
    last = report.get('last_validation') or {}
    rows = read_csv(directory / 'val_predictions_last.csv')
    hazards = hazard_matrix(rows)
    risk = np.array([float(row['risk']) for row in rows]) if rows else np.zeros(0)
    quartiles = np.percentile(risk, [25, 75]) if len(risk) else np.zeros(2)
    flat = (np.nanmax(hazards, axis=1) <= FLAT_HAZARD_EPSILON) if hazards.size else np.zeros(0)
    curve = report.get('validation_curve') or []
    return {
        'arm': arm,
        'model_id': report.get('model_id'),
        'training_objective': report.get('training_objective'),
        'optimizer_steps': report.get('optimizer_steps'),
        'epochs_completed': report.get('epochs_completed'),
        'stage0_sha256': report.get('stage0_sha256'),
        'plan_sha256': report.get('plan_sha256'),
        'runtime_device': (report.get('runtime') or {}).get('device'),
        'Harrell_C': last.get('c_index'),
        'IPCW_C': last.get('c_index_ipcw'),
        'validation_NLL': last.get('validation_nll'),
        'IBS': last.get('ibs'),
        'AUC': last.get('iauc'),
        'risk_IQR': float(quartiles[1] - quartiles[0]) if len(risk) else None,
        'risk_min': float(risk.min()) if len(risk) else None,
        'risk_max': float(risk.max()) if len(risk) else None,
        'near_zero_hazard_fraction': float(flat.mean()) if len(flat) else None,
        'patients_with_flat_hazard': int(flat.sum()) if len(flat) else None,
        'curve': curve,
    }


def stage0_state(run):
    """The stage-0 warmup state of the same fold."""
    directory = run / 'stage0_adaptive'
    report = read_json(directory / 'stage0.json')
    if report is None:
        return None
    validation = report.get('ru_warmup_validation') or {}
    rows = read_csv(directory / 'val_predictions_ru_warmup.csv')
    hazards = hazard_matrix(rows)
    risk = np.array([float(row['risk']) for row in rows]) if rows else np.zeros(0)
    quartiles = np.percentile(risk, [25, 75]) if len(risk) else np.zeros(2)
    flat = (np.nanmax(hazards, axis=1) <= FLAT_HAZARD_EPSILON) if hazards.size else np.zeros(0)
    return {
        'Harrell_C': validation.get('c_index'),
        'IPCW_C': validation.get('c_index_ipcw'),
        'validation_NLL': validation.get('validation_nll'),
        'IBS': validation.get('ibs'),
        'AUC': validation.get('iauc'),
        'risk_IQR': float(quartiles[1] - quartiles[0]) if len(risk) else None,
        'near_zero_hazard_fraction': float(flat.mean()) if len(flat) else None,
    }


def trajectory(curve):
    """The epoch wise validation values of one arm."""
    points = [(c.get('epoch'), c.get('Harrell_C'), c.get('NLL')) for c in curve
              if c.get('epoch') is not None]
    return sorted(points)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fold', action='append', required=True,
                        help='A fold directory name such as brca_fold2, repeatable')
    parser.add_argument('--out', help='Write the comparison as JSON to this path')
    args = parser.parse_args()

    report = {}
    for name in args.fold:
        cancer, _, fold = name.rpartition('_fold')
        run = RUN_ROOT / name
        print(f'=== {name}')
        stage0 = stage0_state(run)
        states = {arm: arm_state(run, arm) for arm in ARMS}
        available = {arm: state for arm, state in states.items() if state}
        for arm, state in available.items():
            if state['model_id'] != arm:
                raise SystemExit(f'{name}: {arm} directory holds model id {state["model_id"]}')
        if len(available) < 2:
            print(f'   only {sorted(available)} available; skipping the paired comparison')
            continue
        aux, nll = states['routed_ru_aux'], states['routed_ru_nll']
        if aux['stage0_sha256'] != nll['stage0_sha256']:
            raise SystemExit(f'{name}: the two arms did not start from the same stage-0')
        if aux['plan_sha256'] != nll['plan_sha256']:
            raise SystemExit(f'{name}: the two arms did not use the same plan')
        if aux['optimizer_steps'] != nll['optimizer_steps']:
            raise SystemExit(f'{name}: the two arms did not use the same optimizer step budget')

        header = (f"   {'state':18s} {'Harrell':>9s} {'IPCW':>9s} {'NLL':>8s} {'IBS':>7s} "
                  f"{'AUC':>7s} {'riskIQR':>9s} {'nearzero':>9s}")
        print(header)
        if stage0:
            print(f"   {'stage-0':18s} {stage0['Harrell_C']:9.4f} {stage0['IPCW_C']:9.4f} "
                  f"{stage0['validation_NLL']:8.4f} {stage0['IBS']:7.4f} {stage0['AUC']:7.4f} "
                  f"{stage0['risk_IQR']:9.4f} {stage0['near_zero_hazard_fraction']:9.4f}")
        for arm in ARMS:
            state = states[arm]
            print(f"   {LABELS[arm]:18s} {state['Harrell_C']:9.4f} {state['IPCW_C']:9.4f} "
                  f"{state['validation_NLL']:8.4f} {state['IBS']:7.4f} {state['AUC']:7.4f} "
                  f"{state['risk_IQR']:9.4f} {state['near_zero_hazard_fraction']:9.4f}")
        print(f"   {'delta (nll - aux)':18s} {nll['Harrell_C'] - aux['Harrell_C']:+9.4f} "
              f"{nll['IPCW_C'] - aux['IPCW_C']:+9.4f} "
              f"{nll['validation_NLL'] - aux['validation_NLL']:+8.4f} "
              f"{'':7s} {'':7s} "
              f"{nll['risk_IQR'] - aux['risk_IQR']:+9.4f} "
              f"{nll['near_zero_hazard_fraction'] - aux['near_zero_hazard_fraction']:+9.4f}")
        if stage0:
            for arm in ARMS:
                state = states[arm]
                print(f"   {LABELS[arm] + ' - stage-0':18s} "
                      f"{state['Harrell_C'] - stage0['Harrell_C']:+9.4f} "
                      f"{state['IPCW_C'] - stage0['IPCW_C']:+9.4f} "
                      f"{state['validation_NLL'] - stage0['validation_NLL']:+8.4f} "
                      f"{'':7s} {'':7s} "
                      f"{state['risk_IQR'] - stage0['risk_IQR']:+9.4f} "
                      f"{state['near_zero_hazard_fraction'] - stage0['near_zero_hazard_fraction']:+9.4f}")

        report[name] = {
            'stage0': stage0,
            'arms': {arm: {k: v for k, v in state.items() if k != 'curve'} for arm, state in states.items()},
            'curves': {arm: trajectory(states[arm]['curve']) for arm in ARMS if states[arm]},
            'shared': {'stage0_sha256': aux['stage0_sha256'], 'plan_sha256': aux['plan_sha256'],
                       'optimizer_steps': aux['optimizer_steps'],
                       'flat_hazard_epsilon': FLAT_HAZARD_EPSILON},
        }

    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1, ensure_ascii=False) + '\n',
                                  encoding='utf-8')
        print(f'\nwrote {args.out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
