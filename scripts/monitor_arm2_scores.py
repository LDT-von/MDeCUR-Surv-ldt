"""Live score monitor for the multi-cancer five-fold runs of the main method.

The main method is ``routed_ru_aux``: a stage-0 warmup followed by 35
supervised continuation epochs with the eight stage-0 auxiliary losses.  The
monitor reads the run directory while the training is still going on, so it
reports the epoch-level validation curve of a fold that has not finished yet
and marks it as unfinished.

It reads three kinds of artefacts:

``<fold>/routed_ru_aux.log``
    the per epoch validation lines of the running continuation.  A line is
    used only when it parses as JSON and carries a ``supervised_validation``
    stage, so a partial line at the end of the file is ignored.

``<fold>/routed_ru_aux/report.json``
    the final report of a finished fold.  It carries the preselected last
    epoch metrics and the whole validation curve.

``<fold>/summary.json``
    the per fold aggregation written by the summary script.

Nothing here trains, writes to a run directory or changes a protocol
constant.  It only reads files and prints a table, so it is safe to run
while the queue is training.

Usage:
    python scripts/monitor_arm2_scores.py [--root DIR] [--interval N] [--watch]

With ``--watch`` the monitor repeats until it is interrupted.  Without it the
monitor prints one snapshot and exits.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

MAIN_ARM = 'routed_ru_aux'
EPOCH_BUDGET = 35
# The cancers that the queue still has to run.  The completed BLCA rows are
# kept in the same table so every number is read under one convention.
CANCERS = ('blca', 'kirc', 'luad', 'hnsc', 'skcm')


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return None


def read_curve_from_log(path):
    """Read the validation curve of a running fold from its log.

    The log is appended while the run trains, so the last line can be
    truncated.  A line is used only when it is complete JSON with a
    validation stage.
    """
    curve = []
    try:
        text = Path(path).read_text(encoding='utf-8', errors='replace')
    except OSError:
        return curve
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith('{'):
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if record.get('stage') != 'supervised_validation':
            continue
        if record.get('epoch') is None or record.get('Harrell_C') is None:
            continue
        curve.append({'epoch': record['epoch'],
                      'Harrell_C': record['Harrell_C'],
                      'NLL': record.get('NLL')})
    return curve


def fold_state(root, cancer, fold):
    """Collect everything known about one fold."""
    directory = root / f'{cancer}_fold{fold}'
    state = {'cancer': cancer, 'fold': fold, 'state': 'pending',
             'last_epoch': 0, 'last_C': None, 'last_NLL': None,
             'best_C': None, 'best_epoch': None, 'curve': []}
    if not directory.is_dir():
        return state
    if not (directory / 'plan_adaptive.json').is_file():
        state['state'] = 'no plan'
        return state

    report = read_json(directory / MAIN_ARM / 'report.json')
    if report is not None:
        state['state'] = 'done'
        last = report.get('last_validation') or {}
        state['last_epoch'] = report.get('last_epoch') or 0
        state['last_C'] = last.get('c_index')
        state['last_NLL'] = last.get('validation_nll')
        state['best_C'] = (report.get('validation_curve') or [{}])[0].get('Harrell_C')
        curve = report.get('validation_curve') or []
        points = [(c.get('epoch'), c.get('Harrell_C'), c.get('NLL')) for c in curve]
        state['curve'] = [p for p in points if p[0] is not None]
        if state['curve']:
            best = max(state['curve'], key=lambda p: p[1])
            state['best_C'], state['best_epoch'] = best[1], best[0]
        return state

    # The fold is still running.  The log holds the curve so far.
    curve = read_curve_from_log(directory / f'{MAIN_ARM}.log')
    state['curve'] = curve
    if curve:
        state['state'] = 'running'
        state['last_epoch'] = curve[-1][0]
        state['last_C'] = curve[-1][1]
        state['last_NLL'] = curve[-1][2]
        best = max(curve, key=lambda p: p[1])
        state['best_C'], state['best_epoch'] = best[1], best[0]
    elif (directory / 'stage0_adaptive').is_dir():
        state['state'] = 'stage-0'
    return state


def mean_sd(values):
    values = [v for v in values if v is not None]
    if not values:
        return None, None
    if len(values) == 1:
        return float(values[0]), 0.0
    m = sum(values) / len(values)
    var = sum((v - m) ** 2 for v in values) / (len(values) - 1)
    return m, var ** 0.5


def print_table(states):
    print(f"{'cancer':8s} {'fold':>4s} {'state':>9s} {'ep':>4s} "
          f"{'last C':>9s} {'last NLL':>9s} {'best C':>9s} {'best ep':>7s}")
    print('-' * 72)
    for s in states:
        last_c = f'{s["last_C"]:.6f}' if s['last_C'] is not None else '-'
        last_n = f'{s["last_NLL"]:.4f}' if s['last_NLL'] is not None else '-'
        best_c = f'{s["best_C"]:.6f}' if s['best_C'] is not None else '-'
        best_e = str(s['best_epoch']) if s['best_epoch'] is not None else '-'
        print(f'{s["cancer"]:8s} {s["fold"]:4d} {s["state"]:>9s} {s["last_epoch"]:4d} '
              f'{last_c:>9s} {last_n:>9s} {best_c:>9s} {best_e:>7s}')


def print_per_cancer(states):
    print()
    print(f"{'cancer':8s} {'folds':>6s} {'mean last C':>12s} {'sd':>9s} "
          f"{'mean best C':>12s} {'sd':>9s}")
    print('-' * 62)
    for cancer in CANCERS:
        subset = [s for s in states if s['cancer'] == cancer]
        if not subset:
            continue
        done = [s for s in subset if s['state'] == 'done']
        if not done:
            print(f'{cancer:8s} {0:6d} {"(no finished fold yet)":>12s}')
            continue
        c_mean, c_sd = mean_sd([s['last_C'] for s in done])
        b_mean, b_sd = mean_sd([s['best_C'] for s in done])
        print(f'{cancer:8s} {len(done):6d} {c_mean:12.6f} {c_sd:9.6f} '
              f'{b_mean:12.6f} {b_sd:9.6f}')
    print()
    print('A running fold is excluded from the per cancer aggregate, because its')
    print('last epoch is not the preselected epoch.  The aggregate therefore uses')
    print('only finished folds, with equal weight per fold.')


def print_progress(states):
    total = len(CANCERS) * 5
    done = sum(1 for s in states if s['state'] == 'done')
    running = [s for s in states if s['state'] in ('running', 'stage-0')]
    print(f'folds finished: {done}/{total}')
    for s in running:
        extra = f'epoch {s["last_epoch"]}/{EPOCH_BUDGET}' if s['last_epoch'] else 'stage-0'
        print(f'  in flight: {s["cancer"]} fold{s["fold"]} ({extra})')


def snapshot(root):
    states = []
    for cancer in CANCERS:
        for fold in range(5):
            states.append(fold_state(root, cancer, fold))
    return states


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default='/data1/decur_runs/MULTICANCER_ARM2_RU_AUX_FIVEFOLD')
    parser.add_argument('--interval', type=int, default=300,
                        help='Seconds between two snapshots in watch mode')
    parser.add_argument('--watch', action='store_true',
                        help='Keep printing snapshots until interrupted')
    args = parser.parse_args()
    root = Path(args.root)
    if not root.is_dir():
        print(f'No run root at {root}', file=sys.stderr)
        return 1
    while True:
        states = snapshot(root)
        print(f'\n===== {time.strftime("%Y-%m-%d %H:%M:%S")} =====')
        print_table(states)
        print_progress(states)
        print_per_cancer(states)
        if not args.watch:
            return 0
        time.sleep(args.interval)


if __name__ == '__main__':
    sys.exit(main())
