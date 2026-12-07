#!/usr/bin/env python3
"""Live monitor for the remaining multi-cancer five-fold runs.

The table answers one question per fold: what is the best epoch score, and
what is the score of the last epoch.  Nothing else is printed, because the
protocol selects the last epoch and the distance between the two is the
only thing worth watching while the queue runs.

A fold that is still training is read from its log, so the numbers move
while it runs.  A fold that already finished is read from its report.  A
running fold is marked as such, because its last epoch is not the
preselected epoch yet.

The monitor only reads files.  It never writes into a run directory and it
never touches a protocol constant.

Usage::

    python scripts/monitor_arm2_new_cancers.py
    python scripts/monitor_arm2_new_cancers.py --watch --interval 300
    python scripts/monitor_arm2_new_cancers.py --cancer brca
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

MAIN_ARM = 'routed_ru_aux'
EPOCH_BUDGET = 35
CANCERS = ('brca', 'coadread', 'lusc', 'stad', 'ucec')


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return None


def curve_from_log(path):
    """Read the validation curve of a running fold from its log.

    The log is appended while the run trains, so the last line can be
    truncated.  A line is used only when it is complete JSON and carries a
    validation stage, so a partial line is ignored.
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
        curve.append((record['epoch'], record['Harrell_C'], record.get('NLL')))
    return curve


def fold_scores(root, cancer, fold):
    """Return the best and the last epoch score of one fold."""
    directory = root / f'{cancer}_fold{fold}'
    state = {'cancer': cancer, 'fold': fold, 'state': 'pending',
             'last_epoch': 0, 'best_C': None, 'best_epoch': None,
             'last_C': None, 'nll': None}

    if not directory.is_dir():
        return state

    report = read_json(directory / MAIN_ARM / 'report.json')
    if report is not None:
        state['state'] = 'done'
        state['last_epoch'] = report.get('last_epoch') or 0
        last = report.get('last_validation') or {}
        state['last_C'] = last.get('c_index')
        state['nll'] = last.get('validation_nll')
        curve = [(c.get('epoch'), c.get('Harrell_C'))
                 for c in (report.get('validation_curve') or [])
                 if c.get('epoch') is not None and c.get('Harrell_C') is not None]
        if curve:
            best = max(curve, key=lambda p: p[1])
            state['best_C'], state['best_epoch'] = best[1], best[0]
        return state

    curve = curve_from_log(directory / f'{MAIN_ARM}.log')
    if curve:
        state['state'] = 'running'
        state['last_epoch'] = curve[-1][0]
        state['last_C'] = curve[-1][1]
        state['nll'] = curve[-1][2]
        best = max(curve, key=lambda p: p[1])
        state['best_C'], state['best_epoch'] = best[1], best[0]
        return state

    if (directory / 'stage0_adaptive').is_dir():
        state['state'] = 'stage-0'
    return state


def running_devices(root):
    """Map each running fold directory to the device that trains it.

    The mapping is read from the live command lines, so it stays correct
    when several queues run at the same time on different devices.  A fold
    that is not running simply has no entry.
    """
    devices = {}
    proc = Path('/proc')
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            raw = (entry / 'cmdline').read_bytes()
        except OSError:
            continue
        parts = [p for p in raw.decode('utf-8', 'replace').split('\0') if p]
        if not any('comparison_fold0' in p or 'train_pathway_parity' in p
                   for p in parts):
            continue
        device = out = None
        for index, part in enumerate(parts):
            if part == '--device' and index + 1 < len(parts):
                device = parts[index + 1]
            if part == '--out' and index + 1 < len(parts):
                out = parts[index + 1]
        if not out:
            continue
        try:
            directory = Path(out).parent
        except (OSError, ValueError):
            continue
        if root in directory.parents or directory.parent == root:
            devices[directory.name] = device or '?'
    return devices


def print_table(states):
    header = (f"{'cancer':9s} {'fold':>4s} {'gpu':>6s} {'state':>8s} {'ep':>4s} "
              f"{'best C':>9s} {'@ep':>4s} {'last C':>9s} {'last NLL':>9s} {'gap':>7s}")
    print(header)
    print('-' * len(header))
    for s in states:
        best = f'{s["best_C"]:.6f}' if s['best_C'] is not None else '-'
        last = f'{s["last_C"]:.6f}' if s['last_C'] is not None else '-'
        nll = f'{s["nll"]:.4f}' if s['nll'] is not None else '-'
        gap = ('-' if s['best_C'] is None or s['last_C'] is None
               else f'{s["best_C"] - s["last_C"]:+.4f}')
        best_ep = str(s['best_epoch']) if s['best_epoch'] is not None else '-'
        gpu = s.get('gpu') or '-'
        print(f'{s["cancer"]:9s} {s["fold"]:4d} {gpu:>6s} {s["state"]:>8s} {s["last_epoch"]:4d} '
              f'{best:>9s} {best_ep:>4s} {last:>9s} {nll:>9s} {gap:>7s}')


def print_rollup(states):
    """One line per cancer, over the folds that already have a last epoch."""
    print()
    for cancer in CANCERS:
        subset = [s for s in states if s['cancer'] == cancer]
        done = [s for s in subset if s['state'] == 'done']
        if not done:
            running = [s for s in subset if s['state'] == 'running']
            note = (f'{len(running)} fold(s) running' if running
                    else 'not started')
            print(f'{cancer:9s} {note}')
            continue
        last = [s['last_C'] for s in done if s['last_C'] is not None]
        best = [s['best_C'] for s in done if s['best_C'] is not None]
        mean = sum(last) / len(last)
        gap = (sum(best) / len(best) - mean) if best else None
        spread = (max(last) - min(last)) if len(last) > 1 else 0.0
        print(f'{cancer:9s} {len(done)}/5 done   mean last C {mean:.4f}   '
              f'mean best C {sum(best) / len(best):.4f}   '
              f'gap {gap:+.4f}   spread {spread:.4f}')
    print()
    print('A running fold is left out of the rollup, because its last epoch is')
    print('not the preselected epoch.  The gap column is the best epoch score')
    print('minus the last epoch score: a large gap means the 35 epoch budget')
    print('overshoots for that cancer.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default='/data1/decur_runs/MULTICANCER_ARM2_RU_AUX_FIVEFOLD')
    parser.add_argument('--cancer', action='append',
                        help='Limit the table to these cancers, repeatable')
    parser.add_argument('--interval', type=int, default=300)
    parser.add_argument('--watch', action='store_true',
                        help='Keep printing snapshots until interrupted')
    args = parser.parse_args()

    root = Path(args.root)
    if not root.is_dir():
        print(f'No run root at {root}', file=sys.stderr)
        return 1
    cancers = args.cancer or list(CANCERS)

    while True:
        devices = running_devices(root)
        states = []
        for cancer in cancers:
            for fold in range(5):
                state = fold_scores(root, cancer, fold)
                state['gpu'] = devices.get(f'{cancer}_fold{fold}')
                states.append(state)
        print(f'\n===== {time.strftime("%Y-%m-%d %H:%M:%S")} =====')
        print_table(states)
        print_rollup(states)
        if not args.watch:
            return 0
        time.sleep(args.interval)


if __name__ == '__main__':
    sys.exit(main())
