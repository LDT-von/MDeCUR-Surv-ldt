#!/usr/bin/env python3
"""Live monitor for the remaining multi-cancer five-fold runs.

Two parts.

The score table answers one question per fold: what is the best epoch
score, and what is the score of the last epoch.  Nothing else is printed,
because the protocol selects the last epoch and the distance between the two
is the only thing worth watching while the queue runs.

The live section answers "is it stuck?".  A training run spends most of its
time in stages that write nothing to the log: loading the patch features
from disk, fitting the parity reference, and running the stage-0 warmup.
A log that has not changed for ten minutes looks exactly like a hang.  So
the live section reports the process CPU time and the bytes it has read, and
the change in both since the previous snapshot.  Those counters advance
while the log is silent, which separates "working" from "hung" without
guessing.

A fold that is still training is read from its log, so the numbers move
while it runs.  A fold that already finished is read from its report.  A
running fold is marked as such, because its last epoch is not the
preselected epoch yet.

The monitor only reads files and process counters.  It never writes into a
run directory and it never touches a protocol constant.

Usage::

    python scripts/monitor_arm2_new_cancers.py
    python scripts/monitor_arm2_new_cancers.py --watch --interval 30
    python scripts/monitor_arm2_new_cancers.py --cancer brca
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

MAIN_ARM = 'routed_ru_aux'
EPOCH_BUDGET = 35
REFERENCE_EPOCHS = 30
STAGE0_EPOCHS = 10
CANCERS = ('brca', 'coadread', 'lusc', 'stad', 'ucec')

CLOCK_TICKS = os.sysconf('SC_CLK_TCK')


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return None


def json_lines(path):
    """Yield the complete JSON objects of a log file.

    The log is appended while the run trains, so the last line can be
    truncated.  Only complete lines that parse are used, so a partial line
    is ignored instead of raising.
    """
    try:
        text = Path(path).read_text(encoding='utf-8', errors='replace')
    except OSError:
        return
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith('{'):
            continue
        try:
            yield json.loads(line)
        except json.JSONDecodeError:
            continue


def curve_from_log(path):
    """Read the validation curve of a running fold from its log."""
    curve = []
    for record in json_lines(path):
        if record.get('stage') != 'supervised_validation':
            continue
        if record.get('epoch') is None or record.get('Harrell_C') is None:
            continue
        curve.append((record['epoch'], record['Harrell_C'], record.get('NLL')))
    return curve


# ---------------------------------------------------------------- processes


def process_table():
    """Find the training processes and describe what each one is doing.

    The command line of the runner carries the device and the output
    directory, and the output directory carries the fold.  Reading the live
    command lines keeps the mapping correct when several queues run at the
    same time on different devices.
    """
    processes = {}
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit():
            continue
        try:
            raw = (entry / 'cmdline').read_bytes()
        except OSError:
            continue
        parts = [p for p in raw.decode('utf-8', 'replace').split('\0') if p]
        if not parts:
            continue
        joined = ' '.join(parts)
        if 'train_pathway_parity' in joined:
            kind = 'reference'
        elif 'comparison_fold0' in joined and ' plan ' in f' {joined} ':
            kind = 'plan'
        elif 'comparison_fold0' in joined:
            kind = 'main'
        else:
            continue
        device = model = out = None
        for index, part in enumerate(parts):
            if part == '--device' and index + 1 < len(parts):
                device = parts[index + 1]
            elif part == '--out' and index + 1 < len(parts):
                out = parts[index + 1]
            elif part == '--model' and index + 1 < len(parts):
                model = parts[index + 1]
        if not out:
            continue
        directory = Path(out).parent
        if directory.parent.name.endswith('_fold'):
            fold_dir = directory.parent
        else:
            fold_dir = directory
        info = {'pid': int(entry.name), 'kind': kind, 'device': device,
                'model': model, 'out': out, 'fold_dir': fold_dir.name,
                'cpu': 0.0, 'rchar': 0}
        info['cpu'] = cpu_seconds(info['pid'])
        info['rchar'] = read_bytes(info['pid'])
        processes[fold_dir.name] = info
    return processes


def cpu_seconds(pid):
    """The accumulated user plus system CPU time of a process, in seconds."""
    try:
        stat = Path(f'/proc/{pid}/stat').read_text()
    except OSError:
        return 0.0
    # The command name is in parentheses and can contain spaces, so the
    # fields after the closing parenthesis are counted from there.
    tail = stat[stat.rindex(')') + 2:].split()
    try:
        ticks = int(tail[11]) + int(tail[12])
    except (IndexError, ValueError):
        return 0.0
    return ticks / CLOCK_TICKS


def read_bytes(pid):
    """The number of bytes the process has read from the file system."""
    try:
        text = Path(f'/proc/{pid}/io').read_text()
    except OSError:
        return 0
    for line in text.splitlines():
        if line.startswith('rchar:'):
            try:
                return int(line.split()[1])
            except (IndexError, ValueError):
                return 0
    return 0


# ------------------------------------------------------------------- folds


def fold_state(directory):
    """Describe one fold directory: what stage it is in and how far along."""
    state = {'stage': 'pending', 'epoch': 0, 'total': 0, 'best_C': None,
             'best_epoch': None, 'last_C': None, 'nll': None, 'log': None}

    if not directory.is_dir():
        return state

    report = read_json(directory / MAIN_ARM / 'report.json')
    if report is not None:
        state['stage'] = 'done'
        state['epoch'] = report.get('last_epoch') or 0
        state['total'] = state['epoch']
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
        state['stage'] = 'main'
        state['epoch'] = curve[-1][0]
        state['total'] = EPOCH_BUDGET
        state['last_C'] = curve[-1][1]
        state['nll'] = curve[-1][2]
        best = max(curve, key=lambda p: p[1])
        state['best_C'], state['best_epoch'] = best[1], best[0]
        state['log'] = directory / f'{MAIN_ARM}.log'
        return state

    stage0 = directory / 'stage0_adaptive'
    if stage0.is_dir():
        state['stage'] = 'stage0'
        state['total'] = STAGE0_EPOCHS
        # Stage 0 is five R/U warmup epochs followed by five teacher epochs.
        # Both are logged, so the teacher epochs are counted as well.
        warmup = sum(1 for record in json_lines(stage0.with_suffix('.log'))
                     if record.get('stage') == 'ru_warmup')
        teacher = sum(1 for record in json_lines(stage0.with_suffix('.log'))
                      if record.get('stage') == 'teacher')
        state['epoch'] = warmup + teacher
        state['log'] = stage0.with_suffix('.log')
        if (stage0 / 'checkpoint.pt').is_file():
            # The stage-0 checkpoint is written only when the whole stage 0
            # is finished, so the fold is about to enter the main run.
            state['stage'] = 'stage0-done'
        return state

    reference = directory / 'reference'
    if reference.is_dir() or (directory / 'reference.log').exists():
        state['stage'] = 'reference'
        state['total'] = REFERENCE_EPOCHS
        epochs = sum(1 for record in json_lines(directory / 'reference.log')
                     if record.get('epoch') is not None)
        state['epoch'] = epochs
        state['log'] = directory / 'reference.log'
        return state

    return state


# ---------------------------------------------------------------- printing


def bar(done, total, width=24):
    if not total:
        return ' ' * width
    filled = int(round(width * min(done, total) / total))
    return '#' * filled + '.' * (width - filled)


def human_seconds(value):
    if value is None:
        return '-'
    value = int(value)
    if value < 60:
        return f'{value}s'
    if value < 3600:
        return f'{value // 60}m{value % 60:02d}s'
    return f'{value // 3600}h{(value % 3600) // 60:02d}m'


def print_table(states):
    header = (f"{'cancer':9s} {'fold':>4s} {'gpu':>6s} {'stage':>13s} {'ep':>4s} "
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
        print(f'{s["cancer"]:9s} {s["fold"]:4d} {gpu:>6s} {s["stage"]:>13s} {s["epoch"]:4d} '
              f'{best:>9s} {best_ep:>4s} {last:>9s} {nll:>9s} {gap:>7s}')


def print_live(states, processes, previous, elapsed):
    """Show what each running fold is doing and prove that it is advancing.

    The deltas since the previous snapshot are the point of this section.
    A fold whose log has been quiet for a long time can still be busy: the
    process keeps burning CPU and keeps reading the patch features.  The
    deltas show that, and the epoch counter shows how far the fold has come.
    """
    active = [s for s in states if s.get('pid')]
    if not active:
        print('no fold is currently training')
        return
    print()
    for s in active:
        info = processes[s['fold_dir']]
        prior = previous.get(s['fold_dir'])
        cpu_delta = info['cpu'] - prior['cpu'] if prior else None
        io_delta = info['rchar'] - prior['rchar'] if prior else None
        epoch_delta = s['epoch'] - prior['epoch'] if prior else None
        log_age = (time.time() - s['log_mtime']) if s.get('log_mtime') else None
        rate = None
        if prior and epoch_delta and elapsed:
            rate = elapsed / epoch_delta
        eta = None
        if rate and s['total'] > s['epoch']:
            eta = rate * (s['total'] - s['epoch'])

        print(f"{s['cancer']} fold{s['fold']}  gpu={s.get('gpu') or '?'}  "
              f"stage={s['stage']}  pid={info['pid']}")
        print(f"  progress   [{bar(s['epoch'], s['total'])}] "
              f"{s['epoch']}/{s['total']} epoch"
              + (f"   rate {human_seconds(rate)}/epoch" if rate else '')
              + (f"   eta {human_seconds(eta)}" if eta else ''))
        print(f"  cpu time   {human_seconds(info['cpu'])} total"
              + (f"   +{human_seconds(cpu_delta)} since last snapshot"
                 if cpu_delta is not None else ''))
        print(f"  disk read  {info['rchar'] / 1e9:.1f} GB total"
              + (f"   +{io_delta / 1e6:.0f} MB since last snapshot"
                 if io_delta is not None else ''))
        print(f"  log age    {human_seconds(log_age) if log_age is not None else '-'}"
              + (f"   epoch +{epoch_delta}" if epoch_delta is not None else ''))
        print()


def print_rollup(states):
    """One line per cancer, over the folds that already have a last epoch."""
    print()
    for cancer in CANCERS:
        subset = [s for s in states if s['cancer'] == cancer]
        done = [s for s in subset if s['stage'] == 'done']
        if not done:
            running = [s for s in subset if s.get('pid')]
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


def collect(root, cancers):
    """Read every fold of every requested cancer and attach the live process."""
    processes = process_table()
    states = []
    for cancer in cancers:
        for fold in range(5):
            directory = root / f'{cancer}_fold{fold}'
            state = fold_state(directory)
            state['cancer'] = cancer
            state['fold'] = fold
            state['fold_dir'] = directory.name
            info = processes.get(directory.name)
            if info is not None:
                state['pid'] = info['pid']
                state['gpu'] = info['device']
                state['kind'] = info['kind']
                log = state.get('log')
                if log is None:
                    log = Path(info['out'])
                try:
                    state['log_mtime'] = log.stat().st_mtime
                except OSError:
                    state['log_mtime'] = None
            states.append(state)
    return states, processes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default='/data1/decur_runs/MULTICANCER_ARM2_RU_AUX_FIVEFOLD')
    parser.add_argument('--cancer', action='append',
                        help='Limit the table to these cancers, repeatable')
    parser.add_argument('--interval', type=int, default=30)
    parser.add_argument('--watch', action='store_true',
                        help='Keep printing snapshots until interrupted')
    args = parser.parse_args()

    root = Path(args.root)
    if not root.is_dir():
        print(f'No run root at {root}', file=sys.stderr)
        return 1
    cancers = args.cancer or list(CANCERS)

    previous = {}
    last_snapshot = time.time()
    while True:
        states, processes = collect(root, cancers)
        now = time.time()
        elapsed = now - last_snapshot
        print(f'\n===== {time.strftime("%Y-%m-%d %H:%M:%S")} =====')
        print_table(states)
        print_live(states, processes, previous, elapsed)
        print_rollup(states)

        previous = {}
        for s in states:
            info = processes.get(s['fold_dir'])
            if info is not None:
                previous[s['fold_dir']] = {'cpu': info['cpu'], 'rchar': info['rchar'],
                                           'epoch': s['epoch']}
        last_snapshot = now
        if not args.watch:
            return 0
        time.sleep(args.interval)


if __name__ == '__main__':
    sys.exit(main())
