"""Live score monitor for the multi-cancer five-fold sixth-arm queue.

The existing ``monitor_multicancer_fivefold.py`` reports progress and the
per fold summaries, but it does not put the scores themselves in one place.
This script does: it shows, for every fold that has started, the current
Harrell C and NLL of the sixth arm, the best epoch reached so far, and the
final epoch, and it aggregates the finished folds per cancer and overall.

It also answers the question the ninth-arm figure raised: the archived
0.699683 came from a legacy read-out, while a from-scratch run lands near
0.65.  The reference levels are printed so a running fold can be compared
against them while it is still going.  The reference levels are historical
measurements of one particular run, not targets, and they are not
comparable with the from-scratch numbers on any other fold or cancer.

The script only reads files.  It never starts, stops or alters a run.
"""
import argparse
import json
from pathlib import Path
import statistics
import sys

# The archived read-out of the fifth arm and the ninth-arm figure value for
# the sixth arm.  Both are legacy-attention read-outs of one archived
# encoder, so they sit on the permissive scale, not on the from-scratch
# scale this queue produces.
ARCHIVE_READOUT = {
    'archive_miib_full_query_last': 0.7020602218700476,
    'nine_arm_figure_arm6_last': 0.6996830427892234,
    'archive_best_over_30_epochs': 0.7218700475435816,
}
# The from-scratch strict value measured on this fold before the queue was
# restarted, and the acceptance report's seed sweep on the same cohort.
FROM_SCRATCH = {
    'blca_fold0_strict_fp32': 0.6513470681458003,
    'acceptance_seed3': 0.659271,
    'acceptance_seed17': 0.593502,
    'acceptance_seed29': 0.572900,
}


def read_json_lines(path):
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding='utf-8', errors='replace').splitlines():
        line = line.strip()
        if line.startswith('{') and line.endswith('}'):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def mean_sd(values):
    values = [v for v in values if v is not None]
    if not values:
        return None, None
    if len(values) == 1:
        return float(values[0]), 0.0
    return float(statistics.fmean(values)), float(statistics.stdev(values))


def fold_curve(run_dir):
    """Return the sixth arm's per epoch validation curve for one fold.

    The running log carries one JSON line per epoch.  A finished fold also
    has the curve in its report, which is authoritative because the log is
    only a stream of the same records.
    """
    report = run_dir / 'miib_full_query' / 'report.json'
    if report.is_file():
        try:
            data = json.loads(report.read_text(encoding='utf-8'))
            curve = data.get('validation_curve') or []
            if curve:
                return [dict(epoch=p.get('epoch'), Harrell_C=p.get('Harrell_C'),
                             NLL=p.get('NLL')) for p in curve], 'complete'
        except (OSError, json.JSONDecodeError):
            pass
    rows = read_json_lines(run_dir / 'miib_full_query.log')
    curve = [dict(epoch=r.get('epoch'), Harrell_C=r.get('Harrell_C'), NLL=r.get('NLL'))
             for r in rows if r.get('stage') == 'supervised_validation'
             and r.get('Harrell_C') is not None]
    if not curve:
        return [], 'not started'
    return curve, 'running'


def stage_progress(run_dir):
    """Report how far the fold got in each of the two stages."""
    plan_path = run_dir / 'plan.json'
    ssl_budget = probe_budget = None
    if plan_path.is_file():
        try:
            plan = json.loads(plan_path.read_text(encoding='utf-8'))
            ssl_budget = (plan.get('miib_settings') or {}).get('ssl_epochs')
            probe_budget = (plan.get('settings') or {}).get('epochs')
        except (OSError, json.JSONDecodeError):
            pass
    rows = read_json_lines(run_dir / 'miib_full_query.log')
    ssl = [r for r in rows if r.get('stage') == 'miib_ssl']
    probe = [r for r in rows if r.get('stage') == 'miib_probe']
    reference = read_json_lines(run_dir / 'reference.log')
    parts = []
    if reference:
        parts.append(f'reference {len(reference)}/30')
    if ssl:
        parts.append(f'SSL {len(ssl)}/{ssl_budget}' if ssl_budget else f'SSL {len(ssl)}')
    if probe:
        parts.append(f'probe {len(probe)}/{probe_budget}' if probe_budget else f'probe {len(probe)}')
    return '  '.join(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default='/data1/decur_runs/MULTICANCER_5FOLD_RUNS')
    parser.add_argument('--all', action='store_true',
                        help='List the folds that have not started yet.')
    parser.add_argument('--follow', action='store_true',
                        help='Refresh until every fold is complete.')
    parser.add_argument('--interval', type=int, default=30)
    args = parser.parse_args()

    root = Path(args.root)
    if not root.is_dir():
        print(f'no such root: {root}', file=sys.stderr)
        return 1

    while True:
        print('=' * 78)
        print(f'BLCA/KIRC/LUAD/HNSC/SKCM  five-fold  sixth arm  '
              f'(SSL 30 + probe 35, from scratch, strict)')
        print('=' * 78)

        fold_dirs = sorted(d for d in root.glob('*_fold*') if d.is_dir())
        results = []
        for run_dir in fold_dirs:
            curve, status = fold_curve(run_dir)
            label = run_dir.name
            if not curve:
                if args.all:
                    print(f'{label:14s} not started')
                continue
            last = curve[-1]
            best = max(curve, key=lambda p: (p['Harrell_C'] if p['Harrell_C'] is not None
                                             else float('-inf')))
            stages = stage_progress(run_dir)
            mark = 'DONE' if status == 'complete' else '....'
            print(f'{label:14s} {mark} ep{last["epoch"]:>3}  '
                  f'C={last["Harrell_C"]:.6f}  NLL={last["NLL"]:.6f}  '
                  f'best={best["Harrell_C"]:.6f}@ep{best["epoch"]:>3}   {stages}')
            results.append((label, last, best))

        # Aggregate the folds that have a final epoch value.
        print('-' * 78)
        by_cancer = {}
        for label, last, best in results:
            cancer = label.rpartition('_fold')[0]
            by_cancer.setdefault(cancer, []).append(last['Harrell_C'])
        for cancer in sorted(by_cancer):
            values = by_cancer[cancer]
            mean, sd = mean_sd(values)
            print(f'{cancer:8s} {len(values)} fold(s)  C={mean:.6f} ± {sd:.6f}   '
                  f'{[round(v, 4) for v in values]}')
        if results:
            mean, sd = mean_sd([last['Harrell_C'] for _, last, _ in results])
            nmean, nsd = mean_sd([last['NLL'] for _, last, _ in results])
            print(f'{"overall":8s} {len(results)} fold(s)  C={mean:.6f} ± {sd:.6f}  '
                  f'NLL={nmean:.6f} ± {nsd:.6f}   (fold level, equal weight per fold)')

        print('-' * 78)
        print('reference levels, historical measurements, not targets:')
        for name, value in ARCHIVE_READOUT.items():
            print(f'  legacy read-out        {name:32s} {value:.6f}')
        for name, value in FROM_SCRATCH.items():
            print(f'  from-scratch strict     {name:32s} {value:.6f}')
        print(f'complete folds: {len(results)}/{len(fold_dirs)}')

        if not args.follow:
            return 0
        if len(results) >= 25:
            return 0
        import time
        print()
        time.sleep(args.interval)
        print('\033[2J\033[H', end='')


if __name__ == '__main__':
    sys.exit(main())
