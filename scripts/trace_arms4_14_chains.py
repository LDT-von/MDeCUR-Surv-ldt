#!/usr/bin/env python3
"""Trace *why* each module is in the arm 4-14 closure: show the import chains."""
import subprocess
from pathlib import Path

from compute_arms4_14_closure import REPO, REFS, STDLIB, source_of, local_imports

SEEDS = [
    'comparison_fold0', 'comparison_routed', 'comparison_miib', 'comparison_miib_readout',
    'comparison_ru_miib_suite', 'comparison_ru_miib_runner', 'comparison_ru_miib_interaction',
    'comparison_ru_miib_source', 'comparison_ru_miib_views',
    'comparison_routed_curves', 'comparison_epoch_stats',
]


def parents_of(mod):
    """Which modules import `mod`."""
    out = []
    for ref in REFS:
        listing = subprocess.run(['git', '-C', str(REPO), 'ls-tree', '-r', '--name-only', ref],
                                 capture_output=True, text=True).stdout.split()
        for path in listing:
            if not path.endswith('.py'):
                continue
            name = path[:-3].replace('/', '.')
            if name.endswith('.__init__'):
                name = name[:-9]
            text = source_of(name)
            if text and mod in local_imports(text):
                out.append((name, ref))
    return out


def chain_to_targets(targets):
    """BFS from seeds, recording the first path that reaches each target."""
    from collections import deque
    paths = {s: [s] for s in SEEDS}
    queue = deque(SEEDS)
    found = {}
    while queue:
        mod = queue.popleft()
        if mod in found:
            continue
        text = source_of(mod)
        if not text:
            continue
        for dep in sorted(local_imports(text)):
            if dep in STDLIB:
                continue
            if dep not in paths:
                paths[dep] = paths[mod] + [dep]
                queue.append(dep)
        for t in targets:
            if t not in found and t in paths:
                found[t] = paths[t]
    return found, paths


if __name__ == '__main__':
    interesting = ['comparison_morphid', 'comparison_camr', 'comparison_camr_official',
                   'comparison_sources', 'comparison_miib', 'comparison_routed',
                   'cancer_morphid_model', 'morphid_probe', 'dense_routed_baseline',
                   'dense_three_features', 'cancer_parity', 'cancer_dense_model',
                   'comparison_ru_miib_suite', 'comparison_ru_miib_runner',
                   'comparison_miib_readout', 'comparison_fold0']
    found, paths = chain_to_targets(interesting)
    for t in interesting:
        if t in paths:
            chain = ' -> '.join(paths[t])
            src = source_of(t)
            where = 'main' if src else '?'
            print(f'{t:32s} [{where}] {chain}')
        else:
            print(f'{t:32s} NOT REACHED')
