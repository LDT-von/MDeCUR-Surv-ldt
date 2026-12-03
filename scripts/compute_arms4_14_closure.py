#!/usr/bin/env python3
"""Compute the transitive local-module dependency closure for the arm 4-14 suite.

Read-only: resolves module sources through `git show` so the live worktree is
never modified.
"""
import re
import subprocess
from pathlib import Path

REPO = Path('/data1/MDeCUR-Surv-ldt')
REFS = ['main', '4e0f3f5']  # main carries arm 4/5, 4e0f3f5 carries arms 6-14

STDLIB = set('''argparse ast asyncio base64 collections copy csv dataclasses datetime enum
functools hashlib io itertools json math os pathlib pickle platform random re shutil
subprocess sys tempfile textwrap time typing unittest warnings weakref'''.split())


def source_of(module):
    for ref in REFS:
        out = subprocess.run(['git', '-C', str(REPO), 'show', f'{ref}:{module}.py'],
                             capture_output=True, text=True)
        if out.returncode == 0:
            return out.stdout
    return None


def local_imports(text):
    found = set()
    for match in re.finditer(r'^\s*(?:from|import)\s+([A-Za-z_][\w]*)', text, re.M):
        name = match.group(1)
        if name not in STDLIB and not name.startswith('_'):
            found.add(name)
    return found


def closure(seeds):
    seen, pending, edges = set(), list(seeds), {}
    while pending:
        mod = pending.pop()
        if mod in seen:
            continue
        text = source_of(mod)
        if text is None:
            edges[mod] = None  # missing
            seen.add(mod)
            continue
        deps = local_imports(text)
        edges[mod] = deps
        seen.add(mod)
        for dep in deps:
            if dep not in seen:
                pending.append(dep)
    return seen, edges


if __name__ == '__main__':
    seeds = [
        # arm 4/5 live in the routed + miib comparison entries
        'comparison_fold0', 'comparison_routed', 'comparison_miib', 'comparison_miib_readout',
        # arms 6-14
        'comparison_ru_miib_suite', 'comparison_ru_miib_runner', 'comparison_ru_miib_interaction',
        'comparison_ru_miib_source', 'comparison_ru_miib_views',
        # reporting / scripts
        'comparison_routed_curves', 'comparison_epoch_stats',
    ]
    seen, edges = closure(seeds)
    missing = sorted(m for m, d in edges.items() if d is None)
    present = sorted(m for m in seen if edges[m] is not None)
    print('=== 依赖闭包: 存在的模块 ===')
    for m in present:
        print(' ', m)
    print('\n=== 缺失(需从别处找) ===')
    for m in missing:
        print(' ', m)
    print(f'\n合计 present={len(present)} missing={len(missing)}')
