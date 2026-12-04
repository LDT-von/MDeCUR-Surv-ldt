#!/usr/bin/env python3
"""Print the progress of the nested outer-test run over the folds.

For every fold the monitor reads the run log of the running fold and the
``selection.json`` of a finished fold, so it never has to open the patient
data itself.
"""
import json
import re
from pathlib import Path

ROOT = Path('/data1/decur_runs/BLCA_NESTED_ARM2_RUNS')
EPOCHS = 35

for fold in sorted(ROOT.glob('blca_fold*')):
    # The archived partial runs are not folds; only the live directories count.
    if not fold.name[len('blca_fold'):].isdigit():
        continue
    selection = fold/'run'/'selection.json'
    if selection.is_file():
        record = json.loads(selection.read_text(encoding='utf-8'))
        report = json.loads((fold/'run'/'nested_report.json').read_text(encoding='utf-8'))
        outer = report.get('outer_test_partition') or {}
        print(f'{fold.name}: DONE  selected_epoch={record["selected_epoch"]} '
              f'inner_C={record["inner_val_harrell_c_at_selected_epoch"]:.4f} '
              f'outer_C={outer.get("harrell_c"):.4f}')
        continue
    log = fold/'run.log'
    if not log.is_file():
        print(f'{fold.name}: waiting')
        continue
    text = log.read_text(encoding='utf-8', errors='replace')
    epochs = re.findall(r'"stage": "supervised_validation".*?"epoch": (\d+)', text)
    warm = re.findall(r'"stage": "ru_warmup".*?"epoch": (\d+)', text)
    cont = re.findall(r'"stage": "ru_continuation".*?"epoch": (\d+)', text)
    print(f'{fold.name}: RUNNING  warmup={len(warm)}/5 continuation={len(cont)}/35 '
          f'validated={len(epochs)}/{EPOCHS}')
