#!/usr/bin/env python3
"""Create the nested inner_train / inner_val / outer_test split for one BLCA fold.

The outer test partition
-------------------------
The shipped BLCA five-fold tables carry **two** columns, ``train`` and ``val``.
There is no third column, so the outer test partition cannot be read from a
reference file.  It is defined here as the **whole of the fold's original
validation cohort**, unchanged, because that cohort is exactly the set of
patients that never took part in that fold's training.  Every other
participant in the original five-fold schedule is therefore free to become an
outer test patient of some fold, and the five outer test cohorts partition the
381 BLCA patients with clinical outcomes.

The inner split
---------------
Only the fold's original **training** patients are divided further, into an
inner training cohort and an inner validation cohort.  The division is
stratified by the event indicator and driven by a fixed seed, so the split is
reproducible without consulting any RNA value, feature file or outcome of the
inner validation cohort.

The inner validation cohort is the **model selection** partition: the
checkpoint is chosen on it and the outer test partition is scored exactly once
with the checkpoint already fixed.

The script reads only patient identifiers and the event indicator.  It never
opens a feature file, an RNA file or a survival outcome beyond the event flag
it uses for stratification.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import random

# The inner validation share of the original training cohort.  It is fixed in
# advance so that the split never depends on anything that is read later.
INNER_VAL_FRACTION = 0.25
# The stratification seed.  It is a protocol constant, not a tuned quantity.
SPLIT_SEED = 20261204
BUILDER_VERSION = 'blca_nested_inner_split_v1'


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def read_split(path):
    """Read the two-column reference split table."""
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        if not {'train', 'val'} <= set(reader.fieldnames or []):
            raise ValueError('The reference split table must carry a train and a val column')
        rows = list(reader)
    columns = {}
    for name in ('train', 'val'):
        members = [row[name].strip() for row in rows if row.get(name) and row[name].strip()]
        # A reference split table may pad its validation column to the width of
        # the training column.  The repeated entries are collapsed to one per
        # patient and the number of collapses is recorded.
        unique = list(dict.fromkeys(members))
        columns[name] = dict(padded_duplicates=len(members)-len(unique), members=unique)
    return columns


def read_events(clinical_csv, endpoint):
    """The event indicator per patient, and the clinical file identity."""
    with Path(clinical_csv).open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        label_column = f'survival_months_{endpoint}'
        censor_column = f'censorship_{endpoint}'
        for column in (label_column, censor_column):
            if column not in fieldnames:
                raise ValueError(f'The clinical table is missing the {column} column')
        events = {}
        for row in reader:
            identity = (row.get('patient_id') or row.get('case id') or '').strip()
            if not identity:
                continue
            label, censor = row.get(label_column), row.get(censor_column)
            if label is None or censor is None or not label.strip() or not censor.strip():
                # A patient without an outcome never enters a cohort.
                continue
            events[identity] = 1-int(float(censor))
    return events


def stratify_inner(train_ids, events, fraction, seed):
    """Split the training cohort by event status, deterministically."""
    if not 0 < fraction < 1:
        raise ValueError('The inner validation fraction must lie strictly between 0 and 1')
    strata = {}
    for identity in train_ids:
        if identity not in events:
            raise ValueError(f'{identity} has no event indicator')
        strata.setdefault(events[identity], []).append(identity)
    if not strata:
        raise ValueError('The training cohort is empty')
    rng = random.Random(seed)
    inner_val = set()
    for status in sorted(strata):
        members = sorted(strata[status])
        if not members:
            # An empty stratum contributes nothing.  It is not an error: the
            # cohort may have no patient of that event status.
            continue
        rng.shuffle(members)
        # The validation share is rounded to the nearest patient, but at least
        # one patient per non-empty stratum is reserved, so a stratum never
        # disappears from the split.  A stratum with a single patient sends
        # that patient to the validation cohort, because the alternative would
        # remove the stratum from the training cohort entirely.
        count = max(1, int(round(len(members)*fraction)))
        count = min(count, len(members)-1) if len(members) > 1 else 1
        inner_val.update(members[:count])
    inner_train = set(train_ids)-inner_val
    if not inner_train or not inner_val:
        raise ValueError('The inner split is degenerate')
    if inner_train & inner_val:
        raise ValueError('The inner split overlaps')
    return inner_train, inner_val


def build(fold, split_csv, clinical_csv, out_dir, endpoint='dss',
          fraction=INNER_VAL_FRACTION, seed=SPLIT_SEED):
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'{out} already exists and is not empty')
    out.mkdir(parents=True, exist_ok=True)
    columns = read_split(split_csv)
    events = read_events(clinical_csv, endpoint)
    train_ids = columns['train']['members']
    val_ids = columns['val']['members']
    if not train_ids or not val_ids:
        raise ValueError('The reference split has an empty cohort')
    if set(train_ids) & set(val_ids):
        raise ValueError('The reference train and val cohorts overlap')
    # The outer test cohort is the whole original validation cohort.  A patient
    # without an event indicator cannot be scored, so it is reported instead of
    # being silently counted.
    outer_test = [identity for identity in val_ids if identity in events]
    outer_missing = [identity for identity in val_ids if identity not in events]
    inner_train, inner_val = stratify_inner(
        [identity for identity in train_ids if identity in events],
        events, fraction, seed)
    inner_missing = [identity for identity in train_ids if identity not in events]
    if inner_train & set(outer_test) or inner_val & set(outer_test):
        raise ValueError('The inner cohorts overlap the outer test cohort')
    # The reference split table that ``build_outer_test_manifest.py`` reads
    # carries the three cohorts in three **parallel** columns: each column is
    # one cohort's member list, padded with empty cells where that cohort is
    # shorter.  The builder reads every column independently, so the three
    # lists never need to be row-aligned with each other.
    target = out/'nested_split.csv'
    cohorts = {'inner_train': sorted(inner_train), 'inner_val': sorted(inner_val),
               'outer_test': outer_test}
    height = max(len(members) for members in cohorts.values())
    with target.open('x', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(['inner_train', 'inner_val', 'outer_test'])
        for row in range(height):
            writer.writerow([cohorts[name][row] if row < len(cohorts[name]) else ''
                             for name in ('inner_train', 'inner_val', 'outer_test')])
    # The three member lists are also written on their own, so a reader can
    # verify the partition without parsing the padded table.
    (out/'cohorts.json').write_text(json.dumps(cohorts, indent=2, ensure_ascii=False),
                                     encoding='utf-8')
    metadata = {
        'builder_version': BUILDER_VERSION,
        'fold': fold,
        'endpoint': f'{endpoint.upper()} (disease-specific survival)',
        'event_definition': f'event = 1 - censorship_{endpoint}',
        'split_source': str(Path(split_csv).resolve()),
        'split_sha256': sha256_file(split_csv),
        'clinical_source': str(Path(clinical_csv).resolve()),
        'clinical_sha256': sha256_file(clinical_csv),
        'seed': seed,
        'inner_val_fraction': fraction,
        'outer_test_definition': ('the whole original validation cohort of the fold, '
                                  'unchanged; the reference split table carries no third '
                                  'column, so the outer test cohort is defined here as the '
                                  'patients that never trained in this fold'),
        'inner_definition': ('a stratified split of the fold original training cohort; the '
                             'inner validation cohort is the model-selection partition'),
        'patients': {
            'inner_train': len(inner_train),
            'inner_val': len(inner_val),
            'outer_test': len(outer_test),
        },
        'events': {
            'inner_train': sum(events[i] for i in inner_train),
            'inner_val': sum(events[i] for i in inner_val),
            'outer_test': sum(events[i] for i in outer_test),
        },
        'reference_split_sizes': {'train': len(train_ids), 'val': len(val_ids)},
        'reference_split_padded_duplicates': {name: columns[name]['padded_duplicates']
                                              for name in columns},
        'patients_without_outcome_excluded': {
            'inner_train': inner_missing, 'outer_test': outer_missing,
            'note': ('These patients have no survival outcome, so they cannot be '
                     'scored. They are excluded from every cohort and are not '
                     'counted as censored.')},
        'mutual_exclusivity_verified': True,
        'feature_files_opened': False,
        'rna_files_opened': False,
        'split_file': str(target.resolve()),
        'split_file_sha256': sha256_file(target),
        'cohorts_file': str((out/'cohorts.json').resolve()),
        'inner_train_ids_sha256': hashlib.sha256(
            json.dumps(sorted(inner_train)).encode()).hexdigest(),
        'inner_val_ids_sha256': hashlib.sha256(
            json.dumps(sorted(inner_val)).encode()).hexdigest(),
        'outer_test_ids_sha256': hashlib.sha256(
            json.dumps(outer_test).encode()).hexdigest(),
    }
    (out/'metadata.json').write_text(json.dumps(metadata, indent=2, ensure_ascii=False),
                                     encoding='utf-8')
    return metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fold', type=int, required=True)
    parser.add_argument('--split-csv', required=True)
    parser.add_argument('--clinical-csv', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--endpoint', default='dss', choices=['dss', 'os', 'pfs', 'dfs'])
    parser.add_argument('--fraction', type=float, default=INNER_VAL_FRACTION)
    parser.add_argument('--seed', type=int, default=SPLIT_SEED)
    args = parser.parse_args(argv)
    print(json.dumps(build(args.fold, args.split_csv, args.clinical_csv, args.out,
                           args.endpoint, args.fraction, args.seed),
                     indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
