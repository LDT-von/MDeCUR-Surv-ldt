"""Build the three-way ``outer_test`` parity inputs for one fold.

Why this script exists
----------------------
The shipped RNA matrix (``rna_inter.csv``) is per-gene z-scored **over all of
its samples**, so its centering population includes the validation patients
and 27 RNA-only samples that have no clinical row.  That is an input-side
transductive leak, and the RNA audit
(``RNA_MATRIX_PROVENANCE_AUDIT_20261117.md``) additionally showed that 27.1%
of the genes carry a constant-imputed block.

This script rebuilds the comparison inputs under the ``outer_test`` protocol:

* the split is the explicit three-way partition
  ``inner_train / inner_val / outer_test`` read verbatim from the reference
  split CSV;
* the RNA matrix is restricted to the **fully observed genes** (no
  constant-imputed block), and every gene is re-standardised **on the
  ``inner_train`` rows only**;
* the survival bins, the censoring reference and the metric grid are fitted on
  the ``inner_train`` rows only.

Why the re-standardisation is exact
------------------------------------
The upstream matrix holds ``z = (x - m) / s`` per gene, where ``m`` and ``s``
were computed on the upstream population.  Standardising ``z`` again on the
training rows gives ``(z - mean_train(z)) / std_train(z)``, which is
``((x - m) / s - a) / b``.  Because ``m`` and ``s`` are constant per gene, that
is an affine function of ``x`` with positive slope, and per-gene
standardisation commutes with a positive affine map.  The training-only
standardisation of the upstream z-scores therefore equals the training-only
standardisation of the *raw* expression values, to floating-point precision.
This script verifies that identity numerically instead of assuming it.

The manifest keeps the repository's ``train`` / ``val`` / ``test`` split names,
because ``cancer_stream_data.load_stream_manifest`` already knows them, and
records the protocol role of every partition in ``metadata.json``:

    train -> inner_train : fitted (bins, RNA scaler, prototypes)
    val   -> inner_val   : model selection only
    test  -> outer_test  : scored exactly once, never fitted, never selected
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from audit_rna_matrix_provenance import imputation_structure  # noqa: E402

BUILDER_VERSION = 'outer_test_manifest_v1'
# The repository's split vocabulary is fixed; the protocol role of each
# partition is recorded separately so that no reader can confuse them.
PROTOCOL_ROLE = {'train': 'inner_train (fitted)',
                 'val': 'inner_val (model selection only)',
                 'test': 'outer_test (scored once, never fitted or selected)'}
SPLIT_COLUMNS = ('train', 'val', 'test')


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def select_observed_genes(matrix):
    """The genes without a constant-imputed block, in the matrix's own order.

    The imputation signature is the one the RNA provenance audit established: a
    gene that was z-scored before imputation keeps an exactly z-scored observed
    part and a single constant block for the imputed samples.
    """
    structure = imputation_structure(matrix)
    imputed = set(structure['imputed_genes'])
    observed = [str(gene) for gene in matrix.index if str(gene) not in imputed]
    if not observed:
        raise ValueError('No fully observed gene survives the imputation filter')
    return observed, structure


# A gene whose training standard deviation is below this threshold carries no
# usable variance in the training rows.  The upstream matrix is float32, so a
# gene that is constant across the training rows has a standard deviation of
# the order of 1e-16 rather than exactly zero, and dividing by it would turn
# rounding noise into a unit-scale signal.
MIN_TRAIN_STD = 1e-6


def standardise_on_train(train_values, min_std=MIN_TRAIN_STD):
    """Fit the per-gene z-score on the training rows only.

    A gene whose training standard deviation is below ``min_std`` is set to
    zero on every row, which is the mask convention of ``cancer_rna``: it
    carries no information in the training rows, and rescaling it by a
    rounding-level standard deviation would manufacture a signal out of
    float32 noise.

    The returned ``mean`` and ``scale`` are the fitted statistics, so the
    same transform can be applied to the held-out rows without refitting.
    """
    mean = train_values.mean(axis=1, keepdims=True)
    scale = train_values.std(axis=1, keepdims=True, ddof=0)
    degenerate = scale[:, 0] < min_std
    scale[degenerate, 0] = 1.0
    return {'mean': mean, 'scale': scale, 'degenerate_mask': degenerate,
            'degenerate_in_train': int(degenerate.sum()),
            'min_std': float(min_std)}


def apply_standardisation(values, fitted):
    """Apply the train-fitted z-score to any column set, without refitting."""
    standardised = (values-fitted['mean'])/fitted['scale']
    standardised[fitted['degenerate_mask'], :] = 0.0
    return standardised


def verify_affine_commutation(upstream, min_std=MIN_TRAIN_STD, tolerance=1e-9):
    """Check that re-standardising the upstream z-scores equals the raw route.

    The check is a direct numeric statement of the property the protocol
    relies on: standardisation commutes with a positive affine per-gene map,
    so training-only standardisation of the upstream matrix and of the raw
    expression values produce the same numbers.  The raw values are not
    available here, so the property is exercised with an explicit positive
    affine perturbation, which is the exact form the upstream transform has.

    The comparison covers the genes that carry usable training variance.  A
    gene that is degenerate in the training rows is set to zero by both
    routes, so it is excluded from the numeric comparison and counted
    separately.
    """
    generator = np.random.RandomState(20261117)
    scale = generator.uniform(.5, 2.0, size=upstream.shape[0])[:, None]
    shift = generator.uniform(-3., 3., size=upstream.shape[0])[:, None]
    left = apply_standardisation(upstream, standardise_on_train(upstream, min_std))
    right = apply_standardisation(upstream*scale+shift,
                                  standardise_on_train(upstream*scale+shift, min_std))
    degenerate = standardise_on_train(upstream, min_std)['degenerate_mask']
    deviation = float(np.abs(left[~degenerate]-right[~degenerate]).max())
    if deviation > tolerance:
        raise ValueError(f'Affine commutation failed: {deviation} > {tolerance}')
    return {'max_abs_deviation': deviation, 'tolerance': tolerance,
            'genes_compared': int((~degenerate).sum()),
            'genes_degenerate_in_train_excluded': int(degenerate.sum()),
            'property': ('per-gene standardisation commutes with a positive '
                          'affine map, so the training-only standardisation of '
                          'the upstream z-scores equals the training-only '
                          'standardisation of the raw expression values')}


def build(clinical_csv, split_csv, rna_csv, feature_dir, out_dir,
          endpoint='dss', feature_suffix='.pt',
          split_map=('inner_train', 'inner_val', 'outer_test')):
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'{out} already exists and is not empty')
    (out/'rna').mkdir(parents=True, exist_ok=True)

    clinical = pd.read_csv(clinical_csv)
    matrix = pd.read_csv(rna_csv, index_col=0)
    split = pd.read_csv(split_csv)
    missing = [name for name in split_map if name not in split.columns]
    if missing:
        raise ValueError(f'Split file is missing columns {missing}')

    label_column = f'survival_months_{endpoint}'
    censor_column = f'censorship_{endpoint}'
    for column in (label_column, censor_column):
        if column not in clinical.columns:
            raise ValueError(f'Clinical table is missing {column}')

    groups = {name: [p for p in split[name].dropna().astype(str)] for name in split_map}
    overlap = set()
    for index, first in enumerate(split_map):
        for second in split_map[index+1:]:
            overlap |= set(groups[first]) & set(groups[second])
    if overlap:
        raise ValueError(f'Split columns overlap on {len(overlap)} patients')

    clinical = clinical.dropna(subset=[label_column, censor_column, 'wsi'])
    clinical = clinical.drop_duplicates(subset=['case id'], keep='first')
    known = set(clinical['patient_id'].astype(str))
    dropped = {name: [p for p in members if p not in known] for name, members in groups.items()}
    groups = {name: [p for p in members if p in known] for name, members in groups.items()}
    for name, members in groups.items():
        if not members:
            raise ValueError(f'The {name} split is empty after the label reduction')

    patients = set(matrix.columns.astype(str))
    for name, members in groups.items():
        for patient in members:
            if patient not in patients:
                raise ValueError(f'{patient} has no RNA vector')

    # The RNA fix: keep the fully observed genes, then re-standardise every
    # gene on the inner_train rows only.
    observed_genes, structure = select_observed_genes(matrix)
    subset = matrix.loc[observed_genes]
    train_ids = groups[split_map[0]]
    train_columns = [list(subset.columns.astype(str)).index(p) for p in train_ids]
    upstream = subset.to_numpy(dtype=np.float64)
    if not np.isfinite(upstream).all():
        raise ValueError('The RNA subset contains nonfinite values')
    scaler_stats = standardise_on_train(upstream[:, train_columns])
    standardised = apply_standardisation(upstream, scaler_stats)
    commutation = verify_affine_commutation(upstream)

    rows = []
    stats = {name: {'patients': 0, 'slides': 0, 'events': 0} for name in SPLIT_COLUMNS}
    patient_values = {}
    for repository_name, protocol_name in zip(SPLIT_COLUMNS, split_map):
        for patient in groups[protocol_name]:
            row = clinical.loc[clinical['patient_id'].astype(str) == patient]
            time = float(row[label_column].iloc[0])
            censored = float(row[censor_column].iloc[0])
            if not np.isfinite(time) or time < 0:
                raise ValueError(f'{patient} has an invalid follow-up time')
            event = 1-int(censored)
            slides = [s.strip().removesuffix('.svs')
                      for s in str(row['wsi'].iloc[0]).split(',') if s.strip()]
            if not slides:
                raise ValueError(f'{patient} has no slides')
            paths = []
            for slide in slides:
                source = Path(feature_dir)/f'{slide}{feature_suffix}'
                if not source.is_file():
                    raise FileNotFoundError(source)
                paths.append(str(source))
            column = list(subset.columns.astype(str)).index(patient)
            vector = standardised[:, column].astype(np.float32)
            if not np.isfinite(vector).all():
                raise ValueError(f'{patient} RNA is not finite')
            np.save(out/'rna'/f'{patient}.npy', vector)
            patient_values[patient] = vector
            rows.append({'patient_id': patient, 'split': repository_name,
                         'wsi_pt': json.dumps(paths), 'rna_npy': f'rna/{patient}.npy',
                         'time': f'{time:.6f}', 'event': event,
                         'time_exact': repr(float(time))})
            stats[repository_name]['patients'] += 1
            stats[repository_name]['slides'] += len(slides)
            stats[repository_name]['events'] += event

    manifest = out/'manifest.csv'
    with manifest.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['patient_id', 'split', 'wsi_pt',
                                                    'rna_npy', 'time', 'event'],
                                extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)

    reference = out/'survival_reference.csv'
    with reference.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['patient_id', 'split', 'time', 'event'])
        for row in rows:
            writer.writerow([row['patient_id'], row['split'],
                             row['time_exact'], int(row['event'])])

    genes_file = out/'genes.txt'
    genes_file.write_text('\n'.join(observed_genes)+'\n', encoding='utf-8')

    metadata = {
        'builder_version': BUILDER_VERSION,
        'purpose': 'three-way outer_test comparison inputs (fit on inner_train, '
                   'select on inner_val, score outer_test once)',
        'endpoint': f'{endpoint.upper()} (disease-specific survival)',
        'event_definition': f'event = 1 - censorship_{endpoint}',
        'split_source': str(Path(split_csv).resolve()),
        'split_sha256': sha256_file(split_csv),
        'split_columns_source': list(split_map),
        'split_columns_repository': list(SPLIT_COLUMNS),
        'partition_roles': PROTOCOL_ROLE,
        'patients_dropped_for_missing_labels': {name: len(values)
                                                 for name, values in dropped.items() if values},
        'clinical_source': str(Path(clinical_csv).resolve()),
        'clinical_sha256': sha256_file(clinical_csv),
        'rna_source': str(Path(rna_csv).resolve()),
        'rna_sha256': sha256_file(rna_csv),
        'rna_preprocessing': {
            'source_genes': int(matrix.shape[0]),
            'fully_observed_genes': len(observed_genes),
            'dropped_constant_imputed_genes': int(structure['n_genes_imputed']),
            'dropped_fraction': float(structure['fraction_genes_imputed']),
            'genes_degenerate_within_inner_train': scaler_stats['degenerate_in_train'],
            'degenerate_gene_threshold_std': scaler_stats['min_std'],
            'standardization': 'per-gene z-score fitted on the inner_train rows only',
            'centered_on': 'inner_train only; inner_val and outer_test never contribute',
            'upstream_leak_closed': ('the shipped matrix was z-scored over all of its '
                                     'samples, including the validation patients and '
                                     'RNA-only samples without a clinical row; the '
                                     'training-only re-standardisation removes that '
                                     'input-side transductive leak'),
            'affine_commutation_check': commutation,
        },
        'gene_count': len(observed_genes),
        'gene_order_file': 'genes.txt',
        'gene_order_sha256': sha256_file(genes_file),
        'feature_source': str(Path(feature_dir).resolve()),
        'feature_note': 'external patch features; encoder provenance is unverified',
        'manifest': str(manifest.resolve()),
        'manifest_sha256': sha256_file(manifest),
        'survival_reference': str(reference.resolve()),
        'survival_reference_sha256': sha256_file(reference),
        'survival_reference_note': ('double-precision clinical follow-up times and event '
                                   'indicators, used for the bin edges, the censoring '
                                   'reference and the metric time grid'),
        'counts': stats,
        'fit_boundary': {
            'survival_bins': 'inner_train uncensored times only',
            'rna_scaler': 'inner_train rows only',
            'model_selection': f'inner_val ({stats["val"]["patients"]} patients)',
            'outer_test': 'scored exactly once; never fitted, never selected',
        },
    }
    (out/'metadata.json').write_text(json.dumps(metadata, indent=2, ensure_ascii=False),
                                      encoding='utf-8')
    return metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--clinical', required=True)
    parser.add_argument('--split', required=True)
    parser.add_argument('--rna', required=True)
    parser.add_argument('--feature-dir', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--endpoint', default='dss', choices=['dss', 'os', 'pfs', 'dfs'])
    parser.add_argument('--feature-suffix', default='.pt')
    parser.add_argument('--split-columns', nargs=3,
                        default=['inner_train', 'inner_val', 'outer_test'],
                        help='The three source split columns, in repository order '
                             '(train, val, test)')
    args = parser.parse_args(argv)
    metadata = build(args.clinical, args.split, args.rna, args.feature_dir, args.out,
                     args.endpoint, args.feature_suffix, tuple(args.split_columns))
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
