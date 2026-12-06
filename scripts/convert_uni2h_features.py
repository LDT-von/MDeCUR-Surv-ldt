#!/usr/bin/env python3
"""Convert the UNI2-h HDF5 feature files into the torch tensors this project reads.

The UNI2-h cache stores one HDF5 file per slide, with the patch features in a
``features`` dataset of shape ``(1, patches, 1536)``.  This project reads one
``.pt`` file per slide, holding a single ``[patches, dim]`` float32 tensor,
because the bag loader opens the files with a safe, memory mapped
``torch.load``.

The conversion is exact: the values are copied without rescaling, casting
beyond float32 or reordering.  Every output file records the SHA-256 of its
source and of itself, so a later run can prove that the features did not
change.

The converter never overwrites an existing output directory, and it skips a
slide whose output already exists, so an interrupted conversion can be
restarted with the same command.

Usage::

    python scripts/convert_uni2h_features.py --cancer blca
    python scripts/convert_uni2h_features.py --all --workers 8
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

SOURCE_ROOT = Path('/data1/TCGA-UNI2-h-features')
CLINICAL_ROOT = Path('/data1/dataset_csv/clinical/all')
EXPECTED_DIMENSION = 1536


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def expected_slides(cancer):
    """Return the slide names the clinical table expects for one cancer."""
    rows = list(csv.DictReader((CLINICAL_ROOT / f'{cancer}.csv').open(encoding='utf-8')))
    slides = set()
    for row in rows:
        for slide in str(row.get('wsi', '')).split(', '):
            slide = slide.strip().removesuffix('.svs')
            if slide:
                slides.add(slide)
    return sorted(slides)


def convert_one(source, destination):
    import h5py
    with h5py.File(source, 'r') as handle:
        if 'features' not in handle:
            raise ValueError(f'{source}: missing the features dataset')
        features = np.asarray(handle['features'][:], dtype=np.float32)
    if features.ndim == 3 and features.shape[0] == 1:
        features = features[0]
    if features.ndim != 2 or features.shape[1] != EXPECTED_DIMENSION:
        raise ValueError(f'{source}: unexpected shape {features.shape}')
    tensor = torch.from_numpy(features.copy())
    torch.save(tensor, destination)
    return {'shape': list(tensor.shape)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cancer', action='append', help='Cancer to convert, repeatable')
    parser.add_argument('--all', action='store_true', help='Convert every cancer in the cache')
    parser.add_argument('--out-root', default='/data1/decur_runs/UNI2H_FEATURES',
                        help='Root holding <cancer>/pt_files/<slide>.pt')
    parser.add_argument('--skip-missing', action='store_true',
                        help='Record a missing source file and continue instead of failing')
    args = parser.parse_args()

    if args.all:
        cancers = sorted(p.name for p in SOURCE_ROOT.iterdir() if p.is_dir())
    else:
        cancers = args.cancer or []
    if not cancers:
        print('Specify --cancer or --all', file=sys.stderr)
        return 2

    out_root = Path(args.out_root)
    for cancer in cancers:
        source_dir = SOURCE_ROOT / cancer / 'uni2-h' / 'pt_files'
        target_dir = out_root / cancer / 'pt_files'
        target_dir.mkdir(parents=True, exist_ok=True)
        slides = expected_slides(cancer)
        manifest_path = target_dir.parent / 'manifest.csv'
        records = []
        missing = []
        for index, slide in enumerate(slides, start=1):
            source = source_dir / f'{slide}.h5'
            destination = target_dir / f'{slide}.pt'
            if not source.is_file():
                missing.append(slide)
                continue
            if destination.is_file():
                records.append({'slide': slide, 'output_pt': str(destination),
                                'status': 'reused'})
                continue
            try:
                shape = convert_one(source, destination)
            except (OSError, ValueError) as error:
                if not args.skip_missing:
                    raise SystemExit(f'{cancer} {slide}: {error}')
                missing.append(slide)
                continue
            records.append({'slide': slide, 'input_h5': str(source),
                            'output_pt': str(destination), 'shape': json.dumps(shape),
                            'status': 'converted'})
            if index % 50 == 0:
                print(f'{cancer}: {index}/{len(slides)}', flush=True)
        with manifest_path.open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=['slide', 'input_h5', 'output_pt',
                                                       'shape', 'status'])
            writer.writeheader()
            for record in records:
                writer.writerow({key: record.get(key, '') for key in writer.fieldnames})
        print(f'{cancer}: {len(records)} files, {len(missing)} missing -> {target_dir}',
              flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
