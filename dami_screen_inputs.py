"""Inner development split for fast pathway screening. Never open outer validation arrays."""
from contextlib import contextmanager
import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
from sklearn.model_selection import StratifiedShuffleSplit

import comparison_fold0 as comparison
from dami_pathway_data import Inputs
from dense_routed_layers import PATH_ATTENTION_WINDOW


_FIELDS = ("manifest", "survival_reference", "genes", "pathways")
_LABELS = ("patient_id", "split", "time", "event")


def _source(args):
    supplied = {k: getattr(args, k, None) for k in (*_FIELDS, "reference_run")}
    old = None
    if getattr(args, "input_plan", None):
        if any(supplied.values()):
            raise ValueError("Supply a comparison_fold0 plan or explicit files, not both")
        supplied = json.loads(Path(args.input_plan).read_text(encoding="utf-8"))
        settings = dict(fold=0, endpoint="DSS", time_unit="months", rna_scale_policy="none", n_bins=4)
        if (supplied.get("protocol") != comparison.PROTOCOL or
                any(supplied["settings"].get(k) != v for k, v in settings.items())):
            raise ValueError("Expected a BLCA fold 0 DSS comparison_fold0 plan")
        old = supplied["inputs"]
    if supplied.get("reference_run") or not all(supplied.get(k) for k in _FIELDS):
        raise ValueError("Screening requires manifest, survival reference, genes and GMT, no reference_run")
    return {name: Path(supplied[name]).resolve() for name in _FIELDS}, old


def _rows(path, columns):
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not set(columns).issubset(reader.fieldnames or ()):
            raise ValueError(f"Missing required columns in {path.name}")
        rows = {}
        for row in reader:
            pid, split = row["patient_id"].strip(), row["split"].strip().lower()
            if split not in ("train", "val"):
                raise ValueError("Only train/val permitted. Reject test before array access")
            if not pid or pid in rows:
                raise ValueError("Duplicate or empty patient ID")
            rows[pid] = dict(row, patient_id=pid, split=split)
    return rows


def _reserve(n):
    # Same positions as dense_routed_runner.reserve_routed_reference(..., 8, 17, 3).
    return set(torch.randperm(n, generator=torch.Generator().manual_seed(3))[:8].tolist())


def _check_paths(rows, base):
    """Reject cross-patient aliases in the CSV without stat'ing outer val files."""
    seen = set()
    for row in sorted(rows.values(), key=lambda r: r["split"]):
        cell = row["wsi_pt"].strip()
        names = json.loads(cell) if cell.startswith("[") else [cell]
        if not isinstance(names, list) or not names or not all(isinstance(x, str) and x.strip() for x in names):
            raise ValueError("Invalid WSI path list")
        for name in [row["rna_npy"], *names]:
            key = os.path.normcase(os.path.normpath(base / name))
            if key in seen:
                raise ValueError("Duplicate feature path in source manifest")
            if row["split"] == "train":
                seen.add(key)
        row["slides"] = json.dumps([str(base / name) for name in names])


def _partition(train, labels, seed, fraction):
    if not 0 < fraction < 1 or not 0 <= seed < 2**32:
        raise ValueError("Invalid inner fraction or split seed")
    reserved = _reserve(len(train))
    pool = [pid for i, pid in enumerate(train) if i not in reserved]
    count = round(len(pool) * fraction)
    if count < 2 or len(pool) - count < 17:
        raise ValueError("Inner split needs >=17 fit and >=2 validation patients after reserving 8")
    split = StratifiedShuffleSplit(n_splits=1, test_size=count, random_state=seed)
    _, hold = next(split.split(pool, [float(labels[p]["event"]) for p in pool]))
    held = {pool[i] for i in hold}
    # Inputs reserves 8 again from its train partition. Put exactly the original
    # donors at those positions while preserving the original fitting order.
    donors = [p for i, p in enumerate(train) if i in reserved]
    reserved_slots = _reserve(len(train) - count)
    donor_it, fit_it = iter(donors), (p for p in pool if p not in held)
    inner_train = [next(donor_it if i in reserved_slots else fit_it) for i in range(len(train) - count)]
    return inner_train, [p for p in pool if p in held], donors


def _materialize(directory, paths, rows, labels, train, val):
    """Write only outer train patients, retaining order within each multi-slide bag."""
    base = paths["manifest"].parent
    pairs = [(p, "train") for p in train] + [(p, "val") for p in val]
    manifest, reference = directory / "manifest.csv", directory / "labels.csv"
    with manifest.open("x", encoding="utf-8", newline="") as f, \
            reference.open("x", encoding="utf-8", newline="") as g:
        a, b = csv.writer(f), csv.writer(g)
        a.writerow([*_LABELS, "wsi_pt", "rna_npy"])
        b.writerow(_LABELS)
        for p, split in pairs:
            row, label = rows[p], labels[p]
            a.writerow([p, split, row["time"], row["event"], row["slides"], str(base / row["rna_npy"])])
            b.writerow([p, split, label["time"], label["event"]])
    return comparison.load_inputs(manifest, reference, genes=paths["genes"], pathways=paths["pathways"])


@contextmanager
def screen_inputs(args):
    """Yield get(patches) sharing one mapped, train-only source across all budgets."""
    paths, old = _source(args)
    csv_hash = {str(paths[k]): comparison.digest(paths[k]) for k in _FIELDS[:2]}
    rows = _rows(paths["manifest"], (*_LABELS, "wsi_pt", "rna_npy"))
    labels = _rows(paths["survival_reference"], _LABELS)
    if rows.keys() != labels.keys() or any(row["split"] != labels[k]["split"] for k, row in rows.items()):
        raise ValueError("Manifest and survival reference disagree on the patient split")
    _check_paths(rows, paths["manifest"].parent)
    train = [p for p in rows if rows[p]["split"] == "train"]
    if old is not None:
        doubles = [[float(labels[p][key]) for p in train] for key in ("time", "event")]
        if (old["order_sha256"]["train"] != comparison.json_hash(train)
                or old["double_labels_sha256"]["train"] != comparison.json_hash(doubles)
                or old["patients"]["train"] != len(train)
                or old["events"]["train"] != sum(doubles[1])
                or any(old["file_sha256"].get(p) != h for p, h in csv_hash.items())):
            raise ValueError("Original train metadata differs from the supplied plan")
    inner, val, donors = _partition(train, labels, args.split_seed, args.inner_fraction)
    with TemporaryDirectory(prefix="dami_inner_") as directory:
        root = Path(directory).resolve()
        cohort, ref, edges, meta = _materialize(root, paths, rows, labels, inner, val)
    try:
        # The prior plan has one combined WSI fingerprint including outer val.
        # Check only available train hashes and retain a new inner fingerprint.
        hashes = meta["file_sha256"]
        for name in ("manifest.csv", "labels.csv"):
            del hashes[str(root / name)]
        hashes.update(csv_hash)
        if old is not None and (any(old["file_sha256"].get(p) != h for p, h in hashes.items())
                                or any(old[k] != meta[k] for k in ("path_dim", "rna_dim", "pathway_indices"))):
            raise ValueError("Training files or pathway mapping differ from the supplied plan")
        if len(meta["pathway_indices"]) != 29:
            raise ValueError("Screening requires 29 mapped pathways")

        def get(patches):
            if type(patches) is not int or patches < 1 or patches % PATH_ATTENTION_WINDOW:
                raise ValueError("Invalid patch budget")
            inp = Inputs(SimpleNamespace(device=args.device, patches=patches), cohort, ref, edges, meta)
            if inp.signature["reserve"] != comparison.json_hash(donors):
                raise RuntimeError("Reserved patients differ from the outer training protocol")
            return inp

        yield get
        for subset in cohort.values():
            for bag in subset["bags"]:
                bag.assert_unchanged()
        if any(comparison.digest(p) != h for p, h in hashes.items()):
            raise RuntimeError("Source changed during screening")
    finally:
        comparison.close(cohort)
