"""Five disjoint development folds, each with its own fit-only preprocessing."""

from contextlib import contextmanager
from dataclasses import dataclass
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold

import comparison_fold0 as comparison
from cancer_parity import discretize_labels
from cancer_parity_bag import BudgetedPatientBag
from cancer_pathway import read_pathway_mapping
from cancer_rna import fit_rna_scaler, transform_rna
from dami_pathway_data import Inputs
from dami_screen_inputs import _LABELS, _rows, _materialize, _partition, _check_paths
from dense_routed_layers import PATH_ATTENTION_WINDOW


def files(root):
    return dict(
        manifest=root / "manifest.csv",
        survival_reference=root / "survival_reference.csv",
        genes=root / "genes.txt",
        pathways=root / "pathways.gmt",
    )


def read_tables(root):
    paths = files(root)
    rows = _rows(paths["manifest"], (*_LABELS, "wsi_pt", "rna_npy"))
    labels = _rows(paths["survival_reference"], _LABELS)
    if labels.keys() != rows.keys() or any(labels[k]["split"] != rows[k]["split"] for k in rows):
        raise ValueError("Inconsistent manifest and survival labels")
    _check_paths(rows, root)
    return rows, labels


def patient_record(root, row, label):
    t, e = float(label["time"]), float(label["event"])
    if (
        not math.isfinite(t)
        or t < 0
        or e not in (0.0, 1.0)
        or float(row["event"]) != e
        or not math.isclose(float(row["time"]), t, abs_tol=2e-6, rel_tol=2e-7)
    ):
        raise ValueError("Check time units and event indicators")
    raw = row["wsi_pt"].strip()
    names = json.loads(raw) if raw.startswith("[") else [raw]
    if (
        not isinstance(names, list)
        or not names
        or not all(isinstance(x, str) and x.strip() for x in names)
        or not row["rna_npy"].strip()
    ):
        raise ValueError("Missing WSI or RNA path")
    slides = tuple(str((root / n).resolve()) for n in names)
    row["slides"] = json.dumps(slides)
    return t, int(e), slides, str((root / row["rna_npy"]).resolve())


@dataclass
class Fold:
    root: Path
    number: int
    fit: list
    stop: list
    val: list
    reserved: list
    mode: str

    def manifest(self):
        groups = dict(fit=self.fit, stop=self.stop, val=self.val, reserved=self.reserved)
        return dict(
            number=self.number,
            mode=self.mode,
            counts={k: len(v) for k, v in groups.items()},
            ids_sha256={k: comparison.json_hash(v) for k, v in groups.items()},
            sources={k: comparison.digest(v) for k, v in files(self.root).items()},
        )


def _split(root, number, train, val, labels, mode):
    # Retain the historical eight withheld development rows. They are never
    # needed for inference and are not included when estimating bin boundaries.
    inner, stop, unused = _partition(train, labels, 137, 0.2)
    withheld = set(unused)
    fit = [pid for pid in inner if pid not in withheld]
    if (
        len(fit) < 17
        or len({float(labels[i]["time"]) for i in fit if float(labels[i]["event"])}) < 4
    ):
        raise ValueError("Insufficient fitting patients or distinct event times for four bins")
    for group in (stop, val):
        last = max(float(labels[i]["time"]) for i in group)
        if not any(float(labels[i]["event"]) and float(labels[i]["time"]) < last for i in group):
            raise ValueError("A stop or validation fold has no comparable patients")
    return Fold(root, number, fit, stop, val, unused, mode)


def development_folds(root):
    """Use supplied five-fold assignments or split only the provided training pool."""
    root = Path(root).resolve()
    folders = [root / f"fold_{i}" for i in range(5)]
    if not any(p.exists() for p in folders):
        rows, labels = read_tables(root)
        ids = [p for p, row in rows.items() if row["split"] == "train"]
        # CSV integrity checks include all rows. Use only training features and outcomes.
        events = [patient_record(root, rows[p], labels[p])[1] for p in ids]
        if sum(events) < 5:
            raise ValueError("Need at least five development events")
        splits = StratifiedKFold(5, shuffle=True, random_state=137)
        return [
            _split(root, i, [ids[j] for j in tr], [ids[j] for j in va], labels, "train_only")
            for i, (tr, va) in enumerate(splits.split(ids, events))
        ]
    if not all(p.is_dir() for p in folders):
        raise ValueError("Supply a complete fold_0 through fold_4 set")
    expected, seen, folds = None, set(), []
    for i, path in enumerate(folders):
        rows, labels = read_tables(path)
        records = {p: patient_record(path, row, labels[p]) for p, row in rows.items()}
        identity = (
            records,
            comparison.digest(files(path)["genes"]),
            comparison.digest(files(path)["pathways"]),
        )
        if expected is not None and identity != expected:
            raise ValueError("Five folds must have identical patient records and pathway mapping")
        expected = identity
        train = [p for p, row in rows.items() if row["split"] == "train"]
        val = [p for p, row in rows.items() if row["split"] == "val"]
        if not val or not seen.isdisjoint(val):
            raise ValueError("Empty or overlapping validation folds")
        seen.update(val)
        folds.append(_split(path, i, train, val, labels, "supplied"))
    if seen != set(expected[0]):
        raise ValueError("Each development patient must be validated exactly once")
    return folds


class FoldInputs:
    # Exact reference and A/B feature-noise convention of the original loader.
    batch = Inputs.batch

    def __init__(self, fold, cohort, ref, edges, meta, device, patches):
        if patches < 1 or patches % PATH_ATTENTION_WINDOW:
            raise ValueError("Invalid patch budget")
        train, val = cohort["train"], cohort["val"]
        self.device, self.patches, self.size = device, patches, len(fold.fit)
        self.ids = train["ids"] + val["ids"]
        if self.ids != fold.fit + fold.stop + fold.val or len(self.ids) != len(set(self.ids)):
            raise ValueError("Unexpected patient order or overlap")
        self.fit, self.stop, self.val = torch.arange(len(self.ids)).split(
            (self.size, len(fold.stop), len(fold.val))
        )
        self.kw = dict(
            path_dim=meta["path_dim"],
            rna_dim=meta["rna_dim"],
            pathway_indices=meta["pathway_indices"],
            bins=4,
            hidden=16,
            local_dim=8,
            local_common=4,
            pairing_reference_size=0,
            path_views="feature_noise",
        )
        paths = files(fold.root)
        mapping = read_pathway_mapping(
            paths["genes"], paths["pathways"], meta["rna_dim"], min_genes=1
        )
        if [p["indices"] for p in mapping["pathways"]] != meta["pathway_indices"]:
            raise RuntimeError("Pathway mapping changed during input assembly")
        self.pathways = [{k: p[k] for k in ("name", "id")} for p in mapping["pathways"]]
        self.gene_sha256 = mapping["gene_sha256"]
        scaler = fit_rna_scaler(train["rna"], policy="none")
        self.rna = transform_rna(torch.cat((train["rna"], val["rna"])), scaler)
        self.mask = scaler["rna_mask"].to(device)
        times, events = (
            np.concatenate(arrays) for arrays in zip(ref["train"], ref["val"], strict=True)
        )
        self.all_time = torch.as_tensor(times, dtype=torch.float64)
        self.all_event = torch.as_tensor(events, dtype=torch.bool)
        self.edges = edges[1:-1].tolist()
        self.y = torch.as_tensor(discretize_labels(times, edges))
        self.c = (~self.all_event).float()
        self.x = torch.empty(len(self.ids), patches, meta["path_dim"])
        self.length = torch.empty(len(self.ids), dtype=torch.long)
        for i, raw in enumerate(train["bags"] + val["bags"]):
            bag = BudgetedPatientBag(raw, patches, "eval", 3)
            (values,) = bag.read_block(next(bag.blocks(patches)), ("features_reference",))
            self.length[i] = patches - bag.padding
            self.x[i].copy_(values)
            if self.length[i] <= 0 or not torch.isfinite(self.x[i]).all():
                raise ValueError("Invalid pathology bag")
            bag.assert_unchanged()
        self.signature = dict(
            cohort=meta["cohort_input_sha256"],
            labels=meta["double_labels_sha256"],
            mapping=comparison.json_hash(meta["pathway_indices"]),
            edges=self.edges,
        )


@contextmanager
def fold_inputs(fold, device, patches):
    rows, labels = read_tables(fold.root)
    used = fold.fit + fold.stop + fold.val
    seen = set()
    for pid in used:
        _, _, slides, rna = patient_record(fold.root, rows[pid], labels[pid])
        for name in (*slides, rna):
            stat = Path(name).stat()
            key = (stat.st_dev, stat.st_ino) if stat.st_ino else name
            if key in seen:
                raise ValueError("Inputs must not share physical slides or RNA files")
            seen.add(key)
    paths = files(fold.root)
    # Existing load_inputs fits edges on 'train'. Here train is strictly fit,
    # with early-stop and outer rows in disjoint slices of the second block.
    with TemporaryDirectory(prefix="dami_v1_") as d:
        cohort, ref, edges, meta = _materialize(
            Path(d), paths, rows, labels, fold.fit, fold.stop + fold.val
        )
        try:
            result = FoldInputs(fold, cohort, ref, edges, meta, device, patches)
            yield result
            for group in cohort.values():
                for bag in group["bags"]:
                    bag.assert_unchanged()
            if any(comparison.digest(path) != h for path, h in meta["file_sha256"].items()):
                raise RuntimeError("Input changed during training")
        finally:
            comparison.close(cohort)
