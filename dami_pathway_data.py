"""Input contract for the BLCA fold 0 pathology query ablation."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import comparison_fold0 as comparison
from cancer_parity import discretize_labels
from cancer_parity_bag import BudgetedPatientBag, patient_batches
from cancer_rna import fit_rna_scaler, transform_rna
from dami_pathway_metrics import fit_pathway_targets
from dense_routed_baseline import FEATURE_NOISE, RNA_NOISE
from dense_routed_layers import _feature_noise_pair, rna_view
from dense_routed_runner import reserve_routed_reference


def load(args):
    fields = ("manifest", "survival_reference", "genes", "pathways", "reference_run")
    paths = {k: getattr(args, k) for k in fields if getattr(args, k)}
    old = None
    if args.input_plan:
        if paths:
            raise ValueError("Supply a comparison_fold0 input plan or explicit inputs, not both")
        old = json.loads(args.input_plan.read_text(encoding="utf-8"))
        settings = old["settings"]
        if (old["protocol"] != comparison.PROTOCOL or settings["fold"] != 0
                or settings["endpoint"] != "DSS" or settings["time_unit"] != "months"
                or settings["rna_scale_policy"] != "none" or settings["n_bins"] != 4):
            raise ValueError("Expected a BLCA fold 0 DSS comparison_fold0 plan")
        paths = {k: Path(old[k]) for k in fields if old.get(k)}
    if set(paths) not in (set(fields[:4]), {"manifest", "survival_reference", "reference_run"}):
        raise ValueError("Supply manifest, survival reference and genes + pathways or reference run")
    sources = comparison.sources()
    cohort, ref, edges, meta = comparison.load_inputs(**paths)
    try:
        if old and old["inputs"] != meta:
            raise ValueError("Inputs differ from the supplied fold 0 plan")
        if set(cohort) != {"train", "val"} or len(meta["pathway_indices"]) != 29:
            raise ValueError("Require train/val and 29 mapped pathways")
        inputs = Inputs(args, cohort, ref, edges, meta)
        for split in cohort.values():
            for bag in split["bags"]:
                bag.assert_unchanged()
        if (sources != comparison.sources()
                or any(comparison.digest(p) != h for p, h in meta["file_sha256"].items())):
            raise RuntimeError("Inputs or sources changed while loading")
        return inputs
    finally:
        comparison.close(cohort)


class Inputs:
    """All patients stay on CPU until batched. Validation rows follow fitting rows."""
    def __init__(self, args, cohort, ref, edges, meta):
        self.device = args.device
        self.meta = meta
        fit, (_, reserve) = reserve_routed_reference(cohort["train"], 8, 17, 3)
        val = cohort["val"]
        self.ids = fit["ids"] + val["ids"]
        if len(set(self.ids + reserve)) != len(self.ids) + len(reserve):
            raise ValueError("Overlapping splits")
        self.signature = {k: comparison.json_hash(ids) for k, ids in
                          [("fit", fit["ids"]), ("reserve", reserve), ("val", val["ids"])]}
        self.size = len(fit["ids"])
        self.fit, self.val = torch.arange(len(self.ids)).split([self.size, len(val["ids"])])
        self.kw = dict(path_dim=meta["path_dim"], rna_dim=meta["rna_dim"],
                       pathway_indices=meta["pathway_indices"], bins=4, hidden=16, local_dim=8,
                       local_common=4, pairing_reference_size=8, path_views="feature_noise")
        scaler = fit_rna_scaler(fit["rna"], policy="none")
        self.rna = transform_rna(torch.cat([fit["rna"], val["rna"]]), scaler)
        self.mask = scaler["rna_mask"].to(self.device)
        targets = fit_pathway_targets(fit["rna"], meta["pathway_indices"])
        self.active = targets.active
        if not self.active.any():
            raise ValueError("No variable pathway targets on fitting patients")
        self.train_target = targets.transform(fit["rna"])
        self.val_target = targets.transform(val["rna"])
        labels = {pid: (t, e) for name in cohort
                  for pid, t, e in zip(cohort[name]["ids"], *ref[name], strict=True)}
        t, e = np.asarray([labels[i] for i in self.ids]).T
        self.time, self.event = t[self.size:], e[self.size:].astype(bool)
        if not (self.event[:, None] & (self.time[:, None] < self.time[None, :])).any():
            raise ValueError("Validation has no comparable survival pairs")
        self.y = torch.as_tensor(discretize_labels(t, edges))
        self.c = torch.tensor(1 - e).float()
        self.patches = args.patches
        self.x = torch.empty((len(self.ids), args.patches, meta["path_dim"]), dtype=torch.float32)
        self.length = torch.empty(len(self.ids), dtype=torch.long)
        for i, original in enumerate(fit["bags"] + val["bags"]):
            bag = BudgetedPatientBag(original, args.patches, "eval", 3)
            block, = bag.read_block(next(bag.blocks(args.patches)), ("features_reference",))
            self.x[i].copy_(block)
            self.length[i] = args.patches - bag.padding
            bag.assert_unchanged()
            if self.length[i] <= 0 or not torch.isfinite(self.x[i]).all():
                raise ValueError("Empty or nonfinite pathology input")

    def batch(self, ix, seed=None):
        x, r = self.x[ix].to(self.device), self.rna[ix].to(self.device)
        length = self.length[ix]
        if seed is None:
            return x[:, None], r[:, None], length.to(self.device)
        if (ix < 0).any() or (ix >= self.size).any():
            raise ValueError("Augment fitting patients only")
        bags = [SimpleNamespace(patient_id=self.ids[j]) for j in ix.tolist()]
        views = x[:, None].expand(-1, 3, -1, -1).clone()
        for i, (n, bag) in enumerate(zip(length.tolist(), bags)):
            views[i, 1:, :n] = torch.stack(_feature_noise_pair(
                x[i, :n], bag.patient_id, ("<parity-budget>", 0, self.patches), seed, FEATURE_NOISE))
        rv = torch.stack([r] + [rna_view(r, bags, seed, v, RNA_NOISE, self.mask)
                                for v in ("A", "B")], 1)
        return views, rv, length.to(self.device)

    def refs(self):
        for ix in self.fit.split(20):
            yield self.batch(ix)

    def named(self):
        for ix in self.fit.split(20):
            yield [self.ids[i] for i in ix.tolist()], *self.batch(ix)

    def batches(self, generator):
        return patient_batches(torch.randperm(self.size, generator=generator), 20, 17)

    def training(self, ix, seed):
        return (*self.batch(ix, seed), self.y[ix], self.c[ix])
