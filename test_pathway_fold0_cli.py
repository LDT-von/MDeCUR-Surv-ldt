"""Portable BLCA fold-0 interface fixtures. All inputs are freshly generated."""
import csv
from pathlib import Path

import numpy as np
import torch

import comparison_fold0 as compare
from cancer_parity_bag import BudgetedPatientBag
from dense_routed_runner import reserve_routed_reference


def make_fixture(root):
    """Return CLI input arguments for 40 fit, 8 reserved and 12 validation rows."""
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "manifest.csv"
    reference = root / "survival_reference.csv"
    genes = root / "genes.txt"
    pathways = root / "pathways.gmt"
    symbols = [f"SYN_GENE_{j}" for j in range(35)]
    rng = torch.Generator().manual_seed(231)
    # Shared synthetic latent coordinates give the paired views some structure.
    linear = torch.randn(12, len(symbols), generator=rng) / (12 ** 0.5)
    with manifest.open("x", newline="", encoding="utf-8") as a, \
            reference.open("x", newline="", encoding="utf-8") as b:
        samples, labels = csv.writer(a), csv.writer(b)
        samples.writerow(["patient_id", "split", "wsi_pt", "rna_npy", "time", "event"])
        labels.writerow(["patient_id", "split", "time", "event"])
        for i in range(60):
            name = f"fixture_{i:02d}"
            split = "train" if i < 48 else "val"
            time = i + 1 if i < 48 else (i - 48) * 4 + 1.5
            event = int(i % 3 != 2)
            latent = torch.randn(12, generator=rng)
            patches = torch.randn(64, 12, generator=rng) + latent
            rna = latent @ linear + 0.1 * torch.randn(len(symbols), generator=rng)
            wsi_name, rna_name = name + ".pt", name + ".npy"
            with (root / wsi_name).open("xb") as f:
                torch.save(patches, f)
            with (root / rna_name).open("xb") as f:
                np.save(f, rna.numpy(), allow_pickle=False)
            samples.writerow([name, split, wsi_name, rna_name, time, event])
            labels.writerow([name, split, time, event])
    with genes.open("x", encoding="utf-8") as f:
        f.write("\n".join(symbols) + "\n")
    with pathways.open("x", encoding="utf-8") as f:
        for i in range(29):
            f.write("\t".join([f"set_{i}", f"id_{i}", *symbols[i:i + 7]]) + "\n")
    return ["--manifest", str(manifest), "--survival-reference", str(reference),
            "--genes", str(genes), "--pathways", str(pathways)]


def test_pathway_development_fixture(tmp_path):
    args = make_fixture(tmp_path / "pathway inputs")
    paths = {flag: Path(value) for flag, value in zip(args[::2], args[1::2])}
    data, labels, edges, meta = compare.load_inputs(
        paths["--manifest"], paths["--survival-reference"],
        genes=paths["--genes"], pathways=paths["--pathways"])
    try:
        assert meta["patients"] == {"train": 48, "val": 12}
        assert meta["events"] == {"train": 32, "val": 8}
        assert meta["pathway_indices"] == [list(range(i, i + 7)) for i in range(29)]
        assert meta["path_dim"] == 12 and meta["rna_dim"] == 35
        fit, (donors, ids) = reserve_routed_reference(
            data["train"], 8, meta["minimum_fit_batch_size"], 3)
        assert donors.shape == (8, 35) and len(fit["ids"]) == 40
        assert len(set(ids) | set(fit["ids"]) | set(data["val"]["ids"])) == 60
        t, e = labels["val"]
        assert ((e[:, None] == 1) & (t[:, None] < t[None, :])).sum() > 0
        assert len(edges) == 5
        bag = BudgetedPatientBag(fit["bags"][0], 64, "eval", 3)
        x, = bag.read_block(next(bag.blocks(64)), ("features_reference",))
        assert x.shape == (64, 12) and bag.padding == 0
    finally:
        compare.close(data)
