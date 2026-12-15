"""V1 split, plan and resume checks with generated tensors only."""

import csv
import json
import shutil

import pytest
import torch

from cancer_parity import dct_bin_edges
from dami_unified_data import development_folds, fold_inputs
from dami_unified_train import Recipe
import run_dami_v1 as entry
from test_pathway_fold0_cli import make_fixture


def test_train_only_isolation_and_fit_bins(tmp_path):
    make_fixture(tmp_path)
    # Held-out features need not be available to this entry point.
    (tmp_path / "fixture_48.pt").unlink()
    (tmp_path / "fixture_48.npy").unlink()
    folds = development_folds(tmp_path)
    expected = {f"fixture_{i:02d}" for i in range(48)}
    assert sorted(i for f in folds for i in f.val) == sorted(expected)
    for fold in folds:
        assert fold.mode == "train_only"
        parts = fold.fit + fold.stop + fold.val + fold.reserved
        assert len(parts) == len(expected) and set(parts) == expected and len(fold.reserved) == 8
    with fold_inputs(folds[0], "cpu", 64) as inp:
        edges = dct_bin_edges(inp.all_time[inp.fit].numpy(), inp.all_event[inp.fit].numpy(), 4)
        assert inp.edges == edges[1:-1].tolist()
        assert len(inp.pathways) == 29 and inp.pathways[0] == dict(name="set_0", id="id_0")
        with pytest.raises(ValueError, match="Augment fitting"):
            inp.batch(inp.stop, seed=3)


def test_reject_invalid_rows(tmp_path):
    make_fixture(tmp_path)
    manifest = tmp_path / "manifest.csv"
    raw = manifest.read_text(encoding="utf8")
    for old, new, reason in [
        ("fixture_01,train", "fixture_00,train", "Duplicate"),
        ("fixture_48,val", "fixture_48,test", "test"),
        ("fixture_48.npy", "fixture_00.npy", "Duplicate"),
    ]:
        manifest.write_text(raw.replace(old, new), encoding="utf8")
        with pytest.raises(ValueError, match=reason):
            development_folds(tmp_path)


def test_supplied_assignment_and_mismatch(tmp_path):
    root = tmp_path / "source"
    make_fixture(root)
    for k in range(5):
        path = tmp_path / f"fold_{k}"
        path.mkdir()
        for name in ("genes.txt", "pathways.gmt"):
            shutil.copyfile(root / name, path / name)
        for name in ("manifest.csv", "survival_reference.csv"):
            with (
                (root / name).open(newline="", encoding="utf8") as src,
                (path / name).open("w", newline="", encoding="utf8") as dst,
            ):
                reader = csv.DictReader(src)
                writer = csv.DictWriter(dst, reader.fieldnames)
                writer.writeheader()
                for i, row in enumerate(reader):
                    row["split"] = "val" if i % 5 == k else "train"
                    if "wsi_pt" in row:
                        for field in ("wsi_pt", "rna_npy"):
                            row[field] = str(root / row[field])
                    writer.writerow(row)
    folds = development_folds(tmp_path)
    assert [len(f.val) for f in folds] == [12] * 5
    assert all(f.mode == "supplied" for f in folds)
    with fold_inputs(folds[1], "cpu", 64) as inp:
        assert len(inp.val) == 12
    for name in ("manifest.csv", "survival_reference.csv"):
        shutil.copyfile(tmp_path / "fold_0" / name, tmp_path / "fold_1" / name)
    with pytest.raises(ValueError, match="overlapping"):
        development_folds(tmp_path)


def test_cli_plan_and_completed_resume(tmp_path, monkeypatch):
    root, out = tmp_path / "source", tmp_path / "out"
    make_fixture(root)
    spec = entry.cohorts([f"demo={root}"])
    recipe = Recipe(patches=64, epochs=1)
    with pytest.raises(ValueError, match="once"):
        entry.cohorts([f"demo={root}", f"DEMO={root}"])
    monkeypatch.setattr(entry, "configure", lambda dev: None)
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        report = entry.run(spec, out, "cpu", False, recipe)
    finally:
        torch.set_num_threads(old)
    assert report == json.loads((out / "summary.json").read_bytes())
    group = report["cohorts"]["DEMO"]
    assert group["patients"] == 48 and group["events"] == 32
    assert group["best_epochs"] == [3] * 5
    assert len(group["c_index"]["per_fold"]) == 5

    def fail(*args, **kwargs):
        raise AssertionError("Should not retrain, re-evaluate or reserve GPU")

    monkeypatch.setattr(entry, "configure", fail)
    monkeypatch.setattr(entry, "train_fold", fail)
    assert report == entry.run(spec, out, "cpu", True, recipe)
    with pytest.raises(FileExistsError):
        entry.run(spec, out, "cpu", False, recipe)
    with pytest.raises(ValueError, match="protocol"):
        entry.run(spec, out, "cpu", True, Recipe())
    (out / "DEMO" / "fold_2" / "best.pt").write_bytes(b"broken")
    with pytest.raises(ValueError, match="inconsistent"):
        entry.run(spec, out, "cpu", True, recipe)
