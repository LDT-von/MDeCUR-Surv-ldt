"""Synthetic split, provenance and leakage checks for the screening entry point."""
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import comparison_fold0 as comparison
from dami_pathway_data import load
from dami_screen_inputs import screen_inputs
from test_pathway_fold0_cli import make_fixture


def _fixture(tmp_path):
    args = make_fixture(tmp_path / "inputs with spaces")
    return SimpleNamespace(**{flag[2:].replace("-", "_"): Path(value)
                              for flag, value in zip(args[::2], args[1::2])},
                           reference_run=None, input_plan=None, device="cpu", patches=64,
                           split_seed=3, inner_fraction=.2)


def _edit(path, fn):
    with path.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    fn(rows)
    with path.open("w", encoding="utf-8", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_reuse_cohort_preserve_reserve_and_exclude_validation(tmp_path, monkeypatch):
    args = _fixture(tmp_path)
    root = args.manifest.parent
    torch.save(torch.ones(5, 12), root / "slide b.pt")
    _edit(args.manifest, lambda rows: rows[1].update(wsi_pt=json.dumps(["fixture_01.pt", "slide b.pt"])))
    original = load(args)
    plan = comparison.make_plan(args.manifest, args.survival_reference, genes=args.genes, pathways=args.pathways)
    frozen = tmp_path / "plan.json"
    frozen.write_text(json.dumps(plan), encoding="utf-8")
    # Any attempt to read outer validation arrays (including hashes) would fail.
    for i in range(48, 60):
        for suffix in (".npy", ".pt"):
            (root / f"fixture_{i:02}{suffix}").rename(root / f"unused_{i:02}{suffix}")
    real = comparison.load_inputs
    calls = []

    def counted(*a, **kw):
        calls.append(1)
        return real(*a, **kw)

    monkeypatch.setattr(comparison, "load_inputs", counted)
    with screen_inputs(args) as get:
        a = get(64)
        b = get(128)
        assert len(calls) == 1
        assert b.size == 32 and len(b.val) == 8
        assert int(b.length[b.ids.index("fixture_01")]) == 69
        assert set(b.ids) == set(original.ids[:original.size])
        assert b.signature["reserve"] == original.signature["reserve"]
        assert b.signature == a.signature and b.meta == a.meta
        assert 0 < b.event.sum() < len(b.val)
        assert not (set(b.ids[:b.size]) & set(b.ids[b.size:]))
    config = SimpleNamespace(input_plan=frozen, device="cpu", inner_fraction=.2, split_seed=3)
    with screen_inputs(config) as get:
        rerun = get(64)
        assert rerun.signature == a.signature and rerun.meta == a.meta
        assert torch.equal(rerun.x, a.x)
    np.save(root / "fixture_00.npy", np.ones(35, dtype=np.float32))
    with pytest.raises(ValueError, match="differ"):
        with screen_inputs(config):
            pytest.fail("changed train RNA should be rejected")


def test_holdout_modification_cannot_change_fit_inputs_or_bin_edges(tmp_path):
    args = _fixture(tmp_path)
    with screen_inputs(args) as get:
        before = get(64)
    hold = set(before.ids[before.size:])

    def change_times(rows):
        for row in rows:
            if row["patient_id"] in hold:
                row["time"] = str(float(row["time"]) + 1000)

    for path in (args.manifest, args.survival_reference):
        _edit(path, change_times)
    for pid in hold:
        np.save(args.manifest.parent / (pid + ".npy"), np.full(35, 1e3, dtype=np.float32))
    with screen_inputs(args) as get:
        after = get(64)
    assert before.signature == after.signature
    assert before.meta["bin_edges"] == after.meta["bin_edges"]
    assert torch.equal(before.train_target, after.train_target)
    assert torch.equal(before.rna[before.fit], after.rna[after.fit])
    assert torch.equal(before.y[before.fit], after.y[after.fit])
    assert not torch.equal(before.val_target, after.val_target)
    assert np.all(after.time > before.time)


@pytest.mark.parametrize("which", ["manifest", "survival_reference"])
@pytest.mark.parametrize("update", [dict(split="test"), dict(patient_id="fixture_01")])
def test_reject_test_and_duplicate_ids_before_arrays(tmp_path, which, update, monkeypatch):
    args = _fixture(tmp_path)
    _edit(getattr(args, which), lambda rows: rows[-1].update(**update))
    monkeypatch.setattr(comparison, "load_inputs", lambda *a, **kw: pytest.fail("opened feature arrays"))
    with pytest.raises(ValueError, match="test|Duplicate"):
        with screen_inputs(args):
            pytest.fail("invalid manifest should be rejected")


@pytest.mark.parametrize("field,path", [("wsi_pt", "./fixture_01.pt"), ("rna_npy", "fixture_01.npy")])
def test_reject_a_training_array_also_assigned_to_outer_validation(tmp_path, field, path):
    args = _fixture(tmp_path)
    _edit(args.manifest, lambda rows: rows[-1].update({field: path}))
    with pytest.raises(ValueError, match="Duplicate feature"):
        with screen_inputs(args):
            pytest.fail("cross-split path collision")
