"""Round-trip synthetic tests for the archived R/U continuation experiments."""

import csv
import json
from contextlib import ExitStack
from unittest.mock import patch

import pytest
import torch

import comparison_fold0 as protocol
import test_comparison_fold0 as legacy
from scripts.audit_ru_continuation import audit
from scripts.run_ru_frozen_control import run_control


@pytest.fixture(scope="module")
def fold():
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    fixture = legacy.Fold0ComparisonTest()
    try:
        fixture.setUp()
        with ExitStack() as config:
            config.enter_context(patch.dict(protocol.SETTINGS, num_patches=64, patch_chunk_size=64))
            config.enter_context(patch.dict(protocol.ROUTED_SETTINGS, donors=3))
            config.enter_context(patch.dict(protocol.MIIB_SETTINGS, heads=2))
            root = fixture.root
            plan = protocol.make_plan(fixture.manifest, fixture.reference, fixture.ref_run,
                                      epochs=2, routed_validation_curves=True)
            plan_path = root / "plan_adaptive.json"
            protocol.write_new(plan_path, plan)
            plan_hash = protocol.digest(plan_path)
            warm_dir = root / "stage0_adaptive"
            warm = protocol.run_model(plan_path, plan_hash, protocol.ROUTED_STAGE0, warm_dir)
            protocol.run_model(plan_path, plan_hash, "routed_ru_aux", root / "routed_ru_aux",
                               stage0=warm_dir / "checkpoint.pt", stage0_sha256=warm["stage0_sha256"])
            yield root
    finally:
        fixture.doCleanups()
        torch.set_num_threads(old_threads)


def test_crossed_readouts_reproduce_both_anchors(fold):
    result = audit(fold, torch.device("cpu"))
    report = json.loads((fold / "routed_ru_aux/report.json").read_text(encoding="utf-8"))
    assert result["plan_sha256"] == protocol.digest(fold / "plan_adaptive.json")
    assert result["warmup_sha256"] == protocol.digest(fold / "stage0_adaptive/checkpoint.pt")
    assert result["final_sha256"] == protocol.digest(fold / "routed_ru_aux/checkpoint_last.pt")
    values = result["validation"]
    assert set(values) == {f"{encoder}_representation__{head}_head"
                           for encoder in ("warmup", "final") for head in ("warmup", "final")}
    for phase, source in (("warmup", "ru_warmup_validation"), ("final", "last_validation")):
        diagonal = values[f"{phase}_representation__{phase}_head"]
        assert diagonal["c_index"] == pytest.approx(report[source]["c_index"])
        assert diagonal["nll"] == pytest.approx(report[source]["validation_nll"])
    for row in values.values():
        good, bad, tied = row["concordant_pairs"], row["discordant_pairs"], row["tied_risk_pairs"]
        assert (good + 0.5 * tied) / (good + bad + tied) == pytest.approx(row["c_index"])
    assert [r["epoch"] for r in result["training_clipped_event_bounds"]] == [1, 2]


def test_audit_refuses_mismatched_saved_predictions(fold):
    path = fold / "stage0_adaptive/val_predictions_ru_warmup.csv"
    original = path.read_bytes()
    try:
        with path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        rows[0]["survival_bin_0"] = "-1"
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        with pytest.raises(AssertionError, match="Baseline replay differs"):
            audit(fold, torch.device("cpu"))
    finally:
        path.write_bytes(original)


def test_control_reuses_schedule_and_updates_only_heads(fold, tmp_path):
    plan = fold / "plan_adaptive.json"
    warm_path = fold / "stage0_adaptive/checkpoint.pt"
    source_dir = fold / "routed_ru_aux"
    inputs = [plan, warm_path, source_dir / "report.json", source_dir / "checkpoint_last.pt",
              fold / "stage0_adaptive/val_predictions_ru_warmup.csv", source_dir / "val_predictions_last.csv"]
    original_hashes = {path: protocol.digest(path) for path in inputs}
    original = json.loads((source_dir / "report.json").read_text(encoding="utf-8"))
    out = tmp_path / "frozen"
    report = run_control(fold, out)
    assert report == json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["model_id"] == "routed_ru_aux_frozen_encoder" and not report["test_evaluated"]
    for key in ("plan_sha256", "stage0_sha256", "start_ru_state_sha256", "train_fit_ids_sha256",
                "donor_ids_sha256", "training_schedule_sha256", "training_sampling_sha256",
                "batch_sizes", "optimizer_steps"):
        assert report[key] == original[key]
    assert [r["epoch"] for r in report["validation_curve"]] == [1, 2]
    assert report["last_validation"]["c_index"] == report["validation_curve"][-1]["Harrell_C"]
    assert report["last_validation"]["validation_nll"] == report["validation_curve"][-1]["NLL"]
    assert report["non_head_state_unchanged"]
    heads = {"common_head.weight", "common_head.bias", "private_head.weight"}
    assert set(report["trainable_parameters"]) == heads
    initial = torch.load(warm_path, weights_only=True, map_location="cpu")["model_state"]
    final = torch.load(out / "checkpoint_last.pt", weights_only=True, map_location="cpu")["model_state"]
    assert initial.keys() == final.keys()
    for name in initial.keys() - heads:
        if torch.is_tensor(initial[name]):
            assert torch.equal(initial[name], final[name]), name
        else:
            assert initial[name] == final[name], name
    assert any(not torch.equal(initial[name], final[name]) for name in heads)
    assert (out / "val_predictions_last.csv").is_file()
    saved = {p: protocol.digest(p) for p in out.iterdir()}
    with pytest.raises(FileExistsError):
        run_control(fold, out)
    assert {path: protocol.digest(path) for path in saved} == saved
    assert {path: protocol.digest(path) for path in inputs} == original_hashes
