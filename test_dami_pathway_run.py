"""Exercise the same public entrypoint used by the shell launcher, on synthetic data."""
import json

import pytest
import torch

import comparison_fold0 as comparison
from dami_pathway_fold0 import main
from test_pathway_fold0_cli import make_fixture


def test_train_resume_replay_and_detect_mismatch(tmp_path):
    files = make_fixture(tmp_path / "fixture")
    out = tmp_path / "results"
    plan = comparison.make_plan(files[1], files[3], genes=files[5], pathways=files[7])
    source = tmp_path / "frozen.json"
    source.write_text(json.dumps(plan), encoding="utf8")
    args = ["--input-plan", str(source), "--device", "cpu", "--out", str(out),
            "--seeds", "17", "--patches", "64", "--warmup-epochs", "1", "--epochs", "1"]
    with torch.random.fork_rng(devices=[]):
        main(args + ["--check-inputs"])
        assert not out.exists()
        main(args)
        result = json.loads((out / "summary.json").read_text())
        assert len(result["rows"]) == 8 and len(result["paired"]) == 10
        for variant in "ABCD":
            folder = out / ("seed17_" + variant)
            first = json.loads((folder / "stage1_epoch001.json").read_text())
            assert first["training"]["patients"] == 40
            assert len(first["training"]["valid_cells"]) == 8
            for grad in first["training"]["gradients"]:
                assert (grad["query"] is not None) == (variant in "BD")
                assert (grad["readout"] is not None) == (variant in "CD")
            second = json.loads((folder / "stage2_epoch001.json").read_text())
            assert "expression" not in second["training"]["loss"]
            report = json.loads((folder / "report.json").read_text())
            for stage in report["endpoints"].values():
                assert stage["rna_swap_invariant"]
                assert len(stage["probe"]["per_pathway"]) == 29
                assert set(stage["roles"]) == {"global", "dense"}
        # A previous partial attempt must not shadow any intact job.
        (out / "seed17_D").rename(out / ".interrupted_D")
        main(args + ["--resume"])
        main(args + ["--verify"])
        with pytest.raises(FileExistsError):
            main(args)
        with pytest.raises(RuntimeError, match="settings"):
            main(args + ["--resume", "--epochs", "2"])
        with (out / "seed17_A" / "stage2.pt").open("ab") as handle:
            handle.write(b"invalid")
        with pytest.raises(RuntimeError, match="Changed artifacts"):
            main(args + ["--verify"])


def test_reject_test_before_reading_any_arrays(tmp_path):
    manifest = tmp_path / "mixed.csv"
    manifest.write_text("patient_id,split,wsi_pt,rna_npy,time,event\n"
                        "synthetic,test,missing.pt,missing.npy,1,1\n", encoding="utf8")
    with pytest.raises(ValueError, match="test rejected BEFORE"):
        main(["--device", "cpu", "--out", str(tmp_path / "unused"), "--manifest", str(manifest),
              "--survival-reference", "missing.csv", "--genes", "missing.txt", "--pathways", "missing.gmt"])
