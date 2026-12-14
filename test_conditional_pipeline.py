"""Synthetic end-to-end acceptance. This file never consumes a cohort on disk."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from dami_conditional_evidence import MODES
from dami_conditional_metrics import interval
from dami_conditional_model import ResidualWarmup, predict
from dami_pathway_training import validate
from dami_screen_inputs import screen_inputs
from dami_screen_training import train_segment
from run_dami_conditional import anchor, checked, focus, main, run, training_targets
from test_pathway_fold0_cli import make_fixture


def fixture(path):
    flags = make_fixture(path)
    return SimpleNamespace(device="cpu", input_plan=None, split_seed=137, inner_fraction=.2,
                           **{k[2:].replace("-", "_"): v for k, v in zip(flags[::2], flags[1::2])})


def test_dry_without_source_and_reject_reuse(tmp_path):
    args = ["--data", "absent", "--screen-plan", "absent", "--out", str(tmp_path/"out"), "--dry-run"]
    main(args)
    assert not (tmp_path/"out").exists()
    (tmp_path/"out").mkdir()
    with pytest.raises(SystemExit):
        main(args)


def test_bootstrap_is_on_gain_difference():
    # Distinct M0 errors. Comparing M2 alone would give a false 10-point advantage.
    a = np.array([11., 12., 13.])-np.array([10., 11., 12.])
    b = np.array([1., 2., 3.])-np.array([0., 1., 2.])
    assert interval([a-b, a-b])["ci95"] == [0., 0.]


def test_reference_and_factorial(tmp_path):
    old = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        _pipeline(tmp_path)
    finally:
        torch.set_num_threads(old)


def _pipeline(tmp_path):
    args = fixture(tmp_path/"source")
    # If any outer validation array is accessed, this test must fail.
    for i in range(48, 60):
        for suffix in (".pt", ".npy"):
            p = tmp_path/"source"/f"fixture_{i:02d}{suffix}"
            p.write_bytes(b"never open")
    dest = tmp_path/"new"
    with screen_inputs(args) as get:
        inp = get(64)
        bad = dict(settings={}, protocol="untrusted")
        with pytest.raises(ValueError):
            checked(bad, inp)
        base = inp.train_target.clone()
        residual = training_targets(inp)
        centered = training_targets(inp, False)
        assert (centered.train_target-residual.train_target).abs().max() > .01
        assert residual.train_target[:, inp.active].mean(1).abs().max() < 1e-6
        torch.testing.assert_close(base, inp.train_target)
        # All equal dense features always yield zero expression, including with nonzero bias.
        model = ResidualWarmup(inp.kw, "D")
        d = torch.randn(2, 29, 8)
        torch.testing.assert_close(model.pathway_scores(d), model.pathway_scores(d+d[:, :1]))
        assert model.pathway_scores(d[:, :1].expand_as(d)).abs().max() < 1e-5
        summary = run(inp, dest, seeds=(3,), w=2, s=1)
        json.dumps(summary, allow_nan=False)
        assert len(summary["arms"]) == 4*len(MODES)+1
        assert len(summary["comparisons"]) == 300
        assert summary["n_patients"] == 8 and summary["fit"] == 32
        for name in ("none", "absolute", "centered", "residual"):
            directory = dest/f"seed_3_{name}"
            report = json.loads((directory/"aggregate.json").read_text(encoding="utf8"))
            assert len(report["expression"]["per_pathway"]) == 29
            assert len(report["warmup"][-1]["valid_cells"]) == 8
            assert all(v["replay_error"] < 1e-5 for v in report["routes"].values())
            if name == "residual":
                assert report["warmup"][-1]["gradients"][-1]["query"] > 0
                assert report["warmup"][-1]["gradients"][-1]["readout"] > 0
        state = torch.load(dest/"seed_3_residual"/"adaptive.pt", weights_only=True)
        x, r, n = inp.batch(inp.val)
        y = predict(state, x, r, n)
        torch.testing.assert_close(y["intercept"]+y["terms"].sum((1, 2, 3))[:, None], y["logits"])
        assert y["terms"].shape == (8, 3, 30, 8)
        alt = predict(state, x, r.roll(1, 0), n)
        torch.testing.assert_close(y["share"][:, 0], alt["share"][:, 0], atol=0, rtol=0)
        # The original D continuation must replay exactly on CPU, including
        # dropout/RNG progression despite all of the additional probes.
        settings = SimpleNamespace(seed=3, variant="D", device="cpu", epochs=[1])
        _, reference = train_segment(settings, inp, 2, 1)
        saved = torch.load(dest/"seed_3_absolute"/"original_stage2.pt", weights_only=True)
        for key, item in reference["net"]["model_state"].items():
            if torch.is_tensor(item):
                torch.testing.assert_close(saved["model_state"][key], item, atol=0, rtol=0)
        from dami_pathway_model import PathwaySurvival
        expected = validate(PathwaySurvival.restore(saved), inp)
        for metric, value in expected.items():
            assert summary["arms"]["original_D"][metric] == pytest.approx(value, abs=1e-6)
        path = tmp_path/"curves.csv"
        path.write_text("patches,warmup_epochs,stage,epoch,c_index,nll\n"
                        f"512,5,2,5,{expected['c_index']},{expected['nll']}\n", encoding="utf8")
        short = focus(summary, anchor(path))
        assert short["anchor_matches"] and len(short["contrasts"]) == 8
        assert not focus(summary, dict(expected, nll=expected["nll"]+.01))["anchor_matches"]
        assert short["contrasts"][0]["candidate"] == "residual/adaptive"
        with pytest.raises(FileExistsError):
            run(inp, dest, seeds=(3,), w=2, s=1)
