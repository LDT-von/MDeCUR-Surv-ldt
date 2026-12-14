"""Synthetic test fixtures for the CPU diagnostics. No patient files are used."""

import pytest
import torch

import synthetic_controls as controls


@pytest.mark.parametrize("case", controls.CASES)
def test_generation_is_float64_reproducible_and_fit_standardized(case):
    rng_before = torch.random.get_rng_state()
    original = controls.generate(case, 3)
    repeat = controls.generate(case, 3)
    assert torch.equal(rng_before, torch.random.get_rng_state())
    assert all(torch.equal(a, b) for a, b in zip(original, repeat))
    x, v, y, t, mask = original
    assert x.shape == (236, 29, 8) and v.shape == (59, 29, 8)
    assert y.shape == (236, 29) and t.shape == (59, 29)
    assert mask.dtype == torch.bool and mask.shape == (29,) and mask.all()
    assert all(a.dtype == torch.float64 and a.device.type == "cpu" for a in (x, v, y, t))
    assert y.mean(0).abs().max() < 1e-12
    assert (y.std(0, correction=0) - 1).abs().max() < 1e-12
    assert not torch.equal(x, controls.generate(case, 17)[0])


def test_affine_and_nonlinear_cases_have_known_global_projection():
    global_x = torch.cat(controls.generate("A", 42)[:2])[:, 0]
    design = torch.cat((torch.ones_like(global_x[:, :1]), global_x), 1)
    for case in "ABCD":
        p = torch.cat(controls.generate(case, 42)[:2])
        assert (p.mean(1) - global_x).abs().max() < 1e-12
        target = (p - global_x[:, None]).flatten(1)
        coef = torch.linalg.lstsq(design[:236], target[:236], driver="gelsd").solution
        error = (design[236:] @ coef - target[236:]).abs().max()
        if case == "D":
            assert error > .01
        else:
            assert error < 1e-12


def test_noise_and_signal_only_change_the_target():
    e = controls.generate("E", 17)
    f = controls.generate("F", 17)
    assert torch.equal(e[0], f[0]) and torch.equal(e[1], f[1])
    assert not torch.equal(e[2], f[2])
    assert not torch.equal(e[3], f[3])


def test_scaled_global_signal_exposes_legacy_false_positive():
    from replay_common import add_baseline
    add_baseline()
    from dami_pathway_metrics import pathway_metrics
    for seed in controls.SEEDS:
        batch = controls.scale_signal(seed)
        p = torch.cat(batch[:2])
        torch.testing.assert_close(p.mean(1), p[:, -1], atol=1e-12, rtol=1e-12)
        legacy = pathway_metrics(*batch)
        assert all(legacy[k] > 0 for k in controls.OLD_KEYS)


def test_gate_retains_noise_summary_and_refuses_bad_or_missing_controls():
    rows = []
    for case in controls.CASES:
        seeds = controls.SEEDS + controls.EXTRA_NOISE_SEEDS if case == "E" else controls.SEEDS
        for s in seeds:
            rows.append(dict(case=case, seed=s, original_valid=False, corrected_valid=False,
                             original_local_gain=0., residual_pathway_gain=0.,
                             residual_local_gain={"E": -.1, "F": .3}.get(case, 0.)))
    noise = [r for r in rows if r["case"] == "E"]
    noise[0]["residual_local_gain"] = .01
    first = controls.summarize(rows)
    assert first["passed"] and first["noise_n"] == 23
    assert first["noise_mean"] < 0 and first["noise_std"] > 0
    assert first["noise_false_positive_rate"] == pytest.approx(1 / 23)
    assert first["noise_joint_false_positive_rate"] == 0
    noise[1]["residual_local_gain"] = noise[2]["residual_local_gain"] = .01
    assert not controls.summarize(rows)["passed"]
    with pytest.raises(ValueError, match="Missing"):
        controls.summarize(rows[:-1])
    with pytest.raises(ValueError, match="duplicate"):
        controls.summarize(rows + [rows[0]])
