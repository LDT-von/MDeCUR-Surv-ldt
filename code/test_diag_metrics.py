"""Probe alignment, patient-only bootstrap, leakage sentinels and hard failure cases."""
import math
import pytest
import torch

from bootstrap_intervals import intervals
from diag_metrics import diagnose, diagnose_detailed, _folds, _regress, GRID


def fixture():
    rng = torch.Generator().manual_seed(241)
    x = torch.randn(58, 5, 3, dtype=torch.float64, generator=rng)
    y = x[:, :, 1] - x[:, :, 1].mean(1, keepdim=True)
    return x[:40], x[40:], y[:40], y[40:], torch.ones(5, dtype=torch.bool)


def test_partial_rank_and_inactive_targets():
    x, z, y, t, a = fixture()
    x[..., 2] = x[..., 1]
    z[..., 2] = z[..., 1]
    y[:, 2] = 3.
    a[4] = False
    m = diagnose(x, z, y, t, a)
    assert len(m) == 20
    for key, v in m.items():
        if key.startswith("per_pathway"):
            assert v.dtype == torch.float64 and v.isnan().tolist() == [False, False, True, False, True]
        else:
            assert math.isfinite(v)
    assert m["residual_local_gain"] > 0


def test_no_validation_leakage_in_lambdas_or_transforms():
    data = fixture()
    first, _, _, choices = diagnose_detailed(*data)
    x, v, y, t, active = data
    second, _, _, other = diagnose_detailed(x, v * 1.5, y, t + 50., active)
    assert all(torch.equal(a, b) for a, b in zip(choices, other))
    assert torch.equal(first["per_pathway_linear_explain"], second["per_pathway_linear_explain"])
    assert second["global_mse"] > 100 * first["global_mse"]
    again = diagnose(*data)
    for key, value in first.items():
        torch.testing.assert_close(again[key], value, rtol=0, atol=0)


def test_per_target_grid_matches_direct_scalar_cv():
    x, v, y, _, _ = fixture()
    folds = _folds(len(x), 4)
    _, choices = _regress(y, x.transpose(0, 1), v.transpose(0, 1), folds=folds)
    for i in range(5):
        err = []
        for lam in GRID:
            total = 0.
            for fit, held in folds:
                a = x[fit, i]
                mu, sd = a.mean(0), a.std(0, correction=0)
                z = (a - mu) / sd
                center = y[fit, i].mean()
                w = torch.linalg.solve(z.T @ z + lam * torch.eye(3, dtype=z.dtype),
                                       z.T @ (y[fit, i] - center))
                pred = center + (x[held, i] - mu) / sd @ w
                total += (pred - y[held, i]).square().sum()
            err.append(total)
        assert choices[i] == GRID[torch.stack(err).argmin()]


def test_exact_copy_and_true_new_information():
    f, v, y, t, a = fixture()
    for z in (f, v):
        g = z.mean(1, keepdim=True)
        z.copy_(g * torch.linspace(.1, 1.9, 5, dtype=z.dtype)[None, :, None])
    m, _, extra, _ = diagnose_detailed(f, v, y, t, a)
    assert extra["exact_affine_columns"] == 15
    assert m["residual_effective_rank"] == 0
    assert abs(m["residual_local_gain"]) < 1e-12 and abs(m["residual_pathway_gain"]) < 1e-12
    assert diagnose(*fixture())["residual_local_gain"] > .1


def test_invalid_inputs():
    f, v, y, t, a = fixture()
    for data in ((f[:19], v, y[:19], t, a), (f, v[:1], y, t[:1], a),
                 (f[:, :1], v[:, :1], y[:, :1], t[:, :1], a[:1]),
                 (f, v, y, t, ~a), (f, v, y, t[:, :-1], a),
                 (f, v * float("inf"), y, t, a), (f, v, y * float("nan"), t, a)):
        with pytest.raises(ValueError):
            diagnose(*data)


def test_bootstrap_rows_stay_together_and_match_raw_point_estimates():
    m, losses, _, _ = diagnose_detailed(*fixture())
    output = intervals("x", losses)
    assert len(output) == 5
    for item in output:
        assert item["estimate"] == pytest.approx(m[item["metric"]])
    rng = torch.Generator().manual_seed(137)
    ix = torch.randint(18, (2000, 18), generator=rng)
    expected = (losses["m0"] - losses["m2"])[ix].mean((1, 2))
    by_name = {r["metric"]: r for r in output}
    assert by_name["residual_local_gain"]["lo"] == pytest.approx(float(expected.quantile(.025)))
    skill = (1 - losses["m2"][ix].mean(1) / losses["mean"][ix].mean(1)).mean(1)
    assert by_name["matched_skill"]["hi"] == pytest.approx(float(skill.quantile(.975)))
    with pytest.raises(ValueError):
        intervals("x", losses, n_boot=1999)
