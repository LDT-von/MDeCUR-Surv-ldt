"""Synthetic checks only. No manifests or patient files are opened."""
import json

import numpy as np
import pytest
from sksurv.metrics import concordance_index_censored

from dami_conditional_stats import compare


def _scores(arm, time, event, ix):
    risk, loss = arm
    c = [concordance_index_censored(event[ix], time[ix], r[ix], tied_tol=1e-8)[0]
         for r in risk]
    return np.array([c, loss[:, ix].mean(1)]).T


def test_paired_resampling_matches_explicit_sksurv_with_ties():
    rng = np.random.default_rng(31)
    time = np.repeat(np.arange(1., 9.), 3)
    event = np.tile([True, True, False], 8)
    arms = {}
    for name in ["z", "a", "x"]:
        risk = rng.integers(0, 3, (3, len(time))) + rng.normal(size=(3, len(time))) * 1e-8
        arms[name] = risk, rng.random(risk.shape)
    result = compare(arms, time, event, draws=111, seed=137)
    json.dumps(result, allow_nan=False)
    assert result["valid_draws"] == dict(c_index=111, nll=111)
    assert result["n_patients"] == 24 and result["n_seeds"] == 3
    for name, item in result["arms"].items():
        expected = _scores(arms[name], time, event, np.arange(len(time)))
        np.testing.assert_allclose([[p["c_index"], p["nll"]] for p in item["per_seed"]], expected)
        np.testing.assert_allclose([item["c_index"], item["nll"]], expected.mean(0))

    assert [(p["reference"], p["candidate"]) for p in result["comparisons"]] == [
        ("z", "a"), ("z", "x"), ("a", "x")]
    diffs = []
    for ix in np.random.default_rng(137).integers(len(time), size=(111, len(time))):
        a, b = [_scores(arms[k], time, event, ix) for k in ("z", "a")]
        diffs.append((b - a).mean(0) * [1, -1])
    pair = result["comparisons"][0]
    for j, key in enumerate(("c_index_gain", "nll_gain")):
        np.testing.assert_allclose(pair[key]["ci95"], np.quantile(diffs, [.025, .975], axis=0)[:, j],
                                   atol=1e-14)


def test_equal_time_event_censor_pair_no_pair_draws_and_direction():
    arms = dict(bad=([[1., 2.]], [[4., 3.]]), good=([[2., 1.]], [[1., 1.]]))
    result = compare(arms, [3., 3.], [1, 0], draws=100)
    assert 0 < result["valid_draws"]["c_index"] < 100
    assert result["valid_draws"]["nll"] == 100
    pair = result["comparisons"][0]
    assert pair["c_index_gain"] == dict(estimate=1., ci95=[1., 1.], per_seed=[1.])
    assert pair["nll_gain"] == dict(estimate=2.5, ci95=[2., 3.], per_seed=[2.5])
    empty = compare(arms, [3., 3.], [1, 0], draws=1, seed=0)
    assert empty["valid_draws"]["c_index"] == 0
    assert empty["comparisons"][0]["c_index_gain"]["ci95"] is None
    json.dumps(empty, allow_nan=False)


def test_identical_arms_have_exact_zero_intervals():
    arm = (np.arange(36).reshape(3, 12), np.zeros((3, 12)))
    pair = compare(dict(ref=arm, copy=arm), np.arange(12), np.ones(12))["comparisons"][0]
    for k in ["c_index_gain", "nll_gain"]:
        assert pair[k] == dict(estimate=0., per_seed=[0.] * 3, ci95=[0., 0.])


def test_rejects_invalid_patients_and_mismatched_arms():
    base = np.ones((2, 3))
    arms = dict(a=(base, base))
    for time, event in (([1, 2], [1, 0]), ([1, 2, np.nan], [1, 0, 0]), ([1, 2, 3], [0, 0, 1]),
                        ([1, 2, 3], [1, 2, 0]), ([1, 1, 1], [1, 1, 1])):
        with pytest.raises(ValueError):
            compare(arms, time, event)
    for arm in [(base[:1], base[:1]), (base, base[0]), (base, base * np.inf)]:
        with pytest.raises(ValueError):
            compare(dict(arms, b=arm), [1, 2, 3], [1, 1, 0])
