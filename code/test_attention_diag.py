"""Synthetic controls for pathology attention diagnostics. No patient files."""
import math

import pytest
import torch

from attention_diagnostics import attention_summary, case_evidence


def _inputs(mode):
    # Different patient lengths exercise masking and equal patient weighting.
    base = torch.eye(2, dtype=torch.float64)
    lengths = torch.tensor([10, 5])
    valid = torch.arange(12)[None] < lengths[:, None]
    tokens = torch.zeros(2, 12, 2, dtype=torch.float64)
    tokens[:, :2] = base
    tokens[~valid] = 777.
    a = torch.zeros(2, 2, 12, dtype=torch.float64)
    if mode == "uniform":
        a[:] = valid[:, None].double() / lengths[:, None, None]
    elif mode == "shared":
        a[:, :, 0] = 1.
    elif mode == "distinct":
        a[:, :, :2] = base
    return base, dict(attention=a, length=lengths, probes=tokens,
                      queries=base.repeat(2, 1, 1), p=a @ tokens)


def test_high_overlap_is_not_necessarily_uniform():
    uniform = attention_summary(*_inputs("uniform"))
    shared = attention_summary(*_inputs("shared"))
    assert uniform["mean_pairwise_overlap"] == pytest.approx(1.)
    assert shared["mean_pairwise_overlap"] == pytest.approx(1.)
    assert uniform["normalized_entropy"] == pytest.approx(1.)
    assert uniform["entropy"] == pytest.approx((math.log(10) + math.log(5)) / 2)
    assert shared["normalized_entropy"] == 0.
    assert uniform["effective_patch_fraction"] == pytest.approx(1.)
    assert shared["effective_patch_fraction"] == pytest.approx(.15)
    assert uniform["top10_boundary_tie_fraction"] == 1.
    assert shared["top10_boundary_tie_fraction"] == 0.
    assert shared["top10_jaccard"] == 1.
    assert shared["pre_projection_rank"] == 1.
    assert shared["low_variance_fraction"] == 1.


def test_mixed_top_sets_and_single_patch():
    base, data = _inputs("distinct")
    data["length"] = torch.tensor([12, 1])
    data["attention"][0, :, :3] = torch.tensor([[.75, .25, 0], [.625, 0, .375]])
    data["attention"][1, :, :2] = torch.tensor([[1., 0], [1., 0]])
    result = attention_summary(base, data)
    assert result["top10_jaccard"] == pytest.approx((1 / 3 + 1) / 2)
    assert result["mean_pairwise_overlap"] == pytest.approx((.625 + 1) / 2)
    assert result["normalized_entropy"] < .5


def test_distinct_pathways_and_projection_collapse():
    base, data = _inputs("distinct")
    data["queries"][1] *= 2
    data["p"].fill_(1.)
    result = attention_summary(base, data)
    assert result["top10_jaccard"] == result["mean_pairwise_overlap"] == 0.
    assert result["pre_projection_cosine"] == result["base_query_cosine"] == 0.
    assert result["post_projection_cosine"] == pytest.approx(1.)
    assert result["pre_projection_rank"] == 2
    assert result["post_projection_rank"] == 1
    assert result["dynamic_relative_change"] == pytest.approx(.5)
    assert result["dynamic_patient_std"] == pytest.approx(.25)
    # Padding contains extreme but finite tokens. They must be ignored.
    data["probes"][data["probes"] == 777] = -33
    assert result == attention_summary(base, data)


def test_nonfinite_and_padding_are_rejected():
    base, data = _inputs("distinct")
    data["attention"][1, 0, [0, -1]] = .5
    with pytest.raises(ValueError, match="padding"):
        attention_summary(base, data)
    base, data = _inputs("shared")
    data["queries"][0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="Nonfinite"):
        attention_summary(base, data)
    with pytest.raises(ValueError, match="zero base"):
        attention_summary(base * 0, _inputs("uniform")[1])


def test_evidence_needs_same_budget_and_limits_causal_interpretation():
    flat = attention_summary(*_inputs("uniform"))
    sharp = attention_summary(*_inputs("shared"))
    row = {"p512_w2_s5": (512, flat)}
    with pytest.raises(ValueError, match="matched random reference"):
        case_evidence(dict(row, random_p1024=(1024, sharp)))
    report = case_evidence(dict(row, random_p512=(512, sharp)))
    assert set("ABCDEFG").issubset(report)
    assert report["D"]["supporting_checkpoints"] == ["p512_w2_s5"]
    assert report["F"]["status"] == report["G"]["status"] == "indistinguishable"
