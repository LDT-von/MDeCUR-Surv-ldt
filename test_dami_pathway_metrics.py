import json
from itertools import combinations

import pytest
import torch

from dami_pathway_metrics import fit_pathway_targets, pathway_metrics, attention_metrics


def test_train_only_rna_targets_and_inactive_genes():
    x = torch.tensor([[0., 2., 5.], [1., 1., 5.], [2., 0., 5.]], requires_grad=True)
    targets = fit_pathway_targets(x, [[0], [0, 1], [2], [0, 2]])
    assert targets.active.tolist() == [True, False, False, True]
    y = targets.transform(x)
    assert not y.requires_grad and y.dtype == torch.float32
    torch.testing.assert_close(y[:, targets.active].mean(0), torch.zeros(2))
    torch.testing.assert_close(y[:, targets.active].std(0, correction=0), torch.ones(2))
    test = torch.tensor([[4., -5., 1000.], [27., 20., 0.]])
    value = targets.transform(test)
    torch.testing.assert_close(value[:1], targets.transform(test[:1]))
    assert not value[:, ~targets.active].count_nonzero()
    assert value[0, 0].item() == pytest.approx(3 / (2 / 3)**.5)
    torch.testing.assert_close(value[:, 0], value[:, 3])
    with pytest.raises(ValueError):
        targets.transform(test[:, :2])
    for invalid in ([], [[]], [[-1]], [[3]], [[1, 1]], [[1.5]]):
        with pytest.raises(ValueError):
            fit_pathway_targets(x, invalid)


def test_identifiable_pathways_outperform_pooled_swaps_and_wrong_patients():
    g = torch.Generator().manual_seed(191)
    x = torch.randn(256, 7, 8, generator=g)
    y = x[..., 0] - x[..., 0].mean(1, keepdim=True)
    active = torch.arange(7) != 2
    y[:, 2] = 500.
    r = pathway_metrics(x[:180], x[180:], y[:180], y[180:], active)
    json.dumps(r, allow_nan=False)
    assert r["active_pathways"] == 6 and r["matched_skill"] > .9
    assert r["local_gain"] > .5 and min(r["pathway_gain"], r["patient_gain"]) > 1.
    assert r["per_pathway"][2] == dict(index=2, active=False)
    s = pathway_metrics(x[:180], x[180:].roll(1, 1), y[:180], y[180:], active)
    assert s["local_gain"] < 0
    assert s["pooled_mse"] == pytest.approx(r["pooled_mse"])
    with pytest.raises(ValueError):
        pathway_metrics(x[:180], x[180:], y[:180], y[180:], ~torch.ones_like(active))


def test_perfectly_identical_tokens_add_no_local_value_or_identity():
    x = torch.arange(9, dtype=torch.float64).view(9, 1, 1).expand(9, 4, 8)
    y = x[..., 2].clone()
    y[:, 3] = 0
    d = pathway_metrics(x[:6], x[6:], y[:6], y[6:], torch.tensor([True, True, True, False]))
    assert abs(d["local_gain"]) < 1e-12 and abs(d["pathway_gain"]) < 1e-12


def test_all_swaps_match_direct_ridge():
    g = torch.Generator().manual_seed(133)
    x = torch.randn(36, 4, 8, generator=g, dtype=torch.float64)
    x[:, 2] *= 6
    y = x[..., 3] + x[..., 1]
    a = pathway_metrics(x[:30], x[30:], y[:30], y[30:], torch.ones(4, dtype=torch.bool))
    pool = x.mean(1)
    target = y[:, 2]
    features = torch.cat([pool, x[:, 2] - pool], dim=1)
    mu, std = features[:30].mean(0), features[:30].std(0, correction=0)
    z = (features[:30] - mu) / std
    center = target[:30].mean()
    coef = torch.linalg.solve(z.T @ z + 6 * torch.eye(16), z.T @ (target[:30] - center))
    expected = a["per_pathway"][2]
    predictions = []
    for j in range(4):
        inp = torch.cat([pool, x[:, j] - pool], dim=1)[30:]
        predictions.append(((inp - mu) / std) @ coef + center)
    wrong = [(predictions[j] - target[30:]).square().mean() for j in (0, 1, 3)]
    shuffled = [(predictions[2] - target[30:].roll(j)).square().mean() for j in range(1, 6)]
    assert expected["swapped_mse"] == pytest.approx(float(torch.stack(wrong).mean()))
    assert expected["shuffled_mse"] == pytest.approx(float(torch.stack(shuffled).mean()))


def test_attention_overlap_padding_and_zero_variance():
    g = torch.Generator().manual_seed(281)
    a = torch.randn(3, 6, 16, generator=g)
    n = torch.tensor([16, 8, 1])
    a = a.masked_fill(torch.arange(16)[None, None] >= n[:, None, None], -torch.inf).softmax(-1)
    x = torch.zeros(3, 6, 8)
    x[1, 3, :] = 1
    r = attention_metrics(a, n, x)
    direct = torch.stack([torch.minimum(a[:, i], a[:, j]).sum(-1)
                          for i, j in combinations(range(6), 2)])
    assert r["mean_pairwise_overlap"] == pytest.approx(float(direct.mean()))
    assert r["effective_patch_fraction"] == pytest.approx(
        float((1 / a.square().sum(-1) / n[:, None]).mean()))
    assert r["low_variance_fraction"] == pytest.approx(2/3)
    json.dumps(r, allow_nan=False)
    for bad in (a.roll(1, -1), a * 2, -a, torch.full_like(a, float("nan"))):
        with pytest.raises(ValueError):
            attention_metrics(bad, n, x)


def test_attention_extremes_large_bag():
    x = torch.ones(1, 29, 8)
    uniform = torch.ones(1, 29, 4096) / 4096
    r = attention_metrics(uniform, [4096], x)
    assert r == dict(mean_pairwise_overlap=1., effective_patch_fraction=1., low_variance_fraction=1.)
    d = attention_metrics(torch.eye(29)[None], [29], x)
    assert d["mean_pairwise_overlap"] == 0 and d["effective_patch_fraction"] == pytest.approx(1 / 29)
