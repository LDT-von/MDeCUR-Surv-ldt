"""Synthetic known-answer controls for reference patch occlusion."""
import pytest
import torch
from torch import nn

from dami_pathway_occlusion import occlusion_metrics


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.inputs = []

    def encode_batch(self, x, rna, length):
        self.inputs.append(x.clone())
        # Three independent targets copy the first three patches.
        return {"p": x[:, :, :3]}


def fixture():
    net = nn.Module()
    net.model = Reader()
    net.eval()
    x = torch.ones(2, 1, 20, 2)
    x[1] *= 2
    rna = torch.zeros(2, 1, 5)
    length = torch.tensor([7, 11])
    attention = torch.eye(3, 20).expand(2, 1, 3, 20).clone()
    # Extra high patch in the second patient, unrelated to any target.
    attention[1, 0, :, 8] = .5
    attention[1] /= 1.5
    return net, x, rna, length, dict(p=x[:, :, :3], attention=attention)


def test_matched_masks_and_counts():
    net, x, rna, length, encoded = fixture()
    before = x.clone()
    state = torch.random.get_rng_state()
    metrics = occlusion_metrics(net, x, rna, length, encoded)
    assert metrics["own_mse"] == metrics["own_minus_other"] == 2.5
    assert metrics["other_mse"] == 0.
    assert metrics["own_minus_random"] == 2.5 - metrics["random_mse"] > 0
    assert isinstance(metrics["random_mse"], float)
    assert torch.equal(state, torch.random.get_rng_state())
    assert torch.equal(before, x) and not net.training
    assert len(net.model.inputs) == 6
    for value in net.model.inputs:
        mask = (value == 0).all(-1).squeeze(1)
        assert mask.sum(-1).tolist() == [1, 2]
        assert not mask[0, 7:].any() and not mask[1, 11:].any()
    rows = [occlusion_metrics(net, x[i:i+1], rna[i:i+1], length[i:i+1],
                              {k: v[i:i+1] for k, v in encoded.items()}) for i in range(2)]
    for key in metrics:
        assert metrics[key] == pytest.approx(sum(row[key] for row in rows) / 2)


def test_collapsed_masks_cannot_show_selectivity():
    net, x, rna, length, encoded = fixture()
    encoded["attention"] = encoded["attention"][:, :, :1].expand(-1, -1, 3, -1)
    out = occlusion_metrics(net, x, rna, length, encoded)
    assert out["own_mse"] == out["other_mse"] > 0
    net.train()
    with pytest.raises(ValueError, match="evaluation"):
        occlusion_metrics(net, x, rna, length, encoded)
    net.eval()
    with pytest.raises(ValueError, match="lengths"):
        occlusion_metrics(net, x, rna, torch.tensor([7, 21]), encoded)
