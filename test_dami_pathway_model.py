"""Synthetic invariants for the four pathology pathway ablations."""
import io

import pytest
import torch
from torch.nn import functional as F

from dami_pathway_model import PathwaySurvival, QUERY_SCALE, VARIANTS
from dami_transfer_warmup import TransferSurvival


@pytest.fixture()
def example():
    threads = torch.get_num_threads()
    try:
        with torch.random.fork_rng(devices=[]):
            torch.set_num_threads(1)
            torch.random.default_generator.manual_seed(237)
            config = dict(path_dim=12, rna_dim=40, hidden=16, path_views="feature_noise",
                          pathway_indices=[list(range(i, i+7)) for i in range(29)])
            x = torch.randn(22, 3, 128, 12)
            r = torch.randn(22, 3, 40)
            length = torch.arange(22) * 5 + 23
            x.masked_fill_(torch.arange(128)[None, None, :, None] >= length[:, None, None, None], 0.)

            def refs():
                return [(x[6:, :1], r[6:, :1], length[6:])]

            yield config, refs, (x[:6], r[:6], length[:6])
    finally:
        torch.set_num_threads(threads)


@torch.no_grad()
def test_original_readout_and_dual_view_objective_are_preserved(example):
    config, refs, inputs = example
    torch.random.default_generator.manual_seed(971)
    old = TransferSurvival(config)
    torch.random.default_generator.manual_seed(971)
    new = PathwaySurvival(config, "A")
    results = []
    for net in (old, new):
        net.calibrate(refs)
        net.eval()
        out = net.model(*inputs)
        loss, stats = net.model.objective(net.head, out, torch.arange(6) % 4,
                                          (torch.arange(6) % 2).float())
        assert len(stats["terms"]) == 8
        results.append((out[0], loss, stats["terms"], out[2]["p"]))
    torch.testing.assert_close(*results, rtol=0., atol=0.)


@pytest.mark.parametrize("variant", VARIANTS)
@torch.no_grad()
def test_pathology_attention_excludes_padding_and_rna(example, variant):
    config, refs, (x, r, n) = example
    net = PathwaySurvival(config, variant)
    net.calibrate(refs)
    net.eval()
    assert net.dynamic == (variant in ("B", "D"))
    assert net.supervised == (variant in ("C", "D"))
    _, parts, f = net.model(x, r, n)
    attention = f["attention"]
    assert attention.shape == (6, 3, 29, 128)
    torch.testing.assert_close(attention.sum(-1), torch.ones(6, 3, 29))
    padding = torch.arange(x.size(2))[None] >= n[:, None]
    assert not attention.masked_select(padding[:, None, None]).any()
    corrupted = x.masked_fill(padding[:, None, :, None], float("nan"))
    _, after, g = net.model(corrupted, r.roll(1, 0), n)
    assert not torch.equal(f["r"], g["r"])
    for name in ("queries", "attention", "gp", "p"):
        assert torch.equal(f[name], g[name])
    for left, right in zip(parts, after):
        for key in ("mp", "common_path", "private_path"):
            assert torch.equal(left[key], right[key])
    q = f["queries"]
    offset = q - net.model.pathway_queries
    if net.dynamic:
        assert not torch.equal(q[0], q[1])
        assert not torch.equal(q[:, 0], q[:, 1])
        assert offset.abs().max() <= QUERY_SCALE + 1e-6
    else:
        assert not offset.any()
    with pytest.raises(ValueError):
        net.model.encode_batch(x, r, n * 0)


@pytest.mark.parametrize("variant", VARIANTS)
def test_shared_pathway_readout_gradients_and_checkpoint(example, variant):
    config, refs, (x, r, n) = example
    net = PathwaySurvival(config, variant)
    net.calibrate(refs)
    net.train()
    optimizer = net.optimizer()
    x.requires_grad_()
    r.requires_grad_()
    out = net.model(x, r, n)
    dense = out[2]["p"][:, 0]
    loss, _ = net.model.objective(net.head, out, torch.arange(len(x)) % 4,
                                   (torch.arange(len(x)) % 2).float())
    if net.supervised:
        scores = net.pathway_scores(dense)
        assert scores.shape == (len(x), 29)
        torch.testing.assert_close(net.pathway_scores(dense.flip(1)), scores.flip(1))
        penalty = F.smooth_l1_loss(scores, torch.randn_like(scores))
        dx, dr = torch.autograd.grad(penalty, (x, r), allow_unused=True, retain_graph=True)
        assert dr is None and dx[:, 0].norm() > 0 and not dx[:, 1:].any()
        loss = loss + .05 * penalty
    loss.backward()
    for layer, enabled in ((net.model.pathway_readout, net.supervised),
                           (net.model.query_residual, net.dynamic)):
        gradient = layer.weight.grad
        if enabled:
            assert torch.isfinite(gradient).all() and gradient.norm() > 0
        else:
            assert gradient is None
    optimizer.step()
    net.eval()
    with io.BytesIO() as f:
        torch.save(net.checkpoint(), f)
        f.seek(0)
        state = torch.load(f, weights_only=True, map_location="cpu")
    replay = PathwaySurvival.restore(state)
    with torch.no_grad():
        args = (x[:, :1], r[:, :1], n)
        assert torch.equal(replay(*args)["logits"], net(*args)["logits"])
    with pytest.raises(ValueError, match="variant"):
        PathwaySurvival.restore(dict(state, variant="A" if variant != "A" else "B"))
