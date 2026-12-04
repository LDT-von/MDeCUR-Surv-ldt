import io

import pytest
import torch

from cancer_parity import discrete_nll
from dense_routed_baseline import (ROUTED_LOSS_WEIGHTS, ExplicitAdaptiveDenseDecoupling, _supported_correlation,
                                   baseline_objective)


class Bag:
    view_source = 'cached_uni'
    distinct_d4_views = True

    def __init__(self, patient, rows, padding=0):
        self.patient_id, self.padding = str(patient), padding
        self.n_patches = len(rows)
        self.views = dict(features_reference=rows, features_a=rows.roll(1, -1), features_b=rows.flip([-1]))

    def blocks(self, size):
        for start in range(0, self.n_patches, size):
            yield self.patient_id, start, min(start + size, self.n_patches)

    def read_block(self, block, names):
        return tuple(self.views[name][block[1]:block[2]] for name in names)


def model(adaptive=True):
    return ExplicitAdaptiveDenseDecoupling(
        5, 5, [[0, 3], [1, 4], [2, 4]], bins=2, hidden=8, local_dim=4,
        local_common=2, adaptive_partition=adaptive, pairing_reference_size=3,
    )


def nll(logits, batch):
    return discrete_nll(logits, batch['label'], batch['censorship'], 0.)


def test_reference_only_routing_and_unimodal_input_isolation():
    torch.manual_seed(21)
    net = model()
    bags = [Bag(i, torch.randn(69, 5), padding=2) for i in range(3)]
    genes = torch.randn(3, 5)
    net.set_reference(genes[:2], ['0', '1'])
    net.rna_noise_mask.zero_()
    net.eval()
    out = net(bags, genes, 11, view_seed=19)
    assert out['path'].shape == out['rna'].shape == (3, 3, 3, 8)
    torch.testing.assert_close(out['rna'][:, 0], out['rna'][:, 1], atol=0, rtol=0)
    torch.testing.assert_close(out['rna'][:, 0], out['rna'][:, 2], atol=0, rtol=0)
    changed = net(bags, genes.roll(1, 0), 17, view_seed=19)
    torch.testing.assert_close(out['path'], changed['path'], atol=0, rtol=0)
    ref = net(bags, genes, 7)
    torch.testing.assert_close(ref['baseline'], out['baseline'])
    assert ref['reference_count'].tolist() == [1, 1, 2]
    for name in ('global', 'dense'):
        parts = out[name]
        assert torch.equal(parts['mask'], ref[name]['mask'])
        for side in ('rna', 'path'):
            torch.testing.assert_close(parts['common_' + side], parts[side] * parts['mask'][:, None])
            torch.testing.assert_close(parts['private_' + side] + parts['common_' + side], parts[side])
    for bag in bags:
        for rows in bag.views.values():
            rows[-2:] = 1e6
    torch.testing.assert_close(net(bags, genes, 9)['baseline'], ref['baseline'], rtol=0, atol=0)


def test_donor_exclusion_and_checkpoint_replay():
    torch.manual_seed(7)
    net = model().eval()
    genes = torch.randn(2, 5)
    bags = [Bag(i, torch.randn(5, 5)) for i in range(2)]
    empty = net(bags, genes, 8)
    assert empty['reference_count'].tolist() == [0, 0]
    assert not empty['dense_common_mask'].any()
    net.set_reference(genes[:1], ['0'])
    with pytest.raises(ValueError, match='distinct'):
        net.set_reference(genes, ['0', '0'])
    saved = net(bags, genes, 8)
    assert saved['reference_count'].tolist() == [0, 1]
    assert not saved['global_common_mask'][0].any() and not saved['dense_common_mask'][0].any()
    handle = io.BytesIO()
    torch.save(net.state_dict(), handle)
    handle.seek(0)
    restored = model().eval()
    restored.load_state_dict(torch.load(handle, weights_only=True))
    replay = restored(bags, genes, 8)
    for name in ('baseline', 'global_common_mask', 'dense_common_mask', 'reference_count'):
        torch.testing.assert_close(saved[name], replay[name], rtol=0, atol=0)


def test_masked_correlations_use_pair_intersection_and_skip_undefined_cells():
    x = torch.tensor([[3., 7., 1.], [0., 5., 1.], [9., 3., 1.], [4., 11., 1.], [2., 1., 1.]])
    y = x.flip([0])
    mask = torch.tensor([[1, 0, 1], [1, 1, 1], [0, 1, 1], [1, 1, 0], [0, 0, 1]], dtype=torch.bool)
    loss, counts = _supported_correlation(x[None], y[None], mask[None], 1)
    expected, low, valid = 0., 0, 0
    for i in range(3):
        for j in range(3):
            select = mask[:, i] & mask[:, j]
            a, b = x[select, i], y[select, j]
            a, b = a - a.mean(), b - b.mean()
            va, vb = a.square().mean(), b.square().mean()
            if min(va, vb) < 1e-4:
                low += 1
                continue
            corr = (a*b).mean() / torch.sqrt((va+1e-4)*(vb+1e-4))
            expected += (corr-1).square() if i == j else .005*corr.square()
            valid += 1
    torch.testing.assert_close(loss, expected)
    assert counts[2:].tolist() == [low, valid, 1, 1]
    no_common, info = _supported_correlation(x[None], y[None], mask[None] & False, 1)
    assert no_common == 0 and info[1:].tolist() == [9, 0, 0, 0, 1]


def test_cross_correlation_backpropagates_to_reference_allocation():
    net = model()
    torch.manual_seed(104)
    path = torch.randn(8, 3, 4, 4)
    rna = path.clone()
    rna[:, 2] += torch.randn_like(rna[:, 2])
    parts = net._route(path, rna, torch.full((8, 4), .6), net.dense_partition)
    loss, counts = _supported_correlation(parts['common_path'][:, 1], parts['common_rna'][:, 2],
                                          parts['mask'], 1)
    assert counts[4] == 8
    loss.backward()
    assert net.dense_partition.dimension_bias.grad.abs().sum() > 0


def test_all_stage_one_terms_and_real_patch_support():
    torch.manual_seed(30)
    bags = [Bag(i, torch.randn(7+i, 5), padding=1) for i in range(6)]
    genes = torch.randn(6, 5)
    net = model(adaptive=False)
    batch = dict(bags=bags, rna=genes, label=torch.arange(6) % 2, censorship=torch.arange(6) % 2)
    loss, stats = baseline_objective(net, batch, 3, 7, nll)
    assert set(stats['terms']) == {'nll', *ROUTED_LOSS_WEIGHTS}
    assert stats['support']['dense_path_within']['paired_row_contributions'] == 16 * sum(range(6, 12))
    assert stats['global_common_fraction'] == stats['dense_common_fraction'] == .5
    loss.backward()
    for param in (net.fusion.self_attn.in_proj_weight, net.pathway_queries, net.global_path.weight,
                  net.global_rna.weight, net.dense_path.weight, net.dense_rna.weight):
        assert param.grad is not None and torch.isfinite(param.grad).all() and param.grad.abs().sum() > 0
    with pytest.raises(ValueError, match='seed'):
        baseline_objective(net, batch, 3, None, nll)
    bags[0].distinct_d4_views = False
    with pytest.raises(ValueError, match='distinct'):
        baseline_objective(net, batch, 3, 0, nll)
