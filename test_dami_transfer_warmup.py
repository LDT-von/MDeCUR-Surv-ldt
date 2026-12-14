"""Generated inputs only. Exercise assignment, gradient, and replay invariants on CPU."""
import io

import pytest
import torch

from dami_transfer_warmup import (
    Teachers, TransferPartition, TransferSurvival, fit_teachers, learning_terms,
    snapshot_teachers, transfer_epoch, transfer_targets,
)


@pytest.fixture(autouse=True)
def reproducible():
    threads = torch.get_num_threads()
    try:
        with torch.random.fork_rng(devices=[]):
            torch.set_num_threads(1)
            torch.random.default_generator.manual_seed(314)
            yield
    finally:
        torch.set_num_threads(threads)


def test_teachers_exclude_entire_held_out_patient_fold():
    p, r = torch.randn(2, 23, 3, 8, requires_grad=True).unbind()
    original = fit_teachers(p, r)
    assert set(original.fold.tolist()) == set(range(4))
    for k in range(4):
        held = original.fold == k
        p2, r2 = p.detach().clone(), r.detach().clone()
        p2[held] += 111.
        r2[held] *= -17.
        after = fit_teachers(p2, r2)
        for field in ("center", "scale", "maps"):
            a, b = getattr(original, field), getattr(after, field)
            assert not a.requires_grad
            assert torch.equal(a[k], b[k])
            other = (k + 1) % 4
            assert not torch.equal(a[other], b[other])
    order = torch.randperm(len(p))
    maps = original.select(order, p)[2]
    assert torch.equal(maps, original.maps[original.fold[order]].to(p))


def test_signed_off_diagonal_prediction_and_private_noise():
    p, r = torch.randn(2, 256, 2, 8)
    r[..., 5] = -p[..., 0]
    r[..., 2] = p[..., 1]
    evidence = transfer_targets(p, r, fit_teachers(p, r))
    for side, informative in enumerate(([0, 1], [2, 5])):
        rest = [j for j in range(8) if j not in informative]
        assert evidence[side, :, :, informative].mean() > .65
        assert evidence[side, :, :, rest].mean().abs() < .12


def test_recoverable_shared_and_private_targets_and_separate_gradients():
    # Pathway-wise exact cross-map on two shared coordinates. All other values
    # are side-specific and identical in views A and B of their own source.
    n, k, d = 16, 3, 4
    p, r = torch.randn(2, n, k, d).clamp(-2, 2)
    r[..., 2], r[..., 0] = -p[..., 0], p[..., 1]
    matrix = torch.zeros(k, d, d)
    matrix[:, 0, 2], matrix[:, 1, 0] = -1., 1.
    maps = torch.stack([matrix, matrix.transpose(-1, -2)])[None]
    bank = Teachers(torch.zeros(n, dtype=torch.long), torch.zeros(1, 2, k, d),
                    torch.ones(1, 2, k, d), maps)
    truth = torch.tensor([[True, True, False, False], [True, False, True, False]])
    truth = truth[:, None, None].expand(2, n, k, d)
    views = [a[:, None].expand(-1, 3, -1, -1).clone().requires_grad_() for a in (p, r)]

    def terms(prob):
        part = dict(path=views[0], rna=views[1],
                    routes=[dict(prob=t, score=t) for t in prob])
        return learning_terms(part, bank, torch.arange(n))

    true_loss = terms(truth.float())
    wrong_loss = terms((~truth).float())
    assert true_loss["residual"].item() == 0.
    scores = torch.zeros(2, n, k, d, requires_grad=True)
    predicted = terms(scores.sigmoid())
    for name in ("transfer", "residual"):
        assert true_loss[name] < predicted[name] < wrong_loss[name]
        grad, gp, gr = torch.autograd.grad(predicted[name], (scores, *views), retain_graph=True)
        assert torch.isfinite(grad).all()
        for side, g in enumerate((gp, gr)):
            assert grad[side][truth[side]].mean() < 0
            assert torch.isfinite(g).all() and g[:, 1:].abs().sum() > 0
            assert g[:, 0].count_nonzero() == 0
    # The oracle cross-map ignores the private axes. Only the residual term
    # directly penalizes allocating those axes to the common branch.
    gt = torch.autograd.grad(predicted["transfer"], scores, retain_graph=True)[0]
    gp = torch.autograd.grad(predicted["residual"], scores)[0]
    assert gt[~truth].count_nonzero() == 0
    assert gp[~truth].mean() > 0


@pytest.mark.parametrize("scheme", ["agreement", "transfer"])
def test_anchor_retirement_and_data_dependent_emergency_repair(scheme):
    p, r = torch.randn(2, 21, 2, 8)
    q = TransferPartition(2, 8, scheme=scheme)
    q.calibrate(p, r)
    with torch.no_grad():
        q.anchors.zero_()
        q.anchors[:, 0], q.anchors[:, 1] = 1, -1
        q.coefficients.zero_()
        q.side_evidence[0].fill_(-1.)
        q.side_evidence[0, :, 5] = -.5
        q.side_evidence[1].fill_(2.)
        q.side_evidence[1, :, 3] = 1.
    q.anchor_strength = 1.
    q.train()
    for i, x in enumerate((p, r)):
        first = q.route(x, i)
        assert first["mask"][..., 0].all() and not first["mask"][..., 1].any()
        assert not first["emergency"].any()
    q.eval()
    a, b = q.route(p, 0), q.route(r, 1)
    assert not a["natural"].any() and b["natural"].all()
    assert a["mask"][..., 5].all() and not b["mask"][..., 3].any()
    assert (a["mask"].sum(-1) == 1).all() and (b["mask"].sum(-1) == 7).all()
    with torch.no_grad():
        q.anchors.neg_()
    for i, (x, saved) in enumerate(((p, a), (r, b))):
        assert torch.equal(q.route(x, i)["mask"], saved["mask"])
        assert torch.equal(saved["emergency"], saved["forced"])
        assert torch.equal(saved["forced"], saved["natural"] ^ saved["mask"])
    q.train()
    q.anchor_strength = 0.
    assert torch.equal(q.route(p, 0)["mask"], a["mask"])
    assert torch.equal(q.route(r, 1)["mask"], b["mask"])


def fixture_data():
    kwargs = dict(path_dim=12, rna_dim=40, hidden=16, path_views="feature_noise",
                  pathway_indices=[list(range(i, i+7)) for i in range(29)])
    n = 24
    x, r = torch.randn(n, 3, 64, 12), torch.randn(n, 3, 40)
    length, y, c = torch.arange(41, 65), torch.arange(n) % 4, (torch.arange(n) % 3 == 0).float()
    refs = lambda: [(x[:16, :1], r[:16, :1], length[:16])]
    rows = torch.randperm(16).split(8)
    batches = [(ix, x[ix], r[ix], length[ix], y[ix], c[ix]) for ix in rows]
    return kwargs, refs, batches, (x[16:, :1], r[16:, :1], length[16:])


def test_malformed_or_incomplete_local_rows_rejected():
    kwargs, refs, batches, _ = fixture_data()
    net = TransferSurvival(kwargs)
    net.calibrate(refs)
    teachers = snapshot_teachers(net, refs)
    optimizer = net.optimizer()
    a, b = batches
    before = [p.detach().clone() for p in net.parameters()]
    for bad in ([a, a], [a], [], [a, (b[0] + 16, *b[1:])],
                [a, (b[0].float(), *b[1:])], [a, (b[0][1:], *b[1:])]):
        with pytest.raises(ValueError):
            transfer_epoch(net, optimizer, bad, teachers, epoch=0, epochs=2, steps=2)
    assert all(torch.equal(p, q) for p, q in zip(net.parameters(), before))
    with pytest.raises(ValueError):
        transfer_epoch(net, optimizer, iter(()), teachers, epoch=0, epochs=2, steps=2)


def test_checkpoint_scheme_tamper_is_rejected():
    kwargs, refs, _, _ = fixture_data()
    warm = TransferSurvival(kwargs, scheme="transfer")
    warm.calibrate(refs)
    state = warm.checkpoint()
    with pytest.raises(ValueError, match="scheme"):
        TransferSurvival.restore(dict(state, scheme="agreement"))
    for name in ("global_partition", "dense_partition"):
        bad = dict(state["model_state"])
        bad[name+".transfer_calibration"] = torch.tensor(False)
        with pytest.raises(ValueError, match="scheme"):
            TransferSurvival.restore(dict(state, model_state=bad))


def test_stage_transition_independence_and_strict_replay():
    kwargs, refs, batches, held = fixture_data()
    warm = TransferSurvival(kwargs)
    warm.calibrate(refs)
    opt = warm.optimizer()
    schedule = []
    for e in range(2):
        banks = snapshot_teachers(warm, refs)
        stats = transfer_epoch(warm, opt, iter(batches), banks, epoch=e, epochs=2, steps=2)
        assert len(stats["valid_cells"]) == 8 and stats["patients"] == 16
        for row in stats["steps"]:
            schedule.append(row["strength"])
            assert min(row["gradient"]) > 0
        if e == 0:
            with pytest.raises(RuntimeError):
                warm.checkpoint()
    assert schedule == pytest.approx([1., 2/3, 1/3, 0.])
    state = warm.checkpoint()
    with pytest.raises(ValueError):
        TransferSurvival(kwargs, "joint", scheme="agreement").calibrate(refs, warmup=state)
    net = TransferSurvival(kwargs, "joint")
    net.calibrate(refs, warmup=state)
    with torch.no_grad():
        assert torch.equal(net.eval()(*held)["logits"], warm.eval()(*held)["logits"])
    net.train_epoch(net.optimizer(), [b[1:] for b in batches])
    net.eval()
    x, r, n = held
    with torch.no_grad():
        truth = net(*held)
        assert truth["delta"].count_nonzero() > 0
        for side, changed in (("path", (x, r.roll(1, 0), n)),
                              ("rna", (x.roll(1, 0), r, n.roll(1, 0)))):
            after = net(*changed)
            for left, right in zip(truth["parts"], after["parts"]):
                for key in ("m"+side[0], "common_"+side, "private_"+side):
                    assert torch.equal(left[key], right[key])
    with io.BytesIO() as buf:
        torch.save(net.checkpoint(), buf)
        buf.seek(0)
        state = torch.load(buf, map_location="cpu", weights_only=True)
    restored = TransferSurvival.restore(state)
    with torch.no_grad():
        assert torch.equal(restored(*held)["logits"], truth["logits"])
    with pytest.raises(ValueError):
        TransferSurvival.restore(dict(state, format="predictive_v1"))
    with pytest.raises(RuntimeError):
        TransferSurvival.restore(dict(state, arm="stop"))
    bad = dict(state["model_state"])
    bad.pop("global_partition.side_evidence")
    with pytest.raises(RuntimeError):
        TransferSurvival.restore(dict(state, model_state=bad))
