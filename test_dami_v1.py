"""CPU-only engineering checks on freshly generated DAMI-Surv V1 fixtures."""

import pytest
import torch

import dami_unified_train as train
from dami_unified import COMPONENTS, UnifiedSurv
from dami_unified_data import development_folds, fold_inputs
from dami_unified_predict import load_model, predict, risk_attribution
from dense_routed_baseline import ROUTED_LOSS_WEIGHTS
from test_pathway_fold0_cli import make_fixture


@pytest.fixture
def inp(tmp_path):
    root = tmp_path / "synthetic"
    make_fixture(root)
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with (
            torch.random.fork_rng(devices=[]),
            fold_inputs(development_folds(root)[0], "cpu", 64) as data,
        ):
            yield data
    finally:
        torch.set_num_threads(old_threads)


def test_survival_loss_mixed_censoring_and_tied_times():
    z = torch.tensor(
        [
            [1.0, 0.0, 1.0, 2.0],
            [0.0, -1.0, -2.0, 0.0],
            [-1.0, 0.0, 1.0, 0.0],
            [-2.0, 0.0, 0.0, 0.0],
        ],
        requires_grad=True,
    )
    y = torch.tensor([1, 1, 1, 2])
    c = torch.tensor([0.0, 0.0, 1.0, 1.0])
    times = torch.tensor([5.0, 5.0, 5.0, 8.0])
    prior = train.hazard_prior(y, c)
    nll, rank, shrink, count = train.survival_loss(z, y, c, times, prior)
    h = z.sigmoid()
    s = (1 - h).cumprod(dim=1)
    # Events include survival through the preceding bin. Censoring includes
    # the current bin, weighted by 1/2 for that patient's entire likelihood.
    expected = -(torch.log(s[:2, 0] * h[:2, 1]).sum() + 0.5 * (s[2, 1].log() + s[3, 2].log())) / 4
    torch.testing.assert_close(nll, expected)
    assert int(count) == 4  # event-event ties are omitted, event-censor ties count
    risk = -s.sum(1)
    torch.testing.assert_close(rank, torch.log1p((risk[2:] - risk[:2, None]).exp()).mean())
    (nll + rank + shrink).backward()
    assert torch.isfinite(z.grad).all()


def test_extreme_logits_and_no_comparable_pairs():
    z = torch.tensor(
        [[1000.0, -1000.0, 1000.0, 0.0], [-1000.0, 1000.0, 1000.0, 0.0]], requires_grad=True
    )
    y = torch.tensor([0, 2])
    c = torch.ones(2)
    nll, rank, shrink, count = train.survival_loss(
        z, y, c, torch.arange(2), train.hazard_prior(y, c)
    )
    assert count == 0 and rank == 0
    assert nll == 750 and torch.isfinite(shrink)
    (nll + rank + shrink).backward()
    assert torch.isfinite(z.grad).all() and z.grad[0, 0] > 0


def test_dual_view_terms_and_survival_gradients(inp):
    torch.manual_seed(3)
    net = UnifiedSurv(**inp.kw).eval()
    ix = inp.fit
    net.calibrate([inp.batch(ix)])
    out = net.train()(*inp.batch(ix, seed=3))
    assert len(out["terms"]) == 8 and set(out["terms"]) == set(ROUTED_LOSS_WEIGHTS)
    aux_grad = torch.autograd.grad(out["aux"], tuple(out["terms"].values()), retain_graph=True)
    for name, grad in zip(out["terms"], aux_grad, strict=True):
        assert grad.item() == pytest.approx(ROUTED_LOSS_WEIGHTS[name]) and grad > 0
        assert out["support"][name] > 0
    for g in out["gates"]:
        a, b = g.bool().unbind(1)
        assert (a & b).any(-1).all() and (~a & ~b).any(-1).all()
    y, c = inp.y[ix], inp.c[ix]
    nll, rank, _, _ = train.survival_loss(
        out["logits"], y, c, inp.all_time[ix], train.hazard_prior(y, c)
    )
    # The task loss itself must train both gates and both interaction projections.
    (nll + 0.2 * rank).backward()
    for module in (
        *net.gates,
        *net.interactions,
        net.mixed_head,
        net.common_head,
        net.private_head,
    ):
        for parameter in module.parameters():
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
            assert parameter.grad.abs().sum() > 0


def test_resume_after_first_main_epoch(inp, tmp_path, monkeypatch):
    direct, resumed = tmp_path / "direct", tmp_path / "resumed"
    direct.mkdir()
    resumed.mkdir()
    recipe = train.Recipe(patches=64, epochs=2)
    expected = train.train_fold(inp, direct, "fixture", recipe)
    save, evaluate = train.save, train.evaluate
    evaluations = []

    def interrupted(path, state):
        save(path, state)
        if path.name == "resume.pt" and len(state["history"]) == recipe.warmup + 1:
            raise InterruptedError("simulated stop after checkpoint")

    def observe(net, data, rows, *, details=False):
        assert torch.equal(rows, data.val if details else data.stop)
        evaluations.append("outer" if details else "stop")
        return evaluate(net, data, rows, details=details)

    monkeypatch.setattr(train, "evaluate", observe)
    with monkeypatch.context() as m:
        m.setattr(train, "save", interrupted)
        with pytest.raises(InterruptedError, match="simulated stop"):
            train.train_fold(inp, resumed, "fixture", recipe)
    with pytest.raises(ValueError, match="different training plan"):
        train.train_fold(inp, resumed, "other", recipe)
    assert train.train_fold(inp, resumed, "fixture", recipe) == expected
    assert evaluations == ["stop", "stop", "outer"]

    # Compare final weights too, even when selection chose the earlier epoch.
    def weights(folder):
        return torch.load(folder / "resume.pt", map_location="cpu", weights_only=True)["model"]

    torch.testing.assert_close(weights(resumed), weights(direct), atol=0, rtol=0)

    net, meta = load_model(resumed / "best.pt")
    x, r, n = inp.batch(inp.val)
    pred = predict(net, meta, x[:, 0], r[:, 0], n)
    assert meta["epoch"] == expected["best_epoch"]
    assert meta["gene_sha256"] == inp.gene_sha256
    assert pred["pathways"] == inp.pathways
    assert tuple(pred["contributions"]) == COMPONENTS and len(COMPONENTS) == 4
    assert pred["token_terms"].shape == (len(n), 1 + net.pathways.count, 4, 4)
    torch.testing.assert_close(sum(pred["contributions"].values()), pred["logits"])
    terms = pred["token_terms"].sum(1)
    terms[:, 0] += pred["intercept"]
    torch.testing.assert_close(terms, torch.stack(list(pred["contributions"].values()), dim=1))
    torch.testing.assert_close(pred["risk"], -pred["survival"].double().sum(1))
    torch.testing.assert_close(
        pred["risk"],
        pred["risk_base"] + sum(pred["risk_contributions"].values()),
        rtol=1e-5,
        atol=1e-5,
    )
    for route in pred["routing"].values():
        score = route["prior"] + 2.5 * route["reliability"] * route["delta"]
        assert torch.equal(score > 0, route["shared"])
    with torch.no_grad():
        base = net(x, r, n)
        torch.testing.assert_close(pred["logits"], base["logits"], atol=0, rtol=0)
        for side, other in enumerate((net(x, r.roll(1, 0), n), net(x.roll(1, 0), r, n.roll(1, 0)))):
            for a, b in zip(base["gates"], other["gates"], strict=True):
                assert torch.equal(a[:, side], b[:, side])
            assert torch.equal(base["components"][:, side + 1], other["components"][:, side + 1])


def test_risk_decomposition_saturation_and_cancellation():
    gen = torch.Generator().manual_seed(13)
    terms = torch.randn(4, 7, 4, 4, generator=gen, dtype=torch.float64)
    terms[0] *= 1000
    terms[1, :, 2:] = -terms[1, :, :2]
    b = torch.tensor([0.0, 0.2, -0.8, 1.5], dtype=torch.float64)
    z = b + terms.sum((1, 2))
    base, split = risk_attribution(z, b, terms)
    assert torch.isfinite(split).all()
    torch.testing.assert_close(
        base + split.sum((1, 2)), -(1 - z.sigmoid()).cumprod(1).sum(1), atol=1e-12, rtol=1e-12
    )
