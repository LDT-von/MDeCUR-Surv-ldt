"""Known-answer tests of the public router interface with synthetic coordinates."""
import pytest
import torch

from dami_conditional_evidence import (
    apply_route, crossfit, expression_residual, folds, heldout_evidence, patch_means,
)


@pytest.fixture(scope="module", autouse=True)
def _small_cpu_solves():
    # Avoid dispatching many threads for small repeated ridge systems.
    old = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        yield
    finally:
        torch.set_num_threads(old)


def _toy(n, seed, k=29):
    rng = torch.Generator().manual_seed(seed)
    g = torch.randn(n, 2, 8, generator=rng)
    d = torch.randn(n, 2, k, 8, generator=rng)
    # Coordinates 0, 1, 2 are common, sign-reversed common and independent.
    g[:, 1, 0] = g[:, 0, 0]
    g[:, 1, 1] = -g[:, 0, 1]
    d[:, 1, :, 0] = d[:, 0, :, 0]
    d[:, 1, :, 1] = -d[:, 0, :, 1]
    # Two shortcuts. Neither carries an incremental local signal.
    d[..., 3] = 1.2 * g[:, :, 0, None] * torch.linspace(-2., 3., k) + torch.arange(k)
    d[..., 4] = d[:, :, :1, 4].clone()
    # Independently at each scale, coordinate 6 is shared iff its own
    # coordinate 5 is positive. Make a zero-centroid local contrast.
    gm = torch.rand(n, generator=rng) > .5
    g[:, :, 5] = (gm.float() * 2 - 1)[:, None]
    g[gm, 1, 6] = g[gm, 0, 6]
    dm = torch.rand(n, generator=rng) > .5
    d[..., 5:7] = 0
    d[:, :, 0, 5] = (dm.float() * 2 - 1)[:, None]
    d[:, :, 0, 6] = torch.randn(n, 2, generator=rng)
    d[dm, 1, 0, 6] = d[dm, 0, 0, 6]
    d[:, :, 1, 5:7] = -d[:, :, 0, 5:7]
    return (g, d), (gm, dm)


@pytest.fixture(scope="module")
def experiment():
    train, _ = _toy(236, 57)
    query, masks = _toy(512, 58)
    _, routers = crossfit(train)
    return train, query, masks, routers


def test_shared_private_affine_and_centroid_copies(experiment):
    train, query, _, routers = experiment
    out = apply_route(routers["adaptive"], query, "adaptive")
    w = out["weight"]
    assert w.shape == (512, 2, 30, 8) and ((w >= 0) & (w <= 1)).all()
    assert (w[..., :2].mean(0) > .55).all()
    assert (out["sign"][..., 0] == 1).all() and (out["sign"][..., 1] == -1).all()
    assert w[..., 2].mean() < .05
    for key in ("x", "weight"):
        assert not out[key][:, :, 1:, 3:5].count_nonzero()
    assert not heldout_evidence(train, query)[:, :, 1:, 3:5].count_nonzero()


def test_known_patient_switch_and_matched_controls(experiment):
    _, query, masks, routers = experiment
    weights = {k: apply_route(r, query, k)["weight"] for k, r in routers.items()}
    assert not weights["private"].count_nonzero()
    for token, mask in enumerate(masks):
        def gap(name):
            w = weights[name][:, :, token, 6]
            return w[mask].mean(0) - w[~mask].mean(0)

        assert (gap("adaptive") > .3).all()
        assert gap("fixed").abs().max() < 1e-12
        assert gap("shuffled").abs().max() < .12
        for name in ("global", "dense"):
            expected = "adaptive" if name == ("global", "dense")[token] else "fixed"
            torch.testing.assert_close(weights[name][:, :, token], weights[expected][:, :, token])


@pytest.mark.parametrize("seed", [3, 17, 42])
def test_switch_replication_on_independent_draws(seed):
    fit, _ = _toy(236, seed)
    query, masks = _toy(512, seed + 1000)
    _, models = crossfit(fit, ("adaptive", "shuffled"))
    for name, model in models.items():
        w = apply_route(model, query, name)["weight"]
        for index, mask in enumerate(masks):
            gap = w[mask, :, index, 6].mean() - w[~mask, :, index, 6].mean()
            if name == "adaptive":
                assert gap > .20
            else:
                assert gap.abs() < .15


def test_mispairing_degrades_transfer_without_changing_marginals(experiment):
    train, query, _, _ = experiment
    mismatch = tuple(torch.stack((x[:, 0], x[:, 1].roll(1, 0)), 1) for x in query)
    matched = heldout_evidence(train, query)[..., :2]
    broken = heldout_evidence(train, mismatch)[..., :2]
    for scale in (slice(0, 1), slice(1, None)):
        assert matched[:, :, scale].mean() > .25
        assert broken[:, :, scale].mean() < -.1


def test_deployment_uses_only_the_same_patient_and_same_side(experiment):
    _, query, _, routers = experiment
    model = routers["adaptive"]
    original = apply_route(model, query, "adaptive")
    alone = apply_route(model, tuple(x[:1] for x in query), "adaptive")
    for key in original:
        torch.testing.assert_close(original[key][:1], alone[key])
    for side in (0, 1):
        changed = tuple(x.clone() for x in query)
        for x in changed:
            x[0, side] *= -10
        out = apply_route(model, changed, "adaptive")
        assert not torch.equal(out["x"][0, side], original["x"][0, side])
        for key in ("x", "score", "weight"):
            torch.testing.assert_close(out[key][1:], original[key][1:])
            torch.testing.assert_close(out[key][0, 1-side], original[key][0, 1-side])


def test_outer_holdout_cannot_change_other_holdout_routes():
    fit, _ = _toy(92, 144, k=3)
    splits = list(folds(len(fit[0])))
    assert len(splits) == 4
    assert torch.equal(torch.cat([h for _, h in splits]).sort().values, torch.arange(92))
    for tr, ho in splits:
        assert not torch.isin(tr, ho).any() and len(tr) + len(ho) == 92
    # Deliberately damage all but one row in an outer holdout. Neither the
    # teacher, normalizer nor student can see these changes for this fold.
    tr, ho = splits[0]
    damaged = tuple(x.clone() for x in fit)
    for x in damaged:
        x[ho[1:]] = x[ho[1:]] * 50 + 10
    modes = ("adaptive", "fixed", "shuffled")
    before, _ = crossfit(fit, modes)
    after, _ = crossfit(damaged, modes)
    # Verify the entire original holdout against explicit train-only refitting.
    _, isolated = crossfit(tuple(x[tr] for x in fit), modes)
    for mode in modes:
        ref = apply_route(isolated[mode], tuple(x[ho] for x in fit), mode)
        for key, value in before[mode].items():
            torch.testing.assert_close(value[ho[0]], after[mode][key][ho[0]])
            torch.testing.assert_close(value[ho], ref[key])


def test_expression_teacher_uses_valid_patches_and_fits_without_holdout():
    rng = torch.Generator().manual_seed(500)
    lengths = torch.randint(1, 13, (108,), generator=rng)
    patches = torch.randn(108, 12, 3, generator=rng)
    means = patch_means(patches, lengths)
    patches[torch.arange(12)[None] >= lengths[:, None]] = torch.nan
    torch.testing.assert_close(patch_means(patches, lengths), means)
    target = means @ torch.tensor([[2., 1.], [.2, -.5], [-1., 2.]], dtype=means.dtype)
    residual = expression_residual(means, target)
    assert residual.square().mean() < .01 * target.square().mean()
    _, ho = next(folds(len(means)))
    delta = torch.zeros_like(target)
    delta[ho] = 13.
    altered = expression_residual(means, target + delta)
    torch.testing.assert_close(altered[ho], residual[ho] + delta[ho])
    changed = means.clone()
    changed[ho[1:]] += 100
    torch.testing.assert_close(expression_residual(changed, target)[ho[0]], residual[ho[0]])


def test_malformed_inputs_and_control_mismatch(experiment):
    _, (g, d), _, routers = experiment
    for lengths in ([2, 0], [1, 4], [1.1, 2.], [1]):
        with pytest.raises(ValueError):
            patch_means(torch.ones(2, 3, 4), torch.tensor(lengths))
    for pair in ((g, d[:1]), (g[:, :1], d), (g, d[:, :, :1]),
                 (g, d[..., :2]), (g[:19], d[:19]), (g[:24]*torch.nan, d[:24])):
        with pytest.raises(ValueError):
            crossfit(pair)
    with pytest.raises(ValueError):
        expression_residual(g[:, 0], g[:10, 0])
    with pytest.raises(ValueError):
        apply_route(routers["shuffled"], (g, d), "adaptive")


def test_empty_shapes_and_incompatible_reference_are_rejected(experiment):
    fit, (g, d), _, routers = experiment
    with pytest.raises(ValueError):
        crossfit((g[..., :0], d[..., :0]))
    with pytest.raises(ValueError):
        patch_means(torch.empty(0, 3, 2), torch.empty(0, dtype=torch.long))
    with pytest.raises(ValueError):
        patch_means(torch.ones(2, 3, 4, dtype=torch.long), torch.tensor([3, 1]))
    with pytest.raises(ValueError):
        expression_residual(g[:, 0], g[:, 1, :0])
    with pytest.raises(ValueError):
        heldout_evidence(tuple(x[:1] for x in fit), (g, d))
    for pair in ((g, d[:, :, :2]), (g[..., :1], d[..., :1])):
        with pytest.raises(ValueError):
            heldout_evidence(fit, pair)
        with pytest.raises(ValueError):
            apply_route(routers["adaptive"], pair, "adaptive")
