"""Synthetic-only checks of the paired D experiment. No production paths or GPU."""

import json
import math
from pathlib import Path

import pytest
import torch

import dami_likelihood_audit as audit
import dami_matched_routing as routing
import run_dami_large as previous
import run_dami_matched as trial
from dami_transfer_warmup import TransferPartition
from test_conditional_pipeline import fixture


def test_event_survival_and_censor_decomposition():
    logits = torch.zeros(4, 4)
    y = torch.tensor([0, 2, 1, 3])
    c = torch.tensor([0.0, 0.0, 1.0, 1.0])
    v = audit.loss_profile(logits, y, c)
    assert v["weighted_nll"] == pytest.approx((1 + 3 + 1 + 2) * math.log(2) / 4)
    assert v["event_survive_before"] == pytest.approx(math.log(2) / 2)
    assert v["event_hit"] == pytest.approx(math.log(2) / 2)
    assert v["censored"]["contribution"] == pytest.approx(3 * math.log(2) / 4)
    assert v["floored_rows"] == 0
    assert v["by_bin"][0]["censored"]["mean"] is None
    assert v["logspace_nll"] == pytest.approx(v["weighted_nll"])
    extreme = audit.loss_profile(torch.full_like(logits, 60), y, c)
    assert extreme["floored_rows"] == 3
    assert extreme["logspace_nll"] > extreme["weighted_nll"]
    assert extreme["max_formula_error"] < 2e-6


def controlled_router(mode):
    base = TransferPartition(3, 4)
    base.ready.fill_(True)
    base.anchors[:, 0] = 1
    base.anchors[:, -1] = -1
    base.coefficients[:, :, :4] = torch.eye(4)
    spec = dict(mean=torch.zeros(2, 3, 4), count=torch.tensor([[1, 2, 3], [2, 2, 1]]))
    return routing.MatchedPartition(base, spec, mode)


def test_dense_policy_equal_counts_invariance_and_live_gradient():
    rank, fixed = controlled_router("rank"), controlled_router("fixed")
    x = torch.tensor(
        [[[0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]], requires_grad=True
    )
    y = x.detach().roll(1, -1)
    selected = rank.route(x, 0)
    assert selected["mask"][0, 0].tolist() == [False, True, False, False]
    assert not torch.equal(selected["mask"], rank.route(y, 0)["mask"])
    # Uniform per-coordinate patient shift cancels across all three pathways.
    shift = torch.tensor([0.6, 0.2, -0.4, 0.1])
    assert torch.equal(selected["mask"], rank.route(x + shift, 0)["mask"])
    assert torch.equal(selected["mask"], rank.route(torch.cat((x, y)), 0)["mask"][:1])
    for side in (0, 1):
        assert torch.equal(fixed.route(x, side)["mask"], fixed.route(y, side)["mask"])
        for q in (rank, fixed):
            mask = q.route(x, side)["mask"]
            assert torch.equal(mask.sum(-1)[0], rank.budget[side])
            assert torch.equal(mask.float(), q.route(x, side)["weight"])
    assert not fixed.route(x, 0)["weight"].requires_grad
    selected["weight"][0, 0, 1].backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().max() > 0
    assert torch.allclose(x.grad.sum(1), torch.zeros_like(x.grad[:, 0]), atol=1e-6)


def test_single_side_and_reference_only():
    q = controlled_router("rank")
    p, r = torch.randn(2, 3, 3, 4), torch.randn(2, 3, 3, 4)
    a = q.split(p, r)
    b = q.split(torch.cat((p[:, :1], -p[:, 1:]), 1), -r)
    assert torch.equal(a["mp"], b["mp"])
    for side, name in (("mp", "path"), ("mr", "rna")):
        torch.testing.assert_close(a["common_" + name], a[name] * a[side][:, None])
        torch.testing.assert_close(a["private_" + name] + a["common_" + name], a[name])


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    root = tmp_path_factory.mktemp("synthetic")
    args = fixture(root / "inputs")
    # Even the CPU replay must not read outer-validation features.
    for i in range(48, 60):
        for ext in ("pt", "npy"):
            (root / "inputs" / f"fixture_{i:02d}.{ext}").write_bytes(b"unavailable")
    try:
        with trial.screen_inputs(args) as get:
            inp = get(64)
            archive = root / "previous"
            archive.mkdir()
            summary = previous.run(inp, archive, 32, False, seeds=(3,), w=2, s=2)
            yield inp, archive / "seed_3_original_D", Path(args.survival_reference), summary
    finally:
        torch.set_num_threads(old)


def test_archive_replay_and_reference_checks(generated):
    inp, folder, ref, summary = generated
    anchor = summary["arms"]["original_D"]
    report = audit.archive_audit(inp, folder, ref, anchor)
    assert report["replay_matches"]
    assert report["binning"]["train_for_edges"] == 40
    assert report["endpoints"]["stage2"]["inner"]["weighted_nll"] == pytest.approx(anchor["nll"])
    assert report["stage2_vs_stage1"]["candidate"] == "stage2"
    delta = report["inner_loss_change"]
    assert delta["mean_increase"] == pytest.approx(
        -report["stage2_vs_stage1"]["nll_gain"]["estimate"]
    )
    assert delta["event_contribution"] + delta["censored_contribution"] == pytest.approx(
        delta["mean_increase"]
    )
    json.dumps(report, allow_nan=False)
    old = inp.y.clone()
    try:
        inp.y[-1] = (inp.y[-1] + 1) % 4
        with pytest.raises(ValueError, match="censoring mismatch"):
            audit.check_bins(inp, ref)
    finally:
        inp.y.copy_(old)


def test_fit_policy_never_uses_heldout_and_no_head_change(generated, monkeypatch):
    inp, folder, _, _ = generated
    state = audit.load(folder / "stage1.pt")
    d = trial.PathwaySurvival.restore(state)
    original = inp.batch

    def guarded(ix):
        assert (ix < inp.size).all()
        return original(ix)

    monkeypatch.setattr(inp, "batch", guarded)
    policy = routing.fit_policy(d, inp)
    expected = dict(d.named_parameters())
    for arm in routing.ARMS:
        net = routing.install(trial.PathwaySurvival.restore(state), arm, policy)
        assert dict(net.named_parameters()).keys() == expected.keys()
        for name, value in net.named_parameters():
            assert torch.equal(value, expected[name])
            assert value.requires_grad


def test_paired_continuations_and_restart(generated, tmp_path, monkeypatch):
    inp, folder, _, _ = generated
    warm = audit.load(folder / "stage1.pt")

    def run(out, key="plan"):
        return trial.run(inp, out, warm, key, batch=32, first=2, second=2)

    complete, partial = tmp_path / "ok", tmp_path / "interrupted"
    reference = run(complete)
    assert len(reference["comparisons"]) == 10
    assert (reference["primary"]["reference"], reference["primary"]["candidate"]) == trial.PRIMARY
    assert reference["training_seed"] == 3 and reference["n_seeds"] == 1
    assert reference["batch_sizes"] == [32]
    json.dumps(reference, allow_nan=False)
    for name, modes in routing.ARMS.items():
        root = complete / name
        exported = audit.load(root / "resume.pt")
        model = routing.restore(exported)
        assert exported["history"][-1]["steps"] == 1
        assert len(exported["history"][-1]["valid_cells"]) == 8
        assert not torch.equal(
            model.model.patch_encoder[0].weight, warm["model_state"]["patch_encoder.0.weight"]
        )
        for scale, mode in zip(("global", "dense"), modes, strict=True):
            gates = reference["profiles"][name]["gate"][scale]
            for side in ("path", "rna"):
                item = gates[side]
                if mode == "fixed":
                    assert item["fraction_changed_from_fixed"] == item["mean_patient_sd"] == 0
                if mode != "native":
                    baseline = reference["profiles"]["fixed"]["gate"][scale][side]
                    assert item["mean_by_token"] == baseline["mean_by_token"]
    save = trial.save

    def interrupt(path, obj):
        save(path, obj)
        if path.name == "resume.pt" and obj["arm"] == "global_only" and len(obj["history"]) == 1:
            raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(trial, "save", interrupt)
        with pytest.raises(InterruptedError):
            run(partial)
    with pytest.raises(ValueError, match="Invalid completed arm"):
        run(partial, "mismatched")
    assert run(partial) == reference
    assert run(partial) == reference


def test_cli_waits_before_cuda_even_when_resuming(tmp_path, monkeypatch):
    args = [
        "--data",
        "missing",
        "--previous",
        "missing",
        "--screen-plan",
        "missing",
        "--out",
        str(tmp_path / "result"),
    ]
    trace = []
    monkeypatch.setattr(trial, "plan", lambda args: {"id": "fake"})

    def audit_only(*args):
        trace.append("cpu")
        return {"scores": {}, "max_abs_replay_error": {}}

    def wait(device):
        trace.append("wait")
        raise InterruptedError

    monkeypatch.setattr(trial, "audit", audit_only)
    monkeypatch.setattr(trial, "wait_idle", wait)
    monkeypatch.setattr(torch.cuda, "set_device", lambda d: pytest.fail("premature GPU allocation"))
    trial.main(args + ["--audit-only"])
    assert trace == ["cpu"]
    with pytest.raises(InterruptedError):
        trial.main(args + ["--resume"])
    assert trace == ["cpu", "wait"]
    with pytest.raises(SystemExit):
        trial.main(args)


def test_cpu_entry_and_artifact_guard(generated, tmp_path, monkeypatch):
    """Build an isolated miniature archive with real old runner artifacts."""
    inp, folder, ref, summary = generated
    screen = tmp_path / "plan.json"
    previous.save(screen, {"meta": inp.meta, "splits": inp.signature})
    source = previous.digest(screen)
    prior = folder.parent / "large_plan.json"
    previous.save(
        prior,
        dict(
            batches=[60, 60, 60, 56],
            spec=dict(source_plan=source, seeds=[3], code=previous.sources()),
        ),
    )
    monkeypatch.setattr(trial, "PRIOR_PLAN", previous.digest(prior))
    monkeypatch.setattr(trial, "SOURCE", source)
    monkeypatch.setattr(trial, "PATCHES", 64)
    monkeypatch.setattr(trial, "ARCHIVED", summary["arms"]["original_D"])

    # Only the generated archive has smaller split counts.
    def check(plan, data):
        assert plan["meta"] == data.meta and plan["splits"] == data.signature

    monkeypatch.setattr(trial, "checked", check)
    monkeypatch.setattr(trial, "wait_idle", lambda _: pytest.fail("GPU in CPU audit"))
    out = tmp_path / "audit"
    args = [
        "--data",
        str(ref.parent),
        "--previous",
        str(folder.parent),
        "--screen-plan",
        str(screen),
        "--out",
        str(out),
        "--audit-only",
    ]
    trial.main(args)
    report = json.loads((out / "nll_audit.json").read_bytes())
    assert report["replay_matches"] and report["replay_device"] == "cpu"
    trial.main(args + ["--resume"])
    screen.write_bytes(b"modified")
    with pytest.raises(ValueError, match="original screen"):
        trial.main(args + ["--resume"])
