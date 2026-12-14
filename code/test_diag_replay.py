"""Synthetic integrity tests only. No patient files or real checkpoints."""
from types import SimpleNamespace

import pytest
import torch

import replay_common as common
from replay_diagnostics import classify


def _inputs(tmp_path):
    common.add_baseline()
    from comparison_routed import json_hash
    from screen_dami_pathways import source_hashes
    plan = {"sources": source_hashes(), "budget": {"compared_endpoints": 2}}
    common.write_json(tmp_path / "screen_plan.json", plan)
    end = dict(stage=2, epoch=5, **{field: .1 for field in common.VERIFY})
    rows = [dict(end, patches=64, warmup_epochs=2, epoch=e) for e in (1, 5)]
    common.write_csv(tmp_path / "curves.csv", rows)
    path = tmp_path / "p64_w2_s5"
    path.mkdir()
    (path / "state.pt").write_bytes(b"integrity test, never deserialize")
    common.write_json(path / "stats.json", dict(key=[json_hash(plan), 64, 2, 5], measurements=[end]))
    common.write_json(path / "complete.json", {k: common.sha(path / k) for k in ("state.pt", "stats.json")})
    return path


def test_only_actual_ends_are_replayable(tmp_path):
    path = _inputs(tmp_path)
    args = SimpleNamespace(screen=tmp_path)
    with pytest.raises(ValueError):
        common.inventory(args)
    _, files, missing = common.inventory(args, contract=lambda *_: None)
    assert set(files) == {(64, 2, 5)} and missing == [(64, 2, 1)]
    (path / "state.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="verification"):
        common.inventory(args, contract=lambda *_: None)


def test_curves_cannot_replace_stats(tmp_path):
    _inputs(tmp_path)
    path = tmp_path / "curves.csv"
    data = common.read_csv(path)
    data[-1]["nll"] = .5
    common.write_csv(tmp_path / "new.csv", data)
    (tmp_path / "new.csv").replace(path)
    with pytest.raises(ValueError, match="disagree"):
        common.inventory(SimpleNamespace(screen=tmp_path), contract=lambda *_: None)


def test_mismatched_frozen_score_stops_before_new_probes(monkeypatch):
    common.add_baseline()
    import dami_pathway_training as train
    from dami_pathway_metrics import pathway_metrics
    p = torch.randn(37, 3, 4, generator=torch.Generator().manual_seed(5))
    y = p[..., 1]
    fit, val = p[:30], p[30:]
    mask = torch.ones(3, dtype=torch.bool)
    data = SimpleNamespace(train_target=y[:30], val_target=y[30:], active=mask,
                           refs=lambda: [(fit, None, None)])
    net = SimpleNamespace(model=SimpleNamespace(encode_batch=lambda x, *_: {"p": x[:, None]}))
    monkeypatch.setattr(common, "features", lambda *_: dict(p=val, attention=torch.ones(7, 3, 2) / 2,
                        length=torch.full((7,), 2), logits=None))
    monkeypatch.setattr(train, "score", lambda *_: dict(nll=.9, c_index=.6))
    expected = pathway_metrics(fit, val, y[:30], y[30:], mask)
    expected.update(nll=.9, c_index=.6)
    common.verify(net, data, expected, "synthetic")
    expected["c_index"] += .00002
    with pytest.raises(ValueError, match="mismatch for c_index"):
        common.verify(net, data, expected, "synthetic")


def test_stability_does_not_hide_sign_reversals():
    rows = [dict(active=True, pathway=0, residual_gain_k=s) for s in (.1, .2, .3, -.1)]
    classify(rows)
    assert rows[0]["stable_across_budgets"] and rows[0]["mixed_sign"]
    assert not rows[-1]["stable_across_budgets"]
