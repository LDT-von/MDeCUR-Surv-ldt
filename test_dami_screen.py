"""Known controls for pruning, selection and exact stage-two continuation."""
import pytest
import torch

from dami_screen_inputs import screen_inputs
from dami_screen_training import train_segment
from screen_dami_pathways import main, parse, budget, candidate, rank, recommend
from test_pathway_fold0_cli import make_fixture


def test_default_budget_without_data():
    expected = dict(initial_runs=6, long_runs=1, max_train_epochs=122,
                    full_grid_with_reuse_epochs=351, naive_grid_epochs=1302, compared_endpoints=21)
    assert main(["--dry-run"]) == expected
    full = budget(parse(["--dry-run", "--full-grid"]))
    assert full["compared_endpoints"] == 72 and full["max_train_epochs"] == 351


def test_selection_separates_geometry_from_signal_and_allows_abstaining(tmp_path):
    a = parse(["--out", str(tmp_path), "--device", "cpu"])
    first = dict(epoch=2, c_index=.7, nll=1., local_gain=.1,
                 pathway_gain=.2, patient_gain=.25, matched_skill=.12)
    real = candidate(512, 2, first, first)
    decoy = candidate(1024, 2, first, dict(first, c_index=.9, local_gain=.4, pathway_gain=-.1))
    assert rank(real, "pathway") > rank(decoy, "pathway")
    assert rank(real, "cindex") < rank(decoy, "cindex")
    assert recommend(a, [decoy], "trial", 4)["confirmation_args"] is None


def test_stage_two_trajectory_is_exact_after_serialization(tmp_path):
    flags = make_fixture(tmp_path / "input")
    args = parse(flags + ["--out", str(tmp_path / "trial"), "--device", "cpu",
                          "--epochs", "1", "2", "--rung", "1", "--patches", "64"])
    torch.set_num_threads(1)
    with screen_inputs(args) as get:
        inp = get(64)
        full, state = train_segment(args, inp, 2, 2)
        short, prefix = train_segment(args, inp, 2, 1)
        torch.save(prefix, tmp_path / "resume.pt")
        restored = torch.load(tmp_path / "resume.pt", weights_only=True, map_location="cpu")
        extension, final = train_segment(args, inp, 2, 2, restored)
        for k in ("measurements", "history"):
            assert full[k] == short[k] + extension[k]
        for k, value in state["net"]["model_state"].items():
            if torch.is_tensor(value):
                assert torch.equal(value, final["net"]["model_state"][k])


def test_inner_screen_reuses_prefix_and_fails_closed(tmp_path):
    out = tmp_path / "trials"
    flags = make_fixture(tmp_path / "inputs") + [
        "--out", str(out), "--device", "cpu", "--patches", "64", "128",
        "--warmups", "2", "3", "--epochs", "1", "2", "--rung", "1"]
    result = main(flags)
    assert result["compared"] == 4 and result["train_epochs"] in (11, 12)
    assert main(flags + ["--resume"]) == result
    assert all((out / path).is_file() for path in ("screen_plan.json", "ranking.csv", "curves.csv",
                                                   "progress.csv", "recommendation.json"))
    with pytest.raises(RuntimeError, match="changed"):
        main(flags + ["--resume", "--seed", "4"])
    with (out / "p64_w2_s1" / "state.pt").open("ab") as f:
        f.write(b"bad")
    with pytest.raises(RuntimeError, match="Changed screen files"):
        main(flags + ["--resume"])
