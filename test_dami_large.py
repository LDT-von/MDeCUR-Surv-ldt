"""Generated fixtures only. No server, patient files or CUDA required."""
import json
import pytest
import torch

import run_dami_large as large
from test_conditional_pipeline import fixture


def test_budget():
    assert large.sizes(236, 60) == [60,60,60,56]
    for cap in range(19,61):
        bins = large.sizes(236, cap)
        assert sum(bins)==236 and min(bins)>=17 and max(bins)<=cap
    def attempt(n, ck):
        if not ck or n>41:
            raise torch.cuda.OutOfMemoryError()
    assert large.choose(attempt)[:2] == (41, True)
    assert large.choose(lambda n,c: None)[:2] == (60, False)


@pytest.mark.parametrize("ck", [False, True])
def test_resume_and_three_arms(tmp_path, monkeypatch, ck):
    torch.set_num_threads(1)
    with large.screen_inputs(fixture(tmp_path/"data")) as get:
        inp = get(64)
        large.trial(inp, 25, ck)
        out = tmp_path/"large"
        out.mkdir()
        def run():
            return large.run(inp, out, 32, ck, w=2, s=2)
        reference = run()
        assert reference["seeds"] == [3]
        assert reference["arms"]["original_D"]["c_index_seed_sd"] is None
        assert list(reference["arms"]) == ["original_D","residual/fixed","residual/adaptive"]
        assert len(reference["comparisons"]) == 3
        assert reference["steps_per_stage"] == [2,2]
        json.dumps(reference, allow_nan=False)
        assert run() == reference
        out = tmp_path/"interrupted"
        out.mkdir()
        save = large.save
        def interrupt(path, obj):
            save(path, obj)
            if path.name=="resume.pt" and len(obj["history"]) in (1,3):
                raise InterruptedError
        with monkeypatch.context() as m:
            m.setattr(large, "save", interrupt)
            for i in range(3):
                with pytest.raises(InterruptedError):
                    run()
        assert run() == reference
