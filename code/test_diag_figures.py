"""Generated CSVs only. No model files, patients, or external data."""
import csv
import subprocess
import sys

import numpy as np
import pytest

import make_figures as plots


def fixture(root, single=False):
    results = root / "results"
    results.mkdir()

    def write(name, rows):
        with (results / (name + ".csv")).open("x", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    rng = np.random.default_rng(37)
    data, paths, intervals, attention, synthetic = [], [], [], [], []
    settings = [(512, 2, 5), (512, 5, 5), (512, 5, 20), (512, 10, 5), (512, 20, 5),
                (1024, 5, 5), (2048, 5, 5)]

    def coverage(ck, p):
        for metric, value in (("mean_pairwise_overlap", rng.uniform(.91, .999)),
                              ("effective_patch_fraction", rng.uniform(.82, .97))):
            attention.append(dict(checkpoint=ck, patches=p, metric=metric, value=value))

    for p, w, s in ([(64, 2, 1)] if single else settings):
        ck = f"p{p}_w{w}_s{s}"
        coverage(ck, p)
        values = rng.uniform(-.035, .025, size=3)
        data.append(dict(checkpoint=ck, patches=p, warmup_epochs=w, epochs=s,
                         orig_local_gain=values[0], original_local_gain=values[1],
                         residual_local_gain=values[2], residual_pathway_gain=rng.uniform(.01, .2),
                         linear_explain=rng.uniform(.75, .94), low_variance_fraction=rng.uniform(0, 1)))
        for k in range(4 if single else 29):
            paths.append(dict(checkpoint=ck, pathway=k,
                              residual_gain_k=np.nan if k == 3 else rng.normal(0, .05),
                              linear_explain_k=rng.uniform(.5, .99)))
        for name in ("original_local_gain", "residual_local_gain"):
            v = data[-1][name]
            intervals.append(dict(checkpoint=ck, metric=name, estimate=v, lo=v - .028, hi=v + .034))
    if not single:
        for p in (512, 1024, 2048):
            coverage(f"random_p{p}", p)
        write("bootstrap_summary", intervals)
    for case in "ABCDEF":
        for seed in range(23 if case == "E" else 3):
            values = rng.normal({"F": .47, "E": -.04}.get(case, 0.), .018, 3)
            synthetic.append(dict(case=case, seed=seed, orig_local_gain=values[0],
                                  original_local_gain=values[1], residual_local_gain=values[2]))
    write("original_vs_corrected_metrics", data)
    write("pathway_level_analysis", paths)
    write("attention_diagnostics", attention)
    write("synthetic_controls", synthetic)
    return results


@pytest.mark.parametrize("single", [True, False])
def test_six_aggregate_figures(tmp_path, single):
    results = fixture(tmp_path, single)
    original = {p: p.read_bytes() for p in results.iterdir()}
    out = tmp_path / "figures"
    if single:
        plots.make_figures(results, out)
    else:
        subprocess.run([sys.executable, "-B", "-X", "utf8", plots.__file__, "--out", str(out)],
                       check=True)
    assert not plots.plt.get_fignums()
    assert {p: p.read_bytes() for p in results.iterdir()} == original
    with pytest.raises(FileExistsError):
        plots.make_figures(results, out)
    assert {p.stem for p in out.iterdir()} == {
        "fig_original_vs_corrected", "fig_pathway_residual_heatmap", "fig_overlap_vs_effective",
        "fig_budget_curves", "fig_linear_explain", "fig_synthetic_controls"}
    for path in out.iterdir():
        assert path.read_bytes().startswith(b"\x89PNG")
        assert path.stat().st_size > 15_000


def test_duplicate_checkpoint_rejected(tmp_path):
    path = fixture(tmp_path) / "original_vs_corrected_metrics.csv"
    row = path.read_text().splitlines()[-1]
    with path.open("a") as f:
        f.write(row + "\n")
    with pytest.raises(ValueError, match="Repeated"):
        plots.make_figures(path.parent, tmp_path / "figures")
