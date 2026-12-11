"""Replay the warmup and final DAMI-Surv representations with both saved readouts.

For a historical server run, pass its source checkout with --source-root.
The fold directory is the one containing plan_adaptive.json. Only validation
predictions are recomputed. The JSON report is written to standard output.
"""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
import torch


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_predictions(path, ids, survival):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if [row["patient_id"] for row in rows] != list(ids):
        raise ValueError(f"Patient order differs from {path.name}")
    expected = np.array([[float(row[f"survival_bin_{j}"]) for j in range(survival.shape[1])]
                         for row in rows])
    np.testing.assert_allclose(survival, expected, rtol=1e-5, atol=1e-6,
                               err_msg=f"Baseline replay differs from {path.name}")


def summarize(logits, labels, times, events, alpha):
    from cancer_parity import dct_risk, discrete_nll, discrete_survival
    from sksurv.metrics import concordance_index_censored

    survival = discrete_survival(logits).numpy()
    risk = dct_risk(survival)
    observed = torch.as_tensor(events == 1)
    hazard = logits.sigmoid()
    event_hazards = hazard[observed].gather(1, labels[observed, None]).flatten()
    c_index, concordant, discordant, tied_risk, _ = concordance_index_censored(events.astype(bool), times, risk)
    nll = discrete_nll(logits, labels, (~observed).float(), alpha=alpha)
    return dict(c_index=float(c_index), nll=float(nll), events=int(observed.sum()),
                concordant_pairs=int(concordant), discordant_pairs=int(discordant),
                tied_risk_pairs=int(tied_risk),
                event_bin_hazard_below_1e_minus_7=int((event_hazards < 1e-7).sum()),
                mean_hazard_per_bin=hazard.mean(0).tolist()), survival


def audit(fold, device):
    from cancer_parity import _json_float, dct_bin_edges, discretize_labels
    from cancer_parity_bag import BudgetedPatientBag
    from cancer_rna import transform_rna
    from cancer_stream_data import load_stream_manifest
    from comparison_fold0 import close, json_hash, read_reference
    from dense_routed_runner import replay_routed

    plan_file = fold / "plan_adaptive.json"
    warm_dir, final_dir = fold / "stage0_adaptive", fold / "routed_ru_aux"
    warm_file, final_file = warm_dir / "checkpoint.pt", final_dir / "checkpoint_last.pt"
    plan = json.loads(plan_file.read_text(encoding="utf-8"))
    report = json.loads((final_dir / "report.json").read_text(encoding="utf-8"))
    warm = torch.load(warm_file, map_location="cpu", weights_only=True)
    final = torch.load(final_file, map_location="cpu", weights_only=True)
    plan_hash, warm_hash = sha256(plan_file), sha256(warm_file)
    if (report["model_id"] != "routed_ru_aux" or warm["arm"] != "ru" or final["arm"] != "ru"
            or not all(s == plan_hash for s in (warm["contract"]["plan_sha256"], final["plan_sha256"], report["plan_sha256"]))
            or not all(s == warm_hash for s in (final["stage0_sha256"], report["stage0_sha256"]))
            or warm["model_kwargs"] != final["model_kwargs"] or final["epoch"] != report["last_epoch"]):
        raise ValueError("Incompatible run, plan, or checkpoint pair")

    heads = {"common_head.weight", "common_head.bias", "private_head.weight"}
    states = {"warmup": warm["model_state"], "final": final["model_state"]}
    for key in ("rna_mean", "rna_scale", "rna_mask"):
        if not torch.equal(warm[key], final[key]):
            raise ValueError("The two checkpoints use different RNA preprocessing")
    for state in states.values():
        if {k for k in state if k.startswith(("common_head.", "private_head."))} != heads:
            raise ValueError("Unexpected readout parameters")

    cohort = load_stream_manifest(plan["manifest"], "single_view", include_test=False)
    try:
        reference = read_reference(plan["survival_reference"], cohort)
        times, events = reference["val"]
        edges = dct_bin_edges(*reference["train"], plan["settings"]["n_bins"])
        inputs = plan["inputs"]
        for split, (t, e) in reference.items():
            if (json_hash([t.tolist(), e.tolist()]) != inputs["double_labels_sha256"][split]
                    or json_hash(cohort[split]["ids"]) != inputs["order_sha256"][split]):
                raise ValueError("Patient order or outcomes differ from the archived plan")
        if [_json_float(x) for x in edges] != inputs["bin_edges"]:
            raise ValueError("Time intervals differ from the archived plan")
        labels = torch.from_numpy(discretize_labels(times, edges))
        val = cohort["val"]
        results = {}
        for encoder, checkpoint in (("warmup", warm), ("final", final)):
            bags = [BudgetedPatientBag(bag, checkpoint["num_patches"], "eval", plan["settings"]["seed"])
                    for bag in val["bags"]]
            rna = transform_rna(val["rna"], checkpoint)
            for head, head_state in states.items():
                state = states[encoder].copy()
                state.update({k: head_state[k] for k in heads})
                mixed = dict(checkpoint, model_state=state)
                logits = replay_routed(mixed, bags, rna, device)["logits"]
                metrics, survival = summarize(logits, labels, times, events, checkpoint["alpha_surv"])
                if encoder == head:
                    if encoder == "warmup":
                        original = warm_dir / "val_predictions_ru_warmup.csv"
                        archived = report["ru_warmup_validation"]
                    else:
                        original = final_dir / "val_predictions_last.csv"
                        archived = report["last_validation"]
                    verify_predictions(original, val["ids"], survival)
                    np.testing.assert_allclose([metrics["c_index"], metrics["nll"]],
                                               [archived["c_index"], archived["validation_nll"]],
                                               rtol=1e-5, atol=1e-6)
                results[f"{encoder}_representation__{head}_head"] = metrics
    finally:
        close(cohort)

    # Each event whose observed-bin hazard is below epsilon costs at least
    # -log(epsilon) in this version of the per-patient objective. Use the full
    # recorded epoch means, not a rounded log line or a final-checkpoint replay.
    if report["loss_version"] != "patientwise_clamped_discrete_v1":
        raise ValueError("Unknown loss version for the clipping bound")
    n_fit = report["train_fit_patients"]
    # Allow for float32 loss reductions before applying the integer bound.
    # An epoch contains at most n_fit positive terms, with no cancellation.
    min_cost = -math.log(1e-7) * (1 - (n_fit + 8) * np.finfo(np.float32).eps)
    if min_cost <= 0:
        raise ValueError("Training cohort exceeds the numerical bound's supported size")
    upper_bounds = []
    for row in report["history"]:
        upper_bounds.append(dict(epoch=row["epoch"], train_nll=row["nll"],
                                 upper_bound=min(n_fit, math.floor(n_fit * row["nll"] / min_cost))))
    return dict(fold=fold.name, plan_sha256=plan_hash, warmup_sha256=warm_hash,
                final_sha256=sha256(final_file), validation_patients=len(times),
                training_patients=n_fit, validation=results, training_clipped_event_bounds=upper_bounds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fold", type=Path)
    parser.add_argument("--source-root", type=Path, default=Path(__file__).resolve().parents[1],
                        help="DAMI-Surv checkout that produced the checkpoints")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    sys.path.insert(0, str(args.source_root.resolve()))
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    print(json.dumps(audit(args.fold.resolve(), torch.device(args.device)), indent=2, allow_nan=False))
