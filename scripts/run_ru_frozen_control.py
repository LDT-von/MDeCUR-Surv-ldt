"""Matched DAMI-Surv continuation with only its original two survival heads trainable."""
import argparse
import json
import os
from pathlib import Path
import platform
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import comparison_fold0 as protocol
from cancer_parity import discrete_nll, discretize_labels
from cancer_parity_bag import BudgetedPatientBag
from cancer_pathway_stream import patient_batches
from cancer_rna import transform_rna
from comparison_routed import fit_baseline
from dense_routed_baseline import RoutedBaseline
from dense_routed_runner import _encode, _state_digest, reserve_routed_reference


HEADS = {"common_head.weight", "common_head.bias", "private_head.weight"}


def matched_training(cohort, reference, edges, plan, warm, minimum, epochs):
    settings = plan["settings"]
    seed = settings["seed"]
    fit, (_, donors) = reserve_routed_reference(
        cohort["train"], plan["routed_settings"]["donors"], minimum, seed)
    positions = {patient: i for i, patient in enumerate(cohort["train"]["ids"])}
    index = [positions[patient] for patient in fit["ids"]]
    times, events = reference["train"]
    bags = [BudgetedPatientBag(bag, settings["num_patches"], "eval", seed) for bag in fit["bags"]]
    train = dict(bags=bags, rna=transform_rna(fit["rna"], warm),
                 label=torch.from_numpy(discretize_labels(times[index], edges)),
                 censorship=torch.as_tensor(1 - events[index]))
    generator = torch.Generator().manual_seed(seed)
    schedule = [patient_batches(torch.randperm(len(index), generator=generator),
                                settings["patient_batch_size"], minimum) for _ in range(epochs)]
    contract = dict(train_fit_patients=len(index), train_fit_ids_sha256=protocol.json_hash(fit["ids"]),
                    donor_ids_sha256=protocol.json_hash(donors),
                    training_sampling_sha256=protocol.json_hash([bag._rows for bag in bags]),
                    training_schedule_sha256=protocol.json_hash([[ix.tolist() for ix in batches]
                                                                 for batches in schedule]),
                    batch_sizes=[[len(ix) for ix in batches] for batches in schedule])
    return train, schedule, contract


def run_control(fold, out, device="cpu"):
    fold, out = Path(fold).resolve(), Path(out).resolve()
    if out.exists():
        raise FileExistsError(out)
    device = torch.device(device)
    plan_path = fold / "plan_adaptive.json"
    warm_path = fold / "stage0_adaptive" / "checkpoint.pt"
    source_report = fold / "routed_ru_aux" / "report.json"
    plan_hash, warm_hash, report_hash = map(protocol.digest, (plan_path, warm_path, source_report))
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    original = json.loads(source_report.read_text(encoding="utf-8"))
    warm = torch.load(warm_path, map_location="cpu", weights_only=True)
    settings, routed = plan["settings"], plan["routed_settings"]
    if (original["model_id"] != "routed_ru_aux" or original["test_evaluated"]
            or original["selection"] != "prespecified_last" or routed["decomposition"] != "adaptive"
            or original["settings"] != settings or original["routed_settings"] != routed
            or warm["arm"] != "ru" or not warm["model_kwargs"]["adaptive_partition"]
            or warm["contract"]["plan_sha256"] != plan_hash or original["plan_sha256"] != plan_hash
            or original["stage0_sha256"] != warm_hash or protocol.sources() != plan["source_sha256"]):
        raise ValueError("Original adaptive continuation, checkpoint, code and plan must match")
    epochs = 1 if original["smoke_only"] else settings["epochs"]
    if epochs != original["last_epoch"] or original["epochs_completed"] != epochs:
        raise ValueError("Original continuation did not finish its planned budget")

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    archived_runtime = original["runtime"]
    if (device.type != torch.device(archived_runtime["device"]).type
            or (device.type == "cuda" and
                (torch.cuda.get_device_name(device) != archived_runtime["cuda_name"]
                 or os.environ["CUBLAS_WORKSPACE_CONFIG"] != archived_runtime["cublas_workspace_config"]))):
        raise ValueError("Use the archived run's device type, GPU model and cuBLAS workspace configuration")
    torch.manual_seed(settings.get("init_seed", settings["seed"]))

    cohort, reference, edges, legacy, hashes = protocol.load_inputs(
        plan["manifest"], plan["survival_reference"], plan["reference_run"])
    try:
        if protocol.input_metadata(cohort, reference, edges, legacy, hashes) != plan["inputs"]:
            raise ValueError("Cohort inputs differ from the archived plan")
        cfg = protocol.full_config(legacy["model_kwargs"])
        minimum = protocol.validate_config(cfg, "feature_noise", settings["patient_batch_size"],
                                           settings["patch_chunk_size"])
        train, schedule, contract = matched_training(cohort, reference, edges, plan, warm, minimum, epochs)
        steps = sum(map(len, schedule))
        if (any(original[k] != v or warm["contract"][k] != v for k, v in contract.items())
                or steps != original["optimizer_steps"]):
            raise ValueError("Fitted patients, donors, patch rows, batch schedule or step count differ")
        model = RoutedBaseline(**warm["model_kwargs"]).to(device)
        model.load_state_dict(warm["model_state"], strict=True)
        if _state_digest(model) != original["start_ru_state_sha256"]:
            raise ValueError("Wrong initial model state")
        model.requires_grad_(False)
        model.common_head.requires_grad_(True)
        model.private_head.requires_grad_(True)
        trainable = sorted(name for name, p in model.named_parameters() if p.requires_grad)
        if set(trainable) != HEADS:
            raise ValueError("Unexpected survival readout parameters")

        val = cohort["val"]
        bags = [BudgetedPatientBag(b, settings["num_patches"], "eval", settings["seed"]) for b in val["bags"]]
        rna = transform_rna(val["rna"], warm)
        labels = torch.from_numpy(discretize_labels(reference["val"][0], edges))

        @torch.no_grad()
        def score():
            prior_mode = model.training
            model.eval()
            try:
                logits = _encode(model, bags, rna, settings["patch_chunk_size"],
                                 settings["patient_batch_size"])["baseline"]
                return protocol.evaluate_logits(logits, labels, reference, edges)
            finally:
                model.train(prior_mode)

        warm_metrics, _ = score()
        for key in ("c_index", "validation_nll"):
            np.testing.assert_allclose(warm_metrics[key], original["ru_warmup_validation"][key],
                                       rtol=1e-5, atol=1e-6, err_msg=f"Warmup {key} replay differs")
        curve = []

        def observe(epoch):
            metrics, _ = score()
            curve.append(dict(epoch=epoch, Harrell_C=metrics["c_index"], NLL=metrics["validation_nll"]))

        def likelihood(logits, batch):
            return discrete_nll(logits, batch["label"], batch["censorship"], settings["alpha_surv"])

        history, updated, _ = fit_baseline(model, schedule, train, settings, likelihood, auxiliary=True,
                                           epoch_offset=warm["epoch"], after_epoch=observe)
        state = model.state_dict()
        for name, before in warm["model_state"].items():
            if name in HEADS:
                continue
            after = state[name]
            equal = torch.equal(before, after.cpu()) if torch.is_tensor(after) else before == after
            if not equal:
                raise RuntimeError(f"Frozen state changed: {name}")
        if set(updated) != HEADS or sum(row["batches"] for row in history) != steps:
            raise RuntimeError("Unexpected gradient parameters or optimizer steps")
        metrics, survival = score()
        protocol.verify_run_inputs(cohort, plan, plan_path, plan_hash)
        if protocol.digest(warm_path) != warm_hash or protocol.digest(source_report) != report_hash:
            raise RuntimeError("Archived input changed during experiment")
        baseline = original["last_validation"]
        report = dict(**contract, model_id="routed_ru_aux_frozen_encoder", fold=fold.name,
                      protocol=original["protocol"], experiment_script_sha256=protocol.digest(__file__),
                      versions=dict(python=platform.python_version(), torch=str(torch.__version__),
                                    numpy=np.__version__),
                      plan_sha256=plan_hash, stage0_sha256=warm_hash, source_report_sha256=report_hash,
                      start_ru_state_sha256=original["start_ru_state_sha256"],
                      runtime={**archived_runtime, "device": str(device)},
                      smoke_only=original["smoke_only"], test_evaluated=False, selection=original["selection"],
                      optimizer_steps=steps, last_epoch=epochs, trainable_parameters=trainable,
                      non_head_state_unchanged=True, history=history, validation_curve=curve,
                      ru_warmup_validation=warm_metrics, original_last_validation=baseline,
                      last_validation=metrics, frozen_minus_original={
                          k: metrics[k] - baseline[k] for k in ("c_index", "validation_nll")})
        checkpoint = {k: v for k, v in warm.items()
                      if k not in ("contract", "teacher_state", "student_init_state", "teacher", "ru_warmup_validation")}
        checkpoint.update(model_state=state, epoch=epochs, plan_sha256=plan_hash, stage0_sha256=warm_hash,
                          experiment=report["model_id"])
        # Stage all files before reserving the final name. A competing run cannot overwrite a result.
        out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out.parent) as temp:
            staged = Path(temp)
            torch.save(checkpoint, staged / "checkpoint_last.pt")
            protocol.save_predictions(staged / "val_predictions_last.csv", val["ids"], survival)
            protocol.write_new(staged / "report.json", report)
            out.mkdir(exist_ok=False)
            for name in ("checkpoint_last.pt", "val_predictions_last.csv", "report.json"):
                (staged / name).replace(out / name)
        return report
    finally:
        protocol.close(cohort)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fold", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    result = run_control(args.fold, args.out, args.device)
    print(json.dumps(dict(fold=result["fold"], frozen_minus_original=result["frozen_minus_original"])))
