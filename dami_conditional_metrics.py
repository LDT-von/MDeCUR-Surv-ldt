"""Paired, aggregate-only mechanism diagnostics with fixed effect definitions."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import torch

from cancer_parity import dct_risk, discrete_survival, discrete_nll
from dami_pathway_metrics import attention_metrics

# 'code' is also a Python standard library module. Load the pinned replay
# probe by path without shadowing it or adding a directory to sys.path.
_spec = spec_from_file_location("dami_frozen_probe", Path(__file__).parent/"code"/"diag_metrics.py")
_probe = module_from_spec(_spec)
_spec.loader.exec_module(_probe)


def patient_scores(inp, logits):
    loss = discrete_nll(logits, inp.y[inp.val], inp.c[inp.val], alpha=.5, reduction="none")
    risk = dct_risk(discrete_survival(logits).numpy())
    return np.asarray(risk), loss.numpy()


def interval(effects, draws=2000):
    """[repeated seeds, same patients]. Positive means improvement."""
    x = np.stack(effects)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("Need finite paired seed-patient effects")
    idx = np.random.default_rng(137).integers(x.shape[1], size=(draws, x.shape[1]))
    ci = np.quantile(x.mean(0)[idx].mean(1), [.025, .975])
    return dict(estimate=float(x.mean()), per_seed=x.mean(1).tolist(), ci95=ci.tolist())


def probe(inp, fit, val, attention):
    p, v = fit[1][:, 0], val[1][:, 0]
    metrics, errors, extra, _ = _probe.diagnose_detailed(
        p, v, inp.train_target, inp.val_target, inp.active, seed=137)
    local = errors["m0"]-errors["m2"]
    correct = errors["m3"]-errors["m2"]
    active = inp.active & (inp.train_target.double().std(0, correction=0) >= 1e-12)
    by_path = [dict(pathway_index=k, local=float(local[:, j].mean()),
                    matched_vs_shifted=float(correct[:, j].mean()))
               for j, k in enumerate(active.nonzero().flatten().tolist())]
    effects = dict(local=local.mean(1), matched=correct.mean(1),
                   versus_noise=(errors["m4"]-errors["m2"]).mean(1),
                   versus_nonlinear=(errors["m5"]-errors["m2"]).mean(1))
    result = dict(attention=attention_metrics(attention, inp.length[inp.val], v),
                  corrected={k: val for k, val in metrics.items() if not torch.is_tensor(val)},
                  per_pathway=by_path, extra=extra)
    return result, {k: value.numpy() for k, value in effects.items()}


def explain(route, terms, evidence, static):
    # The validation teacher is a retrospective diagnostic only. Use no
    # validation labels or partners for inference or parameter updates.
    w = route["weight"]
    details, effects = {}, {}
    for label, sl in (("global", slice(0, 1)), ("dense", slice(1, None))):
        for s, side in enumerate(("path", "rna")):
            key = label+"_"+side
            weight = w[:, s, sl]
            gain = evidence[:, s, sl]
            prior = static[:, s, sl]
            change = ((weight-prior)*gain).mean((1, 2))
            effects[key] = change.numpy()
            share = weight.mean(0)
            # Aggregate coordinate profile, not a binary biological label.
            details[key] = dict(shared_mass=float(weight.mean()),
                                patient_sd=float(weight.std(0, correction=0).mean()),
                                entirely_private=float((weight == 0).all(-1).double().mean()),
                                entirely_shared=float((weight == 1).all(-1).double().mean()),
                                held_gain=float(gain.mean()), excess_credit=float(change.mean()),
                                mean_gate_by_token=share.mean(-1).tolist())
    # Contributions add to the pre-sigmoid logits. Absolute effect is
    # computed AFTER summing coordinates within a token for each patient.
    attribution = {label: terms[:, k].sum(-1).abs().mean(0).tolist()
                   for k, label in enumerate(("common", "private_path", "private_rna"))}
    return dict(evidence=details, mean_absolute_logit=attribution), effects
