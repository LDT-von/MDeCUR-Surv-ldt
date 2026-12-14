"""Paired internal-validation contrasts, conditional on fixed trained seeds."""
from itertools import combinations
from numbers import Integral

import numpy as np


def _array(value, name, shape=None):
    a = np.asarray(value)
    if a.dtype.kind not in "biuf" or (shape is not None and a.shape != shape):
        raise ValueError(f"Expected numeric {name} with shape {shape}")
    a = a.astype(np.float64, copy=False)
    if not np.isfinite(a).all():
        raise ValueError(f"Nonfinite {name}")
    return a


def _resample(n, i, j, credit, loss, draws, seed):
    """Bootstrap each patient with *all* its arms and seeds, in bounded batches."""
    rng = np.random.default_rng(seed)
    sampled_c = np.full((draws, len(credit)), np.nan)
    sampled_loss = np.empty_like(sampled_c)
    chunk = max(1, min(2048, 2_000_000 // max(n, len(i))))
    for start in range(0, draws, chunk):
        stop = min(start + chunk, draws)
        rows = np.arange(stop - start)[:, None]
        ix = rng.integers(n, size=(len(rows), n))
        counts = np.zeros(ix.shape, dtype=np.float64)
        np.add.at(counts, (rows, ix), 1)
        # Drawing a patient m times and another k times replicates their pair m*k times.
        weights = counts[:, i] * counts[:, j]
        denom = weights.sum(axis=1, keepdims=True)
        np.divide(weights @ credit.T, denom, where=denom > 0, out=sampled_c[start:stop])
        sampled_loss[start:stop] = counts @ loss.T / n
    return sampled_c[np.isfinite(sampled_c[:, 0])], sampled_loss


def _gain(per_seed, sampled):
    interval = np.quantile(sampled, [.025, .975]).tolist() if len(sampled) else None
    return dict(estimate=float(per_seed.mean()), per_seed=per_seed.tolist(), ci95=interval)


def compare(arms, time, event, draws=2000, seed=137):
    """Compare arms in insertion order, with earlier arm as reference.

    Each value is (risk, per_patient_nll), both [seed, patient]. Callers must
    align the same patients and seeds across arms. Higher risk means earlier
    failure. Report the mean of seed-specific Harrell C values, then paired
    percentile intervals over patients. Seeds are fixed replicates. Resamples
    without comparable pairs still count for NLL. Their C is undefined.
    Positive gains favor the candidate for both metrics.
    """
    if not isinstance(arms, dict) or not arms or any(
            not isinstance(k, str) or not k.strip() for k in arms):
        raise ValueError("Expected a nonempty dict of named arms")
    for value, minimum in ((draws, 1), (seed, 0)):
        if not isinstance(value, Integral) or isinstance(value, bool) or value < minimum:
            raise ValueError("Expected positive integer draws and nonnegative integer seed")
    draws, seed = int(draws), int(seed)
    time = _array(time, "time")
    if time.ndim != 1 or len(time) < 2 or (time < 0).any():
        raise ValueError("Expected a vector of nonnegative times for at least two patients")
    event = _array(event, "event", time.shape)
    if not np.isin(event, [0, 1]).all():
        raise ValueError("Use event=1 for observed and event=0 for censored")
    event = event.astype(bool)
    n = len(time)
    # Match sksurv, including event versus censoring at the same time.
    i, j = np.nonzero(event[:, None] & ((time[:, None] < time[None, :]) |
                     ((time[:, None] == time[None, :]) & ~event[None, :])))
    if not len(i):
        raise ValueError("No comparable patient pairs")
    shape = None
    summary, credits, losses, scores = {}, [], [], []
    for name, (risk, loss) in arms.items():
        risk = _array(risk, "risk", shape)
        if risk.ndim != 2 or risk.shape[0] < 1 or risk.shape[1] != n:
            raise ValueError("Expected risk and loss with shape [seeds, patients]")
        shape = risk.shape
        loss = _array(loss, "loss", shape)
        diff = risk[:, i] - risk[:, j]
        credit = (diff > 1e-8) + .5 * (np.abs(diff) <= 1e-8)
        c, nll = credit.mean(axis=1), loss.mean(axis=1)
        summary[name] = dict(c_index=float(c.mean()), nll=float(nll.mean()),
                             per_seed=[dict(c_index=float(a), nll=float(b))
                                       for a, b in zip(c, nll, strict=True)])
        # Comparable pairs and denominators are independent of seed. Averaging
        # credits here gives the same mean C as scoring each seed separately.
        credits.append(credit.mean(axis=0))
        losses.append(loss.mean(axis=0))
        scores.append((c, nll))
    boot_c, boot_loss = _resample(n, i, j, np.stack(credits), np.stack(losses), draws, seed)
    pairs = []
    for (a, ref), (b, candidate) in combinations(enumerate(arms), 2):
        pairs.append(dict(reference=ref, candidate=candidate,
                          c_index_gain=_gain(scores[b][0] - scores[a][0], boot_c[:, b] - boot_c[:, a]),
                          nll_gain=_gain(scores[a][1] - scores[b][1], boot_loss[:, a] - boot_loss[:, b])))
    return dict(n_patients=n, n_events=int(event.sum()), n_seeds=shape[0], draws=draws,
                seed=seed, valid_draws=dict(c_index=len(boot_c), nll=len(boot_loss)),
                arms=summary, comparisons=pairs)
