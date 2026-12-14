"""Frozen pathology attention geometry on the inner validation patients only.

All geometric measurements use CPU float64. Each patient has equal weight.
The same random initialization is evaluated at each sampled patch budget.
"""
import argparse
import math
from pathlib import Path

import torch


def _tensor(value, ndim):
    if (not isinstance(value, torch.Tensor) or value.ndim != ndim or not value.numel()
            or not torch.is_floating_point(value)):
        raise ValueError(f"Expected a nonempty {ndim}D floating tensor")
    value = value.detach().to(device="cpu", dtype=torch.float64)
    if not torch.isfinite(value).all():
        raise ValueError("Nonfinite feature or attention")
    return value


def _offdiag(m):
    k = m.shape[-1]
    return m[..., ~torch.eye(k, dtype=torch.bool, device=m.device)].mean()


def _cos(x):
    # Follow the zero-vector convention of torch.nn.functional.normalize.
    unit = torch.nn.functional.normalize(x, dim=-1)
    return _offdiag(unit @ unit.transpose(-1, -2)).clamp(-1., 1.)


def _top10(a, lengths, invalid):
    count = ((lengths + 9) // 10)[:, None, None]
    order = a.masked_fill(invalid, -torch.inf).argsort(dim=-1, descending=True, stable=True)
    n = a.size(-1)
    keep = (torch.arange(n) < count).expand_as(a)
    chosen = torch.zeros_like(a).scatter_(-1, order, keep.to(a))
    intersection = chosen @ chosen.transpose(-1, -2)
    jaccard = _offdiag(intersection / (2 * count - intersection))
    # Equal boundary scores make the index-based top set ambiguous.
    last = a.gather(-1, order.gather(-1, (count - 1).expand(-1, a.size(1), -1)))
    nxt = a.gather(-1, order.gather(-1, count.clamp_max(n - 1).expand(-1, a.size(1), -1)))
    tied = (count < lengths[:, None, None]) & (last == nxt)
    return jaccard, tied.double().mean()


@torch.no_grad()
def attention_summary(base_queries, features):
    """Return pooled geometry for a single model and a single patch budget.

    Inputs have no view axis. Probes are the transformer output before pathway
    pooling. A singleton patch bag receives zero normalized entropy. Query
    patient SD is the mean of coordinate-wise population SDs across patients.
    """
    base = _tensor(base_queries, 2)
    a, q, p, tokens = [_tensor(features[key], 3)
                       for key in ("attention", "queries", "p", "probes")]
    lengths = torch.as_tensor(features["length"], device="cpu")
    b, k, n = a.shape
    if (b < 2 or k < 2 or base.size(0) != k or q.shape != (b, *base.shape)
            or p.shape[:2] != (b, k) or tokens.shape != (b, n, base.size(1))
            or lengths.shape != (b,) or lengths.dtype not in (torch.int32, torch.int64)
            or lengths.min() < 1 or lengths.max() > n):
        raise ValueError("Incompatible dimensions or patch counts")
    invalid = torch.arange(n)[None, None, :] >= lengths[:, None, None]
    mass = a.sum(-1, keepdim=True)
    if (a.min() < 0 or a.masked_select(invalid).ne(0).any()
            or (mass - 1).abs().max() > 1e-5):
        raise ValueError("Invalid attention probabilities or padding")
    norm = torch.linalg.vector_norm(base, dim=-1)
    if norm.min() <= 0:
        raise ValueError("Undefined relative change for a zero base query")

    pre = a @ tokens
    a = a / mass
    entropy = torch.special.entr(a).sum(-1)
    norm_entropy = entropy / lengths.clamp_min(2).double().log()[:, None]
    effective = a.square().sum(-1).reciprocal() / lengths[:, None]
    # Each ranked value is the minimum of this many unordered pairs.
    # Avoid constructing a [patients, K, K, patches] tensor.
    weights = torch.arange(k - 1, -1, -1, dtype=a.dtype)
    overlap = (a.sort(1).values.sum(-1) @ weights).mean() / (k * (k - 1) / 2)
    jaccard, tied = _top10(a, lengths, invalid)
    valid = (~invalid).transpose(-1, -2)
    mean = (tokens * valid).sum(1, keepdim=True) / lengths[:, None, None]
    token_var = (((tokens - mean).square() * valid).sum(1) / lengths[:, None]).mean()
    pre_rank = torch.linalg.matrix_rank(pre).double().mean()
    post_rank = torch.linalg.matrix_rank(p).double().mean()
    result = dict(
        entropy=entropy.mean(), normalized_entropy=norm_entropy.mean().clamp(0., 1.),
        effective_patch_fraction=effective.mean().clamp(0., 1.),
        mean_pairwise_overlap=overlap.clamp(0., 1.), top10_jaccard=jaccard,
        top10_boundary_tie_fraction=tied, token_variance=token_var,
        pre_projection_cosine=_cos(pre), post_projection_cosine=_cos(p),
        pre_projection_rank=pre_rank, post_projection_rank=post_rank,
        pre_rank_fraction=pre_rank / min(pre.shape[1:]),
        post_rank_fraction=post_rank / min(p.shape[1:]),
        base_query_cosine=_cos(base), dynamic_query_cosine=_cos(q),
        dynamic_relative_change=(torch.linalg.vector_norm(q - base, dim=-1) / norm).mean(),
        dynamic_patient_std=q.std(0, correction=0).mean(),
        low_variance_fraction=(p.var(1, correction=0) < 1e-4).double().mean(),
    )
    if not all(math.isfinite(float(value)) for value in result.values()):
        raise ValueError("Nonfinite attention diagnostic")
    return {key: float(value) for key, value in result.items()}


# Positive signs indicate values expected to rise under the hypothesis.
# Negative signs indicate values expected to fall. Signs are descriptive.
_HYPOTHESES = {
    "A": ("查询向量相似度过高", {"base_query_cosine": 1, "dynamic_query_cosine": 1},
          "查询的余弦相似度无法直接决定不同切片上的注意力重叠程度。"),
    "B": ("动态查询调整幅度不足", {"dynamic_relative_change": -1, "dynamic_patient_std": -1},
          "尚未测定改变调整幅度对通路预测的因果效应。"),
    "C": ("病理 patch 表征差异不足", {"token_variance": -1},
          "仅观测编码器输出，幅度受表征尺度影响，不能定位到原切片或预提取特征。"),
    "D": ("注意力分布过于平坦", {"normalized_entropy": 1, "effective_patch_fraction": 1},
          "高重叠也可能来自共同聚焦少量 patch，须结合绝对熵、有效比例与重叠率。"),
    "E": ("投影层压缩通路差异", {"cosine_increase": 1, "rank_fraction_change": -1},
          "比较投影后减投影前的变化与随机参考。秩按可达到的维度上限归一化，仍依赖数值精度。"),
    "F": ("学习目标可由整图信息满足", {},
          "注意力几何无法区分整图预测捷径与真正的局部增益，需结合通路残差和目标消融。"),
    "G": ("数据不足以支持某些通路的局部预测", {},
          "固定样本和固定模型不能区分数据量不足、表达噪声和表征能力不足。"),
}


def _contrasts(values):
    return dict(values,
                cosine_increase=values["post_projection_cosine"] - values["pre_projection_cosine"],
                rank_fraction_change=values["post_rank_fraction"] - values["pre_rank_fraction"])


def case_evidence(summaries):
    """Report consistent directions versus the same-budget random reference."""
    references = {}
    trained = {}
    for name, (patches, row) in summaries.items():
        if name.startswith("random_"):
            if patches in references:
                raise ValueError("Duplicate random reference at the same patch budget")
            references[patches] = _contrasts(row)
        else:
            trained[name] = (patches, _contrasts(row))
    if not trained or any(p not in references for p, _ in trained.values()):
        raise ValueError("Need trained data and a matched random reference for each budget")

    report = {"notes": [
        "仅使用内部验证患者，按患者等权汇总。同一批患者上的不同权重不能当作独立重复。",
        "支持和反对只表示相对同预算随机初始化的方向。无显著性检验，不能推出因果关系。",
        "evidence 中的差值是训练权重减去随机初始化。全部指标同向才列入单一方向。",
        "Top 10% 向上取整，分数相同时按原下标排序。边界并列时集合重合度可能偏高。",
        "长度为一的序列归一化熵按零计。零向量的余弦按零计。使用 float64 数值秩。",
    ]}
    for case, (hypothesis, signs, limitation) in _HYPOTHESES.items():
        pro, con, mixed, evidence = [], [], [], {}
        for name, (patches, values) in trained.items():
            delta = {k: values[k] - references[patches][k] for k in signs}
            evidence[name] = delta
            signed = [delta[k] * sign for k, sign in signs.items()]
            if signed and min(signed) > 1e-12:
                pro.append(name)
            elif signed and max(signed) < -1e-12:
                con.append(name)
            else:
                mixed.append(name)
        status = "indistinguishable"
        if len(pro) == len(trained):
            status = "supporting_direction"
        elif len(con) == len(trained):
            status = "opposing_direction"
        report[case] = dict(hypothesis=hypothesis, status=status, limitation=limitation,
                            supporting_checkpoints=pro, opposing_checkpoints=con,
                            indistinguishable_checkpoints=mixed, evidence=evidence)
    return report


def main(argv=None):
    from replay_common import iter_attention, add_replay_args, write_csv, write_json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    add_replay_args(parser)
    args = parser.parse_args(argv)
    summaries = {}
    for name, patches, base, features in iter_attention(args):
        if name in summaries:
            raise ValueError("Duplicate checkpoint")
        summaries[name] = (patches, attention_summary(base, features))
    evidence = case_evidence(summaries)
    rows = [dict(checkpoint=name, patches=patches, metric=key, value=value)
            for name, (patches, summary) in summaries.items() for key, value in summary.items()]
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "attention_diagnostics.csv", rows)
    write_json(args.out / "attention_case_evidence.json", evidence)


if __name__ == "__main__":
    main()
