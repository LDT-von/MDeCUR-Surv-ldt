"""Generate the Chinese handoff from verified, aggregated outputs only."""
import argparse
from pathlib import Path

from replay_common import read_csv, read_json, require


def render(out):
    stamp = read_json(out / "replay_verified.json")
    syn = read_json(out / "synthetic_summary.json")
    absent = read_json(out / "missing_endpoints.json")
    rows = read_csv(out / "original_vs_corrected_metrics.csv")
    paths = read_csv(out / "pathway_level_analysis.csv")
    boot = read_csv(out / "bootstrap_summary.csv")
    evidence = read_json(out / "attention_case_evidence.json")
    attention = {(r["checkpoint"], r["metric"]): float(r["value"])
                 for r in read_csv(out / "attention_diagnostics.csv")}
    names = set(stamp["states"])
    require(len(rows) == len(names) == 7 and {r["checkpoint"] for r in rows} == names
            and len(paths) == 29 * len(names) and len(boot) == 5 * len(names)
            and syn["passed"], "Incomplete aggregate report")
    ci = {(row["checkpoint"], row["metric"]): (float(row["lo"]), float(row["hi"]))
          for row in boot}
    def interval(tag):
        lo, hi = ci[tag, "residual_local_gain"]
        return f"[{lo:+.4f}, {hi:+.4f}]"
    def count(field):
        return sum(float(row[field]) > 0 for row in rows)
    credible = sum(ci[name, "residual_local_gain"][0] > 0 for name in names)
    strong = sum(float(r["residual_local_gain"]) > 0 and float(r["gain_vs_nonlinear_global"]) > 0
                 and float(r["residual_local_gain"]) > float(r["noise_control_gain"]) for r in rows)
    persistent = sorted({int(r["pathway"]) for r in paths if int(r["positive_checkpoints"]) >= 3
                         and r["mixed_sign"] == "False"})
    low_variance = [float(row["low_variance_fraction"]) for row in rows]
    raw = syn["extra_scale_signal"]
    summary = [
        "# DAMI-Surv 病理通路机制诊断",
        "## 已验证事实",
        "本报告仅评价原训练折内部的 59 人，其中 19 人有事件。探针使用 236 人拟合，另预留 8 人。"
        "同一批内部验证患者已用于筛参，结果只支持探索性判断。原验证集和独立测试集未参与建模或评分。",
        f"7 份权重均通过原记录复核。另有 {len(absent['stage2_unsaved'])} 个第二阶段终点只有记录。"
        "第一阶段末权重未保存。512 / 20 / 1 无法回放，512 / 20 / 5 只能说明续训第 5 轮的表现。",
        "### 1　29 条通路是否产生不同的信息",
        f"不同权重下，病理投影低方差比例从 {min(low_variance):.1%} 到 {max(low_variance):.1%}。"
        "该比例按患者和坐标统计，方差阈值为 0.0001。向量存在数值差异时，仍可能来自同一份整图信息。",
        "### 2　整图特征能解释多少差异",
        "G 表示同一患者 29 个病理通路向量的均值。拟合组 R² 衡量 G 对通路偏差的线性解释程度。"
        "整图预测器和剩余特征预测器均在内部验证患者计算误差。非线性整图列使用固定结构的 MLP。",
        "| 权重 | 拟合组 R² | 剩余秩 | 线性整图 MSE | 非线性整图 MSE | 加剩余特征 MSE | C-index | NLL |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        summary.append("| " + r["checkpoint"] + " | " + " | ".join(
            f"{float(r[k]):.4f}" for k in ("linear_explain", "residual_effective_rank",
                                          "global_mse", "nonlinear_global_mse", "mse2",
                                          "c_index", "nll")) + " |")
    summary.extend([
        "### 3　哪些局部表示带来新增预测信息",
        f"7 个终点中，{count('residual_local_gain')} 个修正增益为正，{credible} 个配对区间下界高于 0。"
        f"其中同时优于整图线性、非线性和等维噪声对照的终点共 {strong} 个。"
        "区间只对固定模型和探针的内部验证患者重采样，未纳入重新训练、重新筛选和多重比较的不确定性。",
        "逐通路正增益至少 3 次且无负增益的通路索引（从 0 开始）为 "
        + ("、".join(map(str, persistent)) if persistent else "无")
        + "。不同检查点共享患者，不能当作独立重复。各通路的正负次数见逐通路表。",
        "| 权重 | 旧固定惩罚 | 原偏差 CV | 修正增益 | 配对 95% 区间 | 通路错配 | 患者错配 | 噪声增益 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for r in rows:
        name = r["checkpoint"]
        summary.append(f"| {name} | {float(r['orig_local_gain']):+.4f} | "
                       f"{float(r['original_local_gain']):+.4f} | {float(r['residual_local_gain']):+.4f} "
                       f"| {interval(name)} | {float(r['residual_pathway_gain']):+.4f} "
                       f"| {float(r['residual_patient_gain']):+.4f} | {float(r['noise_control_gain']):+.4f} |")
    summary.extend([
        "### 4　原指标是否会误报",
        f"额外缩放反例只含可预测整图信息，旧四项联合通过率 {raw['legacy_joint_rate']:.1%}，"
        f"修正后 {raw['corrected_joint_rate']:.1%}。独立噪声共 {syn['noise_n']} 次，"
        f"修正增益均值 {syn['noise_mean']:+.5f}，标准差 {syn['noise_std']:.5f}，"
        f"严格正增益频率 {syn['noise_false_positive_rate']:.1%}。"
        "拟合组精确仿射复制列会被清零，纯岭回归敏感性分析另存于 ridge_only 两列。"
        "错配代价可能来自尺度变化，单独为正无法证明局部新增信息。",
        "### 5　查询、聚合与投影的观察",
        "重叠率与有效 patch 比例一起看。高重叠伴高有效比例提示共同广泛读取，"
        "高重叠伴低有效比例提示共同集中读取。投影前后维数不同，秩需对照各自可达上限。",
        "| 权重 | 重叠率 | 有效比例 | 归一化熵 | 前 10% Jaccard | 投影前 / 后余弦 | 动态变化 |",
        "|---|---:|---:|---:|---:|---:|---:|"])
    for name in sorted({name for name, _ in attention}):
        def value(key):
            return f"{attention[name, key]:.4f}"
        summary.append(f"| {name} | {value('mean_pairwise_overlap')} | {value('effective_patch_fraction')} "
                       f"| {value('normalized_entropy')} | {value('top10_jaccard')} "
                       f"| {value('pre_projection_cosine')} / {value('post_projection_cosine')} "
                       f"| {value('dynamic_relative_change')} |")
    summary.append("## 合理但未验证的假设")
    for key in "ABCDEFG":
        item = evidence[key]
        summary.append(f"- {key}　{item['hypothesis']}。相对随机初始化，支持方向 "
                       f"{len(item['supporting_checkpoints'])} 组，反向 {len(item['opposing_checkpoints'])} 组，"
                       f"难区分 {len(item['indistinguishable_checkpoints'])} 组。{item['limitation']}")
    summary.extend([
        "### 6　是否需要更多轮次",
        "当前只有一个种子。可在 512 patch、续训 5 轮下比较不同预热预算，"
        "无法据此确定更长预热是否有效。筛选时的 20 轮上界值得做受控复核。",
        "### 7　是否应引入残差监督",
        "冻结特征的探针可以发现线性冗余。训练中引入残差目标的价值须通过相同初始化和训练预算的对照检验。"
        "线性残差仍可能含有全局非线性变换，不能据此认定统计独立、模态私有或生物学解耦。",
        "### 8　全局和稠密是否需要不同学习目标",
        "现有检查点都来自 D 组。不同尺度的保底触发率只能描述划分行为，不能识别两个学习目标的因果作用。",
        "## 下一步实验",
        "### 9　按顺序推荐的三个对照",
        "1. 最小补跑为固定 512 patch、种子 3、第一阶段 20 轮，保存该阶段末与第二阶段第 1 轮权重，"
        "复核原记录。随后再单独评估更大 patch 预算及长预热，逐项改变因素。",
        "2. 固定通路查询和训练预算，比较无表达监督、原表达监督与拟合组交叉拟合的残差表达监督。"
        "检查修正增益、非线性整图对照和等量遮挡。",
        "3. 在同一训练预算下做全局与稠密弱约束的四组配对实验，按种子报告结果。"
        "候选方案冻结后方可另行验证。本轮未训练 DAMI-Surv，也未运行这些对照。"])
    return "\n".join(line + ("\n" if not line.startswith(("|", "- ")) else "") for line in summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Directory containing replay CSVs")
    args = parser.parse_args()
    content = render(args.out)
    with (args.out.parent / "diagnostic_report.md").open("x", encoding="utf8") as handle:
        handle.write(content)
