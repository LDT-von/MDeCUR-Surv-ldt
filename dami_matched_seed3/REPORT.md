# DAMI-Surv 同主干解耦实验（research/dami-matched-seed3）

- 提交：`35aa00f0275bf4d189c4a4b983ca5b044f5bb50d`，独立目录 `/data1/dami_matched_seed3_code/repo`
- 数据：BLCA fold 0，236 fit / 59 inner，78 fit 事件；4096 patches，batch 60，seed 3
- Stage 2：55 epochs（220 次参数更新），RNG reset，D 从共享 warmup 重跑
- 范围：仅 inner 的探索性结果，单 seed，bootstrap 区间很宽
- GPU：用户明确授权跳过空闲等待（Xorg 常驻）；`nvidia-smi` 无其他计算进程

## 一致性核验

- 16 个合成测试全部通过（`test_dami_matched.py`、`test_dami_gpu_idle.py`）。
- 上一轮缓存权重已核验（`stage1.pt`、`original_stage2.pt`、`completed.pt`）。
- GPU 回放核验：`replay_matches: true`，risk/NLL 最大误差均为 0。此前 CPU 回放的 3.7e-4 差异纯属 CPU/GPU 数值差异。

## Part 1：上一轮 NLL 异常审计（10 问）

1. **分箱**：阈值 [7.866, 15.123, 22.085] 个月，由 244 个内层训练患者确定；若剔除 8 个 reserve 患者，仅 2 个 fit 患者换箱、0 个 inner 验证患者换箱。
2. **是否数学错误**：否。`max_formula_error` 约 6e-8（stage 1）、0（stage 2），离散生存 NLL 公式与 log-space 计算一致。
3. **拟合 vs 验证**：stage 1 fit 0.0206 / inner 1.6641；stage 2 fit 0.0015 / inner 2.5017。训练集几乎零损失而验证集损失高 → 过拟合式过校准。
4. **损失来源**：inner 中 19 个事件患者贡献 2.454 / 2.502（约 98%），事件项 `event_hit` 为 2.4505。
5. **集中度**：top 5 患者占 inner 损失 39.95%，top 1 占 9.59%；去掉 top 5 后仍为 1.6413。
6. **极端风险**：77.5% 的 inner 预测为极端 hazard，|logit| 的 95 分位为 14.76。
7. **是否只是尺度问题**：logit 减半后 inner NLL 从 2.5017 降到 1.3302，排序（C-index = 0.6223）不变。
8. **是否数据损坏/NaN**：未见 NaN 或 floor 行（`floored_rows: 0`），且各患者损失分布连续。
9. **结论**：原因是模型在内层验证上极度过度自信（事件概率被压到极低存活概率），而非分箱、公式或数据错误。
10. **GPU 复核**：在 GPU 上完全复现（误差 0），确认结果并非 CPU 数值伪影。

## Part 2：五组结果（inner，59 患者，1 seed）

| 组 | C-index | NLL | fit NLL | 极端 hazard 比例 | logit 减半后 NLL |
|---|---|---|---|---|---|
| original_D | 0.6223 | 2.5017 | 0.0015 | 0.775 | 1.3302 |
| fixed | 0.5731 | 2.8225 | 0.0008 | 0.737 | 1.4958 |
| global_only | 0.5499 | 2.8732 | 0.0007 | 0.788 | 1.5155 |
| dense_only | 0.5904 | 2.5522 | 0.0011 | 0.699 | 1.3710 |
| both | 0.5774 | 2.6448 | 0.0019 | 0.771 | 1.4074 |

关键配对比较（bootstrap 95% 区间，单 seed）：

- both vs global_only（预注册主比较）：ΔC = +0.0275 [-0.1187, +0.1886]；ΔNLL = +0.2284 [-0.1593, +0.6364]
- global_only vs fixed：ΔC = -0.0232 [-0.1679, +0.1077]；ΔNLL = -0.0508 [-0.4033, +0.3220]
- dense_only vs fixed：ΔC = +0.0174 [-0.0538, +0.0932]；ΔNLL = +0.2703 [-0.0229, +0.6289]
- both vs fixed：ΔC = +0.0043 [-0.0814, +0.0912]；ΔNLL = +0.1777 [-0.1801, +0.5791]
- both vs original_D：ΔC = -0.0449 [-0.1458, +0.0618]；ΔNLL = -0.1431 [-0.4550, +0.2160]

坐标数（global / dense 共享坐标）：assigned global [3]、dense 平均约 [1.34, 1.38]，即每组使用相同的 k。

掩码差异（global / dense，shared_on_both、private_on_both、different_sides、no_shared_intersection）：

- fixed: 0.250/0.500/0.250/0.000 与 0.112/0.741/0.147/0.172
- global_only: 0.123/0.373/0.504/0.305 与 0.112/0.741/0.147/0.172
- dense_only: 0.250/0.500/0.250/0.000 与 0.090/0.719/0.191/0.339
- both: 0.161/0.411/0.428/0.136 与 0.094/0.723/0.182/0.312
- original_D: 0.042/0.614/0.343/0.661 与 0.094/0.448/0.457/0.434

交集：fixed 与 dense_only 的 global 完全一致；global_only 有 30.5% 患者 global 无共享交集；original_D 有 66.1% 患者 global 无共享交集，且 `native_emergency_rate` 为 0.17（path）/0.41（rna），是唯一触发“emergency”路径的组。

机制指标（差值 = 匹配 vs 打乱）：

- fixed: matched = +0.2517 [+0.1236, +0.4383]；local = -0.0044；vs noise = +0.0186；vs nonlinear = +0.0465
- global_only: matched = +0.0348 [-0.0608, +0.1116]；local = -0.0450 [-0.1080, -0.0069]
- dense_only: matched = +0.0952 [+0.0466, +0.1464]；local = -0.0355 [-0.0707, -0.0014]
- both: matched = +0.2633 [+0.1125, +0.4703]；local = -0.0331；vs noise = -0.0080；vs nonlinear = -0.0159
- original_D: matched = +0.0763 [+0.0114, +0.1584]；local = -0.0482 [-0.0963, -0.0129]

约束轨迹（final，global_common/unique、dense_common/unique）：

- original_D: 0.650/0.840、1.246/0.330
- fixed: 0.197/0.284、0.107/0.070（全部为 5 组中最低，最“塌缩”）
- global_only: 1.288/0.746、0.195/0.096
- dense_only: 0.250/0.347、0.353/0.495
- both: 2.342/1.050、0.462/0.527

耗时/显存（stage 2，55 epochs）：每组约 6.7–7.2 s/epoch，总计 367–395 s，峰值 reserved 约 7.06–7.08 GiB。

## 四个核心问题

1. **global 自适应解耦是否有效？** 没有证据。global_only 是 C-index 最低（0.5499）、NLL 最高（2.8732）的组，对比 fixed 的 ΔC 为负且区间跨 0；其 global 掩码还有 30.5% 患者无共享交集，机制 “matched” 效应不显著（+0.0348）。
2. **pathway 自适应解耦是否有增量收益？** 主比较 both vs global_only 的点估计为正（ΔC +0.0275，ΔNLL 改善 0.228），但 95% 区间均跨 0，单 seed 下无法确认；dense_only 相对 fixed 的 ΔC +0.0174 同样不显著。
3. **双尺度 vs 固定解耦？** both vs fixed 基本持平（ΔC +0.0043 [-0.0814, +0.0912]），没有显示出双尺度优势；fixed 的 NLL 最差，both 的 NLL 居中。
4. **original_D 的 NLL 异常根因？** 过校准/过度自信：训练集 NLL 0.0015 而验证集 2.5017，事件项占约 98% 损失，77.5% 预测极端 hazard；logit 减半后 NLL 降至 1.33。其路由最激进（66% 患者 global 无共享交集，并触发 emergency 路径），共享坐标最少，可能是极端化的来源之一，但本实验无法单独归因。

## 注意事项

- 仅 1 个 seed、inner 59 患者，所有区间都很宽；不能据此得出显著性结论。
- `summary.json` 与 `focus.json` 只含聚合统计，无患者级标识或路径。
- 原始输出位于服务器 `/data1/dami_matched_seed3_results`，未入库。
