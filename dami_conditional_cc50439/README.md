# 条件自适应解耦实验：BLCA fold0 内部验证汇总

- 代码提交：`cc50439b8eef13e1f4725429cfd4f8ad3bf326a0`（`research/dami-conditional-routing`）
- 运行入口：`run_dami_conditional.py`，独立目录 `/data1/dami_conditional_cc50439/`
- 数据：BLCA fold0 内部划分，拟合 236、预留 8、内部验证 59（19 个事件），512 patches，种子 3/17/42，第一阶段 5 轮、第二阶段 5 轮，每种子 25 个终点（共 75）
- 未使用原始 77 人验证集特征和独立测试集；未覆盖旧权重与旧结果
- `screen_plan.json` 指纹：`b39d2e3613fc92d5c6373886f909ec2a2667496c3f659a8df5f2b83e3f190908`
- 验收：18 个新增单元测试通过；`synthetic_conditional_survival.py` 与 `--hidden` 反例退出码均为 0
- 复现锚点：`anchor_matches: true`，原 D 的 C-index 误差 0.0，NLL 误差 3.98e-08

## 汇总（59 人内部验证，三种子均值）

| 方案 | C-index | NLL |
|---|---|---|
| original_D | 0.5808 | 0.8881 |
| residual/adaptive | 0.5523 | 0.9107 |
| residual/global | 0.5562 | 0.9098 |
| residual/fixed | 0.5562 | 0.9126 |
| residual/dense | 0.5562 | 0.9135 |
| residual/shuffled | 0.5552 | 0.9143 |
| residual/private | 0.5562 | 0.9145 |
| absolute/adaptive | 0.5615 | 0.9040 |
| centered/adaptive | 0.5576 | 0.9089 |

配对差值（候选减参照，正为改善；2000 次患者级 bootstrap，三种子共用抽样索引）：

| 对照 | ΔC-index | ΔNLL |
|---|---|---|
| residual/adaptive − residual/fixed | −0.0039 [−0.0191, +0.0113] | +0.0019 [−0.0030, +0.0068] |
| residual/adaptive − residual/shuffled | −0.0029 [−0.0184, +0.0128] | +0.0036 [−0.0011, +0.0090] |
| residual/adaptive − residual/global | −0.0039 [−0.0120, +0.0023] | −0.0008 [−0.0019, +0.0002] |
| residual/adaptive − residual/dense | −0.0039 [−0.0179, +0.0116] | +0.0028 [−0.0021, +0.0075] |
| residual/adaptive − residual/private | −0.0039 [−0.0196, +0.0103] | +0.0039 [−0.0009, +0.0086] |
| residual/adaptive − original_D | −0.0285 [−0.0935, +0.0321] | −0.0226 [−0.1510, +0.1157] |

机制指标：residual/local −0.0634 [−0.1589, −0.0072]；residual/matched +0.0834 [+0.0307, +0.1646]；
residual/versus_noise −0.0425 [−0.1383, +0.0152]；residual_minus_centered/local +0.0134 [+0.0002, +0.0382]。

## 结论

- 没有任何 adaptive 相对各对照的 C-index 区间完全落在 0 以上；配对差值多在 0.004–0.009，低于种子间波动 ±0.03。
- 全局自适应与固定分配在 C-index 上无差别；稠密分支共享比例仅 0.2%–0.6%，13%–18% 的患者全私有，基本退化为私有。
- 残差表达监督没有把修正 local_gain 变为正值；相对 centered 有小区间为正的差，但绝对值仍为负。
- 59 名患者已多轮使用，结论只能视为探索性，需在锁定未用患者上验证。

## 文件

- `focus.json`：预先指定的机制与预后对照（区间、逐种子值）
- `summary.json`：全部 300 个比较、各方案分数、版本与代码哈希
- 模型权重、患者标识与原始日志均留在服务器 `/data1/dami_conditional_cc50439/`，未上传
