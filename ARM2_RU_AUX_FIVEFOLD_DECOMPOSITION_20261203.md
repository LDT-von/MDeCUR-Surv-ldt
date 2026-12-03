# 第 2 臂 · BLCA 五折 · 自适应解耦 vs 固定解耦（2026-12-03）

## 目标

跑**第 2 臂**（`routed_ru_aux`，R/U 编码器 + 8 个 stage-0 辅助损失）在 **BLCA 五折**、
**35 个监督 epoch** 下的成绩，并且**同时**跑一遍**关掉自适应解耦的固定解耦**版本。

**臂编号口径**（本批固定）：第 2 臂 = `routed_ru_aux`，取自
`results/all_arms_curves_20261203/all_arms_last_epoch.csv` 的 `ARM_STYLE` 表。
⚠️ 仓库里还有另一套编号（`ARMS4_14_DEPENDENCY_FACTS_20261203.md` 的源码对照表），
那里第 2 臂是 `routed_s_nll`。**本批不跑 `routed_s_nll`**。两套编号不要混用。

## 两个变体

| 变体 | model id | 共同/独有划分 | 供体门控 |
|---|---|---|---|
| **adaptive** | `routed_ru_aux` | `AdaptiveDimensionPartition` 按每个患者/每个视角学权重 | 用（`excess_gate` + 供体 RNA 库） |
| **fixed** | `routed_ru_aux_fixed_decomposition` | 前 `local_common=4` 个坐标恒为共同，其余恒为独有 | **不用**（路由完全不查供体 RNA 库） |

**两者的差就是"自适应解耦"这一个因素。** 具体地：

- 架构不同 → **不能共用 stage-0 checkpoint**（checkpoint 记录 `model_kwargs`，
  架构不符会被 `Shared stage-0 checkpoint differs from this plan` 拒绝）。
  所以每个变体各自生成 plan、各自训练自己的 stage-0。
- 其余全部相同：队列、折划分、训练拟合的 bin 边界、供体预留（8 人）、
  批次调度、patch 采样（固定等间隔 4096 行）、优化器（AdamW lr=5e-4 wd=5e-4）、
  评估代码（`comparison_fold0.evaluate_logits`）。

## 实现要点（本批改了什么）

改动都在 `feature/arm2-fixed-decomposition` 分支的独立 worktree
`/data1/MDeCUR-Surv-ldt-1-arm2fixed`，**没有动 `main`**（`main` 上当时有
多癌五折队列在跑，改 `comparison_fold0.py` 会让它的 plan 源码哈希失配而中断）。

### 1. 分解策略变成 plan 属性

`comparison_fold0.py plan` 新增 `--decomposition {adaptive,fixed}`，写进
`plan['routed_settings']['decomposition']`。`make_plan` 重建时必须带上同一个值，
否则 `Plan no longer matches inputs/source/runtime/sampling settings` 会拒绝运行。

### 2. 臂名与 plan 策略必须一致

`comparison_routed.ARM_DECOMPOSITION` 固定了每个臂的策略。`run_model` 在
**stage-0 检查之前**先校验，所以用错的 plan 跑会得到
`The plan decomposition 'adaptive' does not match the arm 'routed_ru_aux_fixed_decomposition'`
而不是一个含糊的"缺 checkpoint"。

### 3. 架构真的变了

`RoutedBaseline(..., adaptive_partition=False)` 时，`_route` 走固定掩码分支，
`_gates` 直接返回零门控（不查供体库）。checkpoint 里的
`model_kwargs['adaptive_partition']` 分别是 `True`/`False`，可直接核验。

### 4. 汇总绕开五臂要求

`comparison_fold0.py summary` 拒绝单臂（它要五臂齐全才能互比）。
`scripts/summarize_multicancer_arm2.py` 直接读每折的 `report.json`，
按折等权平均，并额外算**配对差** `fixed - adaptive`（只对两个变体都产出的折计算）。

## 新增文件

| 文件 | 作用 |
|---|---|
| `scripts/run_multicancer_fivefold_arm2.sh` | 单折：reference → 每变体 plan → 每变体 stage-0 → 每变体臂 → 汇总 |
| `scripts/summarize_multicancer_arm2.py` | 双变体跨折聚合 + 配对差 |
| `test_comparison_fold0.py` | 两项新契约测试（变体一致性、固定路由不用供体门控） |

## 运行

```bash
export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd /data1/MDeCUR-Surv-ldt-1-arm2fixed

for fold in 0 1 2 3 4; do
  bash scripts/run_multicancer_fivefold_arm2.sh blca "$fold" \
    /data1/decur_runs/MULTICANCER_ARM2_RU_AUX_FIVEFOLD
done
```

`VARIANTS="adaptive"` 或 `VARIANTS="fixed"` 可只跑一个变体。
`EPOCHS=35`（默认 35）。

### 产物

```
/data1/decur_runs/MULTICANCER_ARM2_RU_AUX_FIVEFOLD/
├── blca_fold{0..4}/
│   ├── plan_adaptive.json          # adaptive 变体的 plan
│   ├── plan_fixed.json             # fixed 变体的 plan
│   ├── stage0_adaptive/checkpoint.pt
│   ├── stage0_fixed/checkpoint.pt
│   ├── routed_ru_aux/report.json
│   ├── routed_ru_aux_fixed_decomposition/report.json
│   └── summary.json                # 该折两个变体的读数
├── summary.csv                     # 每变体每折一行
├── summary_curves.csv              # 每变体每折每轮
└── summary.summary.json            # 跨折均值/sd + 配对差
```

## 耗时估计（实测口径）

- 已有 reference 复用（BLCA 5 折的 reference 都在
  `/data1/decur_runs/MULTICANCER_5FOLD_RUNS/blca_fold*/reference`，各约 24 分钟，
  本批**不重跑**）。
- 每折每变体：stage-0（5 轮 R/U warmup + 5 轮 teacher）约 10 分钟，
  臂续训 35 轮约 12 分钟 → 每变体约 22 分钟。
- 每折两变体约 45 分钟 → **5 折约 3.7 小时**（单 worker 串行）。
- GPU 利用率低：瓶颈在 CPU 侧 patch 读取，不在 GPU。

## 口径与限制（写报告时必须照抄）

1. **单癌（BLCA）、五折、每折一个开发验证队列**。折内平均是等权折平均，
   从不把患者合并，所以验证队列大的折不会获得更多权重。
2. **选择口径是 `prespecified_last`**（第 35 轮），不是选轮最优。
   最高 C / 最低 NLL 另列，附该轮的配对指标。
3. **这是开发验证集上的 C-index，不是独立外测**。分辨力是 1/可比对数。
   验证患者反复参与口径判断，不能当独立测试估计。
4. **臂间差 < 0.12 在单折甚至 5 折上都无法判定**（沿用既有交接文档的口径）。
5. **RNA 输入侧泄漏**：RNA 矩阵在上游按整张矩阵 z-score，验证折参与了输入统计。
   这是输入侧转导泄漏，非标签泄漏；两变体共用同一输入，**不影响**两者的配对差。
6. **病理是单一 UNI v1 缓存视图**，不是双视图 D4。`feature_noise` 扰动的是
   **编码后的 UNI patch 特征**，不是图像空间增强，不能当图像增强声称。
7. **两个变体不共享 stage-0**（架构不同）。它们共享队列、划分、bin 边界、
   供体预留、批次调度、patch 采样、优化器和评估代码。
8. **这批不改任何训练实现、损失系数或协议常量**；只新增了一个可声明的变体。
9. 严格确定性：`torch.use_deterministic_algorithms(True, warn_only=False)`、
  TF32 关闭、`PYTHONHASHSEED=0`、`CUBLAS_WORKSPACE_CONFIG=:4096:8`。
  ⚠️ 但历史归档的臂 2 数字（30 轮 C=0.6712）是 **legacy 注意力 + 宽松确定性**
  跑出来的，本批 35 轮 strict 口径的数字**不能与它并列**。

## 与历史数字的关系

| 来源 | 轮数 | 确定性 | 注意力 | 末轮 Harrell C |
|---|---|---|---|---|
| `results/routed_five_arm_curves_fold0_20261130.json`（BLCA fold0） | 30 | 宽松（`warn_only`） | legacy `nn.MultiheadAttention` + BF16 → Flash | 0.6711568938193344 |
| 本批 BLCA fold0 adaptive | 35 | strict | 同一份源码（`ExplicitMultiheadAttention` 只用于 MIIB 臂） | 待跑 |
| 本批 BLCA fold0 fixed | 35 | strict | 同上 | 待跑 |

⚠️ 本批的 routed 臂走的是 `dense_transformer.TokenTransformer`（`nn.TransformerEncoderLayer`），
不是 `ExplicitMultiheadAttention`。`ExplicitMultiheadAttention` 只在
`comparison_miib.py` 的 MIIB 臂里用。所以本批与历史 30 轮数字的差可能来自
**轮数（30→35）**、**确定性口径（宽松→strict）** 和 **初始化/调度**，
**不能只归因于某一个因素**。报告里要如实这么写。

## 本批不做的事

- 不跑 `routed_s_nll`、不跑其他臂、不跑其他癌种。
- 不读 outer test。
- 不改 `main`、不动既有患者产物、不删任何数据树。
- 不宣布"自适应解耦更好/更差"——五折配对差出来之前不下这个结论。
