# 第 2 臂 · BLCA 五折 · 自适应解耦 vs 固定解耦 —— 结果（2026-12-04）

## 一句话结论（只给数字，不下方向判断）

在 BLCA 五折、35 个监督 epoch、严格确定性口径下，`routed_ru_aux` 的**自适应解耦**变体末轮
Harrell C 均值 **0.6736 ± 0.0396**，**固定解耦**变体末轮 Harrell C 均值 **0.6251 ± 0.0448**，
五折配对差 `fixed − adaptive` = **−0.0485 ± 0.0508**（4/5 折为负）。按既有交接文档的口径，
**臂间差 < 0.12 在单折甚至 5 折上都无法判定**，因此本报告不宣布"自适应解耦更好/更差"。

## 臂编号口径（先行确认）

- 本批第 2 臂 = **`routed_ru_aux`**，取自 `results/all_arms_curves_20261203/all_arms_last_epoch.csv`
  的 `ARM_STYLE` 表（第 2 行 label "2 R/U + 8 aux"）。
- 仓库里另一套编号（`ARMS4_14_DEPENDENCY_FACTS_20261203.md` 的源码对照表）把第 2 臂写成
  `routed_s_nll`。**本批未跑 `routed_s_nll`**，两套编号未混用。

## 两个变体

| 变体 | model id | 共同/独有划分 | 供体门控 |
|---|---|---|---|
| adaptive | `routed_ru_aux` | `AdaptiveDimensionPartition` 按每个患者/每个视角学权重 | 用（`excess_gate` + 供体 RNA 库） |
| fixed | `routed_ru_aux_fixed_decomposition` | 前 `local_common=4` 个坐标恒为共同，其余恒为独有 | 不用（路由完全不查供体 RNA 库） |

两者**架构不同**，因此**不能共用 stage-0 checkpoint**（checkpoint 记录 `model_kwargs`，架构不符会被
`Shared stage-0 checkpoint differs from this plan` 拒绝）。每个变体各自生成 plan、各自训练自己的
stage-0。

## 口径与限制（原文照抄，不可省略）

1. **单癌（BLCA）、五折、每折一个开发验证队列**。折内平均是等权折平均，
   从不把患者合并，所以验证队列大的折不会获得更多权重。
2. **选择口径是 `prespecified_last`**（第 35 轮），不是选轮最优。
   最高 C / 最低 NLL 另列，附该轮的配对指标，平局取最早一轮。
3. **这是开发验证集上的 C-index，不是独立外测**。分辨力是 1/可比对数。
   验证患者反复参与口径判断，不能当独立测试估计。
4. **臂间差 < 0.12 在单折甚至 5 折上都无法判定**。
5. **RNA 输入侧泄漏**：RNA 矩阵在上游按整张矩阵 z-score，验证折参与了输入统计。这是
   输入侧转导泄漏、非标签泄漏；两变体共用同一输入，不影响配对差。
6. **病理是单一 UNI v1 缓存视图**，不是双视图 D4。`feature_noise` 扰动的是
   **编码后的 UNI patch 特征**，不是图像空间增强，不能当图像增强声称。
7. **本批不改任何训练实现、损失系数或协议常量**，只新增了一个可声明的变体。
8. 严格确定性：`use_deterministic_algorithms(True, warn_only=False)`、TF32 关闭、
   `PYTHONHASHSEED=0`、`CUBLAS_WORKSPACE_CONFIG=:4096:8`。
9. **【不要与历史数字并列比较】** 历史归档的臂 2 数字（BLCA fold0、30 轮、C=0.6711568938193344）
   是 legacy 注意力 + 宽松确定性跑出来的。本批是 35 轮 strict。本批 routed 臂走的是
   `dense_transformer.TokenTransformer`（`nn.TransformerEncoderLayer`），不是
   `comparison_miib.py` 里那个 `ExplicitMultiheadAttention`（后者只用于 MIIB 臂）。
   所以两者的差可能来自轮数(30→35)、确定性口径(宽松→strict)和初始化/调度，
   **不能只归因于某一个因素**。
10. **【在配对差出来之前，不要宣布"自适应解耦更好/更差"】**。本报告只给数字和分布。

## 主结果：末轮（prespecified_last，第 35 轮）

| 折 | adaptive C | fixed C | 配对差 (fixed − adaptive) | adaptive NLL | fixed NLL | 配对差 NLL |
|---|---|---|---|---|---|---|
| fold0 | 0.674326 | 0.553090 | **−0.121236** | 2.087477 | 2.459869 | +0.372392 |
| fold1 | 0.615059 | 0.619289 | **+0.004230** | 2.378775 | 2.413993 | +0.035218 |
| fold2 | 0.669335 | 0.664532 | **−0.004804** | 1.816346 | 1.943417 | +0.127071 |
| fold3 | 0.683060 | 0.628415 | **−0.054645** | 1.417345 | 1.774219 | +0.356874 |
| fold4 | 0.725979 | 0.660142 | **−0.065836** | 1.762774 | 1.887020 | +0.124246 |
| **均值 ± sd** | **0.6736 ± 0.0396** | **0.6251 ± 0.0448** | **−0.0485 ± 0.0508** | 1.8925 ± 0.3616 | 2.0957 ± 0.3178 | +0.2032 ± 0.1521 |

sd 是**折间离散度**（等权折平均的 5 个折级值），不是标准误；n=5。

其它末轮指标（`last_validation`）：

| 折 | adaptive IPCW C / IBS | fixed IPCW C / IBS |
|---|---|---|
| fold0 | 0.506557 / 0.201748 | 0.456715 / 0.232712 |
| fold1 | 0.617912 / 0.275884 | 0.608614 / 0.232377 |
| fold2 | 0.672009 / 0.179429 | 0.669688 / 0.260194 |
| fold3 | 0.635649 / 0.270527 | 0.557399 / 0.279944 |
| fold4 | 0.710116 / 0.165140 | 0.656843 / 0.210514 |

可比对数（分辨力 1/可比对数）：fold0=1261、fold1=1181、fold2=1249、fold3=915、fold4=1123。

## 最高 C / 最低 NLL（另列，附该轮的配对指标，平局取最早一轮）

| 折 | adaptive 最高 C（轮） | 该轮 NLL | fixed 最高 C（轮） | 该轮 NLL | 配对差（最高 C） |
|---|---|---|---|---|---|
| fold0 | 0.690174 (32) | 1.917834 | 0.660856 (10) | 0.902155 | −0.029318 |
| fold1 | 0.637936 (18) | 1.382900 | 0.670924 (5) | 0.858442 | +0.032988 |
| fold2 | 0.694241 (16) | 0.973853 | 0.715809 (20) | 1.146700 | +0.021568 |
| fold3 | 0.726838 (9) | 0.703545 | 0.699525 (9) | 0.700229 | −0.027313 |
| fold4 | 0.755335 (19) | 1.205681 | 0.724226 (13) | 0.787509 | −0.031109 |
| **均值 ± sd** | **0.7009 ± 0.0441** | | **0.6942 ± 0.0276** | | **−0.0066 ± 0.0313** |

| 折 | adaptive 最低 NLL（轮） | 该轮 C | fixed 最低 NLL（轮） | 该轮 C | 配对差（最低 NLL） |
|---|---|---|---|---|---|
| fold0 | 0.863005 (4) | 0.579239 | 0.850029 (4) | 0.616482 | −0.012976 |
| fold1 | 0.879795 (2) | 0.554975 | 0.858442 (5) | 0.670924 | −0.021353 |
| fold2 | 0.841810 (5) | 0.686868 | 0.834469 (8) | 0.694241 | −0.007341 |
| fold3 | 0.682694 (8) | 0.699525 | 0.686712 (8) | 0.661231 | +0.004018 |
| fold4 | 0.775000 (10) | 0.698377 | 0.758636 (9) | 0.700226 | −0.016364 |
| **均值 ± sd** | **0.8085 ± 0.0808** | | **0.7976 ± 0.0735** | | **−0.0108 ± 0.0098** |

**最高 C 的轮次极不稳定**（adaptive 在第 9–32 轮之间，fixed 在第 5–20 轮之间），而**最低 NLL 的轮次
集中在前 2–10 轮**。两个指标不同步：验证 C 在训练后期仍在爬升，而 NLL 早段最优后持续退化。这说明
**"最高 C" 与 "最低 NLL" 各自选中的轮不是同一轮**，两者不可互相替代。

## 配对差汇总（`fixed − adaptive`，5 折）

| 指标 | 配对差均值 ± sd | 逐折值 | fixed 更优的折数 |
|---|---|---|---|
| 末轮 Harrell C | **−0.0485 ± 0.0508** | −0.1212, +0.0042, −0.0048, −0.0546, −0.0658 | 4/5 |
| 末轮 NLL | **+0.2032 ± 0.1521** | +0.3724, +0.0352, +0.1271, +0.3569, +0.1242 | 0/5 |
| 最高 C | −0.0066 ± 0.0313 | −0.0293, +0.0330, +0.0216, −0.0273, −0.0311 | 3/5 |
| 最低 NLL | −0.0108 ± 0.0098 | −0.0130, −0.0214, −0.0073, +0.0040, −0.0165 | 4/5 |

**只给数字和分布**：`prespecified_last` 口径下配对差为 −0.0485，远小于 0.12 的判定门槛；
`最高 C` 与 `最低 NLL` 两个口径的配对差分别只有 −0.0066 和 −0.0108，方向与末轮口径并不一致。
按既定口径，本批**不足以判定**自适应解耦与固定解耦的优劣。

## 核验结果（全部通过）

由 `scripts/audit_multicancer_arm2.py` 从产物读取并核对：

| 检查项 | 结果 |
|---|---|
| 每折 `routed_settings['decomposition']` = adaptive / fixed | ✅ 5/5 折 |
| 每折 stage-0 checkpoint `model_kwargs['adaptive_partition']` = True / False | ✅ 5/5 折 |
| 两变体 `training_schedule_sha256` 相同 | ✅ |
| 两变体 `training_sampling_sha256` 相同 | ✅ |
| 两变体 `optimizer_steps` 相同（490） | ✅ |
| 两变体 `train_fit_patients` 相同（295） | ✅ |
| 两变体 `donor_patients` 相同（8） | ✅ |
| 两变体 `protocol` / `settings` / `batch_sizes` 相同 | ✅ |
| 两变体 stage-0 SHA256 **不同**（架构不同，各自 stage-0） | ✅ 5/5 折 |
| `runtime.deterministic_algorithms == 'strict'` | ✅ 10/10 |
| `runtime.tf32 == False` | ✅ 10/10 |
| `runtime.cublas_workspace_config == ':4096:8'` | ✅ 10/10 |
| `epochs_completed == 35` | ✅ 10/10 |
| `selection == 'prespecified_last'` | ✅ 10/10 |
| 验证曲线点数 == 35 | ✅ 10/10 |
| 未评估 outer test（`test_evaluated` 为假） | ✅ 10/10 |

两变体的 `routed_settings` 除 `decomposition` 外**逐字段相同**（脚本已断言）。

## 运行配置

- 协议：`blca_fold{0..4}_full_dense_patientwise_v3`
- 训练目标：`patientwise NLL + 8 auxiliary losses`；loss 版本 `patientwise_clamped_discrete_v1`
- R/U warmup 5 轮 + teacher 5 轮（stage-0），续训 35 轮
- `patient_batch_size=20`、`num_patches=4096`、`patch_chunk_size=4096`、`n_bins=4`
- AdamW，`lr=5e-4`、`weight_decay=5e-4`、`seed=3`、`init_seed=3`
- 供体预留 8 人；训练患者 295 人；`optimizer_steps=490`
- 端点 DSS，单位 months
- 硬件：RTX 5090（sm_120），`/data1/venv_cu128/bin/python`（torch 2.8.0+cu128）
- 参考 run（30 轮 parity）复用自 `/data1/decur_runs/MULTICANCER_5FOLD_RUNS/blca_fold*/reference`，**未重跑**

### 并行说明（只影响耗时，不影响口径）

实测瓶颈在 **CPU 侧串行 Python**（单进程 CPU 93.8% 单核、GPU 17%、读盘 0 MiB/s，数据已在 page cache），
不是 GPU 算力也不是磁盘带宽。因此把 5 折拆到 2 张卡并行（`scripts/run_multicancer_arm2_parallel.sh`），
5 个训练进程同时在跑，耗时从按协议文档估计的 3.7 h 变成实测约 6.5 h（文档估计偏低）。
**plan 不记录 device，各折之间无任何共享状态**，逐折产物与指纹核验全部通过，说明并行未改变任何数值口径。

## 产物

```
/data1/decur_runs/MULTICANCER_ARM2_RU_AUX_FIVEFOLD/
├── blca_fold{0..4}/
│   ├── plan_adaptive.json / plan_fixed.json
│   ├── stage0_adaptive/checkpoint.pt / stage0_fixed/checkpoint.pt
│   ├── routed_ru_aux/report.json
│   ├── routed_ru_aux_fixed_decomposition/report.json
│   └── summary.json
├── summary.csv            # 每变体每折一行
├── summary_curves.csv     # 每变体每折每轮
└── summary.summary.json   # 跨折均值/sd + 配对差
```

- 报告：`ARM2_RU_AUX_FIVEFOLD_RESULTS_20261204.md`
- 回执：`results/arm2_ru_aux_fivefold_20261204.json`
- 核验脚本：`scripts/audit_multicancer_arm2.py`
- 并行调度脚本：`scripts/run_multicancer_arm2_parallel.sh`

## 本批不做的事

- 不跑 `routed_s_nll`、不跑其他臂、不跑其他癌种。
- 不读 outer test。
- 不改 `main`、不动既有患者产物、不删任何数据树。
- 不宣布"自适应解耦更好/更差"。
