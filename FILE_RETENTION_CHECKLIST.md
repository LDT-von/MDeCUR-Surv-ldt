# DAMI-Surv 项目文件保留清单

项目主方法是 **DAMI-Surv**，代码类为 `DAMISurv`，历史运行编号为 `routed_ru_aux`。`routed_stage0` 是同一模型的预热阶段。五折实验中的 `routed_ru_aux_fixed_decomposition` 是固定划分消融。请保留主方法的独立运行能力，以及已出分实验的复现材料。

## 一、当前精简版源码

在**已经切换到精简版**的工作区，保留下列文件。根目录的 `AGENTS.md`、`START_HERE.md`、`PROJECT_HANDOFF.md` 和本清单一并保留。下列路径相对于本仓库根目录。

| 用途 | 保留文件 |
| --- | --- |
| 计划、训练和验证 | `comparison_fold0.py`、`comparison_routed.py` |
| 模型、划分机制和回放 | `dense_routed_baseline.py`、`dense_routed_layers.py`、`dense_routed_runner.py` |
| 病理与 RNA 输入 | `cancer_parity_bag.py`、`cancer_pathway.py`、`cancer_rna.py`、`cancer_single_view.py`、`cancer_stream_data.py`、`uni_views/__init__.py`、`uni_views/core.py` |
| 生存损失和指标 | `cancer_parity.py`、`cancer_metrics.py`、`cancer_parity_audit.py` |
| 输入清单工具与通路资源 | `scripts/build_parity_manifest.py`、`resources/reactome_human_roots.gmt`、`resources/reactome_human_roots.json` |
| 说明与 Git 配置 | `README.md`、`ROUTED_FOLD0_RUNBOOK.md`、`AGENTS.md`、`.gitignore`、`.gitattributes` |
| 本地测试 | `test_cancer_metrics.py`、`test_cancer_parity_audit.py`、`test_cancer_parity_bag.py`、`test_cancer_parity.py`、`test_comparison_fold0.py`、`test_dense_routed_baseline.py`、`test_discrete_nll_patientwise.py` |

服务器唯一的日常源码目录为 `/data1/MDeCUR-Surv-ldt-1`。在这个仓库本体检出 `research/explicit-adaptive-dense-decoupling`，共享 Git 对象、分支及配置继续保存在原有 `.git` 中。

本地的 `tmp/blca_routed_local_20261130/` 包含既有输入及历史试验。随本地存档一起保留。架构图保留 `architecture_zh.svg`、`architecture_zh.pdf`、`architecture_zh.png`，分别用于修改、排版和预览。

## 二、五折实验源码和结果

在同一仓库的 Git 历史中保留实验分支 `feature/arm2-fixed-decomposition` 和完整的 `3530594` 源码树，其 Git 文件树与原报告版本 `db05d1e` 相同。`/data1/MDeCUR-Surv-ldt-1-arm2fixed` 是历史运行路径，旧并行脚本写死了这个路径。以后需要复跑时，按需临时检出 `3530594`，从实际检出目录调用 `scripts/run_multicancer_fivefold_arm2.sh`，按原协议为新的运行目录生成计划。

- **复现已报告的 BLCA 五折和固定解耦消融**。使用 `feature/arm2-fixed-decomposition` 的 `3530594` 源码树。当前 `comparison_fold0.py run` 支持预热 `routed_stage0` 和主方法 `DAMI-Surv`，兼容旧入口 `routed_ru_aux`。底层仍能用 `adaptive_partition=False` 将前 `local_common` 个坐标划为共有。历史 `routed_ru_aux_fixed_decomposition` 的计划和训练入口在实验分支，两种设置各用自己的计划和预热检查点。
- **复跑阻断 token 间信息交换的旧对照**。使用包含 `TokenTransformer(contextual=False)` 和对应消融脚本的历史源码树。`3530594` 保留了 `dense_transformer.py` 和 `scripts/check_dense_transformer_ablation.py`，后者提供合成对照。精简版的 Transformer 固定采用历史主方法的上下文注意力路径。

两版自适应模型已在同一 CPU 环境使用旧版权重进行 8 组合成对照，覆盖特征扰动和缓存图像视图。该对照只支持**同权重、同输入下的单批次前向与反传一致**，不构成端到端复现的证明。精简版能否重现原分数，需以相同的五折划分和训练协议端到端重跑后确认。精简版的新实验使用自身源码重新生成计划。已有 BLCA 五折成绩（`0.7009 ± 0.0441` 逐折峰值、`0.6736 ± 0.0396` 末轮）归属实验分支的原始运行记录。

- 报告 `ARM2_RU_AUX_FIVEFOLD_RESULTS_20261204.md`。
- 回执 `results/arm2_ru_aux_fivefold_20261204.json`。
- 曲线 `results/arm2_ru_aux_fivefold_curves_20261204/`，共 7 张 PNG。
- 原始运行与汇总脚本 `scripts/run_multicancer_fivefold_arm2.sh`、`scripts/run_multicancer_arm2_parallel.sh`、`scripts/summarize_multicancer_arm2.py`。
- 核验与制图脚本 `scripts/audit_multicancer_arm2.py`、`scripts/build_arm2_fivefold_receipt.py`、`scripts/plot_arm2_fivefold_curves.py`、`scripts/plot_arm2_fivefold_mean_curve.py`。

请保留服务器目录 `/data1/decur_runs/MULTICANCER_ARM2_RU_AUX_FIVEFOLD/`。五折采用各自的输入和计划，两种设置各用自己的预热权重。

- 每折保留 `plan_adaptive.json` 和 `plan_fixed.json`，以及两个 `stage0_*/checkpoint.pt` 和同目录的训练记录。
- 每折保留 `routed_ru_aux/` 和 `routed_ru_aux_fixed_decomposition/` 里的 `report.json`、`checkpoint_last.pt`、`val_predictions_last.csv`，以及该折的 `summary.json`、GMT 副本和现存训练日志。
- 汇总保留 `summary.csv`、`summary_curves.csv` 和 `summary.summary.json`。五折两种设置合计应能找到 10 份续训报告。末轮和逐折最高分都是 BLCA 开发验证结果。

## 三、服务器输入与运行环境

以下路径来自五折脚本和报告。服务器复核时以实际计划记录为准，包含环境变量覆盖后的真实路径。

| 内容 | 保留范围 |
| --- | --- |
| 五折患者清单、标签与基因顺序 | `/data1/decur_runs/MULTICANCER_5FOLD_INPUTS/blca_fold{0..4}/` 下的 `manifest.csv`、`survival_reference.csv`、`genes.txt` 及现存划分生成记录 |
| WSI 与 RNA | 各折 `manifest.csv` 引用的 UNI v1 病理特征和对应 RNA 向量。保留源文件和可解析的路径，患者数据留在授权的服务器存储 |
| 通路配置 | 实际使用的 GMT，脚本默认 `/data1/decur_runs/PARITY_DCT_FOLD0/combine_signatures.gmt`，各折输出中的 GMT 副本一并保留 |
| 原实验的参考运行 | `/data1/decur_runs/MULTICANCER_5FOLD_RUNS/blca_fold{0..4}/reference/`，至少保留计划引用的 `report.json`、`checkpoint.pt` 和相关配置 |
| 环境与日志 | 记录实际 Python 路径、Python、PyTorch、CUDA 及关键依赖版本，保留确定性设置和实际运行命令。原实验使用 `/data1/venv_cu128/bin/python` 与 `/data1/decur_runs/arm2_logs/` |

## 四、服务器整理与验收

1. 在 `/data1/MDeCUR-Surv-ldt-1` 查看 `git worktree list`，核对主目录和两个旧链接工作树干净且无任务使用。先将旧 `-research` 工作树切到同一提交的分离 HEAD，释放研究分支，再在主目录切到 `research/explicit-adaptive-dense-decoupling` 并快进到远端发布版本。
2. 对计划、检查点和结果登记路径、大小与 SHA-256。确认两种设置各有 5 份续训报告和对应预热权重，三份汇总和 7 张曲线齐全。缺项按路径列出，保留已有产物。
3. 主目录验收通过后，对没有未提交、未跟踪或忽略文件的旧 `-research` 和 `-arm2fixed` 链接工作树执行普通的 `git worktree remove`，保留两条分支及共享 `.git`。归档核验时可用固定提交 `3530594` 直接检查 Git 树中的历史源码。
4. 精简版就绪后检查 `python -B comparison_fold0.py run --help`，应显示预热 `routed_stage0`、主方法 `DAMI-Surv` 和兼容入口 `routed_ru_aux`。需要复跑时，在目标环境按运行说明重新生成计划。原五折计划随历史结果归档。
5. 回传实际保留和归档的路径、分支 SHA、五折产物件数与缺项。整理阶段以文件登记和本地检查为主。

## 五、解耦效果诊断（2026-12-05，基于 BLCA fold0 归档 checkpoint）

本节记录在归档 adaptive checkpoint 上做的只读诊断。**不启动训练，不改动 checkpoint 与归档产物。** 结论是：**解耦质量尚未确定。** 目前只支持「划分确实随患者变化」，不支持「共享信号被有效分离」。

### 5.1 回放一致性

用当前分支 `d3f7490` 的实现回放归档 checkpoint
`/data1/decur_runs/MULTICANCER_ARM2_RU_AUX_FIVEFOLD/blca_fold0/routed_ru_aux/checkpoint_last.pt`：

- 验证集 Harrell C = `0.6743264659270999`，与归档 `summary.summary.json` 的 fold0 adaptive 值完全一致。
- 门控 margin 离线重算的最大绝对误差 = `0.0`；密集掩码离线重算与模型自身掩码在 202,664 个单元上 **0 个不一致**。

因此下列诊断是在与归档等价的实现上测得的。

### 5.2 共同划分确实随患者变化

| 口径 | 自适应 `routed_ru_aux` | 固定 `routed_ru_aux_fixed_decomposition` |
| --- | --- | --- |
| 验证集每患者共同坐标数 | 0×50、3×2、4×1、5×7、6×7、7×10 | 4×77 |
| 验证集共同坐标占比（全局尺度） | 0.255 | 0.500 |
| 与固定掩码完全相同的患者 | **0 / 77** | 77 / 77 |
| 供体门控非零比例 | 0.416 | 0（固定分支不查供体库） |

训练集上同样为 0 / 303。全局尺度门控为零的患者：验证集 45 / 77（其中 5 人门控为正但无坐标入选，故 50 人全私有），训练集 153 / 303。

### 5.3 密集尺度的 89.8% 单元因门控为零被排除

验证集 77 患者 × 329 通路 × 8 坐标 = 202,664 单元：

| 步骤 | 丢失单元 | 占全部单元 |
| --- | --- | --- |
| 第 1 步：门控为零 | **182,040** | **89.8%** |
| 第 2 步：门控为正但坐标未入选 | 12,965 | 6.4% |
| 其中被「最低分坐标必私有」规则排除 | 2,578 | 1.3% |
| 其中 `score ≤ 0` 未过零 | 10,387 | 5.1% |
| 最终共同单元 | 5,081 | **2.51%** |

训练集口径同构：90.5% 卡在第 1 步，共同占比 2.0%。

**主因在第 1 步。** 22755 个（患者×通路）组中只有 2578 个（10.2%）门控为正。margin 分布显示 89.8% 的组本人配对**根本没胜过最强供体**（不是胜得不够多）；正 margin 的中位数仅 0.0269、均值 0.0478、最大 0.517。

**调低门控常数 `0.05` 不会改变这些单元的状态。** 从缓存 margin 离线扫描（无需重训）：

| `0.05` → | 门控为正比例 | 共同单元 | 共同占比 | 每个正门控组的共同坐标数 |
| --- | --- | --- | --- | --- |
| 0.005 | 10.18%（不变） | 12,950 | 6.39% | 5.02 |
| 0.02 | 10.18% | 7,875 | 3.89% | 3.05 |
| **0.05（现值）** | **10.18%** | **5,081** | **2.51%** | **1.97** |
| 0.2 | 10.18% | 1,875 | 0.93% | 0.73 |

`0.05` 只缩放正门控的幅度、不改变正负号，因此只能在 2.51% 与 6.39% 之间移动，**天花板就是那 10.18% 的正门控组**。

### 5.4 共同划分未能在另一批患者上指向更强的跨模态相关

按患者整块交叉拆分（77 人分为 38 / 39 两组，seed=3），一组估共同占比、另一组估跨患者 WSI–RNA 相关，再交换。bootstrap 按患者整块重采样（2000 次）；置换固定第一组估出的共同占比，在第二组按患者打乱整套 RNA，保留患者内所有通路（2000 次）。**预设方向为正相关，反方向作复核。**

| 尺度 | 交叉拟合 rho（split 1 / split 2） | bootstrap 95% CI | 置换 p（正方向，预设） | 置换 p（负方向，复核） |
| --- | --- | --- | --- | --- |
| 全局（仅 8 个坐标，探索性） | −0.143 / +0.667 | [−0.429, +0.905] | 0.633 | 0.387 |
| 密集（每坐标聚合 329 通路） | −0.333 / −0.119 | [−0.786, +0.452] | 0.754 | 0.270 |

**两个尺度、两种拆分的方向都不一致，且都远未达到显著。** 全局尺度只有 8 个坐标，其 rho 只能作探索性读数。

不可估的情形已记录：全局尺度 8 个坐标全部可估；密集尺度每坐标聚合 329 通路后同样 8 个坐标可估，但每次划分只剩 38 / 39 名患者，任一坐标的跨患者相关都由这一半样本估出。

### 5.5 门控对照：真实配对与错配配对难以区分

在同一供体库（8 名训练预留供体）与同一打分规则下，把患者本人的 RNA 行换成队列中另一名患者的 RNA 行，其余全部不变。

**密集尺度**（25333 个患者×通路组）：

| 口径 | 门控胜出比例 | margin 均值 | 排名均值 | 排名第 1 比例 | 原始分数为正比例 |
| --- | --- | --- | --- | --- | --- |
| 真实配对 | 0.10176 | 0.004862 | 5.037 | 0.10176 | 0.2728 |
| 错配配对 | 0.10180 | 0.004690 | 5.080 | 0.10184 | 0.2731 |
| 配对差（真实 − 错配） | — | +0.000172 | — | — | +0.00179 |

逐组配对：真实更好的组 2331、真实更差 2338、持平 20664（真实更好的比例 0.0920）。排名分布在 1–9 上几乎完全一致。

**全局尺度**（77 名患者）：真实门控胜出 0.4286、错配 0.4156；margin 均值 +0.0093；真实更好的比例 0.3636、真实更差 0.3117、持平 0.3247。患者本人的 RNA 在同一病理编码下、在 77 名验证患者中的平均排名为 **38.1 / 77**（最佳比例 0.0130，等于随机水平 1/77）。

**判断：更接近「两种配对的排名本身就接近」。** 真实配对并没有普遍排得更高、只是经常输给最强供体；真实与错配的配对优势分布和排名分布基本重合。这说明**配对打分本身携带的配对信息很少**，而不是门控判据过严。

### 5.6 辅助项的可估支持

用训练时双视图结构（view_seed=3040）实测 `_supported_correlation` 的计数器：

| 项 | loss 均值 | eligible_groups | used_cells | 每组可用单元 | insufficient_cells | low_variance_cells |
| --- | --- | --- | --- | --- | --- | --- |
| `common`（密集） | 4.366 | 304 / 308 | 7,018 | 23.1 | **12,316** | 378 |
| `unique`（密集） | 0.057 | 308 / 308 | 19,264 | 62.5 | 0 | 448 |
| `path_within` | 0.094 | 77 / 77 | 4,928 | 64.0 | 0 | 0 |
| `rna_within` | 0.094 | 77 / 77 | 4,928 | 64.0 | 0 | 0 |

共同项有 12316 个 `insufficient_cells`，可用单元只有 eligible 单元的约三分之一；私有项没有这个问题。

### 5.7 限制与表述

- 本节全部结论基于**单一癌种（BLCA）单折 fold0 的开发验证集（77 名患者）**，不是独立外测，也不是五折汇总。
- **辅助项损失值之和约为 NLL 的 1.74 倍，这是损失值之比，不代表梯度贡献比例。** 辅助项在训练中反向上升，也可能伴随可估通路与坐标对数量的变化，不能仅凭曲线归因于掩码漂移。
- 5.4 的两个尺度都没有通过检验，因此**保留「解耦质量尚未确定」的表述**；不得据此宣布自适应解耦更好或更差。
- 5.5 的结论只针对归档 checkpoint 的当前权重，不构成对配对机制在其他折、其他癌种或其他权重下的判断。

### 5.8 下一次已授权训练时需要记录

在固定验证患者与固定参考输入上记录：全局与密集的共同占比、正门控比例、`used_cells`、`eligible_groups`；以及相邻 checkpoint 的**掩码翻转率**，用于区分「占比变化」与「成员变化」——相同的占比可以对应完全不同的掩码。现有五折 epoch history 只写了 NLL 与八项辅助损失，未记录这些量。

