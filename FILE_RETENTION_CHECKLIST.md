# 自适应稠密解耦项目文件保留清单

项目主方法是**显式自适应稠密解耦自监督网络**，代码类为 `ExplicitAdaptiveDenseDecoupling`，运行编号为 `routed_ru_aux`。`routed_stage0` 是同一模型的预热阶段。五折实验中的 `routed_ru_aux_fixed_decomposition` 是固定划分消融。请保留主方法的独立运行能力，以及已出分实验的复现材料。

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

- **复现已报告的 BLCA 五折和固定解耦消融**。使用 `feature/arm2-fixed-decomposition` 的 `3530594` 源码树。精简版的 `comparison_fold0.py run` 只提供 `routed_stage0` 和 `routed_ru_aux`。底层仍能用 `adaptive_partition=False` 将前 `local_common` 个坐标划为共有。历史 `routed_ru_aux_fixed_decomposition` 的计划和训练入口在实验分支，两种设置各用自己的计划和预热检查点。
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
4. 精简版就绪后检查 `python -B comparison_fold0.py run --help`，运行编号应为 `routed_stage0` 和 `routed_ru_aux`。需要复跑时，在目标环境按运行说明重新生成计划。原五折计划随历史结果归档。
5. 回传实际保留和归档的路径、分支 SHA、五折产物件数与缺项。整理阶段以文件登记和本地检查为主。
