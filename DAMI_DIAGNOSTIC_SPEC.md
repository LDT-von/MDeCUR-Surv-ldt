# DAMI-Surv 机制诊断：代码实现规范（v1）

## 0. 背景

- 代码仓库：`https://github.com/LDT-von/MDeCUR-Surv-ldt.git`
- 基线提交：`3add857a3a6dc04fdd214859a8ab36be806243cc`
  分支 `research/explicit-adaptive-dense-decoupling`
- 上一轮筛选产物（只读，不得覆盖）：
  `/data1/decur_runs/BLCA_screen_20261214_122610/`
- 新增诊断工作目录（所有新代码与结果）：
  `/data1/dami_diagnose_3add857/`
  - `code/` 新诊断代码
  - `results/` CSV / JSON
  - `figures/` 聚合图表

目标：判断 29 条病理通路是否学到不同信息、局部通路是否提供整图无法解释的
新增信息，并判断问题来自训练轮数、结构、目标还是评价指标本身。

## 1. 硬性约束

1. 只在 `code/` 下新增文件；**不得修改仓库原有任何文件**，也不得修改
   `/data1/Screen_DAMI_3add857` 中的代码。
2. 不重新训练、不更新 DAMI-Surv 网络权重；GPU 只用于前向推理。
3. 所有回归系数、截距、标准化参数**只能由拟合患者（fit，236 人）估计**；
   内部验证患者（inner val，59 人）只使用已固定的参数做变换与评分。
4. 任何正则化超参数只能通过**拟合患者内部**交叉验证选择，不得用 59 名
   内部验证患者反复挑选。
5. 禁止使用原始 fold0 验证集（77 人）和独立测试集。
6. 固定随机种子；同一输入必须可复现。
7. 环境：`/data1/venv_cu128/bin/python`（Python 3.12，torch 2.8.0+cu128），
   `CUDA_VISIBLE_DEVICES=0`（RTX 5090）。探针计算统一用 CPU `float64`。
8. 不得提交患者数据、清单、训练计划、权重到 Git。

## 2. 已核实的现有事实（供实现者参考，无需重新发现）

- 数据目录：`/data1/decur_runs/BLCA_fold0_screen_inputs_3add857/`
  （`manifest.csv`、`survival_reference.csv`、`genes.txt`、`pathways.gmt`，其中
  `pathways.gmt` 是仓库 `resources/reactome_human_roots.gmt` 的副本，映射出 29 条通路）。
- 划分：train 303 / val 77；内部拟合 236、预留 8、内部验证 59（事件 19），
  seed 3，split seed 137，inner fraction 0.2。
- 现有探针：`dami_pathway_metrics.pathway_metrics(fit_dense, val_dense,
  fit_y, val_y, active)`，输入 `[N, 29, 8]` 与 `[N, 29]`。
- 现有 `_ridge` 使用**固定** 惩罚 `.2 * N * I`，且对所有目标共用同一组
  标准化参数（按通路特征维度标准化，而非按目标）。
- 现有 `local_gain = pooled_mse - matched_mse`，其中 `pooled` 是 `[G]` 模型，
  `matched` 是 `[G, D_k]` 模型。
- 检查点：7 个 `state.pt`，全部是训练段末状态
  （`p512_w2_s5`、`p512_w5_s5`、`p512_w10_s5`、`p512_w20_s5`、
  `p1024_w5_s5`、`p2048_w5_s5`、`p512_w5_s20`）。
  第一阶段末的权重**没有**单独保存；`p512_w5_s20` 的 `state.pt` 是第二阶段
  第 20 轮，不能当作第一阶段权重使用。
- 已核实：`p512_w20_s5` 精确回放可复现记录值
  （第二阶段第 5 轮：local=-0.020020、path=+0.141686、C=0.560058、NLL=2.050083）。

## 3. 模块一：`code/diag_metrics.py`

### 3.1 公共接口

```python
def diagnose(fit_dense, val_dense, fit_y, val_y, active, seed=0) -> dict
```

- `fit_dense`、`val_dense`：`Tensor[N, K, D]`（K=29，D=8）。
- `fit_y`、`val_y`：`Tensor[N, K]`，已标准化的 RNA 通路表达汇总目标。
- `active`：`Tensor[K]` bool。
- 返回 dict，键名严格如下（标量均为 Python `float`/`int`）：
  `original_local_gain, residual_local_gain, residual_pathway_gain,
  residual_patient_gain, noise_control_gain, nonlinear_global_mse,
  global_mse, nonlinear_skill, matched_skill, linear_explain,
  residual_variance, residual_effective_rank, low_variance_fraction,
  lam0, lam1, lam2`
  以及逐通路数组（`float64` Tensor，长度 K）：
  `per_pathway_mse0, per_pathway_mse2, per_pathway_linear_explain,
  per_pathway_residual_var`。

### 3.2 记号

对患者 n、通路 k、维度 d：

- `P[n,k,d]` 为病理投影特征。
- 整图特征 `G[n,d] = mean_k P[n,k,d]`（注意：先沿通路维取均值）。
- 局部偏差 `D[n,k,d] = P[n,k,d] - G[n,d]`。
- 目标 `Y[n,k]`。

### 3.3 六个模型（全部只用 fit 拟合，再在 val 上评估 MSE）

| 模型 | 输入特征 | 说明 |
|---|---|---|
| M0 | `G` | 整图线性 |
| M1 | `[G, D_k]` | 整图 + 原始局部偏差 |
| M2 | `[G, R_k]` | 整图 + 整图无法线性解释的残差 |
| M3 | `[G, R_perm]` | 残差按通路维度置换（错配对照） |
| M4 | `[G, noise]` | 与 `R_k` 等维的高斯噪声对照 |
| M5 | `MLP(G)` | 非线性整图对照 |

其中 `R_k` 由 fit 患者估计：

```python
# 对每条通路 k、每个维度 c：
#   D[n,k,c] ~ 1 + G[n,:]    （带截距的岭回归）
#   R[n,k,c] = D[n,k,c] - D_hat[n,k,c]
# 系数、截距、标准化参数仅用 fit 患者；val 患者只做 predict。
```

### 3.4 岭回归规范

- 输入列在 fit 上做 z-score（均值/总体标准差），标准差阈值 `1e-12`：
  低于阈值时令 scale=1 且该列标准差视为 0。**不得**把数值舍入噪声
  重新标准化成“有效信号”。
- 对目标中心化，拟合截距。
- `w = solve(ZᵀZ + λI, Zᵀ(Y-Ȳ))`；矩阵病态时回退 `torch.linalg.lstsq`。
- 正则化网格 `λ ∈ {1e-3, 1e-2, 1e-1, 1, 10}`，用**fit 患者内 5 折 CV**
  （`torch.randperm(..., generator=manual_seed(seed))`）选择，最小化留出折
  平方误差之和。每个模型、每条通路/坐标独立选择。
- 所有计算使用 `float64`；检测非有限值并抛出异常。

### 3.5 增益定义

- `original_local_gain = mean_active(MSE0 - MSE1)`
- `residual_local_gain = mean_active(MSE0 - MSE2)`
- `residual_pathway_gain = mean_active(MSE3 - MSE2)`
  （M3 与 M2 使用同一拟合头与输入分布，仅残差通路错配）
- `residual_patient_gain = mean_active(MSE_shuffled - MSE2)`：
  固定 M2 预测，将 val 目标按患者错位一位后计算 MSE。
- `noise_control_gain = mean_active(MSE0 - MSE4)`
- `nonlinear_global_mse = mean_active(MSE5)`
- `nonlinear_skill = mean_active(1 - MSE5 / MSE_mean)`，
  `MSE_mean` 为用 fit 目标均值预测 val 的 MSE。
- `matched_skill = mean_active(1 - MSE2 / MSE_mean)`
- `linear_explain = mean_over_pathway_and_coord(R²(D_k ~ G))`，仅 fit。
- `residual_variance = mean_k var_val(R_k)`（跨坐标平均）。
- `residual_effective_rank = matrix_rank(R_val)`，丢弃 val 上方差 < 1e-10 的列。
- `low_variance_fraction`：与现有 `attention_metrics` 相同的定义
  （`P` 沿通路维方差 < 1e-4 的比例）。

### 3.6 边界情况

- `K < 2`、`N_fit < 20`、`N_val < 2`、形状不匹配、含 NaN/Inf：抛 `ValueError`。
- `G` 列秩亏：使用 `lstsq`，不得产生 NaN。
- 目标某列在 fit 上方差为 0：该通路不进入 `mean_active`，但仍在逐通路数组
  中给出 `NaN` 并在文档中注明。
- M4 噪声使用独立固定种子（`seed+11`、`seed+13`），不得与残差相关。

### 3.7 验收测试（必须全部通过）

用第 4 节合成数据：

| Case | 期望 |
|---|---|
| A 全相同 | `residual_local_gain ≈ 0`（`|·| < 0.01`），`original_local_gain ≈ 0` |
| B 缩放 | `residual_local_gain ≈ 0`，`residual_pathway_gain ≈ 0` |
| C 线性变换 | `residual_local_gain ≈ 0`，`residual_pathway_gain ≈ 0` |
| D 非线性复制 | 记录原始指标是否出现假阳性；修正指标应接近 0 或明显小于 F |
| E 独立噪声 | 多次重复下 `residual_local_gain` 均值 ≤ 0，假阳性率 < 10% |
| F 真实局部信息 | `residual_local_gain > 0` 且多数种子明显大于 0 |

原始指标在 A/B/C 上的结果作为“数学漏洞”的证据一并输出。
**不得**要求有限样本下所有噪声实验的增益严格小于 0；报告均值、标准差、
假阳性频率即可。

## 4. 模块二：`code/synthetic_controls.py`

- 维度：`K=29, D=8, N_fit=236, N_val=59`；种子至少 `3, 17, 42`。
- `G ~ N(0, I_D)`，`Y ~ N(0, I_K)`（基础随机部分）。
- 构造（`p` 为 `[N, K, D]`，`G[n]` 为 `[D]`）：

```text
A: P_k = G
B: P_k = a_k G，a_k = (0.6 + 0.8·u_k) / mean(a)，u_k ~ U(0,1)
C: P_k = A_k G + b_k，A_k ≈ I + 0.3·N(0,1)，b_k ~ 0.5·N(0,1)，
   然后减去跨通路均值并加回 G，保证 mean_k P_k = G
D: P_k = tanh(G·(1 + u_k))，同样恢复 mean_k P_k = G
E: P_k = G + 0.5·ε_k，ε_k ~ N(0, I_D)，与目标无关
F: P_k = G + L_k，L_k ~ 0.5·N(0, I_D)
   Y_k = 0.5·(G @ W_k) + h_k·L_k + 0.2·N(0,1)
   其中 W_k ~ N(0,I_D)，h_k ~ 0.8·N(0,1)
```

- 对每个 (case, seed)：分别运行现有 `pathway_metrics` 与新的 `diagnose`。
- Case E 额外重复至少 20 次，报告均值、标准差、假阳性频率。
- 输出 `results/synthetic_controls.csv`，列至少包含：
  `case, seed, truth, original_valid, corrected_valid,
  orig_local_gain, orig_pathway_gain, orig_patient_gain, orig_matched_skill,
  original_local_gain, residual_local_gain, residual_pathway_gain,
  residual_patient_gain, noise_control_gain, nonlinear_global_mse,
  linear_explain, residual_variance`。

## 5. 模块三：`code/replay_common.py` + `code/replay_diagnostics.py`

### 5.1 回放要求

对 7 个 `state.pt` 逐一：

1. 用原参数重建输入：`device=cuda:0, patches=<p>, seed=3, split_seed=137,
   inner_fraction=0.2, variant=D`，以及第 2 节的数据目录。
2. `PathwaySurvival.restore(state["net"], device)`，`eval()`。
3. 收集 fit/val 的 `p[:,0]`（`[N,29,8]`）、attention、length、logits、queries、
   保底触发率。
4. 先核对回放与 `curves.csv` 中该段的记录值（C-index、NLL、local_gain、
   pathway_gain、patient_gain、matched_skill），容差 `1e-5`。不一致则报错并
   停止，不得继续用新指标。
5. 再运行 `diagnose` 与逐通路分析。

### 5.2 输出

- `results/original_vs_corrected_metrics.csv`：每行一个检查点，
  包含第 7 节列出的 14 项指标。
- `results/pathway_level_analysis.csv`：每行 (检查点, 通路 k)，
  包含 `mse0, mse2, residual_gain_k = mse0-mse2, linear_explain_k,
  residual_var_k, stable_across_budgets`。
- `results/checkpoint_inventory.csv`：每行一个 `state.pt`，
  包含段名、patch、warmup、stage2 终点、是否有独立权重、可回放的评价终点。
- 逐通路分类：
  - “正局部新增信息”：`residual_gain_k > 0`
  - “基本可由整图解释”：`linear_explain_k > 0.9`
  - “剩余部分主要为噪声”：`residual_var_k` 高且 `residual_gain_k <= 0`
  - “跨预算稳定”：至少在 3 个检查点上符号一致。

## 6. 模块四：`code/attention_diagnostics.py`

对每个可回放检查点与一个**同结构随机初始化**模型（seed 0，不训练）计算：

- 注意力熵与归一化熵（除以 `log(length)`）
- `effective_patch_fraction`（与现有定义一致）
- 29 条通路两两注意力重叠率（现有定义）
- Top 10% patch 集合的 Jaccard 相似度（两两平均）
- 投影前通路特征（`attention @ tokens`）的余弦相似度（两两平均）
- 投影后通路特征（`dense_path(...)`）的余弦相似度（两两平均）
- 投影前/后有效秩（`matrix_rank`，对 `[29, dim]` 按患者平均）
- 29 个可学习查询（`pathway_queries`）两两余弦相似度
- 动态查询相对原始查询的变化：`||queries_k - base_k|| / ||base_k||`
- 同一通路在不同患者间动态查询的差异（患者间标准差）

输出 `results/attention_diagnostics.csv`，每行一个 (检查点/随机模型, 指标)。
另输出 `results/attention_case_evidence.json`，按 A–G 七种可能原因
列出支持/反对证据，无法区分时写 `"indistinguishable"` 并说明原因。

## 7. 模块五：`code/bootstrap_intervals.py`

- **患者级配对 bootstrap**：以患者为单位有放回重采样，
  同一患者的 29 条通路必须一起重采样。
- 至少 2000 次，固定种子。
- 模型与探针参数固定（不重新训练、不重新拟合），只对 val 患者的
  平方误差做重采样平均。
- 对 `original_local_gain, residual_local_gain, residual_pathway_gain,
  residual_patient_gain, matched_skill` 给出 2.5% / 97.5% 分位数。
- 输出 `results/bootstrap_summary.csv`：
  `checkpoint, metric, estimate, lo, hi, n_boot, seed`。
- 文档中注明：这是“模型与探针固定”下的区间，不是重新训练后的泛化置信区间。

## 8. 模块六：`code/make_figures.py`

使用 `matplotlib`（Agg 后端），只展示聚合信息，不展示患者身份：

1. `fig_original_vs_corrected.png`：各检查点原始 vs 修正局部增益。
2. `fig_pathway_residual_heatmap.png`：检查点 × 29 通路剩余信息热力图。
3. `fig_overlap_vs_effective.png`：注意力重叠率 vs 有效 patch 比例。
4. `fig_budget_curves.png`：不同 patch / epoch 预算下的通路诊断指标。
5. `fig_linear_explain.png`：通路特征被整图解释的比例。
6. `fig_synthetic_controls.png`：六类合成数据上原始与修正指标。

## 9. 运行顺序与环境

```bash
set -euo pipefail
export PY=/data1/venv_cu128/bin/python
export CUDA_VISIBLE_DEVICES=0
cd /data1/dami_diagnose_3add857/code

$PY -B synthetic_controls.py --out ../results
$PY -B replay_diagnostics.py --out ../results
$PY -B attention_diagnostics.py --out ../results
$PY -B bootstrap_intervals.py --out ../results
$PY -B make_figures.py --out ../figures
```

`results/environment.txt` 记录 Python、torch、numpy、sksurv 版本、提交号、
GPU 型号与 `nvidia-smi` 摘要。

## 10. 最终交付

- `diagnostic_report.md`（中文）：严格区分
  **已验证事实 / 合理但未验证的假设 / 下一步实验**，
  回答 9 个研究问题，不得把残差解释为统计独立或生物学解耦。
- `original_vs_corrected_metrics.csv`
- `synthetic_controls.csv`
- `pathway_level_analysis.csv`
- `attention_diagnostics.csv`
- `checkpoint_inventory.csv`
- `bootstrap_summary.csv`
- 全部新增代码、运行命令与环境信息。

## 11. 明确不做的事

- 不修改原网络结构、损失权重、默认筛选规则。
- 不启动 A/B/C/D 正式实验。
- 不增加协同模块。
- 不做大规模超参数搜索。
- 发现缺少第一阶段末检查点时，只记录“将来最小补跑方案”，本次不补跑。
