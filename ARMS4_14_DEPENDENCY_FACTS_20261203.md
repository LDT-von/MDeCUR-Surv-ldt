# 臂 4–14 依赖闭包与删库范围（2026-12-03 实测）

> 状态：**调查完成，删库范围待定**（用户选择"跑完再说"）。
> 本文件只记录**只读调查结论**，未删除任何文件、未修改任何源码。

## 1. 臂编号对照（实测自源码，非文档转述）

臂 4–14 的实现分布在三个入口：

| 臂 | 模型 ID | 实现位置 | 来源 ref |
| --- | --- | --- | --- |
| 1 | `routed_ru_nll` | `comparison_routed.py` (`ROUTED_MODELS`) | `main` |
| 2 | `routed_s_nll` | 同上 | `main` |
| 3 | `routed_s_miib` | 同上 | `main` |
| **4** | **`routed_ru_aux`** | 同上 | `main` |
| **5** | **`miib_full_query`** | `comparison_miib.py` (`MIIB_MODEL`) | `main` |
| 6 | `miib_fusion_cls` | `comparison_miib_readout.py` (`NEW_ARMS`) | `main` |
| 7 | `miib_synergy_cls` | 同上 | `main` |
| 8 | `miib_fusion_plus_synergy_cls` | 同上 | `main` |
| 9 | `routed_ru_plus_miib_synergy_cls` | 同上 | `main` |
| 10 | `routed_ru_aux_miib_interaction` | `comparison_ru_miib_runner.py` (`INTERACTION_ARMS`) | **`4e0f3f5`** |
| 11 | `routed_ru_aux_miib_trainable_s` | 同上 | **`4e0f3f5`** |
| 12 | `routed_ru_aux_miib_trainable_s_cut_aux` | 同上 | **`4e0f3f5`** |
| 13 | `routed_ru_aux_miib_trainable_s_no_miib_loss` | 同上 | **`4e0f3f5`** |
| 14 | `routed_ru_aux_miib_trainable_s_additive` | 同上 | **`4e0f3f5`** |

**臂 10–14 的实现只存在于 `4e0f3f5`（`release/blca-fold0-arms6-14-35e`）分支**，
`main` 上没有这 5 个文件：

```
comparison_ru_miib_suite.py        (197 行)  九臂总控
comparison_ru_miib_runner.py       (209 行)  臂 10-14 运行器
comparison_ru_miib_interaction.py  ( 88 行)  跨侧交互适配器
comparison_ru_miib_source.py       ( 56 行)  来源产物校验
comparison_ru_miib_views.py        ( 77 行)  冻结双视图
test_ru_miib_interaction.py        (278 行)  契约测试
```

⚠️ 这 5 个文件必须**从 `4e0f3f5` 取**，不能从 `main` 取。

## 2. 依赖闭包（`scripts/compute_arms4_14_closure.py` 实测）

种子：`comparison_fold0` `comparison_routed` `comparison_miib` `comparison_miib_readout`
`comparison_ru_miib_*`（4 个）`comparison_routed_curves` `comparison_epoch_stats`

**闭包内本地模块 45 个**，即项目大半身：

```
cancer_model            cancer_morphid_model      cancer_parity
cancer_parity_audit     cancer_parity_bag         cancer_pathway
cancer_pathway_stream   cancer_rna                cancer_single_view
cancer_stream           cancer_stream_data        cancer_train
cancer_dense_model      cancer_dense_independent  cancer_dense_tokens
cancer_independent_interaction  cancer_auxiliary   cancer_metrics
comparison_camr         comparison_camr_official  comparison_epoch_stats
comparison_fold0        comparison_miib            comparison_miib_readout
comparison_morphid      comparison_routed          comparison_routed_curves
comparison_ru_miib_interaction  comparison_ru_miib_runner
comparison_ru_miib_source       comparison_ru_miib_suite
comparison_ru_miib_views
dense_routed_baseline   dense_routed_runner       dense_routed_synergy
dense_three_features    dense_three_score         dense_three_training
dense_transformer       dense_adaptive_three_features  dense_adaptive_three_training
dense_cohort_routing    dense_pairing
decur_losses            morphid_probe             parity_checkpoint_controls
```

外部依赖（不在仓库内）：`torch` `numpy` `pandas` `h5py` `sksurv` `matplotlib`
`uni_views`（本仓库子目录）、`../papers/comparators/{CAMR,PIBD,DeReF,DIMAF}`（**仓库外**）

## 3. 为什么闭包这么大：`comparison_fold0` 是五臂总控

`comparison_fold0.py` 顶层 import 了 CAMR 与 MorphID 相关模块：

```25:32:/data1/MDeCUR-Surv-ldt/comparison_fold0.py
from comparison_camr_official import COX_PARTIAL_LIKELIHOOD_VERSION
from cancer_parity_bag import BudgetedPatientBag
from cancer_pathway_stream import (PathwayConfig, pathway_stream_forward, patient_batches,
```

但**关键细节**（`scripts/trace_arms4_14_chains.py` 实测）：

| 模块 | 引入位置 | 臂 4–14 运行时是否执行 |
| --- | --- | --- |
| `comparison_camr_official` | **顶层** import，只取常量 `COX_PARTIAL_LIKELIHOOD_VERSION` | ⚠️ import 会执行，但只定义常量 |
| `comparison_camr` | **函数内延迟 import**（第 515/519 行） | ❌ 不执行 |
| `comparison_morphid` | **函数内延迟 import**（第 500 行） | ❌ 不执行 |
| `comparison_camr` / `comparison_morphid` 源码本体 | `SOURCE_MODULES` 哈希指纹列表（第 92–97 行） | ⚠️ 指纹校验时会被 `importlib.import_module` 加载 |

→ **CAMR / MorphID 在跑臂 4–14 时几乎不被执行**，只是被顶层 import 与源码指纹哈希列表挂着。
→ 删掉它们的**源码**会导致 `comparison_fold0` 顶层 import 失败 ⇒ 整个入口崩 ⇒ 臂 4–14 也跑不了。
→ 删掉它们的**结果产物**无影响。

## 4. 三种删库范围（待用户在训练结束后选定）

| 方案 | 做法 | 后果 |
| --- | --- | --- |
| **A 保守** | 保留 45 模块完整闭包；删臂 1/2/3 专属脚本与结果、删无关 `*.md`、删 `results/` 中臂 4–14 以外产物、删 CAMR/MorphID 结果产物。**保留** `comparison_camr*.py` / `comparison_morphid.py` 源码 | ✅ 代码一行不改 → `implementation_sha256` 全部有效 → 历史 plan 与结果可复现 |
| **B 激进** | 在 A 基础上改 `comparison_fold0`（内联 COX 常量、裁剪 `SOURCE_MODULES`），删除 CAMR/MorphID 源码 | ❌ 源码哈希全变 → 已归档 plan / `suite_plan.json` / `implementation_sha256` 作废 |
| **C 激进+重跑** | 做 B 后重跑臂 4–14，重建 plan 与结果 | ✅ 干净自洽，❌ 需重新训练（时间成本高） |

**无论选哪个方案，删除动作都必须等五折跑完**：
运行中进程 cwd 即本目录，直接读这里的源码文件。

## 5. 当前运行状态（记录于 2026-12-03 08:1x）

| PID | 进程 | 影响 |
| --- | --- | --- |
| 372659 | `train_pathway_parity.py ... blca_fold3/reference` | import `cancer_parity` `cancer_dense_model` `dense_three_features` 等 |
| 337702 | 轮询 25 个 `summary.json` → `scripts/summarize_multicancer_miib.py` | 用本仓库脚本 |
| 368075 | `scripts/monitor_arm6_scores.py --follow` | 用本仓库脚本 |

五折进度：**3 / 25**

### 重要边界

- ❌ **不能删**：`cancer_parity*` `cancer_dense_model` `cancer_pathway*` `dense_three_features`
  `dense_routed_*` `comparison_miib*` `comparison_fold0` `comparison_routed*`
  `decur_losses` `cancer_rna` 等 45 个闭包模块
- ❌ **不能删**：臂 10–14 的 5 个 `comparison_ru_miib_*.py`（只在 `4e0f3f5` 分支）
- ❌ **不能删**：`comparison_camr.py` `comparison_camr_official.py` `comparison_morphid.py`
  `cancer_morphid_model.py` `morphid_probe.py`（除非选方案 B/C）
- ⚠️ **可删**：臂 1/2/3 专属的 `comparison_5fold.py` `comparison_deref.py` `comparison_dimaf.py`
  `comparison_pibd.py` `comparison_outer_test.py` `comparison_merge.py` 等（**须逐个复核是否在闭包内**）
- ✅ **可删**：CAMR/MorphID 的 `results/` 产物、臂 1/2/3 的 `results/` 产物
- ⚠️ `.gitignore` 含 `*.csv` ⇒ `results/` 下的 CSV 本来就**不会入库**（PNG/SVG 会）

## 6. 工具（本轮新增，只读）

| 文件 | 用途 |
| --- | --- |
| `scripts/compute_arms4_14_closure.py` | 算出臂 4–14 的传递依赖闭包 |
| `scripts/trace_arms4_14_chains.py` | 打印每个模块的 import 链（说明"为什么被拖进来"） |

两者都通过 `git show` 读取源码，**不修改工作树**，可安全重复运行。
