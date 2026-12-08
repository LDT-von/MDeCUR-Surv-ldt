# 多癌种五折主方法结果（`routed_ru_aux`，35 epoch）

记录时间：2026-12-07（分数首次产出 2026-12-06 13:49）
主方法：`routed_ru_aux`（`ExplicitAdaptiveDenseDecoupling`，2 R/U 编码器 + 8 项 stage-0 辅助损失，自适应划分）
协议：stage-0 预热（5 epoch R/U warmup + 5 epoch teacher）→ 35 epoch 监督续训，选型为**协议预选的末轮**（`prespecified_last`）
源码树：`3530594`（实验分支 `feature/arm2-fixed-decomposition`），队列与监控脚本在 `feature/arm2-remaining-cancers-queue`
执行环境：`/data1/venv_cu128/bin/python`，PyTorch 2.8.0+cu128，RTX 5090，`PYTHONHASHSEED=0`，`CUBLAS_WORKSPACE_CONFIG=:4096:8`，确定性算法 strict

> **第二批（BRCA / COADREAD / LUSC / STAD / UCEC）的结果另见
> [`MULTICANCER_ARM2_RU_AUX_SECOND_BATCH_RESULTS_20261208.md`](MULTICANCER_ARM2_RU_AUX_SECOND_BATCH_RESULTS_20261208.md)。**
> 第二批是重跑，产物齐全，并额外引入了 `routed_ru_nll` 对照臂。两个批次的癌种不重叠。

## 零、产物丢失与分数恢复说明

2026-12-06 17:16 起，`/data1/decur_runs/MULTICANCER_ARM2_RU_AUX_FIVEFOLD/` 下的 25 折**续训产物**（`report.json`、checkpoint、逐折预测 CSV、逐 epoch 曲线）与三份汇总文件被外部删除，同一时间检出源码的 worktree 目录 `/data1/decur_runs/worktree_arm2_3530594` 也被删除，导致当时在跑的队列全线失败（status 127）。

**幸存并已核实的部分**：

| 内容 | 路径 | 状态 |
| --- | --- | --- |
| 30-epoch 参考运行（18 折） | `/data1/decur_runs/MULTICANCER_5FOLD_RUNS/` | 完整 |
| 五折输入（50 折） | `/data1/decur_runs/MULTICANCER_5FOLD_INPUTS/` | 完整 |
| UNI2-h 转换特征（296 GB，10 癌种） | `/data1/decur_runs/UNI2H_FEATURES/` | 完整 |
| UNI2-h 五折输入（50 折） | `/data1/decur_runs/UNI2H_5FOLD_INPUTS/` | 完整 |
| **25 折的分数** | `/data1/decur_runs/arm2_score_monitor.log` | 完整，逐折可读 |

**分数没有丢失**：实时分数监控每 5 分钟写一次快照，日志里保留了全部 25 折的末轮 Harrell C、NLL、逐折峰值与峰值 epoch。本文档第一节的数值即从该日志恢复，逐折值与当时 `summary.csv` 完全一致。

**丢失的只有文件**：逐折 `report.json`、checkpoint、`val_predictions_last.csv`、逐 epoch 曲线与图表 PNG 无法从参考运行重建，需要重跑才能复现。本文档保留的是分数记录，不是产物清单。

## 一、癌种汇总（末轮 Harrell C，协议预选末轮）

| 癌种 | 折数 | Harrell C | 逐折峰值 C | NLL（逐折） |
| --- | --- | --- | --- | --- |
| KIRC | 5 | **0.7786 ± 0.0333** | 0.7897 ± 0.0295 | 1.50 / 1.61 / 1.71 / 1.97 / 2.38 |
| BLCA | 5 | 0.6736 ± 0.0396 | 0.7009 ± 0.0441 | 2.09 / 2.38 / 1.82 / 1.42 / 1.76 |
| LUAD | 5 | 0.5880 ± 0.0805 | 0.6237 ± 0.0737 | 2.23 / 2.37 / 2.38 / 1.95 / 2.79 |
| HNSC | 5 | 0.5394 ± 0.0734 | 0.6075 ± 0.0549 | 3.43 / 3.10 / 3.62 / 3.21 / 3.46 |
| SKCM | 5 | 0.5108 ± 0.0358 | 0.6570 ± 0.0631 | 2.80 / 2.86 / 3.07 / 2.69 / 2.43 |
| 全部 | 25 | 0.6181 ± 0.1119 | — | 2.4408（均值） |

**癌种排序完全不重叠**：KIRC > BLCA > LUAD > HNSC > SKCM。KIRC 与 SKCM 相差 26.8 个 C 点。

## 二、逐折分数

| 癌种 | fold | 末轮 Harrell C | NLL | 逐折峰值 | 峰值 epoch |
| --- | --- | --- | --- | --- | --- |
| KIRC | 0 | 0.797696 | 1.5002 | 0.822894 | 8 |
| KIRC | 1 | 0.798706 | 1.6109 | 0.798706 | 35 |
| KIRC | 2 | 0.808374 | 1.7145 | 0.809179 | 30 |
| KIRC | 3 | 0.730147 | 1.9678 | 0.756618 | 1 |
| KIRC | 4 | 0.757974 | 2.3798 | 0.761101 | 16 |
| BLCA | 0 | 0.674326 | 2.0875 | 0.690174 | 32 |
| BLCA | 1 | 0.615059 | 2.3788 | 0.637902 | 18 |
| BLCA | 2 | 0.669335 | 1.8163 | 0.694155 | 16 |
| BLCA | 3 | 0.683060 | 1.4173 | 0.726776 | 9 |
| BLCA | 4 | 0.725979 | 1.7628 | 0.755338 | 19 |
| LUAD | 0 | 0.689252 | 2.2251 | 0.734424 | 11 |
| LUAD | 1 | 0.514729 | 2.3735 | 0.556589 | 4 |
| LUAD | 2 | 0.505410 | 2.3786 | 0.576507 | 15 |
| LUAD | 3 | 0.647011 | 1.9455 | 0.662359 | 25 |
| LUAD | 4 | 0.583524 | 2.7869 | 0.588863 | 21 |
| HNSC | 0 | 0.621674 | 3.4285 | 0.628164 | 32 |
| HNSC | 1 | 0.455927 | 3.0983 | 0.516109 | 4 |
| HNSC | 2 | 0.499034 | 3.6226 | 0.619446 | 3 |
| HNSC | 3 | 0.611663 | 3.2074 | 0.663353 | 21 |
| HNSC | 4 | 0.508498 | 3.4607 | 0.610469 | 1 |
| SKCM | 0 | 0.549584 | 2.8009 | 0.626041 | 15 |
| SKCM | 1 | 0.508772 | 2.8609 | 0.602339 | 2 |
| SKCM | 2 | 0.455572 | 3.0749 | 0.675452 | 6 |
| SKCM | 3 | 0.506163 | 2.6943 | 0.622021 | 8 |
| SKCM | 4 | 0.534073 | 2.4256 | 0.759113 | 5 |

另有 `IPCW C`、`IBS`、`AUC` 三项，恢复自当时的 `summary.csv`：

| 癌种 | IPCW C | IBS | AUC |
| --- | --- | --- | --- |
| KIRC | 0.7734 | 0.1103 | 0.8570 |
| BLCA | 0.6284 | 0.2185 | 0.6289 |
| LUAD | 0.5888 | 0.2449 | 0.6195 |
| HNSC | 0.5066 | 0.3303 | 0.6590 |
| SKCM | 0.5668 | 0.2892 | 0.6331 |

HNSC fold1 的 `IPCW C` 与 `AUC` 为 `None`：该折验证集最晚随访 210.97 个月，超过训练集最大事件时间 100.57 个月，IPCW 权重在该范围无定义。数据性质，不是代码缺陷。

## 三、末轮与峰值的距离

| 癌种 | 末轮 C | 逐折峰值 C | 差 | 峰值 epoch |
| --- | --- | --- | --- | --- |
| KIRC | 0.7786 | 0.7897 | −1.1 点 | 8 / 35 / 30 / 1 / 16 |
| BLCA | 0.6736 | 0.7009 | −2.7 点 | 32 / 18 / 16 / 9 / 19 |
| LUAD | 0.5880 | 0.6237 | −3.6 点 | 11 / 4 / 15 / 25 / 21 |
| HNSC | 0.5394 | 0.6075 | −6.8 点 | 32 / 4 / 3 / 21 / 1 |
| SKCM | 0.5108 | 0.6570 | −14.6 点 | 15 / 2 / 6 / 8 / 5 |

35 epoch 这个固定预算对不同癌种的合适程度差别很大。SKCM 与 HNSC 的峰值集中在训练早期（多数 ≤ 8），末轮比峰值低 6.8 至 14.6 个 C 点；KIRC 的末轮几乎贴着峰值。**这是协议观察，不是调参结论**：要靠早停取用这些峰值，需要先做嵌套验证，否则就是在开发验证集上挑 epoch，比预选末轮更乐观。

## 四、消融对照

BLCA 上 `routed_ru_aux_fixed_decomposition` 与自适应分解的配对差为 **−0.0485 ± 0.0508**（5 折，负值表示自适应更优），逐折为 −0.1212 / +0.0042 / −0.0048 / −0.0546 / −0.0658。该消融的产物随 25 折一并删除；剩余癌种未跑固定划分消融。

## 五、适用范围与限制

1. 每折数字是**一个开发验证集上的一折 C**，不是独立外测；五折平均也不是泛化估计。
2. 癌种之间的差距只在同一协议、同一输入、同一评估实现下可比。
3. RNA 矩阵在整队列矩阵上做过 z-score，验证折参与了输入统计。这是输入侧的直接传导泄漏，被所有臂共享，不影响同一癌种内的排序。
4. 病理输入是缓存 UNI v1 特征（1024 维）的单视图，不是两种图像变换的双视图。
5. KIRC、HNSC、SKCM 每张切片只缓存 2048 个 patch，而协议预算是 4096，缺口以零填充。
6. 逐折峰值一列是**事后**在验证曲线上读出的最大值，仅作协议背景记录，不是可选的选型方案。

## 六、复跑方式

```bash
git worktree add /data1/decur_runs/worktree_arm2_3530594 feature/arm2-remaining-cancers-queue
cd /data1/decur_runs/worktree_arm2_3530594
bash scripts/run_multicancer_arm2_parallel.sh --workers 1   # 可恢复，跳过已完成的折
python scripts/monitor_arm2_scores.py --watch              # 实时分数
python scripts/plot_arm2_cancer_folds.py --cancer kirc     # 逐折曲线
```

队列在 `scripts/run_multicancer_arm2_parallel.sh`，按 GPU 分配折，每折独立目录、独立计划、独立预热权重。历史脚本 `scripts/run_multicancer_fivefold_arm2.sh` 原先强制 adaptive 与 fixed 两个变体成对出现，本分支改为逐元素校验，因此只跑主方法时不再附带消融。

## 七、本次运行对代码的改动

1. `scripts/run_multicancer_fivefold_arm2.sh`：变体列表由「必须同时含 adaptive 与 fixed」改为逐元素校验，允许只跑主方法。
2. `scripts/run_multicancer_arm2_parallel.sh`（新增）：可恢复队列，按 GPU 分配折，`--workers` 控制并发。
3. `scripts/run_remaining_arm2_queue.sh`（新增）：另一份队列脚本，同样可恢复。
4. `scripts/watch_arm2_queue.sh`（新增）：守护监控，只读，不重复启动队列。
5. `scripts/monitor_arm2_scores.py`（新增）：实时分数监控，运行中的折不计入癌种均值。
6. `scripts/plot_arm2_cancer_folds.py`（新增）：逐折曲线图。
7. `scripts/convert_uni2h_features.py`（新增）：UNI2-h 的 h5 特征转 torch 张量。
8. `scripts/build_uni2h_fivefold_inputs.sh`（新增）：UNI2-h 独立输入根目录与划分。

改动均在分支 `feature/arm2-remaining-cancers-queue`，不触及 `3530594` 的模型与训练代码。
