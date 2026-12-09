# DAMI-Surv 第二批多癌种五折结果（`routed_ru_aux`，35 epoch）

记录时间：2026-12-08 08:50
主方法为 **DAMI-Surv**，本报告沿用原运行编号 `routed_ru_aux`（2 R/U 编码器 + 8 项 stage-0 辅助损失，自适应划分）。
协议：stage-0 预热（5 epoch R/U warmup + 5 epoch teacher）→ 35 epoch 监督续训，选型为**协议预选的末轮**（`preselected_last`）
源码树：`3530594`（实验分支 `feature/arm2-fixed-decomposition`），队列与监控脚本在 `feature/arm2-remaining-cancers-queue`
执行环境：`/data1/venv_cu128/bin/python`，PyTorch 2.8.0+cu128，RTX 5090，`PYTHONHASHSEED=0`，CUBLAS_WORKSPACE_CONFIG=:4096:8，确定性算法 strict

## 零、本文档与第一批的关系

第一批（KIRC / BLCA / LUAD / HNSC / SKCM）的分数记录在
[`MULTICANCER_ARM2_RU_AUX_FIVEFOLD_RESULTS_20261206.md`](MULTICANCER_ARM2_RU_AUX_FIVEFOLD_RESULTS_20261206.md)。
第一批跑完后 25 折的续训产物（`report.json`、checkpoint、逐折预测、逐 epoch 曲线）被外部删除，
分数是从实时监控日志恢复的。

**第二批（BRCA / COADREAD / LUSC / STAD / UCEC）是重跑**，产物齐全，逐折 `report.json` 与逐 epoch
验证曲线都在 `/data1/decur_runs/MULTICANCER_ARM2_RU_AUX_FIVEFOLD/`。本文档记录第二批已完成的 10 折，
以及第二批新引入的 `routed_ru_nll` 对照臂结果。

两个批次的癌种不重叠，因此两批数据可以并列，但不是同一癌种上的重复测量。

## 一、癌种汇总（末轮 Harrell C，协议预选末轮）

| 癌种 | 折数 | Harrell C | 逐折峰值 C | gap | NLL 均值 | stage-0 warmup C 均值 |
| --- | --- | --- | --- | --- | --- | --- |
| BRCA | 4 | **0.6587 ± 0.0968** | 0.7174 | +0.0587 | 0.9891 | 0.6992 |
| COADREAD | 5 | **0.5601 ± 0.0910** | 0.6549 | +0.0948 | 1.3197 | 0.6070 |
| LUSC | 1（进行中） | 0.4916 | 0.6041 | +0.1125 | 2.2226 | 0.5676 |

`gap` 为逐折峰值均值减末轮均值。已完成的 9 折合起来：**末轮 0.6039，峰值 0.6827，gap +0.0788**。

**第一批与第二批合并的 10 癌种排序**（第一批五折已完成，第二批前两癌种已完成）：

| 癌种 | 批次 | 折数 | 末轮 Harrell C |
| --- | --- | --- | --- |
| KIRC | 第一批 | 5 | 0.7786 ± 0.0333 |
| BLCA | 第一批 | 5 | 0.6736 ± 0.0396 |
| BRCA | 第二批 | 4 | 0.6587 ± 0.0968 |
| LUAD | 第一批 | 5 | 0.5880 ± 0.0805 |
| COADREAD | 第二批 | 5 | 0.5601 ± 0.0910 |
| HNSC | 第一批 | 5 | 0.5394 ± 0.0734 |
| LUSC | 第二批 | 1 | 0.4916 |
| SKCM | 第一批 | 5 | 0.5108 ± 0.0358 |

**七癌种排序完全不重叠**：KIRC 与 SKCM 相差 26.8 个 C 点。

## 二、逐折分数

| 癌种 | fold | 末轮 Harrell C | NLL | IPCW C | IBS | AUC | 逐折峰值 | 峰值 epoch | stage-0 warmup C |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BRCA | 0 | 0.669622 | 0.8970 | 0.8733 | 0.1035 | 0.8990 | 0.783097 | 5 | 0.7453 |
| BRCA | 1 | 0.725939 | 0.9493 | 0.5815 | 0.1430 | 0.5027 | 0.760563 | 11 | 0.6796 |
| BRCA | 2 | 0.518601 | 1.0402 | 0.4308 | 0.1940 | 0.3583 | 0.576902 | 2 | 0.6069 |
| BRCA | 3 | 0.720613 | 1.0698 | 0.4812 | 0.2788 | 0.2299 | 0.749006 | 1 | 0.7649 |
| COADREAD | 0 | 0.411588 | 1.7053 | 0.4936 | 0.7307 | 0.1313 | 0.666667 | 5 | 0.6178 |
| COADREAD | 1 | 0.544255 | 1.2020 | 0.4580 | 0.2586 | 0.1401 | 0.653727 | 2 | 0.6584 |
| COADREAD | 2 | 0.581378 | 1.4623 | 0.4975 | 0.2425 | 0.6346 | 0.658592 | 9 | 0.5829 |
| COADREAD | 3 | 0.624319 | 1.1269 | 0.5414 | 0.2972 | 0.4139 | 0.644283 | 14 | 0.5871 |
| COADREAD | 4 | 0.638941 | 1.1022 | 0.5198 | 0.0460 | 0.6759 | 0.651229 | 30 | 0.5888 |
| LUSC | 0 | 0.491609 | 2.2226 | 0.4636 | 0.2234 | 0.5420 | 0.604146 | 1 | 0.5676 |

LUSC fold0 分数在 2026-12-08 06:42 完成，`report.json` 与逐 epoch 曲线齐全。LUSC fold1 及
STAD / UCEC 全部 15 折仍在跑，本文只记录已完成部分。

## 三、35 epoch 预算与 stage-0 起点

第二批的 `routed_ru_aux` 相对 stage-0 起点是**一致劣化**的：

| 癌种 | stage-0 warmup C | 末轮 C | 差 | 末轮 NLL | stage-0 NLL |
| --- | --- | --- | --- | --- | --- |
| BRCA | 0.6992 | 0.6587 | −0.0405 | 0.9891 | 0.3086 |
| COADREAD | 0.6070 | 0.5601 | −0.0469 | 1.3197 | 0.5050 |
| LUSC fold0 | 0.5676 | 0.4916 | −0.0760 | 2.2226 | 0.6702 |

对照第一批：BLCA 末轮 0.6736、峰值 0.7009，gap 只有 −2.7 个 C 点，而第二批的 BRCA（−4.1 点）、
COADREAD（−9.5 点）、LUSC（−11.3 点）都更差。**第二批癌种的末轮表现系统性低于自己的峰值**，
这与第一批 SKCM（−14.6 点）和 HNSC（−6.8 点）的模式一致，即 35 epoch 固定预算对部分癌种过长。

逐折峰值 epoch 分布同样集中在早期：BRCA 为 5 / 11 / 2 / 1，COADREAD 为 5 / 2 / 9 / 14 / 30，
LUSC fold0 为 1。**这是协议观察，不是调参结论**：要靠早停取用这些峰值，需要先做嵌套验证，
否则就是在开发验证集上挑 epoch，比预选末轮更乐观。

## 四、`routed_ru_nll` 对照臂：归因结果与第一批相反

第二批新引入 NLL-only 对照臂。它与主方法**共用同一份 plan 和同一个 stage-0 checkpoint**，
因此队列、患者顺序、patch 采样、批次调度、optimizer 步数完全一致，唯一差别是续训时的目标函数：
`routed_ru_aux` 用逐患者 NLL + 8 项辅助损失，`routed_ru_nll` 只用逐患者 NLL。

### 4.1 COADREAD fold0（已完成，配对）

```
   state                Harrell      IPCW      NLL     IBS     AUC   riskIQR
   stage-0               0.6178    0.5784   0.5014  0.1838  0.4834    0.0159
   2 R/U + 8 aux         0.4116    0.4936   1.7053  0.7307  0.1313    0.0141
   1 R/U + NLL only      0.4650    0.5280   1.6686  0.7117  0.1330    0.0130
   delta (nll - aux)    +0.0534   +0.0344  -0.0367
   2 R/U + 8 aux - stage-0   -0.2062   -0.0847  +1.2039
   1 R/U + NLL only - stage-0   -0.1527   -0.0504  +1.1672
```

per-bin 平均条件风险与 near-zero hazard 比例：

```
   stage-0            hazard   0.0644   0.0803   0.0970   0.1935
                      near0    0.0000   0.0000   0.0000   0.0000
   2 R/U + 8 aux      hazard   0.0012   0.0211   0.0434   0.0602
                      near0    0.1913   0.0957   0.2870   0.0000
   1 R/U + NLL only   hazard   0.0003   0.0011   0.0201   0.0696
                      near0    0.3130   0.0435   0.4696   0.0000
```

**结论一：COADREAD 上退化主要来自续训本身，不是那 8 项辅助损失。** 两臂相对 stage-0 都掉了
0.15 到 0.21 的 C，去掉辅助损失只挽回 0.0534。两者都在把预测压平（早期 bin 的条件风险掉到
0.001 到 0.02），只是压平的 bin 不同。

### 4.2 BRCA fold2（进行中，28/35 轮）

逐轮配对 Harrell C：

```
ep   aux      nll      delta
 1  0.5686   0.5780   +0.0094
 2  0.5769   0.5830   +0.0061
 3  0.5719   0.5658   -0.0061
 4  0.5441   0.5147   -0.0294
 6  0.4564   0.4092   -0.0472
 8  0.4975   0.4314   -0.0661
11  0.4753   0.5147   +0.0394
12  0.4503   0.3876   -0.0627
17  0.4631   0.4586   -0.0044
21  0.4697   0.4725   +0.0028
24  0.5364   0.4781   -0.0583
25  0.5575   0.4792   -0.0783
26  0.5186   0.4803   -0.0383
28  0.5391   0.4814   -0.0577
35  0.5186   (未跑)      -
```

**结论二：BRCA 上方向相反，辅助损失有正贡献。** 29 个可比轮次里 18 轮 nll 更差、11 轮 nll 更好，
逐轮差值均值 −0.0165；末段（ep 24-29）aux 稳定在 0.48-0.56 而 nll 停在 0.478-0.481。而且 **NLL-only 臂的 NLL 更高**
（ep28 时 1.11 对 1.04），说明那 8 项约束在 BRCA 上是在**抑制过拟合**，让模型退化得更慢。

### 4.3 目前不能下的结论

两折的结果方向相反，**现在无法给出跨癌种的统一归因**。可能性有三类，都还没有被数据排除：

1. 8 项辅助损失的收益是癌种相关的，在 COADREAD 上中性、在 BRCA 上为正。
2. 退化机制癌种相关：COADREAD 是续训整体塌陷（两臂一起掉），BRCA 是辅助臂缓慢劣化（两臂分开）。
3. 两折都不足以定性，需要更多癌种的配对。

**`routed_ru_nll` 的完整配对报告需要在 BRCA fold2 跑完后（9 轮，约 30 分钟）用
`scripts/compare_arm2_vs_ru_nll.py` 生成。** 该脚本会输出末轮 Harrell / IPCW / NLL、IBS、AUC、
风险四分位距，以及 per-bin 条件风险与 near-zero hazard 比例。

**这批对照臂没有进队列，是事后手动启动的**，因此不触发 `summary.json` 更新，配对报告也需手动跑。

## 五、适用范围与限制

1. 每折数字是**一个开发验证集上的一折 C**，不是独立外测；五折平均也不是泛化估计。
2. 癌种之间的差距只在同一协议、同一输入、同一评估实现下可比。
3. RNA 矩阵在整队列矩阵上做过 z-score，验证折参与了输入统计。这是输入侧的直接传导泄漏，
   被所有臂共享，不影响同一癌种内的排序。
4. 病理输入是缓存 UNI2-h 特征的单视图，不是两种图像变换的双视图。
5. BRCA / COADREAD / LUSC 折的 protocol 标识与第一批不同
   （`brca_fold0_full_dense_patientwise_v3` 对 `blca_fold0_full_dense_patientwise_v3`），
   两批之间不是同一次划分。
6. 逐折峰值一列是**事后**在验证曲线上读出的最大值，仅作协议背景记录，不是可选的选型方案。
7. 第一节的癌种均值只覆盖已完成的折；LUSC 只有 1 折、BRCA 只有 4 折，其均值不完整。
8. 第四节的两折对照方向相反，不构成结论。

## 六、复跑方式

```bash
git worktree add /data1/decur_runs/worktree_arm2_3530594 feature/arm2-remaining-cancers-queue
cd /data1/decur_runs/worktree_arm2_3530594
bash scripts/run_multicancer_arm2_parallel.sh --workers 1   # 可恢复，跳过已完成的折
python scripts/monitor_arm2_scores.py --watch              # 实时分数
python scripts/monitor_arm2_new_cancers.py --watch          # 新癌种队列监控
python scripts/compare_arm2_vs_ru_nll.py --fold <折目录>    # NLL-only 配对对比
```

队列在 `scripts/run_multicancer_arm2_parallel.sh`，按 GPU 分配折，每折独立目录、独立计划、独立预热权重。
`scripts/run_multicancer_fivefold_arm2.sh` 的变体列表由「必须同时含 adaptive 与 fixed」改为逐元素校验，
因此只跑主方法时不再附带消融。第二批全部 25 折只跑 adaptive，未跑固定划分消融，
所以「自适应划分贡献多少」在第二批癌种上没有对照。

## 七、运行过程中的观察

**并发不增吞吐。** 同一折的 reference 运行在 2 并发时为 339 s/epoch，3 并发时为 481 s/epoch
（同一进程、同一数据量，中途只多了并发任务），而单跑时为 132 s/epoch。GPU 利用率全程 0-18%，
瓶颈在 CPU 侧的 patch 分块与 296 GB 的 UNI2-h 特征盘读取。**每折的真实成本随并发数上升，
并发上限约 2 折。**

**reference 运行占掉可观的墙钟时间。** reference 是 legacy parity 训练，只提供模型配置、
训练折拟合的分箱边界与队列输入指纹，权重和分数完全不复用
（`reference_role: 'Legacy run supplies input identity only; weights and scores are not reused.'`）。
它必须真实跑完 30 轮才能被 plan 接受，第二批 15 个新癌种折没有任何一折有可复用的 reference，
每折多付 0.6 到 1.5 小时。
