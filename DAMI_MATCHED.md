# 原 D 的损失回放与同主干解耦实验

这项实验仅用于 BLCA fold 0 内部开发。用种子 3，拟合 236 人，另预留 8 人，内部验证 59 人、19 个事件。保留外层验证及测试数据。先在 CPU 上回放原 D 的两份检查点，再等待 GPU，最后比较第二阶段五组分配方式。

## 服务器运行

使用上一轮的 Linux 训练环境，在新分支根目录运行。旧目录只读。先检查 tmux 或作业调度器，避免启动重复实例。用 tmux 持久会话或现有作业调度器运行下方命令，日志放在新结果目录外。原始输入路径应与旧计划一致。

```bash
set -euo pipefail
CUDA_VISIBLE_DEVICES='' python -m pytest -q test_dami_matched.py test_dami_gpu_idle.py

DATA=/data1/decur_runs/BLCA_fold0_screen_inputs_3add857
PLAN=/data1/decur_runs/BLCA_screen_20261214_122610/screen_plan.json
PREV=/data1/dami_large_4096_seed3_results
OUT=/data1/dami_matched_seed3_results
args=(--data "$DATA" --screen-plan "$PLAN" --previous "$PREV" --out "$OUT" --device cuda:0)
python -u run_dami_matched.py "${args[@]}" 2>&1 | tee -a "$OUT.log"
```

- 首次使用新的 OUT。程序先核对原计划、旧结果的 large_plan.json 指纹、源文件及输入划分，记录三份旧产物的指纹并创建 matched_plan.json。旧产物位于 PREV/seed_3_original_D，包括 stage1.pt、original_stage2.pt、completed.pt。只加载可信的本机训练产物。
- 只做回放时在 Python 命令末尾、管道前加 `--audit-only`。已有 matched_plan.json 时，在确认没有活跃实例后以相同参数加 `--resume` 进入等待、继续训练或跳过已完成组。未完成轮从该轮起点重做。保留 nll_audit.json 以免重复 CPU 回放。
- 训练及续训均先按 CUDA 逻辑序号解析设备 UUID，每隔 30 秒检查一次。连续三次无任何 GPU 进程、利用率为 0%、占用不超过 32 MiB 才会开始。包括 Xorg 在内的任何进程均会阻止启动。遇到常驻进程，保持等待并告知用户，禁止绕过或结束其他任务。检查不提供设备独占保障。
- 原始缓存必须复现上次报告的 C-index 和 NLL。CPU 与原缓存的逐人风险或损失最大绝对差超过 0.0001 时，在 GPU 空闲后额外回放核验，优先读取 nll_audit_gpu.json。两端都未复现则停止，保留报告排查。
- 正常结束以 OUT/summary.json 为准。服务器只返回聚合结果。所有 .pt、逐人结果、日志、患者标识及输入留在原服务器。不在仓库提交实验产物。

## 先查 NLL 为什么高

原代码计算带权离散生存损失。发生事件的患者贡献此前各区间的生存损失和事件所在区间的风险损失，删失患者贡献截至该区间的累计生存损失乘以 0.5。原实现保留 1e-7 的概率下限。判读 nll_audit.json 时按以下顺序查看。

1. 检查 replay_matches、max_abs_replay_error、max_formula_error、floored_rows 和 logspace_nll。交叉计算使用原始 NLL，与不截断的双精度对数域计算分开报告。
2. 原流程在预留 8 人前用 244 名内层训练患者中的事件时间划定四个区间。核对左右边界、时间与删失编码，再统计只按 236 人划分时标签的变动数量。替代边界不参与训练、评估或选择。该检查只能验证与输入记录是否一致，原始时间单位需由数据来源确认。
3. 比较 endpoints 两阶段的 fit 与 inner。训练损失下降而验证损失上升时，记录泛化差距。inner_loss_change 给出恶化人数、两组对平均损失增量的贡献，以及最大 5 人占全部正增量的比例。端点的 loss_share_top5 是该端点总损失中最高 5 人的占比。二者分母不同。
4. 查看 event_survive_before、event_hit、censored.contribution 和 by_bin。三项贡献之和应接近总 NLL。极端风险比例高且将 logits 固定减半后 NLL 明显下降，提示预测过于极端，仍需独立数据验证。减半是一次诊断，不改变模型或正式成绩。

## 固定比较方案

所有组复用同一份原 D 阶段一检查点，保留参考视图预测、病理及 RNA 的 A/B 双视图八项约束、同样的证据监督、端到端可训练编码器和生存头。均采用每人最多 4096 个 patch，批次为 60、60、60、56，第二阶段训练 55 轮共 220 步，只在最后一轮计分。旧预热检查点没有保存当时的随机数状态，因此新五组在第二阶段统一重设种子 3，使用原来的批次顺序和增强种子。新 original_D 与旧检查点回放分开报告。

| 组别 | 全局 | 通路 |
|---|---|---|
| original_D | 原 D 阈值 | 原 D 阈值 |
| fixed | 固定 | 固定 |
| global_only | 个体排序 | 固定 |
| dense_only | 固定 | 个体排序 |
| both | 个体排序 | 个体排序 |

后四组在每一侧、每个通路或全局向量上使用相同的共享坐标数 k。k 取原 D 预热后在拟合患者上实际选择的平均数量，取最接近的整数，正中间取偶数。原 D 在每侧保留至少一个共享、一个私有坐标。每侧数量匹配并不保证两侧选中相同坐标。

- 固定组按 236 人的平均得分选前 k 个坐标，每名患者用同一份模板。自适应全局组按本人的单侧得分排序。
- 自适应通路组先逐坐标去掉患者在各通路上的整体偏移。设单侧原得分为 s，拟合组模板均值为 μ，通路 t、坐标 d 的排序依据为 `s[i,t,d] − mean_u(s[i,u,d] − μ[u,d])`。仅在此人同一模态的通路间求均值，推理不访问对侧或其他患者。硬排序按 1e-6 精度处理并列，并列时按坐标索引。反向传播在第 k 与 k+1 个得分的中点附近用平滑近似，并去掉梯度中的共同偏移。
- 两侧均复用各自参考视图的掩码。新分组只在第二阶段改变分配方式。没有新增协同分支。这里的共享、私有是模型内部标签，强制数量本身不能证明解耦成功。

## 结果判断

主比较是 both 相对 global_only，回答已有全局个体化时，通路个体化能否进一步改善风险排序。先看 summary.json 的 primary，再看 global_only 相对 fixed、dense_only 相对 fixed、both 相对 fixed 和各组相对新 original_D 的表现。后四组与原 D 的差异还包含分配数量规则的变化。不要用原来的 residual/fixed 代替本轮 fixed。

C-index 增益用候选减参照，NLL 增益用参照减候选，正值均表示改善。2000 次配对患者 bootstrap 只刻画当前种子和内部样本的不确定性。C-index 区间跨零时保留不确定结论。排序改善且 NLL 明显变差时单独报告权衡。不要据此挑选轮次或声称已证实泛化。

profiles 中的 gate 给出单侧共享量、相对固定模板的改变比例、两侧交集和分歧。dense.no_shared_intersection 的单位为患者与通路组合，patients_without_any_intersection 才是所有通路均无交集的患者比例。这两项都与单侧全私有不同。mechanism 的 local 和 matched 各有独立参照。各子目录 epochs.json 记录八项约束、有效支持数、梯度、显存和耗时，resume.pt 是最后的可恢复检查点，可由 dami_matched_routing.restore 读取。
