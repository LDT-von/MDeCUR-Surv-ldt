# 大预算 4096-patch 对照：BLCA fold0 内部验证（seed 3）

- 代码提交：`bd751dacab27075a3332d2cd2863c6132c628015`（`research/dami-large-4096`，单种子并内置 GPU 空闲等待）
- 运行入口：`run_dami_large.py`，独立目录 `/data1/dami_large_4096/`
- 数据：沿用上一轮的 `DATA=/data1/decur_runs/BLCA_fold0_screen_inputs_3add857`、
  `PLAN=/data1/decur_runs/BLCA_screen_20261214_122610/screen_plan.json`；
  拟合 236、预留 8、内部验证 59（19 个事件），未使用外部验证集与独立测试集
- 配置：seed 3，batch 60/60/60/56，4096 patches，第一阶段 55 轮、第二阶段 55 轮，
  三组 original_D / residual/fixed / residual/adaptive，每阶段 220 步
- 单元测试：`test_dami_large.py test_dami_gpu_idle.py` 11 个通过（CPU）
- GPU 0 由 root 的 Xorg 占用（图形会话，约 4 MiB），经确认后跳过空闲等待直接训练；
  未终止任何其他进程，未重启驱动
- 峰值显存：allocated 7.1 GiB，reserved 10.6 GiB；每轮约 7 秒；总墙钟约 20 分钟

## 分数（59 人内部验证，单种子）

| 方法 | C-index | NLL |
|---|---|---|
| original_D | 0.6223 | 2.5017 |
| residual/fixed | 0.5948 | 0.9615 |
| residual/adaptive | 0.5847 | 0.9752 |

配对差值（候选减参照，正为改善；2000 次患者级 bootstrap）：

| 对照 | ΔC-index | ΔNLL |
|---|---|---|
| residual/adaptive − residual/fixed | −0.0101 [−0.0570, +0.0306] | −0.0137 [−0.0589, +0.0307] |
| residual/adaptive − original_D | −0.0376 [−0.1713, +0.1225] | +1.5265 [+0.7499, +2.4081] |
| residual/fixed − original_D | −0.0275 [−0.1656, +0.1227] | +1.5402 [+0.7807, +2.3992] |

机制指标：residual/local −0.0271 [−0.0821, +0.0151]；residual/matched +0.2169 [+0.1253, +0.3097]；
residual/versus_noise −0.0124 [−0.0673, +0.0331]；adaptive/excess_global_rna +0.0076 [+0.0045, +0.0109]。

## 与上一轮 seed=3 小预算对比

| 方法 | 小预算 C / NLL | 4096 C / NLL |
|---|---|---|
| original_D | 0.5991 / 0.8984 | 0.6223 / 2.5017 |
| residual/fixed | 0.5499 / 0.9103 | 0.5948 / 0.9615 |
| residual/adaptive | 0.5485 / 0.9103 | 0.5847 / 0.9752 |

C-index 上升约 0.02–0.045，NLL 上升；只有单种子，不能区分真实变化与种子波动。

## 结论

- adaptive 相对 fixed 的 C-index 与 NLL 区间均跨越 0，没有证据表明自适应分配优于固定分配。
- 稠密头共享比例不足 0.5%，12%–24% 的患者全私有，仍存在解耦退化；全局头共享约 23%。
- 八项约束在训练中未保持：within 与 unique 项上升，阶段 2 的 common 项回升。
- original_D 的 NLL 2.50 明显偏高，需排查生存分箱或时间尺度。
- 单种子、59 名患者已多轮使用，结果仅供探索，需在锁定未用患者上验证。

## 文件

- `summary.json`：三组终点评分、机制诊断、配对区间、批次与有效 patch 分位数
- `focus.json`：三个关键配对对照的子集
- 权重、逐患者缓存与日志全部留在服务器 `/data1/dami_large_4096_seed3_results/`，未上传
