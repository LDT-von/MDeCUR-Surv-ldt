# DAMI-Surv 冻结机制诊断

本目录在 `diagnostics/dami-spec` 的 `911ba755f6f67c286a2fe353c678626dcd49c925` 上新增，遵循仓库根目录的 [诊断规范](../DAMI_DIAGNOSTIC_SPEC.md)。只在内部分割上回放已保存的第二阶段模型。原网络只做推理。CPU 探针只使用 236 名拟合患者估计参数，59 名内部验证患者仅用于评分，8 名预留患者不参与探针拟合。原验证患者只出现在源分组元数据，程序不加载其特征数组，也不读取独立测试集。

## 服务器交接

从已有仓库获取诊断分支，使用交接消息给出的完整 SHA 检查提交。下列命令仅导出 `code/`，无需切换当前工作分支。先确认目标目录没有旧代码或输出，如有则新建独立目录。

```bash
set -euo pipefail
repo=/data1/MDeCUR-Surv-ldt-1
git -C "$repo" fetch --no-tags origin refs/heads/diagnostics/dami-replay
export DAMI_DIAGNOSTIC_COMMIT="$(git -C "$repo" rev-parse FETCH_HEAD)"
work=/data1/dami_diagnose_3add857
mkdir -p "$work"
test ! -e "$work/code"
git -C "$repo" archive "$DAMI_DIAGNOSTIC_COMMIT" code | tar -x -C "$work"
cd "$work/code"
export CUDA_VISIBLE_DEVICES=0
bash run_diagnostics.sh
```

- 执行前检查 GPU 空闲情况。默认解释器 `/data1/venv_cu128/bin/python`，可用 `PY` 覆盖。依赖原项目环境和 matplotlib。`DAMI_BASE` 默认为 `/data1/Screen_DAMI_3add857`，脚本检查该工作区提交及原筛参源码指纹。`DAMI_SCREEN` 默认为 `/data1/decur_runs/BLCA_screen_20261214_122610`，`DAMI_INPUTS` 默认为 `/data1/decur_runs/BLCA_fold0_screen_inputs_3add857`。
- 输出为同级 `results/`、`figures/` 和 `diagnostic_report.md`。完成标志为报告生成且进程正常退出。脚本依次执行合成验收、原始回放、修正探针、注意力几何、配对区间导出、聚合图及中文报告。已有结果不会被覆盖，重试可指定全新绝对路径 `DAMI_WORK`。请勿将输出、输入、模型文件或计划提交到 Git。
- `screen_plan.json`、患者分组哈希、输入指纹、源码、段摘要、权重哈希及 `curves.csv` 末端都要一致。依次复算 C-index、逐患者 NLL、原四项通路指标、注意力与保底率。任一差异超过绝对容差 1e-5 即停止。全部七份通过后才计算新患者诊断。缺失的 14 个第二阶段评价点和所有第一阶段末权重不作推断或补训。
- 当前筛参采用参考视图确定病理和 RNA 两侧的共有、私有分量，并输出离散生存预测。训练时两份增强视图复用参考划分，计算双尺度八项约束。本次不生成增强视图，不更新网络，不启动协同分支。

## 指标口径

1. `orig_local_gain` 等字段保留原项目固定惩罚探针。`original_local_gain` 对比 M0 和 M1，改用拟合组五折 CV。`residual_local_gain` 对比 M0 和 M2。三者必须分开报告。M0 使用病理 29 个通路的均值 G，M1 加入原始偏差 D，M2 加入预测 D 后的剩余特征 R。
2. 全部回归在 CPU float64 上计算。候选惩罚为 0.001、0.01、0.1、1、10。每个目标独立按拟合组内五折误差选择，每个训练折各自中心化、标准化。M2 选择惩罚时，外层训练折内部重新五折选择剩余特征回归参数。近零列按常量处理，病态矩阵使用带惩罚的增广最小二乘。总表中的 `lam0/1/2` 为有效通路选择值的中位数，逐项值在逐通路表。
3. **精确线性复制的边界处理**。正岭惩罚会让纯线性复制残留收缩误差。若拟合组带截距最小二乘的某个坐标重建 RMSE 不超过 1e-12 × max(1, 该坐标总体标准差)，该坐标的剩余输入置零。`exact_affine_columns` 记录数量。`ridge_only_local_gain` 与 `ridge_only_pathway_gain` 同时保留不清零的纯岭回归对照。该检测只使用拟合行。近似复制、非线性依赖及病理组织空间定位仍需独立检查。
4. M3 只在评分时沿通路轴循环错位一位，使用固定 M2 的标准化和预测头。患者错配只沿患者轴移动目标一位。M4 的拟合和评分噪声用独立生成器。M5 是整图预测表达的固定 32 单元 tanh MLP，CPU 全批量 AdamW 共 100 步，学习率和权重衰减均为 0.01，无外部验证选轮。它衡量一种非线性基线，不代表所有整图信息的预测上限。
5. 拟合组恒定目标及 inactive 通路在逐通路结果中标 NaN，排除在预测指标平均值之外。常数 D 由截距完全解释，R² 记 1。剩余矩阵先删除验证方差小于 1e-10 的列再求数值秩。`noise_flag` 是同一检查点内剩余方差高于中位数而增益非正的描述性标记。`stable_across_budgets` 按至少三次同号记录，需同时查看 `mixed_sign` 和 `positive_checkpoints`，不同检查点并非独立队列。
6. 每个预算的随机对照均为种子 0 的同结构模型，仅编码参考视图。各指标按患者等权。高重叠可能对应共同集中关注少量 patch，也可能对应广泛读取。注意力证据按同预算随机模型比较，不能单独确定病因或模型因果机制。
7. 每份模型用同一随机种子配对抽取 2000 组有放回患者索引。原预测头、错位关系及所有预处理固定，同一患者所有通路共同重采样。技能分数逐次重算误差比。回放时在内存中计算区间，只缓存聚合结果 `bootstrap_fixed.json`，独立导出脚本核对哈希后写 `bootstrap_summary.csv`。区间不包括重新训练、模型筛选或选择偏差。
8. 确认额外缩放负对照见 `synthetic_scale_signal.csv`。A–E 的基础目标独立，单靠这些组无法暴露有预测力的整图被复制引发的误报。不同随机种子上未观察到误报也不能证明理论误报率为零。

## 本地自检

在包含原基线代码的仓库根目录执行 `python -B -m pytest -q -p no:cacheprovider code`。仅测试合成样本。独立执行 `python -B code/synthetic_controls.py --out <全新临时目录>` 可复现 A–F 和额外缩放反例。禁止将合成输出当作患者结果。
