# DAMI-Surv 病理通路对照 · BLCA fold 0

一次启动按同一批患者、同一种子依次运行 A、B、C、D。目标是判断病理表示是否包含特定通路的信息。只允许开发划分 train 和 val，使用 DSS 月数。保留原 `comparison_fold0.py` 的训练入口和默认设置。本实验从头初始化，使用独立入口 `dami_pathway_fold0.py`，关闭额外协同校正。

| 组 | 病理查询 | 第一阶段的表达监督 |
|---|---|---|
| A | 全体患者共用 29 个可学习查询 | 关 |
| B | 根据本患者有效病理 patch 调节查询 | 关 |
| C | 与 A 相同 | 开 |
| D | 与 B 相同 | 开 |

## 在服务器执行

从包含本文件的仓库根目录运行。沿用原 DAMI-Surv 的 Python 环境，需 Python 3.10 及以上，PyTorch、NumPy、scikit-survival 及原项目依赖。启动脚本默认优先使用 `/data1/venv_cu128/bin/python`，否则用当前环境的 `python`。可设置 `PY` 指定解释器。单张 GPU 即可，`DEVICE` 默认为 `cuda:0`。

优先复用服务器上已有的 BLCA fold 0 开发集 `comparison_fold0.py plan` 生成的 `plan.json`。将第一行改成实际路径。只继承输入路径，重新验证文件哈希、患者顺序、通路映射和分箱。沿用原先的训练 / 验证患者，使用下面列出的新实验预算。请先核对该计划确为 BLCA fold 0，文件内容本身无法证明癌种。

```bash
export INPUT_PLAN=/path/to/blca_fold0/plan.json
export OUT="/data1/decur_runs/BLCA_pathway_fold0_$(date +%Y%m%d_%H%M%S)"
echo "$OUT"
bash scripts/run_dami_pathway_fold0.sh
```

也可以直接使用存放 `manifest.csv`、`survival_reference.csv`、`genes.txt` 和 `pathways.gmt` 的目录。两种输入方式选一种。

```bash
unset INPUT_PLAN
export DATA=/path/to/blca_fold0_inputs
export OUT="/data1/decur_runs/BLCA_pathway_fold0_$(date +%Y%m%d_%H%M%S)"
bash scripts/run_dami_pathway_fold0.sh
```

- 清单列为 `patient_id,split,wsi_pt,rna_npy,time,event`。生存参照列为 `patient_id,split,time,event`，二者须逐人一致。`event=1` 表示事件发生。禁止将含 test 的清单传入。保持原预处理和 RNA 基因顺序，GMT 匹配后须有 29 条通路。自定义文件名和旧归档可用 `python dami_pathway_fold0.py --help` 查看参数，直接在 GPU 运行 Python 前设 `export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0`。
- 可在上述命令后加 `--check-inputs`，仅检查输入，不训练、不创建输出。首次运行请用尚不存在的输出目录。运行计划含文件路径，检查点和运行产物仅保存在服务器。不要将它们推入仓库。
- 运行中断后，恢复同一输入变量、原 `OUT` 和所有原参数，执行 `bash scripts/run_dami_pathway_fold0.sh --resume`。核对完整任务的哈希后跳过，从头重跑中断的组。临时目录保留以供检查。请勿在同一输出目录并发启动。
- 全部完成后，原命令加 `--verify`，会重新加载两个阶段的权重核对验证 C-index、NLL、各文件哈希和汇总表。该命令不优化网络。每组训练结束时已经自动回放过一次。
- 只检查单个种子可加 `--seeds 3`，也可在新目录指定 `--seeds 3 17 42 --warmup-epochs 2 --epochs 5 --patches 512`。补跑或验证时保持相同参数。

## 固定的开发实验协议

默认用清单内的完整 train / val。训练折用种子 3 固定留出 8 人，延续前一轮的样本划分。其余拟合患者用于校准、训练、表达目标标准化和诊断探针拟合。生存时间分箱沿用原协议，在留出前用完整 train 计算。每例固定均匀选取最多 512 个预提取病理 patch，不足部分掩蔽。批大小 20，少于 17 的尾批并入上一批。每个种子的四组共享初始化、批次顺序和增强随机数。

- 两阶段均使用参考视图预测生存。参考视图在全局、稠密两个尺度分别生成病理和 RNA 侧的共有 / 私有掩码。两份增强视图复用掩码，计算两个尺度的八项模态内与跨模态约束。增强基于预提取特征。保持逐患者生存 NLL、证据损失和两阶段独立 AdamW，学习率 0.0005。
- 第一阶段默认 2 轮。每轮从拟合患者更新交叉拟合预测器，保留跨模态预测、私有残差和两个尺度各 0.05 的非空弱约束。初始强制锚点随更新线性降至零，各侧极端划分保护保留。B、D 给每个查询加上 `0.02 × tanh(W · 有效病理特征均值)` 的对应分块。C、D 在解耦前用共享线性头读病理通路向量，Smooth L1 权重 0.05。目标先按拟合组标准化基因、按基因集取均值，再按拟合组标准化通路分数。忽略无变异目标。预测头不接收 RNA 和通路编号。该目标是表达汇总的代理量。
- 第二阶段默认 5 轮。继承第一阶段末轮权重，重建优化器，撤掉额外表达监督及第一阶段预测器相关损失，每轮按拟合组投影均值校正路由中心。动态查询保留。主比较取各阶段末轮，不按验证分数挑选最佳轮次。原流程的 100 + 100 轮设置保持原样。

## 先看哪些结果

默认 3 个种子分别为 3、17、42，共 12 个任务。每个种子都在同一验证组上比较，不能把三个种子当成三个患者队列。

| 文件 | 读法 |
|---|---|
| `means.csv` | 分阶段、分组的种子均值，先看第一阶段 C 与 A，再看第二阶段效果是否保留 |
| `paired.csv` | 同种子前组减后组，C−A、B−A、D−C、D−B、D−A。C-index 越大越好，NLL 和 MSE 越小越好 |
| `summary.csv` 和 `summary.json` | 两阶段每组每个种子的末轮指标及汇总 |
| `seed3_C/report.json` 等 | 每条通路的验证误差、注意力、遮挡、RNA 交换、全局与稠密的共有和私有配对优势、保护触发率 |
| `stage1_epoch001.json` 等 | 每轮验证、训练损失、八项有效单元数、梯度和批次顺序哈希 |
| `stage1.pt`、`stage2.pt` | 两个阶段各自的末轮权重，需和本次计划一起保管 |

优先核对三个增益在各个种子上的方向。探针在拟合患者上逐通路拟合岭回归，冻结后对验证患者评分。`local_gain` 是整图均值与加入该通路局部偏差后的 MSE 之差，后者多一组输入维度。`pathway_gain` 是同一患者所有错误通路替换相对正确通路的额外误差。`patient_gain` 是换成其他患者表达目标的额外误差。三项为正支持匹配表征，仍需结合每条通路结果与对照组判断。

`own_minus_other` 与 `own_minus_random` 比较屏蔽本通路高权重 10% 有效 patch 和其他通路或等量随机 patch 引起的表征均方变化。随机初始化也可能出现正差值。注意力分散或遮挡敏感本身不足以说明空间表达定位、解耦有效或生存获益。该实验使用开发验证集，不提供独立测试结论。
