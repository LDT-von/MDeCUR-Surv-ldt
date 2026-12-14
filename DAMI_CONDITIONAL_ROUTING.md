# DAMI-Surv 条件共享与预后对照

本分支在 `d270c1cdd417b830245a245580b355473909f296` 之上新增独立入口，复用原 D 组编码器、患者级生存损失和冻结诊断探针。原始训练入口和旧权重保持原样。本轮只检验解耦，未引入协同头。

## 为什么换方法

[SurvPath](https://openaccess.thecvf.com/content/CVPR2024/papers/Jaume_Modeling_Dense_Multimodal_Interactions_Between_Biological_Pathways_and_Histology_for_CVPR_2024_paper.pdf) 已研究通路和组织块的双向交互，[DIMAF](https://papers.miccai.org/miccai-2025/0246-Paper4457.html) 已研究共享与模态特异表示。这里要检验一个更窄的问题。扣除整图可解释的部分后，由同一患者另一模态带来的折外预测改善，能否帮助模型按患者分配共享权重，并改善生存预测？目前没有首创或临床有效性的结论。

可在本地对 `ff45948cecba55096dbcf271a72bb898a8cbeb17` 的 `dami_attention_intervention` 目录单独运行下列审计。它只读取聚合表，不需要原模型。

```bash
python -B audit_dami_attention_tables.py "$ATTENTION/results" --report "$ATTENTION/attention_intervention_report.md"
```

原报告随机对照表中的学习列只对应最后一份权重，配对区间的统计量是两组 M2 的误差差值，逐通路表缺少通路索引。不同 patch 预算的 logits 汇总也存在重复。原随机对照使用验证注意力分布匹配集中度，结果只作为探索性线索。多个检查点复用相同患者，不能视作多次独立重复。下一步直接检验预测能力，不以注意力变尖作为成功判据。

## 两阶段分别学什么

1. 第一阶段保留原始参考视图生存预测、A/B 双视图八项加权约束、渐退的锚定规则与转移学习目标。四组共享初始化、顺序、预算和增强种子。`none` 为 B 组，`absolute` 为 D 组，`centered` 对病理表达读出和目标做患者内通路中心化，`residual` 在中心化前再减去整图预测。最后两组用相同的标量读出和带 0.05 下限的均方根归一化，表达损失权重保持 0.05。`residual − centered` 单独检验扣除整图预测的作用。
2. 残差目标为 $Y_{ik}-\hat f_{-i,k}(\bar X_i)$。$\bar X$ 为有效原始 WSI patch 的均值，忽略 padding。$\hat f$ 是拟合集四折的线性核岭回归，在每个训练折拟合特征均值和标准差。整图模型从未见过其预测对象的拟合行。RNA 通路目标沿用拟合集统一的标准化。验证患者不参与这些估计。中心化读出对所有通路都相同的患者偏置不敏感。
3. 新版第二阶段冻结第一阶段编码器，使用单一参考视图。全局坐标保留。稠密坐标先去除本患者的通路均值，再减去本侧全局表示的训练集线性预测。近乎完全由整图解释的列置零。估计稠密共享证据时，教师同时扣除两侧全局表示。全局教师只扣除截距。两侧编码和推理时的分配都只读取本侧输入。
4. 用对侧同坐标做带收缩的有符号预测，允许符号相反。设留出行标准化观测为 $v$，预测为 $p$，证据为 $[v^2-(v-p)^2]/[v^2+p^2+0.5]$。零预测得零分，错误预测可以得负分。用本侧同一 token 的一阶和二阶项做岭回归，预测该分数 $s$。共享比例 $w=\mathrm{clip}(s/0.40,0,1)$。没有最低共享配额。0.40、正则强度和方差阈值属于预设归纳偏好，不能解释为生物学分界。
5. 外层四折给拟合患者生成第二阶段输入，内层四折估计上一步的折外预测分数。部署时只在完整拟合组重估分配器。交叉拟合针对冻结表示之上的回归，编码器已用过拟合患者。该协议没有对整个深度网络做嵌套重训。
6. 每一侧均严格满足 $x=wx+(1-w)x$。共享部分按训练符号对齐并共用系数，私有部分各有自己的系数。全局与稠密分别缩放，训练带 L2 正则的加性离散风险头，四个时间段有各自截距和相同患者效应。`predict` 返回 `terms[B,3,30,8]`。三个角色依次是共享、病理私有和 RNA 私有。token 0 是全局，1 至 29 对应原 GMT 映射顺序。每个患者的全部贡献之和加截距精确等于各时间段的 logit。贡献可正可负，不能直接相加解释生存概率。共享和私有是可预测性定义下的模型内部角色，尚不代表空间或生物学真值。

第二阶段的六种读出在同一冻结模型、同一训练顺序和同一零初始化下比较。

| 名称 | 共享权重 | 能回答的问题 |
| --- | --- | --- |
| private | 全部为零，保留两侧独立系数 | 不做共享是否足够 |
| fixed | 训练组内每侧每通路每坐标的平均门值 | 按患者变化有无必要 |
| shuffled | 拟合门时对折外证据做患者错排 | 输入和证据的对应关系有无价值 |
| global | 全局自适应，稠密固定 | 稠密自适应的独立增量 |
| dense | 全局固定，稠密自适应 | 全局自适应的独立增量 |
| adaptive | 全局和稠密均自适应 | 预先指定的完整分配方法 |

另保留 `original_D`，按旧流程解冻并继续训练第二阶段，含双视图八项损失。原 D 与新模型在冻结策略、目标和头部均有区别，二者差值只能说明系统总体变化。归因按上述六组做。第一阶段使用原路由器，第二阶段的 `private` 对照只撤掉新读出中的共享。

## 先做无患者验收

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
python -B -m pytest -q -p no:cacheprovider test_conditional_pipeline.py test_conditional_evidence.py test_conditional_stats.py
python -B synthetic_conditional_survival.py
python -B synthetic_conditional_survival.py --hidden
```

模拟器直接生成表示。每个种子独立生成 236 个拟合样本和 512 个评估样本，共享时两侧目标轴相关，私有时独立。可见状态场景中两侧均有指示变量，风险方向随真实角色变化。`--hidden` 删除这一线索，保留完全相同的结局。此时两侧各自的边际分布不包含状态信息，单侧分配器在理论上无法可靠恢复该状态。`null` 使用与表示无关的风险，`oracle` 直接获得真值分配。模拟实验只检验给定信号的机制可行性，不检验真实 WSI 编码器。禁止把模拟数值填入患者结果表。

## 服务器复现

先单独导出已核实提交，避免覆盖已有工作区。进入导出目录，在原 5090 环境运行。这里的输入目录须与旧筛选所用路径一致，含 `manifest.csv`、`survival_reference.csv`、`genes.txt`、`pathways.gmt`。若路径不同，以现存筛选计划及 `d270c1c` 回放实际使用的文件为准。严禁改写指纹绕过校验。

```bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
PY=/data1/venv_cu128/bin/python
DATA=/data1/decur_runs/BLCA_fold0_screen_inputs_3add857
PLAN=/data1/decur_runs/BLCA_screen_20261214_122610/screen_plan.json
OUT="/data1/decur_runs/BLCA_conditional_$(date +%Y%m%d_%H%M%S)"
args=(--data "$DATA" --screen-plan "$PLAN" --out "$OUT" --device cuda:0)
"$PY" -B run_dami_conditional.py "${args[@]}" --dry-run
```

`--dry-run` 只打印预算，不读取输入。下列命令涉及真实患者训练，仅在研究者明确授权后用空闲 GPU 运行。

```bash
"$PY" -B run_dami_conditional.py "${args[@]}"
```

固定 512 patch 预算、种子 3/17/42、第一阶段 5 轮、第二阶段 5 轮。每个种子 4 个第一阶段各自复用 6 次，加原 D，共 25 个终点。只用原 train 内部 236 名拟合、预留 8 名、59 名内部验证（19 个事件）。不加载原 val 的特征数组，含 test 行的清单会被拒绝。验证期间不会据此选 epoch。核对 `screen_plan.json`、同目录 `curves.csv` 中的原 D 终点、输入及旧代码指纹。若原 D 种子 3 的 C-index 或加权 NLL 与旧记录差异大于 1e-5，程序报错，先排查复现偏差。

## 读结果的顺序

优先读 `focus.json`。所有差值以正数代表候选改善，C 取候选减参照，NLL 取参照减候选，删失样本沿用原项目的 0.5 权重。95% 区间重采样相同患者，三种子共用抽样索引。区间依赖已训练模型，未包含重训、跨队列或多重比较的不确定性。

1. 看 `residual/local` 是否为正且区间下界大于零，再看 `residual/matched`、与噪声和非线性整图的对照。局部增益定义为修正探针的 M0 误差减 M2 误差。跨方案时对每名患者先相减再抽样。检查 `residual_minus_centered/local`，分清居中本身与额外残差监督的作用。
2. 看 `excess_global_*` 与 `excess_dense_*`。指标为患者自适应相对固定分配的权重差乘以留出患者双侧预测证据，再对坐标平均。该诊断可用成对信息，不进入预测。查看各组 `aggregate.json` 的共享比例、按患者变化幅度、全私有率、全共享率和逐通路增益，排除退化。局部增益与路由证据分别检验 RNA 表达和中间表示。
3. 首要预后对照是 `residual/adaptive` 对 `residual/fixed`，再检查打乱教师和只开全局。若只超过固定而不能超过全局，不能归功于稠密自适应。若只超过原 D 而不能超过固定，无法证明个体化分配有效。若区间跨零，报告证据不足。
4. `summary.json` 保留所有探索性比较，不从 300 个配对中挑显著结果。只回传汇总指标、版本、用时和最大回放误差。权重、输入、患者标识与日志留在服务器。该批内部验证患者已用于多轮开发，即使改善也需在后续锁定的未用患者上验证。暂不启动协同实验。
