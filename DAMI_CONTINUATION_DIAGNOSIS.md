# DAMI-Surv 续训退化诊断

先检查 COADREAD fold 0，再用同一协议检查 BRCA fold 2。原服务器记录中，COADREAD 的验证 Harrell C 从预热结束时的 0.6178 降到续训第 35 轮的 0.4116，BRCA 从 0.6069 降到 0.5186。本实验检查原有表征和生存预测头在续训后是否仍兼容，以及冻结表征能否改善同折末轮表现。两折的新增患者实验结果待运行。

## 单折运行

在分支 `experiment/dami-continuation-diagnosis` 的独立检出目录下运行（实验基线 `783705b`）。使用原训练的 Python 环境、RTX 5090 和 cuBLAS 设置。归档目录需保留 `plan_adaptive.json`、`stage0_adaptive/` 的预热检查点及验证预测、`routed_ru_aux/` 的末轮检查点、验证预测及报告，以及计划中引用的原始输入和参考运行。

以下 Bash 命令每次只处理一折。第二次运行时将 `CASE` 改为 `brca_fold2`。每次建立独立的输出目录，原始运行仅作输入。

```bash
set -euo pipefail
export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
PY=/data1/venv_cu128/bin/python
CASE=coadread_fold0
FOLD="/data1/decur_runs/MULTICANCER_ARM2_RU_AUX_FIVEFOLD/$CASE"
OUT=$(mktemp -d "/data1/decur_runs/DAMI_DIAG_${CASE}_XXXXXX")
echo "$OUT"

"$PY" -B scripts/audit_ru_continuation.py "$FOLD" --device cuda:0 \
  > "$OUT/readout_swap.json"
"$PY" -B -u scripts/run_ru_frozen_control.py "$FOLD" \
  --device cuda:0 --out "$OUT/frozen_control" | tee "$OUT/frozen_control.log"
```

## 读回放结果

`readout_swap.json` 含四组开发验证结果。表征涵盖编码器和自适应共有／私有划分，预测头包含原有的共有头和私有头。首先分别回放完整预热模型和完整末轮模型，核对患者顺序、逐患者生存曲线、原报告的 C-index 与 NLL。通过后，再看两组交叉组合。

| 表征 | 预测头 | 回答的问题 |
|---|---|---|
| 预热 | 预热 | 能否复现续训起点？ |
| 预热 | 末轮 | 在同一预热表征上，换成末轮头会怎样？ |
| 末轮 | 预热 | 同一个预热头读取末轮表征，表现如何？ |
| 末轮 | 末轮 | 能否复现原续训终点？ |

查看四组的 `c_index`、`nll`、可比患者对排序计数，以及真实事件所在区间预测风险低于 `1e-7` 的事件数。交叉组变差可反映表征和预测头在联合训练时共同调整，单凭交换结果不足以判定掉分原因。`training_clipped_event_bounds` 给出各轮训练中真实事件区间触发低风险截断的人数上界，来自当轮训练 NLL。

## 读冻结对照结果

冻结组从同一份预热检查点出发，保留原患者、供体、patch、批次顺序、优化步数和损失设置。只有共有头的权重与偏置、私有头的权重可以更新。编码器与划分模块被冻结，八项表征辅助损失仍按原公式计算，对生存头的参数更新没有梯度贡献。

打开 `frozen_control/report.json`，并排看 `ru_warmup_validation`、`original_last_validation`、`last_validation`。正式比较使用预先指定的第 35 轮。`frozen_minus_original.c_index` 为正表示冻结组排序更好，`frozen_minus_original.validation_nll` 为负表示冻结组 NLL 更低。`validation_curve` 供定位变化轮次，`non_head_state_unchanged` 核实冻结参数和缓冲区保持一致。该目录还包含冻结组的 `checkpoint_last.pt` 和 `val_predictions_last.csv`。

如果固定表征后，第 35 轮的 C-index 和 NLL 都改善，说明在这一折、这一训练预算下，允许表征随头一起更新会影响泛化表现。如果冻结后仍明显差于预热，说明仅更新生存头也足以出现退化。若排序和 NLL 方向不同，应分别记录。两折都使用原开发验证集。
