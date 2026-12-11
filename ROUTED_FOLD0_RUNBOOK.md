# DAMI-Surv 的 BLCA fold 0 运行说明

`--model routed_stage0` 默认训练 DAMI-Surv 100 轮并保存检查点，`--model DAMI-Surv` 加载该检查点后默认再训练 100 轮。两阶段均使用有结局标签的逐患者离散生存 NLL 和八项自监督双视图相关约束。病理双视图由预提取特征扰动生成。主结果取最后一轮开发验证。

## 输入

- 患者清单含 `patient_id,split,wsi_pt,rna_npy,time,event`。只提供 `train` 和 `val`，时间单位为月，终点为 DSS，`event=1` 表示观察到事件。
- 生存标签 CSV 含 `patient_id,split,time,event`，患者、划分及结局与清单一致。训练分箱使用训练折的时间和事件。
- `genes.txt` 每行一个基因，顺序与 RNA 向量一致。`pathways.gmt` 提供基因集，按基因名精确匹配。以旧 BLCA 归档复跑时，可用 `--reference-run` 读取归档的患者与通路配置，替代 `--genes` 和 `--pathways`。

## 运行

在代码目录执行。将环境与输入文件路径设为实际路径。

```bash
set -euo pipefail
export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
PY=/data1/venv_cu128/bin/python
DATA=/path/to/blca_fold0_inputs
OUT="/data1/decur_runs/ROUTED_RU_AUX_FOLD0_$(date +%Y%m%d_%H%M%S)"
mkdir "$OUT"

"$PY" comparison_fold0.py plan --routed-validation-curves \
  --manifest "$DATA/manifest.csv" --survival-reference "$DATA/survival_reference.csv" \
  --genes "$DATA/genes.txt" --pathways "$DATA/pathways.gmt" --out "$OUT/plan.json"
PLAN_SHA=$(sha256sum "$OUT/plan.json" | cut -d " " -f 1)
common=(--plan "$OUT/plan.json" --plan-sha256 "$PLAN_SHA" --device cuda:0)
"$PY" comparison_fold0.py run "${common[@]}" --model routed_stage0 --out "$OUT/stage0"
STAGE0="$OUT/stage0/checkpoint.pt"
STAGE0_SHA=$(sha256sum "$STAGE0" | cut -d " " -f 1)
"$PY" comparison_fold0.py run "${common[@]}" --model DAMI-Surv \
  --stage0 "$STAGE0" --stage0-sha256 "$STAGE0_SHA" --out "$OUT/routed_ru_aux"
```

新旧代码的源码哈希不同，复跑时请用当前代码重新创建计划。计划必须在实际运行的 Python 环境中生成。

旧命令 `--model routed_ru_aux` 仍可用于续训，产物沿用该运行编号。新报告和检查点用 `method_name` 记录 `DAMI-Surv`，检查点的架构字段继续使用 `RoutedDenseSurvival`。

`routed_ru_aux/report.json` 保存末轮指标和每轮损失。启用 `--routed-validation-curves` 时另保存逐轮验证指标。`checkpoint_last.pt` 和 `val_predictions_last.csv` 对应末轮检查点和逐患者生存预测。
