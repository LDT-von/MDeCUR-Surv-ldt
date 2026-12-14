# BLCA fold 0 快速筛参

本轮只筛 D 组的 patch 预算和两阶段轮数。冻结学习率、解耦设置、表达损失权重、网络宽度和其余超参数。只在原始 train 中按患者分割，不使用原 val 的数组和成绩，不接受含 test 行的清单。内部筛选结果只用于提出候选预算。不要将筛选分数写成外部验证效果。

## 服务器启动

在此文件所在仓库目录使用原来的 DAMI-Surv 环境。单张空闲 GPU 即可。按实际情况设置 `CUDA_VISIBLE_DEVICES`，脚本默认在可见的第一张卡上运行。默认优先使用 `/data1/venv_cu128/bin/python`，否则使用当前环境的 `python`。可通过 `PY` 指定解释器。不会自动启动原四组实验。

```bash
set -euo pipefail
unset DATA
export INPUT_PLAN=/path/to/original_blca_fold0/plan.json
export OUT="/data1/decur_runs/BLCA_fold0_screen_$(date +%Y%m%d_%H%M%S)"
echo "$OUT"
bash scripts/screen_dami_pathways.sh --dry-run
bash scripts/screen_dami_pathways.sh 2>&1 | tee "$OUT.log"
cat "$OUT/recommendation.json"
```

- 使用原 `comparison_fold0.py plan` 生成、带 genes 和 pathways 的 BLCA fold 0 DSS 月数计划。另可 `unset INPUT_PLAN`，设置 `DATA` 为含 `manifest.csv`、`survival_reference.csv`、`genes.txt` 和 `pathways.gmt` 的原始开发集目录。格式见 [输入要求](DAMI_PATHWAY_FOLD0.md)。旧 `reference_run` 归档、筛参计划和四组实验输出计划均不能直接用作输入。请核对癌种和折号，不要混用其他切分。
- 每次新运行使用独立的 `OUT`，不要预建该目录。保留原变量与参数并在命令后加 `--resume` 可复用哈希核对通过的完整训练段，未完成的段从该段起点重跑。运行记录、日志、权重和文件路径仅保存在服务器，禁止提交。
- 默认保留原训练折固定种子 3 的 8 位预留者，其他患者按事件分层，种子 137，留 20% 内部验证。若原 train 为 303 人，得到 236 拟合、8 预留、59 内部验证。生存分箱沿用训练分箱规则，排除内部验证。路由、基因和通路标准化、教师和岭回归探针只用拟合患者。原 train 和 val 的清单与标签表需要读取以核对分组，WSI 和 RNA 数组只打开 train。旧计划中的 WSI 总指纹包含原 val，因此单独记录内部数据指纹，核对可用的训练文件哈希。

## 预算和选择

1. 固定模型种子 3。用 512 个 patch 分别从头运行第一阶段 2、5、10、20 轮。每个候选接第二阶段 5 轮。第一阶段锚点强度依赖预定总轮数，不能截取长训练的中间状态代替短训练。
2. 在相同的第二阶段第 5 轮，选择一个第一阶段轮数，分别在 1024、2048 个 patch 重新训练到同一预算。六条路径中排序最高的一条保留优化器、随机数和校准状态续到 20 轮。第二阶段评估点为 1、2、5、10、15、20。每轮另记录内部生存指标和有效约束单元数。
3. 默认模式比较 21 个实际运行过的终点，最多累计训练 122 轮。`--keep 2` 可多保留一条候选，`--full-grid` 可关闭淘汰并比较全部 72 个终点，复用第二阶段前缀后累计 351 轮。不同 patch 数的单轮耗时不同。快速筛选可能错过起效较晚或依赖更高采样量的组合。可用 `--dry-run` 预览任一自定义预算。
4. 默认 `--objective pathway`。先检查两个阶段末端的 `local_gain`、`pathway_gain`、`patient_gain` 和 `matched_skill` 是否全部为正，即局部特征优于整图均值、正确通路优于错位、正确患者优于错配且误差低于训练均值预测。符合条件者优先，再按两个阶段中较小的局部增益降序，平局时按 NLL、C-index 和开销排序。这是初筛规则，不检验统计显著性。阈值只在实测候选上判断。若没有通过者，输出 `no_positive_pathway_candidate`，保留探索性排名，`confirmation_args` 为空。切勿将此时的第一名解释为已学会解耦。
5. `--objective nll` 或 `--objective cindex` 可另行指定生存筛选标准，默认不使用。除非另有安排，请先只运行默认配置。若推荐值位于搜索上界，应报告边界问题，不要自动扩大预算或反复换分割。

## 返回结果

- `recommendation.json` 给出筛选状态、已测候选首位、内部生存 NLL 最低和 C-index 最高的配置、碰到的上界、可用于后续确认的参数。各指标可以属于不同配置。
- `ranking.csv` 给出全部已测终点排名。`curves.csv` 给出阶段内机制曲线。`progress.csv` 每完成一段刷新。各子目录 `stats.json` 含逐轮记录，`state.pt` 只用于本次续训。
- 请返回上述前三份汇总文件、实际划分人数与事件数、运行耗时和提交号。只报聚合结果，不要发送患者清单、训练计划、权重和原始数据。候选预算需要另行固定后，在同样的 A/B/C/D 组和多个种子上核对。本轮不自动运行确认实验。
