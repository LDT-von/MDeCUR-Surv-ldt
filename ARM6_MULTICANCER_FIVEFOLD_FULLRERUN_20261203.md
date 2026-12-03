# 第 6 臂 · 多癌五折 · 全量重跑（2026-12-03 第二轮）

## 用户指令

以**第 6 臂**（Joint Fusion CLS → 线性离散风险探针）的方法，跑**多癌症 × 5 折**，
**每折 30 轮自监督预训练 + 35 轮监督第二阶段**，**每折全部从头训练**，
旧的队列产物**直接删干净**。

用户确认了协议描述无误。

## 本轮与上一轮（`0ee93e0`）的关系

上一轮已经实现了这套协议并跑完了 BLCA fold0/fold1，但队列在第三折前被会话中断带走。
本轮**删掉那两折并全部重跑**，理由是用户要求「全部从新开始训练」，避免任何
「部分折来自较早批次」的疑虑。

**删除前已归档凭证**：`results/deleted_20261203_evidence/pre_rerun_20261203/`

| 折 | 末轮 Harrell C | 末轮 NLL | SSL 轮 | 探针轮 | 步数 |
|---|---|---|---|---|---|
| blca fold0 | 0.651347 | 0.894632 | 30 | 35 | 490 |
| blca fold1 | 0.691201 | 0.840565 | 30 | 35 | 525 |

删除前已核实：两折 plan 的 41 个 `source_sha256` 与当时工作树**逐个一致**，
`stage0_sha256` 为 `None`。这些数字**不再进入任何排名**，只作历史留痕。

删除的目录：`/data1/decur_runs/MULTICANCER_5FOLD_RUNS/`（792 MB）。

## 口径（本轮不变）

| | 本轮 |
|---|---|
| 注意力 | `ExplicitMultiheadAttention`，float32，显式 matmul，**不调度 Flash Attention** |
| 确定性 | `torch.use_deterministic_algorithms(True)`，TF32 关闭，`PYTHONHASHSEED=0` |
| SSL 轮数 | **30**（`miib_settings.ssl_epochs`） |
| 监督轮数 | **35**（plan `settings.epochs`，随 plan 走，runner 拒绝覆盖） |
| 初始化 | 每折随机（seed 3），编码器随机权重，探针零初始化 |
| 复用 | **无**。`stage0_sha256` 为 `None`，不消费任何其他臂的检查点 |
| 选择规则 | `prespecified_last`（第 35 轮为主比较） |
| 外测 | **从未加载**（`test_evaluated: false`） |

## 队列

```bash
export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd /data1/MDeCUR-Surv-ldt
bash scripts/run_multicancer_fivefold_queue.sh --workers 1
```

- 启动：**2026-12-03T05:38:59Z**，单 worker。
- 25 折 = 5 癌种（BLCA / KIRC / LUAD / HNSC / SKCM）× fold0-4，癌种为外层循环。
- 单 worker：单个 reference 训练进程占约 28 GB 内存（本机 62 GB），并发 2 有 OOM 风险。
- 队列可恢复：已完成的折（存在 `summary.json`）会被跳过，中断后重跑同一条命令即可。
- 进度监控：`/data1/venv_cu128/bin/python scripts/monitor_multicancer_fivefold.py`

### 每折的两个阶段

1. **reference**（30 轮 stage-0 parity 训练，约 24 分钟）—— **不是第 6 臂的产物**。
   它存在只是因为 plan 需要它的模型配置、训练集拟合的分箱边界和队列输入指纹。
2. **第 6 臂**（SSL 30 轮 + 探针 35 轮，约 12.5 分钟）。

**时间**：25 折 × (24 + 12.5) 分钟 ≈ **15 小时**。

## 已完成的验证

- **25/25 折输入全部加载正常**（2026-12-03T05:04Z，
  `scripts/check_multicancer_fivefold_inputs.py --inputs /data1/decur_runs/MULTICANCER_5FOLD_INPUTS`）：

  | 癌种 | 各折 train/val | 事件（train/val） |
  |---|---|---|
  | BLCA | 303-305 / 75-77 | 101-105 / 23-27 |
  | KIRC | 390-391 / 97-98 | 91-92 / 22-23 |
  | LUAD | 365-366 / 91-92 | 105-107 / 26-27 |
  | HNSC | 348-350 / 86-88 | 112 / 28 |
  | SKCM | 310-311 / 77-78 | 131-133 / 32-34 |

- 队列清单 `--dry-run` 核对：25 个任务，癌种为外层循环，顺序正确。
- 启动时 GPU 空闲（23 MiB / 0%），内存可用 59 GB，磁盘可用 8.1 TB。

## 限制（与上一轮相同，必须随任何排名一起引用）

- **每折都是开发验证集上的分数**，不是独立测试集。队列**从未读取 outer test**。
- **RNA 矩阵在上游对整张队列矩阵做了 z-score**，验证折参与了输入统计。这是输入侧
  转导泄漏，**所有臂共享**，不影响同一癌症内的排名（`RNA_MATRIX_PROVENANCE_AUDIT_20261117.md`）。
- **病理输入是缓存 UNI v1 特征的单视图**，不是两种图像变换的双视图。
- **KIRC、HNSC、SKCM 每张切片恰好缓存 2048 个 patch**，协议预算是 4096，缺口用零填充。
- **只跑了第 6 臂。** 与其余四臂的排名仍取自经过验证的 BLCA fold0 对照，
  **对其他队列不成立**。
- 五折均值是**折级平均**（每折等权），不合并患者，所以验证队列大的折不会获得更多权重。
- **本轮数字不能与归档的 0.702060 或上一批读出臂的 0.699683 并列比较**：
  那是 legacy 注意力 + Flash Attention 口径的一次抽样，不是可复现的量
  （`MIIB_ATTENTION_NONDETERMINISM_20261201.md`）。
