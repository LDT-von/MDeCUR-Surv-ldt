# DAMI-Surv

**Dense Adaptive Decoupling with Mutual Information–Inspired Self-Supervision for Multimodal Survival Prediction**

主方法 DAMI-Surv 由 [`DAMISurv`](dense_routed_baseline.py) 实现，使用配对的 WSI 病理 patch 与 bulk RNA 预测癌症生存。先用 `--model routed_stage0` 预热，再用 `--model DAMI-Surv` 续训。旧命令 `--model routed_ru_aux` 继续可用，报告中的运行编号仍为 `routed_ru_aux`。按 [BLCA fold 0 运行说明](ROUTED_FOLD0_RUNBOOK.md) 执行。

模型比较同患者 WSI–RNA 配对和训练折错配参照的证据，在患者级和通路级用硬掩码划分共同与私有坐标。推理从参考视图读取这两类特征，输出离散时间危险率和生存曲线。预热与续训均联合优化有结局标签的逐患者生存 NLL 和八项自监督双视图相关约束。每个尺度各有病理模态内、RNA 模态内、跨模态共同坐标对齐、跨模态私有坐标去相关四项。

- `comparison_fold0.py` 生成和核验训练计划，启动预热与续训。
- `comparison_routed.py` 运行训练与开发集验证，保存检查点和预测。
- `dense_routed_baseline.py` 与 `dense_routed_layers.py` 实现双尺度模型、坐标分配和辅助目标。
- `dense_routed_runner.py` 预留错配参照并回放 R/U 检查点。

运行环境需要 PyTorch、NumPy、pandas、h5py、scikit-survival。测试另需 pytest。从本目录运行 `python -X utf8 -m pytest -q`。

项目交接见 [架构与回放](PROJECT_HANDOFF.md)，服务器归档见 [文件保留清单](FILE_RETENTION_CHECKLIST.md)。
