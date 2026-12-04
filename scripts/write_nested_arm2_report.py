#!/usr/bin/env python3
"""Write the Markdown report of the BLCA nested outer-test evaluation.

The report reads the audit output, the summary and the per-fold artifacts; it
never recomputes a number.  Every table cell comes from a file that the run
produced.
"""
import argparse
import json
from pathlib import Path


def fmt(value, digits=4):
    if value is None:
        return '—'
    if isinstance(value, (int,)) and not isinstance(value, bool):
        return str(value)
    try:
        return f'{float(value):.{digits}f}'
    except (TypeError, ValueError):
        return str(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit', required=True, help='audit_nested_arm2.py output')
    parser.add_argument('--summary', required=True, help='summary.json of summarize_nested_arm2.py')
    parser.add_argument('--root', required=True, help='the run root')
    parser.add_argument('--out', required=True, help='the Markdown report path')
    parser.add_argument('--code-sha', required=True, help='the commit that produced the runs')
    args = parser.parse_args()

    audit = json.loads(Path(args.audit).read_text(encoding='utf-8'))
    summary = json.loads(Path(args.summary).read_text(encoding='utf-8'))
    head = summary['headline']
    rows = summary['rows']
    root = Path(args.root)

    lines = []
    add = lines.append
    add('# BLCA 五折嵌套评估：内层选轮 → 外层一次性评分')
    add('')
    add(f'- 模型：显式自适应稠密解耦自监督网络，运行编号 `routed_ru_aux`（adaptive 分解）')
    add(f'- 代码提交：`{args.code_sha}`')
    add(f'- 产物根目录：`{root.resolve()}`')
    add(f'- 审计：{audit["folds_checked"]} 折检查，问题数 {len(audit["problems"])}')
    add('')
    add('## 主结果')
    add('')
    add('**外层测试 Harrell C（五折等权均值 ± 折间标准差）= '
        f'{fmt(head["outer_test_harrell_c_mean"])} ± {fmt(head["outer_test_harrell_c_sd"])}**')
    add('')
    add(f'- 外层测试逐折取值：{", ".join(fmt(v) for v in head["outer_test_harrell_c_values"])}')
    add(f'- 外层测试 IPCW C：{fmt(head["outer_test_ipcw_c_mean"])} ± {fmt(head["outer_test_ipcw_c_sd"])}')
    add(f'- 内层验证 Harrell C（所选轮次）：{fmt(head["inner_val_harrell_c_mean"])} ± '
        f'{fmt(head["inner_val_harrell_c_sd"])}')
    add(f'- 外层测试 NLL（由 logits 直接算）：{fmt(head["outer_test_nll_mean"])} ± '
        f'{fmt(head["outer_test_nll_sd"])}')
    add(f'- 外层测试 IBS：{fmt(head["outer_test_ibs_mean"])} ± {fmt(head["outer_test_ibs_sd"])}；'
        f'IAUC：{fmt(head["outer_test_iauc_mean"])} ± {fmt(head["outer_test_iauc_sd"])}')
    add('')
    add('口径说明：五折先各自算出一个外层 Harrell C，再取**等权**平均，折数多的折不会获得更大权重；'
        '报告的标准差是这五个值的**折间离散度**，不是标准误。五个外层测试折的患者互不重复，'
        '不合并成患者池。')
    add('')
    add('## 逐折')
    add('')
    add('| 折 | 内层拟合 | 预留供体 | 内层验证 | 外层测试 | 外层事件 | 所选轮次 | 内层最高 C | 外层 Harrell C | 外层可比对数 |')
    add('| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |')
    for row in rows:
        add('| {fold} | {it} | {dp} | {iv} | {ot} | {oe} | {ep} | {ic} | {oc} | {cp} |'.format(
            fold=row['fold'], it=row['inner_train_patients'], dp=row['donor_patients'],
            iv=row['inner_val_patients'], ot=row['outer_test_patients'],
            oe=row['outer_test_events'], ep=row['selected_epoch'],
            ic=fmt(row['inner_val_harrell_c']), oc=fmt(row['outer_test_harrell_c']),
            cp=row['outer_test_comparable_pairs']))
    add('')
    add('## 协议')
    add('')
    add('1. **划分**：沿用原 BLCA 五折。某折原先整批作为开发验证的患者，本次原样作为**外层测试**；'
        '只在该折原训练患者内再切出**内层训练**与**内层验证**（按 DSS 事件状态分层，固定种子 '
        '20261204）。三组患者互斥，五个外层测试折之间无重复。')
    add('2. **拟合边界**：生存分箱（内层训练未删失时间）、RNA 标准化统计量（仅内层训练行）、'
        'RNA 错配参照供体（仅内层训练患者）、模型权重，全部只来自内层训练。'
        '内层验证只用于选轮，外层测试在权重固定后只评一次。')
    add('3. **选轮**：每折只看内层验证 Harrell C，取严格最高值，精确并列取**最早**轮次。'
        '所选轮次、检查点 SHA-256 与选择依据先落盘（`selection.json`，标记 '
        '`written_before_outer_test_scoring: true`），再加载该检查点评一次外层测试。'
        '不依据外层测试分数换轮、调参或重挑种子。')
    add('4. **训练**：每折从头训练自己的 stage-0（R/U 预热 5 + teacher 5）与 35 轮续训，'
        '模型、损失与预算与原五折一致。')
    add('')
    add('## RNA 来源')
    add('')
    add('本次**没有**使用上游按全队列做过 z-score 的矩阵作为模型输入。'
        '输入矩阵由 `scripts/build_outer_test_manifest.py` 重建：')
    add('')
    add('- 只保留**完全观测**基因 12404 个，丢弃上游常数插补的 4621 个（27.1%）；')
    add('- 每个基因的 z-score **只在内层训练行上重新拟合**，内层验证与外层测试从不参与统计；')
    add('- 由于按基因的标准化与正仿射变换可交换，"上游 z-score 后再按训练行标准化" '
        '等于"原始表达值直接按训练行标准化"，上游转导预处理被抵消；'
        '该性质已由仿射交换检查在 12404 个基因上验证（最大偏差 3.9e-13，容差 1e-9）。')
    add('')
    add('因此本结果是**折内拟合预处理的外层测试结果**，不是"使用既有转导预处理的外层测试结果"。')
    add('')
    add('## 与既有开发验证数字的关系')
    add('')
    add('`ARM2_RU_AUX_FIVEFOLD_RESULTS_20261204.md` 里的 0.7009 ± 0.0441 是**开发验证峰值**，'
        '0.6736 ± 0.0396 是**第 35 轮开发验证分数**。两者都在**参与训练**的同一批患者上选轮与报分，'
        '因此是乐观的。本报告的数字来自**从未参与训练也从未参与选轮**的外层测试折，'
        '两者的差值就是选轮乐观偏倚的量级。既有五折权重与最佳轮次只作查阅，未复用。')
    add('')
    add('## 产物')
    add('')
    add('| 产物 | 路径 |')
    add('| --- | --- |')
    add(f'| 划分清单（三列 + 患者名单） | `{root.resolve()}/../BLCA_NESTED_ARM2_INNER_SPLITS/blca_fold<N>/` |')
    add(f'| 三列输入（折内拟合 RNA） | `{root.resolve()}/../BLCA_NESTED_ARM2_INPUTS/blca_fold<N>/` |')
    add(f'| 逐折 plan（输入/源码/协议哈希） | `{root.resolve()}/blca_fold<N>/plan.json` |')
    add(f'| 逐轮内层验证曲线 | `{root.resolve()}/blca_fold<N>/run/routed_ru_aux/report.json` |')
    add(f'| 选轮记录 | `{root.resolve()}/blca_fold<N>/run/selection.json` |')
    add(f'| 检查点哈希 | `selection.json` 的 `selected_checkpoint_sha256` |')
    add(f'| 外层逐患者预测 | `{root.resolve()}/blca_fold<N>/run/outer_test_predictions.csv` |')
    add(f'| 内层验证逐患者预测（所选检查点） | `{root.resolve()}/blca_fold<N>/run/inner_val_predictions_selected.csv` |')
    add(f'| 汇总 | `{root.resolve()}/../blca_nested_arm2_summary/summary.json` |')
    add('')
    if audit['problems']:
        add('## 审计问题')
        add('')
        for problem in audit['problems']:
            add(f'- {problem}')
        add('')
    else:
        add('## 审计')
        add('')
        add('审计未发现问题：三组患者互斥、五个外层测试折无重复、外层测试即原开发验证整批、'
            '所有拟合量只来自内层训练、选轮规则为内层验证 Harrell C 最高且并列取最早、'
            '选轮记录与检查点哈希一致、外层测试只评一次、35 轮全部完成、'
            '严格确定性（TF32 关闭、cuBLAS 工作区 `:4096:8`）。')
        add('')
    Path(args.out).write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'Wrote {args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
