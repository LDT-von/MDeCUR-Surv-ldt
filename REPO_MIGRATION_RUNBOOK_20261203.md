# 换库执行手册：MDeCUR-Surv-ldt → HistoOmics-MI-Surv（2026-12-03）

## 0.1 目录改名（新增，2026-12-03 08:3x）

用户要求把**文件夹本身**改名为 `/data1/HistoOmics-MI-Surv-1`（带 `-1` 后缀，避开
已存在的 `/data1/HistoOmics-MI-Surv`——那是另一个 08:08 出现的空壳克隆）。

- 执行方式：`bash scripts/rename_repo_dir.sh`（**等五折跑完后**执行）
- 实测依据（`/tmp/mvtest` 真实 mv 实验）：Linux 下 `mv` 只改目录项名，
  进程已打开的 fd 与 cwd 跟随 inode 自动更新，进程存活正常
- 代码审查依据：`train_pathway_parity.py` 不调 git；`comparison_fold0.py` 的
  `sources()` 算的是文件**内容**哈希（`importlib.import_module(name).__file__`），
  与路径无关；`run_multicancer_fivefold_*.sh` 用
  `cd "$(dirname "${BASH_SOURCE[0]}")/.."` 相对定位
- 需连带修复：
  - 3 个关联 worktree 的 `.git` 文件（指向 `.../MDeCUR-Surv-ldt/.git/worktrees/<name>`）
  - `scripts/wait_aux_comparison.py`、`scripts/run_parity_controls.sh`、
    `search_harness/search_config.py` 里的旧路径字面量
- ⚠️ Cursor IDE 的工作区根目录与已打开终端 cwd 仍指向旧路径，改名后需重新打开


## 0. 用户决定（已确认）

| 决策项 | 结论 |
|---|---|
| 换库方式 | **只换远程指向**：`origin` 改为 `HistoOmics-MI-Surv`，本地历史与文件全部保留 |
| 原库 `MDeCUR-Surv-ldt` | **不管**（不删库、不加 legacy 远程，直接丢弃旧远程配置） |
| 新库原有 MIIB 项目（3 提交 / 9 文件） | **彻底丢弃，不留备份分支** |
| GitHub 仓库本体 | **不删除**，只把 `main` 清干净并换成当前项目内容 |
| 旧分支引用 | 保留本地 `backup/...`、`miib-arm5-fold0-retrain`、`experiment/seed15-miib`（旧库仍在 GitHub，历史可回溯） |
| 执行时机 | **等 BLCA 多癌种五折跑完**（当前 3/25）再动 |

## 1. 现状事实（2026-12-03 07:55 实测）

### 1.1 新库 `git@github.com:LDT-von/HistoOmics-MI-Surv.git`
- `ls-remote` → `b9c2ed798f6c11f5c0039a75f5b9abdf73c8512d  refs/heads/main`
- 3 个提交：`3184bdb` Initialize project README → `a055be3` Add HistoOmics-MI-Surv project files → `b9c2ed7` Connect MIIB Synergy to survival risk prediction
- 9 个文件，292 KB：`architecture.py` `training.py` `train.py` `survival.py` `data.py` `demo.py` `MIIB_ALIGNMENT.md` `README.md` `requirements.txt`
- **与当前仓库无重名文件**（当前仓库对应实现叫 `comparison_miib.py` / `comparison_miib_readout.py`）
- **与当前仓库无共同祖先**（当前 `origin/main` = `0ee93e0`，130+ 提交）

### 1.2 当前仓库 `/data1/MDeCUR-Surv-ldt`
- 工作树 52 MB，`.git` 21 MB
- 分支：`main`(= `0ee93e0`) + `backup/local-parity-controls-20261116`(= `111a241`) + `miib-arm5-fold0-retrain`(= `8ebfd10`) + `experiment/seed15-miib`(在 worktree `/data1/seed15-miib-arm5`)
- **远程分支（旧库 `origin`）共 4 个**：`origin/HEAD -> origin/main`、`origin/main`、
  `origin/backup/local-parity-controls-20261116`、`origin/miib-arm5-fold0-retrain`、
  `origin/release/blca-fold0-arms6-14-35e`
- **worktree 列表**（`.git/config` 被共享，改远程 URL 会同时影响这 3 个）：
  - `/data1/MDeCUR-Surv-ldt` → `main`
  - `/data1/arms6-14-release` → detached `4e0f3f5`
  - `/data1/routed-five-curves-f2e3978` → detached `f2e3978`
  - `/data1/seed15-miib-arm5` → `experiment/seed15-miib` (`57af14e`)
- 7 项未跟踪内容（`git status --porcelain`）：

| 路径 | 体积 | 说明 |
|---|---|---|
| `ARM6_MULTICANCER_FIVEFOLD_FULLRERUN_20261203.md` | 8 KB | 文档 |
| `results/all_arms_curves_20261203/` | 1.5 MB | 曲线图（PNG/SVG）+ 2 个 CSV |
| `results/arms4_14_curves_20261203/` | ~1.5 MB | 同上（运行中新增） |
| `results/deleted_20261203_evidence/pre_rerun_20261203/` | 12 KB | `deleted_folds_scores.csv` + `README.md` |
| `results/repro_blca_fold0_20261201/plan.json` | 220 KB | 复现 plan |
| `scripts/monitor_arm6_scores.py` | 8 KB | 监控脚本 |
| `scripts/plot_all_arms_curves.py` | 16 KB | 绘图脚本 |

  ⚠️ `.gitignore` 含 `*.csv`，所以上述目录里的 `all_arms_curves.csv` / `all_arms_last_epoch.csv` /
  `deleted_folds_scores.csv` **不会被提交**（PNG/SVG 会提交）。如需 CSV 入库须 `git add -f`。

### 1.3 写权限
- ✅ `git push --dry-run` 到新库成功（`* [new branch] HEAD -> _perm_probe_20261203`），SSH key 有效
- ❌ `gh` CLI 未安装 → **无法用 API 删除 GitHub 仓库 / 改可见性**。本方案不需要删库，故不阻塞。

## 2. 为什么必须等五折跑完

三条依赖本仓库源码的进程正在运行，改 git 配置或切换工作树会打断它们：

| PID | 命令 | 影响 |
|---|---|---|
| 372659 | `train_pathway_parity.py ... --out /data1/decur_runs/MULTICANCER_5FOLD_RUNS/blca_fold3/reference` | 直接 import 本仓库模块 |
| 337702 | 轮询 25 个 `summary.json` 后调 `scripts/summarize_multicancer_miib.py` | 用本仓库脚本 |
| 368075 | `scripts/monitor_arm6_scores.py --follow` | 用本仓库脚本 |

它们 **cwd 就是本仓库目录**，且都只读本仓库源码 + 写 `/data1/decur_runs/`。
本方案最终会做 `git push --force origin main`，虽然不改工作树文件，但
`git status`/索引操作与正在跑的任务叠加会增加风险 —— 按用户指示，等跑完再执行。

**进度判据**：`ls -d /data1/decur_runs/MULTICANCER_5FOLD_RUNS/*_fold*/summary.json | wc -l` 应为 **25**。

## 3. 执行步骤（顺序不可调换）

> 全部在 `/data1/MDeCUR-Surv-ldt` 下执行。每步都有校验点，任一步失败立即停。

### Step 0 — 前置校验
```bash
N=$(ls -d /data1/decur_runs/MULTICANCER_5FOLD_RUNS/*_fold*/summary.json 2>/dev/null | wc -l)
[ "$N" -eq 25 ] || { echo "五折未完成: $N/25，中止"; exit 1; }
pgrep -f "train_pathway_parity|summarize_multicancer|monitor_arm6" && { echo "仍有任务运行，中止"; exit 1; }
```

### Step 1 — 提交未跟踪内容（先落盘再动远程）
```bash
git add -A                       # 若需 CSV 入库，另加: git add -f results/**/*.csv
git commit -m "Add arm-6 rerun report, curve plots and monitoring scripts"
```
校验点：`git status --porcelain` 应为空。

### Step 2 — 丢弃旧远程配置
```bash
git remote remove origin
git remote add origin git@github.com:LDT-von/HistoOmics-MI-Surv.git
git remote -v                     # 期望只剩 origin → HistoOmics-MI-Surv
```
⚠️ `git remote remove origin` 会一并清掉 `refs/remotes/origin/*`（旧库的 4 个远程跟踪分支）。
本地分支 `backup/...`、`miib-arm5-fold0-retrain`、`experiment/seed15-miib` **不受影响**，
且旧库仍在 GitHub，历史随时可取回。

### Step 3 — 拉取新库 main（建立对象库）
```bash
git fetch origin main
git log --oneline -1 origin/main    # 期望 b9c2ed7
```
此时 `main` 与 `origin/main` **无共同祖先**（unrelated histories），这是预期状态。

### Step 4 — 用当前项目内容覆盖新库 main（force push）
```bash
git push --force origin main:main
```
- force push 的含义：新库 `main` 指向 `0ee93e0`(+Step 1 新提交)，原 MIIB 的 3 个提交在远端变成
  不可达对象（GitHub 会逐步 GC）。用户已确认「不备份」。
- 这是**破坏性**操作：远端 `main` 原有内容被替换。因用户已明确「彻底丢弃 / 不留备份」，
  且旧库与本仓库本地历史都还在，本地零风险。
- 校验点：
  ```bash
  git ls-remote origin refs/heads/main
  git ls-remote origin            # 期望只剩 main 一个分支（无 histoomics-miib-original）
  ```

### Step 5 — 重建 upstream 绑定
```bash
git branch --set-upstream-to=origin/main main
git status -sb                   # 期望 ## main...origin/main（无 ahead/behind）
```

### Step 6 — 复核
```bash
git ls-remote origin
git log --oneline -3
git worktree list                # 4 个 worktree 应仍在
ls /data1/MDeCUR-Surv-ldt | wc -l # 文件数应不变
```

## 4. 明确不做的事

- ❌ 不删除 GitHub 上的 `HistoOmics-MI-Surv` 仓库本体（用户选择 "not_delete_repo"）
- ❌ 不删除 GitHub 上的 `MDeCUR-Surv-ldt` 仓库本体（用户选择「不管」）
- ❌ 不留 `histoomics-miib-original` 备份分支（用户选择 "no_backup"）
- ❌ 不改 `MIIB_ALIGNMENT.md` 等 MIIB 文件进新库（它们不在当前仓库里）
- ❌ 不动 `/data1/arms6-14-release`、`/data1/routed-five-curves-f2e3978`、`/data1/seed15-miib-arm5`
  三个 worktree 的内容与提交（只共享远程配置变更）
- ❌ 不重新训练任何模型、不碰 outer test

## 5. 风险与回滚

| 风险 | 缓解 | 回滚 |
|---|---|---|
| Step 4 force push 后远端 main 的 MIIB 3 提交不可达 | 用户已确认不要；本地克隆 `/tmp/hos_check` 仍有完整副本 | `git push --force origin b9c2ed7:main` 可精确还原 |
| Step 2 删远程跟踪分支 | 旧库仍在 GitHub，`git fetch <old-url> <branch>` 可重建 | `git remote add legacy <old-url> && git fetch legacy` |
| 7 项未跟踪内容丢失 | Step 1 先提交 | `git reset --hard <pre-step1-sha>` |
| force push 被 pre-receive 拒绝 | dry-run 已验证权限；GitHub 默认允许 main force push | 换用 `+main:main` 或临时 PR |

## 6. 与历史文档的关系

- 本文档只覆盖 **换库** 这件事，不改动任何实验协议、模型实现或指标口径。
- 旧库 `MDeCUR-Surv-ldt` 的所有历史文档（`AGENTS.md` 里的各批次记录、`results/`、
  `*.md` 协议文件）随工作树一并保留在本目录，**内容与结论全部有效**，只是 GitHub 托管位置变了。
- 换库完成后需在本文件顶部追加执行结果（时间、推送 SHA、复核输出）。
