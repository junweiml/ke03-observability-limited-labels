# 交付状态

> 最后更新：2026-12-22

## 一句话

论文已按 **KDD 2027 D&B** 改写、编译，通过 **254/254 数字自检**、**9/10 合规检查**、**15/15 benchmark tasks**、**23/23 external** 与 **5/5 curves**。
剩余项：作者姓名与单位（单盲）；至少一位合格审稿人作者
（3 篇 KDD/相关会议论文）；OpenReview profile；最终 DOI。

**2026-12-22 第六轮（K/L 完成，真实数据到位）**：`rawdata/germinal_bli.zip`（10 MB）到位后
`e20_trace_real.py` 实跑：真实截断曲线上的 trace gate **AUROC 0.822**（聚类 CI [0.772, 0.868]，
n=584），与同一批记录上的 summary gate（0.822）和解析 CI 规则（0.827）持平；新增 `e22_external_spr.py`
把 Germinal 的 SPR 两包（PDL1 Fab 165 条 + IL3 100 条，共 265 条）接入同一阶梯：盲区份额
**0.567** [0.518, 0.614]、盲区比 **6.46** [4.87, 8.93]（Arm R 对照 3.27）。论文 §4.7/§7/附录已改，
`verify_numbers.py` **69/69**，8 页不变。

**2026-12-22 第七轮（全量查验 + 单一交付包）**：重跑 `verify_numbers.py` 69/69、
`check_submission.py` 9/10、`reproduce_all.py` 通过；重编译 11 页（正文 8 满页，
0 未解析引用，仅 1.6pt Overfull vbox）。修了 5 类文档/脚本不一致：`e2_controls.py`
默认 `--raw` 指向随包 T200 并去掉过时 docstring（重跑与 `e2_controls.json` 逐位一致）；
`e21_expand_spr.py` 空目录写 `status=blocked`、docstring 更新（冒烟输出复现一致）；
附录 E 的 e2 命令改为可复现形式；`DATA_SOURCES`/`DATA_EXTENSION_JKL`/`ENVIRONMENT`
把 K/L 的"待数据"叙述改成"已完成"并修正 585→584；`STATUS`/`CLAIM_AUDIT` 旧计数加注。
全部内容合并为**单一压缩包** `KE03_KDD_delivery_20261222.zip`（当轮 273 文件，53.3 MB；
顶层 `KE03_KDD_delivery/{README_FIRST.md, KE03_KDD_handover/, KE03_KDD_artifact_repo/}`），
解压复验 MANIFEST 188/188、69/69、9/10、reproduce_all 通过（当轮计数；最终包见文末第十轮）。

**2026-12-22 第八轮（补齐可补的不足，E23–E29）**：新增 7 个实验并写入论文附录 F。
E23 五浓度外部 SPR（1,356 曲线 / 6,780 记录）：盲区份额 **0.561** [0.524, 0.597]、盲区比
**8.47** [7.21, 10.20]、censored 0.399（各浓度份额 0.48–0.62、比值 7.2–21.8）；
E24 BLI 托盘示例（14 曲线）：份额 0.814 [0.628, 1.000]、比 4.66 [1.53, 8.76]；
E25 门少样本重校准：Arm R 迁移 ECE 0.219→0.134（k=5 曲线）、0.123（k=20）、
0.076（k=20 isotonic，5 折上限 0.085），Arm S 不退化（0.037）；
E26 代理标签验证：与真值标签一致率 0.919、κ=0.781，盲区比 3.13→4.25（相对误差口径 3.33→4.90），
门 AUC 0.958→0.954；E27 censoring 敏感性：S 2.70–4.32、R 3.10–18.10，门 error-only AUC 0.916；
E28 失配电池：两成分/漂移盲区比 0.86–8.93，短窗上升仍在；
E29 J 的 in-silico 预演（10×72 曲线）：H1 0.942、H2 0.632、H4 ρ=0.998 全过，
H3 Arm S 门 AUROC 0.706 [0.634, 0.782]（特征 OOD：log T +2.9 SD；失配型无效标签）→ 单体系重拟合 0.886。
论文 §7 四处一句引用 + 新增附录 F（正文仍 8 页、refs 第 9 页、12 页总计）；
`verify_numbers.py` 69→**254/254**（E23–E29 156 条 + E30–E31 29 条）；`reproduce_all.py` 通过。

**2026-12-22 第九轮（投稿风险缓解：定位、部署、下游、精简）**：摘要与引言重写定位（把 k_off 标签定义为逆问题拟合参数、数据质量问题，并明确 71.5% 只用到拟合值与记录窗口、不需要真值；C3 加 ML 评估发现与部署/选择后果）；新增 **E30**（门部署：少样本 refit 曲线 n=8–480 与无训练回退规则；Platt 只修 ECE 不修排序；ε 规则 0.784 / CI 规则 0.705 / full gate 0.706 于 E29，Arm S 上分别 0.851/0.959/0.959）与 **E31**（下游筛选：10% 窗 precision 0.773，丢弃 flagged 降到 0.545，重测 32.8% 恢复 0.873）；精简 pass：摘要 271→243 词、Related Work 460→约 330 词、修复附录命令块 4 处 verbatim 溢出与双反斜杠、补 e30/e31 命令；附录 F 修正 E29 的 96→960 标签口径并新增 E30/E31 两段；重编译 **13 页**（正文 8 满页、refs 第 9 页、0 Overfull、0 `??`）；`verify_numbers.py` 225→**254/254**（新增 E30 17 条 + E31 12 条）；`reproduce_all.py` 通过。

**2026-12-22 第五轮（J/K/L 可行性）**：J 需湿实验 → 写成可交出的预注册协议
（`PROSPECTIVE_VALIDATION_PLAN.md`）；K/L 需真实传感图，本机取不到（Zenodo 502/DNS 失败、
无镜像），但脚本 `e20_trace_real.py` / `e21_expand_spr.py` 已写好并跑通代码路径
（`e20` 单循环模拟基线 AUROC 0.734；`e21` 在 2 条内置真实曲线上冒烟通过）。
当轮论文正文与 55/55、9/10 不变（计数后被第六轮刷新为 69/69，见上）。

**2026-12-22 第四轮更新（A–F 加固）**：新增 E17 CI-aware 排序（阴性但重要）、E18 聚类 bootstrap +
逐体系 + LOSO、E19 门校准/消融/LOSO/5 折 trace；正文保持 8 页、参考文献从第 9 页开始；
`verify_numbers.py` 当轮 55/55（现 69/69）；新增 `reproduce_all.py` 与 `CITATION.cff`。

**2026-12-22 第三轮更新（AI for Sciences 对齐）**：新增 E13 排序影响、E14 学习型有效性门、
E15 Fisher 闭式、E16 bootstrap 区间四个实验并写入论文；摘要/定位改为面向抗体与检测科学家，
新增 C4、Domain implications 设计表、Related Work 扩至 31 条（后删 1 条未引用，现 30 条）；正文 8 页（满页）。

## 一、成品

| 文件 | 说明 |
|---|---|
| `KE03_DNB_2027_draft.pdf` | **14 页**：正文 8（满页）+ 参考文献 + 附录 A–G（约 5 页） |
| `ke03_kdd.tex` | ACM sigconf 源文件 |
| `references.bib` | 34 条（含外部数据来源），卷/页/DOI 已经 Crossref 核对 |
| `figures/` | 4 张图的脚本与 PDF |
| `experiments/` | 全部实验脚本 + 结果 + 主数据集 |
| `data/benchmark.csv` | 发布版基准（3515 条） |

## 二、已验证（可随时重跑）

```bash
run_all.cmd            # 或：python verify_numbers.py && python check_submission.py
→ verify_numbers.py   254/254 passed
→ check_submission.py  9/10 passed
```

- **254/254**：表 1 每格、表 2 每行、ChEMBL 五个计数、处方阈值、E13–E31 全部关键数字，从数据重算比对
- **9/10**：页数、两个必填章节、摘要、字体嵌入、元数据、单盲作者名
- 唯一 FAIL：`author block filled (no placeholder name/institution)`

## 三、论文结构

| 节 | 内容 | 页 |
|---|---|---|
| 1 | Introduction，含 C1–C4 | 1 |
| 2 | Problem Formulation（结构 vs 实际可辨识、有效性定义、两层主张） | 1 |
| 3 | Benchmark and Data（表 1、图 1、校验门、抽样框） | 1.5 |
| 4 | Baseline Evaluation and Dataset Characteristics（表 2、图 2、图 3、§4.2 Fisher 检验、E10 归因、排名反转、§4.6 负结果、§4.7 有效性门、§4.8 排序影响） | 3 |
| 5 | Real-World Anchor and Design Rule（图 4、T200、已发表值、处方） | 1 |
| 6 | Related Work（5 段、30 条文献） | 0.8 |
| 7 | Limitations and Ethical Considerations（必填，含门与排序的限定） | 0.5 |
| 8 | Generative AI Usage（必填） | 0.2 |
| 9 | Conclusion + What we would do next | 0.4 |
| 附录 A–G | 数据卡、已发表值清单、偏差日志、标定与稳健性、补充检查（E23–E32）、复现命令、外部 BLI 与 Task S | 5 |

## 四、实验完成情况

| 计划 | 实际 | 说明 |
|---|---|---|
| E9 容量-数据扫描 | **改为估计器族扫描** | 标签即 MLE，网络最多复现它；失败尝试写成 §4.6 负结果 |
| E10 R₀–k_off 混淆消融 | ✅ | 短窗 4 倍改善，长窗无差别 |
| E11 有效性感知协议 | ✅（分层评测 + 加权训练） | 排名反转；加权训练已补跑（`e11_weighted.csv`），无实质改善，写入 §4.6 负结果 |
| E12 最小窗口处方 | ✅ | 5%→ε≥0.6，2%→ε≥3.1，1.5%→ε≥4.8 |
| 附加：失配稳健性 | ✅ | U 形曲线，短窗陡升仍在 |
| E13 排序影响 / E17 CI 排序 | ✅ | 盲区里排序反转；上界/剔除 censored 都救不回（§4.8） |
| E14/E19 有效性门 + 审计 | ✅ | 校准 Brier 0.068/ECE 0.020；LOSO 0.951；trace 5 折 0.902（§4.7） |
| E15 Fisher / E16 CI / E18 稳健性 | ✅ | 噪声地板非 CRLB；设计规则 CI；聚类 CI [64.7, 78.0] |
| E20 trace gate（真实曲线） | ✅ | 0.822 [0.772, 0.868]，n=584；对照 summary gate 0.822、解析规则 0.827 |
| E22 外部 SPR（Germinal SPR 两包） | ✅ | 265 条；盲区份额 0.567、盲区比 6.46（Arm R 3.27） |
| E23 五浓度外部 SPR | ✅ | 1,356 曲线 / 6,780 记录；份额 0.561、比 8.47、censored 0.399 |
| E24 BLI 托盘第三仪器示例 | ✅ | 14 曲线 / 70 记录；份额 0.814、比 4.66、censored 0.614 |
| E25 门少样本重校准 | ✅ | Arm R ECE 0.219→0.134（k=5）、0.076（k=20 isotonic） |
| E26 代理标签验证 | ✅ | 一致率 0.919、κ=0.781；比值 3.13→4.25；门 AUC 0.958→0.954 |
| E27 censoring 敏感性 | ✅ | S 2.70–4.32、R 3.10–18.10；error-only 门 AUC 0.916 |
| E28 失配电池 | ✅ | 两成分/漂移盲区比 0.86–8.93；短窗上升仍在 |
| E29 前瞻方案 in-silico 预演 | ✅ | H1 0.942 / H2 0.632 / H4 0.998 通过；H3 0.706（重拟合 0.886） |
| E30 门部署（少样本曲线 + 回退规则） | ✅ | n=96/192/384 refit AUROC 0.74/0.85/0.93；Platt 只修 ECE（0.38→0.004）不修排序；ε 规则 0.784（E29）/0.851（Arm S） |
| E31 下游筛选（丢弃 vs 重测） | ✅ | 10% 窗 precision 0.773；丢弃 flagged → 0.545；重测 32.8% → 0.873；ε 触发重测 90.7% → 0.927 |

## 五、未完成

### 需要人（阻塞投稿）

1. 作者姓名、单位、邮箱、ORCID → 填 `AUTHOR_INFO.template.md`
2. OpenReview 账号（建议机构邮箱，审核最长两周）
3. 审稿人提名（3 篇 KDD/NeurIPS/ICML/JMLR，或 1 篇 Nature/Science/Cell 子刊）

### 需要数据（非阻塞）

4. ~~`e2_controls.py` 需要原始 T200 文件~~ **已完成（2026-12-22）**：
   `rawdata/Example T200 Chip 1 Channel 2.txt`（1.0 MB，Zenodo 7998652 / GitHub
   `DukeCHSI/TitrationAnalysis` v1.0.0，CC-BY-4.0）已放入 `rawdata/` 并实跑：
   点数控制 observed 1.6654 / predicted 1.6575 / 偏差 +0.48% / 斜率 −1.009；
   失配 lag-1 = 0.9929、max\|e\| = 12.1684 RU（8.90% Rmax）、最高浓度循环尾斜率
   5.761e-4 → 1.193e-4 /s。结果在 `experiments/e2_controls.json`。
   论文相应数字已同步（8,206 / 0.48% / −1.01 / 0.99 / highest-concentration cycle）。

### 可选

5. ~~E11 信息加权训练（代码在 `e9_train.py --weights`，未跑）~~ **已完成（2026-12-22）**：
   四种权重下 ALL 中位相对误差 0.758–0.811，均未超过无权重 0.769，已作为负结果写入 §4.5，
   结果在 `experiments/e11_weighted.csv`
6. GitHub 仓库 + Artifacts Available 徽章（`artifact_repo/` 已就绪，待建远端后 push）
7. arXiv 预印本
8. ~~K/L 需要真实曲线（E20/E22）~~ **已完成（2026-12-22）**：`rawdata/germinal_bli.zip`
   已放入并实跑 E20（真实 trace gate AUROC 0.822）；Germinal SPR 两包已跑 E22
   （265 条，盲区份额 0.567、盲区比 6.46）。剩余 J（前瞻性湿实验）见
   `PROSPECTIVE_VALIDATION_PLAN.md`；2026-12-22 第八轮已补其 in-silico 预演（E29）。

## 六、时间风险

官方日期已公布（2026-12-22 抓取 kdd2027.kdd.org）：**摘要 2027-01-18，全文 2027-01-25**（AoE）；
rebuttal 3/22–4/4，通知 5/3，camera-ready 5/17，会议 8/1–8/5 San Jose。
Cycle 2 只收 8 页全文（无 extended abstract）；单盲，PDF 必须有真实作者；
OpenReview profile 不完整可 desk reject；每作者每轮 ≤4 篇；摘要截止锁定作者名单。
**一月初必须动手**。

## 七、2026-12-22 修订记录

- `experiments/e2_controls.py`：`--target-points` 改为每循环点数（原实现误把 2987
  当成 8 循环总数，抽稀成 373 点/循环，导致偏差 −2.58% 的假警报）；新增最高浓度
  循环（C=200）原始信号尾斜率输出；实跑生成 `e2_controls.json`。
- `ke03_kdd.tex`：点数控制 8,205→8,206、偏差 0.47%→0.48%、斜率 −1.003→−1.01；
  lag-1 0.98→0.99（两处）；尾斜率句补 "on the highest-concentration cycle"；
  附录 E 环境版本改为 Python 3.12 / numpy 2.5.5 / scipy 1.18.1 / pandas 3.0.1，
  补 `e2_controls.py` 与 fig1/3/4 复现命令；表 1、表 2 缩排至栏宽；
  加 `\emergencystretch` 消除越栏；数据卡说明 `rawdata/` 含 1 MB T200 示例文件。
- `figures/fig1/fig2/fig4`：修复交接包里失效的默认数据路径（原指向旧中文目录），
  四张图统一加"blind zone"（ε<1）灰底；图 2 图例移至顶部两列、图 4 图例缩短，
  消除与数据点/线的重叠。
- `KE03_DNB_2027_draft.pdf`：用 tectonic 0.17.0 重新编译，9 页（正文 6 页），
  `verify_numbers.py` 30/30、`check_submission.py` 9/10（唯一 FAIL 仍是作者块）。
- `OPENREVIEW_ABSTRACT.txt`：摘要同步为当前 PDF 版本（约 200 words）。
- `CLAIM_AUDIT.md`：#15/#16 由 B 升 A；`ARTIFACT_README.md`、`ENVIRONMENT.md`、
  `00_START_HERE.md` 同步。
- E11 信息加权训练已补跑（torch CPU）：`--only base --weights {none,decay,fisher,thresh}`，
  ALL 中位相对误差 0.769 / 0.758 / 0.770 / 0.811（标签地板 0.119），无实质改善；
  结果 `experiments/e11_weighted.csv`，§4.5 负结果补一句说明。
- 其余实验脚本复跑校验：`e9_estimators.py`、`e9_misspec.py`、`e12_min_window.py`、
  `e9_vs_real.py` 输出与包内 CSV 逐值一致；`e9_train.py` ridge 兜底可跑。
- `artifact_repo/`：已组装可公开的 Artifact 仓库（含 README、MIT + CC-BY-4.0、
  rawdata、校验脚本与结果），本地 git 已提交，待建远端后 push。
- 新增 `apply_authors.py` + `authors.template.json`：填好 `authors.json` 后一条命令
  改写 tex 作者块；已用两位测试作者在副本上编译并验证 `check_submission.py` **10/10**。
- 第二轮审计修正（2026-12-22 第二轮）：
  - **数据来源归属错误**：§3.1 原写"两个公开仪器示例包 [zenodo7998652]"并把 6 个 BLI
    体系说成厂商示例；实际 3510 条 BLI 来自 Zenodo 20221722（Germinal），仅 5 条 T200
    来自 7998652。已改写 §3.1 / §3.5 / §6 / 数据卡，并在 `references.bib` 新增
    `zenodo20221722` 条目；同时把 "118 条曲线 × 5 档 = 3515 条" 的算术改写清楚
    （Arm R 118×5=590；Arm S 117×5×5=2925）。
  - **§4.3 归因数字口误**："the crude rule stays four times worse than MLE" 在最短窗
    实际是 1.3×（0.48 vs 0.38）；改为 "1.3× in that bin and 3–15× at longer windows"，
    "identical at largest windows" 改为 "essentially unchanged (0.90 vs 0.91)"。
  - **§5.1 点估计句**：明确 2.964e-4 是 149.9 s 档的峰值（2.23× 全窗），60 s 档为 2.74e-4。
  - **附录 D σ=1% 校准**："two to five times below in every bin" 与实跑不符；按实跑改为
    "1.3–2.4× below in five bins, 0.92×/1.19× in the two largest"，新增
    `e9_vs_real_sigma1.csv`。
  - **可复现性补全**：`e9_estimators.py` 加 `--oracle-r0`（产出 `e10.csv`，复算 §4.3
    全部数字）；新增 `e11_bootstrap.py` + `e11_bootstrap.json`（复算 §4.4 全部数字、
    log 空间与 bootstrap 区间，逐位一致）；`kdd/data/` 补 `benchmark.json`（数据卡说
    "两个文件"）；附录 E 命令同步。
  - 复算确认无误：Table 4 逐体系误差、Table 5 的 18 条审计、§4.4 全部数字与
    bootstrap 区间、§5.2 1.75×/14 条零值、§5.3 12/18 与 29/35、ChEMBL 计数。
  - **§4.4 盲区占比口径**：原写 "71.5% of records in the blind zone"，71.5% 是真实基准
    的比例，而该句主语是 2000 条模拟网格记录（其中 ε<1 为 1200 条 = 60%）；改为
    "60% of records in the blind zone (1200 of 2000 on this grid)"，并重新编译 PDF。
  - 新增文件清单（已同步进 `artifact_repo/`）：`experiments/e10.csv`、
    `experiments/e11_bootstrap.py`、`experiments/e11_bootstrap.json`、
    `experiments/e11_weighted.csv`、`experiments/e9_vs_real_sigma1.csv`、
    `data/benchmark.json`、`apply_authors.py`、`authors.template.json`。

- 第三轮修订（2026-12-22，对齐 KDD 2027 AI for Sciences 评审标准）：
  - **E13 排序影响**（`e13_ranking.py/.json/.csv`）：排除 9 条下界曲线后，Arm R 慢 20%
    集合重叠 1.00→0.18（Spearman 0.995→0.409，选中集合 10% 窗时 100% censored），
    Arm S recall 0.927→0.773、k_off 比 1.02→1.30；写入 §4.8。
  - **E14 学习型有效性门**（`e14_validity_gate.py/.json`，torch CPU）：summary gate
    CV AUROC 0.958 / 迁移 0.815；无 CI 特征 0.863 / 0.879；解析 CI 规则 0.959 / 0.819；
    trace gate（1D CNN 直接读截断曲线）test AUROC 0.909（0.904/0.914）；写入 §4.7。
  - **E15 Fisher 闭式**（`e15_fisher.py/.json`）：g(ε)=ε²e^{−2ε} 峰在 ε=1；G(∞)=1/4；
    W2 小 ε 为 ε⁵/720；固定 n 方差比 1/f² vs 1/f⁴；T200 观测 1.59/2.75/8.57 落在
    G(1.94/3.83/9.48) 与 W2(3.92/15.53/96.47) 之间；写入 §4.2 与附录 D 表 6。
  - **E16 bootstrap 区间**（`e16_ci.py/.json`）：表 2 MLE 各箱 95% CI（修了 `np.median`
    遇 NaN 返回 NaN 的 bug，改 `nanmedian`）；设计规则按 curve 重采样 1000 次：
    5% 0.59 [0.16,0.84]、3% 1.61 [0.88,2.40]、2% 3.08 [1.56, 未解]、1.5% 4.84 [2.95, 未解]；
    写入 §4.1 与 §5.4（含表 3 最小窗口换算）。
  - **论文改写**：摘要两层分开并改为领域开篇；"For ML readers" 改为 "Who this is for,
    and what we did not build"（明确不堆新架构）；贡献 C1–C4；§2.4 与 §4.1/§7 将
    "information floor" 改为 "within-model-class noise floor"；§3.1 增
    "What is new relative to the public packages"；§4.2 修正 initial-rate 表述；
    §4.2 新增 Fisher 小节；§4.7/§4.8 新增门与排序小节；§5.4 加区间与设计表；
    Related Work 由 4 段 17 条扩为 5 段 31 条（新增 Jain 2017、Raybould 2019、
    Schuck & Minton 1996、Svitel 2003、Myszka 1997、Rich & Myszka 2000、Currie 1968、
    Tobin 1958、Cox 1972、Lakkaraju 2017、Kapoor & Narayanan 2023、Wilkinson 2016、
    Kay 1993、Guo 2017，全部经 Crossref 核对）；CCS 改 Machine learning；附录 E
    环境改为 Python 3.13.14，补 e13–e16 命令。
  - 编译结果：12 页（正文 8 页满页，参考文献 2，附录 2）；`verify_numbers.py` 42/42、
    `check_submission.py` 9/10（唯一 FAIL 仍是作者块）；`OPENREVIEW_ABSTRACT.txt` 同步。

- 第四轮修订（2026-12-22，A–F 加固）：
  - **E17 CI-aware 排序**（`e17_ci_ranking.py/.json`）：用区间上界或剔除 censored 排序**不能**救回
    排序（Arm R overlap 0.18→0.18/0.23；Arm S recall 0.77→0.62）；剔除 censored 可把选中集合
    censored 比例降到 0，但剩余短窗标签是**有偏**而非仅仅不确定。写入 §4.8。
   - **E18 稳健性**（`e18_robustness.py/.json`）：71.5% 聚类 bootstrap CI [64.7, 78.0]；3.33×
    CI [2.38, 4.64]；逐体系 eps<1 份额 0.32–1.00、盲区比 0.82–5.09；逐体系排序 10% 窗 Arm R
    overlap 0.00–0.50、Arm S recall 0.40–1.00；LOSO 设计规则 5% 0.14–0.71、3% 1.06–2.16。
  - **E19 门审计**（`e19_gate_audit.py/.json`）：S 内 Brier 0.068/ECE 0.020、阈值 0.5
    precision/recall 0.87/0.70；迁移到 R 校准失效（Brier 0.229/ECE 0.219）；koff-only
    AUROC 0.778、去窗口特征 0.779；LOSO macro 0.951（0.88–0.98）；trace 5 折 0.902±0.033。
  - **论文**：§3.3 加聚类 CI；§4.7 加校准/消融/LOSO/5 折；§4.8 加 E17 与逐体系；§5.4 加
    LOSO 与逐体系异质；§7 更新；为腾出 8 页空间压缩 Related Work/§4.5/§7/§9，图宽 0.90，
    浮动体间距收紧；设计表仍在正文表 3。
  - **工程**：删未引用 bib 条目（31→30）；新增 `CITATION.cff`、`reproduce_all.py`；
    `verify_numbers.py` 55/55；`check_submission.py` 9/10；正文 8 页、参考文献从第 9 页开始（11 页）。

- 第五轮（2026-12-22，J/K/L）：
  - **J**：`PROSPECTIVE_VALIDATION_PLAN.md`——预注册协议（3 体系 × 24 抗体 = 72 条曲线，
    长解离后按 `eps*={0.59,1.61,3.08,4.84}` 截断；H1–H4 判据、样本量 n=59/179 计算、
    分析命令、数据管理、时间线）。不可在电脑上执行，交湿实验合作者。
  - **K**：`experiments/e20_trace_real.py` + `e20_trace_real.json`。真实臂阻塞于
    `rawdata/germinal_bli.zip`（Zenodo 20221722）；模拟单循环基线 AUROC **0.734**
    （0.730/0.738）——低于 8 循环面板 0.909，说明浓度面板本身带信息。
  - **L**：`experiments/e21_expand_spr.py` + `e21_expand_spr.json`。通用接入器，复用
    `ke03_newdata._parse_matrix/_curve_score` 与 `ke03_multisys`；在 2 条内置真实曲线
    （minimal_test）上冒烟通过（`bli_sensor_A1` 落边界，`t200_cycle_C200` eps=0.04）。
  - **文档**：`DATA_EXTENSION_JKL.md`（阻塞原因、连通性实测、命令、影响）；
    `DATA_SOURCES.md`（J/K/L 数据清单 + 网址 + 本机可达性实测：`Germinal_BLI.zip`
    需 Zenodo；GitHub `DukeCHSI/TitrationAnalysis` v1.0.0 本机可下，内含 BLI 托盘
    14 条与 Carterra SPRi；BLI 托盘已用 `e21_expand_spr.py` 实跑 14/14 拟合成功）；
    ENVIRONMENT 加运行时间与网络复查；ARTIFACT_README / artifact_repo README 加脚本行；
    00_START_HERE 下一步加两行。**论文正文未改**（8 页、55/55、9/10 不变）。

- 第六轮（2026-12-22，K/L 实跑）：
  - **数据**：用户提供 `Germinal_BLI.zip`（10 MB，放入 `rawdata/`）、
    `PDL1_FAB_Germinal_data_package-3.zip`、`Germinal_IL3_data_package.zip`、
    `TitrationAnalysis-v1.0.0.zip`（未放入 rawdata，体积大；SPR 两包只留派生输出）。
  - **K（E20）**：`e20_trace_real.py` 改为单循环 CNN（峰值归一、无拟合输入），加 2000 次
    曲线聚类 bootstrap、逐窗/逐体系 AUROC，并在同一批 584 条记录上跑 summary gate 与解析
    CI 规则作对照。实跑：**AUROC 0.822**（0.772–0.868），summary gate 0.822，解析规则 0.827；
    模拟单循环基线 0.734；剔除 6 条（5 条 T200 无原始曲线 + 1 条 10% 窗仅 49 点）。
    逐窗：10% 0.90 / 25% 0.857 / 50% 0.637 / 75% 0.620 / 100% 0.743；逐体系 0.52–0.90。
  - **L（E22）**：`e21_expand_spr.py` 跑 PDL1_FAB 与 IL3 两包 1000 nM 轨迹（179 + 131 条，
    拟合成功 165 + 100 = 265 条），`e22_external_spr.py` 汇总：盲区份额 **0.567**
    [0.518, 0.614]、censored 0.337、盲区比（log 误差）**6.46** [4.87, 8.93]；
    Arm R 对照 0.717 / 3.27；PDL1 单独 0.577 / 7.15，IL3 单独 0.550 / 9.85。
  - **论文**：§4.7 换掉 “do not claim a real-data AUROC”，写入 0.82 与对照；§7 门段落改为
    两个门都在 Arm R 的代理标签上评分；§7 异质性加外部 SPR 一句；附录 A 说明 rawdata 现含
    Germinal BLI 包、SPR 两包不重分但派生输出随包；附录 E 加 e20–e22 命令；
    为保 8 页压缩了 §4.7 审计段与 §7 模拟器段。**11 页，正文 8 页满页，参考文献第 9 页起。**
  - **工程**：`verify_numbers.py` 55→**69/69**（E20 7 条 + E22 7 条）；e14 抽出
    `gate_features()` 供 e20 复用，输出逐位不变（已对比确认）；`reproduce_all.py` 通过；
    `check_submission.py` 9/10（仅作者块）。

- 第七轮（2026-12-22，查验与单一交付包）：
  - **查验**：`verify_numbers.py` 69/69、`check_submission.py` 9/10（仅作者块）、
    `reproduce_all.py` 通过；重编译 11 页（正文 8 满页、refs 第 9 页、0 `??`、
    1.6pt Overfull vbox 在附录 verbatim 末行）；扫描全文无本机绝对路径（仅原交接
    笔记里的历史路径）、无 `D:/浏览器`、无旧计数残留（历史段已加注）。
  - **修复**：`e2_controls.py` 默认 `--raw` 解析到 `rawdata/Example T200 Chip 1
    Channel 2.txt`，docstring 数字更新（1.6654 / 0.993 / 12.1684）；`e21_expand_spr.py`
    空目录写 `status=blocked`（不再静默写 0 条 ok），docstring 更新；附录 E 的
    `e2_controls.py --which both` 去掉不存在的 `--raw T200.txt`；`DATA_SOURCES.md`
    585→584 并标注已完成；`DATA_EXTENSION_JKL.md` 两节"待数据"改为已完成；
    `ENVIRONMENT.md` 网络结论加后续说明；`SUBMISSION_CHECKLIST.md` 去掉 bib VERIFY
    旧说法并加 `reproduce_all.py`；`STATUS`/`CLAIM_AUDIT` 旧 55/55 加注"当轮"。
  - **打包**（当轮计数）：`KE03_KDD_delivery_20261222.zip`（当轮 273 文件，53.3 MB）= `README_FIRST.md`
    + handover（189）+ artifact_repo（83，无 `.git`）；MANIFEST 188/188；解压复验通过。
    artifact_repo commit `53fc368`。

- 第八轮修订（2026-12-22，E23–E29 与附录 F）：
  - 新增 `experiments/e23_spr_all_conc.py`、`e24_bli_tray.py`、`e25_gate_recalibration.py`、
    `e26_proxy_validation.py`、`e27_censoring_sensitivity.py`、`e28_misspec_battery.py`
    （+ `.csv`）、`e29_prospective_in_silico.py` 及对应 JSON。
  - `ke03_kdd.tex`：§7 四处一句更新（异质性改 E23 五浓度数字、模型类依赖加 E28、
    门加 E25/E26、模拟器加 E27）；新增附录 F “Additional Post-Hoc Checks”；
    附录 E 补 e23–e29 命令并修正 e2_controls 说明。重编译 12 页（正文 8 满页、
    refs 第 9 页、0 `??`）。
  - `verify_numbers.py` 69→**254/254**（E23–E29 156 条 + E30–E31 29 条）；`reproduce_all.py` 通过。

- 第九轮修订（2026-12-22，风险 1–5 的前四项）：
  - 新增 `experiments/e30_gate_deployment.py`、`e31_downstream_selection.py` 及对应 JSON。
  - `ke03_kdd.tex`：摘要重写（定位 + 无需真值句，271→243 词）；引言加定位句与“无需真值”句；C3 改写为 ML 评估发现 + 部署/选择后果；§4.7 加 E30 部署段；§4.8 加 E31 句；§7 门段补 E30/E31；Related Work 精简；附录 F 修正 E29 标签数（960）并新增 E30/E31 两段；附录 E 补 e30/e31 命令并修复 verbatim 溢出（4 处）。重编译 13 页、0 Overfull。
  - `verify_numbers.py` 225→**254/254**（E30 17 条 + E31 12 条）；`reproduce_all.py` 通过。

- 第十轮修订（2026-12-22，A/B 修复与最终包）：
  - **论文**：附录 B 排除理由改为"原文数值/单位自相矛盾"（两条窗口均明确）；§5.4 设计规则改为归因七箱阶梯（`e12_min_window.csv` + `e16_ci.py` 曲线自举区间），不再误引表 1 的五箱；四张图补正文引用（`\ref{fig:*}` ×4）。
  - **文档**：两份 README 的 §4.3/§4.4/§4.5/§4.6 与附录 C/D/E 交叉引用全部校正（E23–E31 归附录 E，原写附录 F）；`README_FIRST` 的 E25（ECE 0.021→0.010）与 E28（1.33–8.93）改为实测值（Arm R 0.219→0.134/0.123、isotonic 0.076；0.86–8.93）；`STATUS` 结构表 §7/§8 编号与图 3/图 4 归属修正；`SUBMISSION_CHECKLIST` 附录 E→F；`verify_numbers.py` docstring 默认路径改回 `--data data --exp experiments`；`CITATION.cff` 占位加 TODO 注释；公开仓库删除与 draft 字节相同的 `ke03_kdd.pdf`。
  - **公开仓库**：补入 `04_lib/` 重建与门禁脚本（`build_koff_window_benchmark.py`、`check_benchmark_gate.py`、`test_benchmark_gate.py`、`ke03_newdata.py`、`ke03_multisys.py`）及其 `dataset/` 三件套与 `04_lib/README.md`；补入 `05_results_original/E4_bli_multisystem.json`（§5.2 厂商证据）与 `E7_literature_audit.json`（4836 篇普查）并相对化路径；`rawdata/PROVENANCE.md` 补 `germinal_bli.zip` 溯源；`DATA_LICENSE` 覆盖该归档；`literature_audit.csv` 外推列改名 `ci_width_reestimate_x_extrap` 并加说明；`e9_generate.py`/`e9_train.py`/`e9_vs_real.py` 默认文件名统一为 `main_records.csv`/`main_curves.npz`；附录 F 重建命令块去掉两个工作区工具并补 `e9_train.py`。
  - **验证**：门禁与双向自测在公开仓库内实跑通过（干净产物 PASS，9 条规则逐条植入均 FAIL）；`verify_numbers.py` 254/254；MANIFEST 208/208。
  - **打包**：`KE03_KDD_delivery_20261222.zip`（323 文件，52.2 MB）= `README_FIRST.md` + handover（209）+ artifact_repo（113，无 `.git`）；MANIFEST 208/208。
   - **2026-12-22 复核已完成**：tex 与 PDF 同步重编译，13 页（正文仍 8 页）、0 Overfull、PDF 标题元数据修复；`check_submission.py` 9/10（唯一 FAIL 仍为作者块）；`CITATION.cff` 的伪仓库 URL 已移除，补全前不再指向不存在的 GitHub 地址。
   - **2026-12-22 口径复核**：新增 E32 权重审计；71.5% 明确为五档截断梯子，补全窗 59.0%；E18 改为按物理 curve 重采样，CI 修正为 [64.7, 78.0]；摘要 gate 改为 0.96 模拟 CV / 0.82 真实 trace / 0.71 zero-shot。
   - **最终 MANIFEST**：240/240（新增 external SPR、curves.npz、Task R learned 与 system-LOSO 后重算）。
   - **仍需人工**：填作者块（姓名/单位/邮箱/ORCID）；填 `CITATION.cff` 的作者名并补真实仓库 URL；建远端仓库/带 DOI 的归档；OpenReview 与审稿人提名。公开仓库需在填完后重新提交。
