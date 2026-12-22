# 声称–证据对账（Claim Audit）

> 目的：正文每一句事实性断言，都能指到一个具体产物。
> 对账时间：2026-12-08。分级：
> **A** = 我在本次会话中从原始 CSV/代码独立复算过；
> **B** = 来自项目内已有的 JSON/报告，我只做了交叉阅读，没有重跑；
> **C** = 目前无产物支撑，必须补或删。

---

## 一、已复算（A 级）

| # | 断言（所在位置） | 产物 | 我复算的结果 |
|---|---|---|---|
| 1 | 3515 条记录 / 7 体系 / 2 仪器（§3.1、摘要、C1） | `03_数据集/*.csv` | 3515；6 BLI + 1 SPR；7 个 system |
| 2 | Arm S 2925 / Arm R 590（§3.2） | 同上 | 2925 / 590 |
| 3 | 118 条不同曲线、5 档窗口（§3.1） | 同上 | curve 唯一值 118；trunc = 0.1/0.25/0.5/0.75/1.0 |
| 4 | 五档 71.5% / 全窗 59.0% 落在 ε<1（摘要、§1、§3.3、图 1） | 同上；`e32_full_window_audit.json` | 0.7149 / 0.5903 |
| 5 | 表 1 全部数字（615/570/905/425/410 与各中位误差） | 同上 | 逐格一致 |
| 6 | 最短箱 340/615 为 censored（§3.3、表 1） | 同上 | 340 |
| 7 | Arm S 共 347 条 censored，占 11.9%（§6） | 同上 | 347 / 2925 = 11.86% |
| 8 | 五档盲区/充足区 = 3.33×；剔除 censored 后 3.14×；全窗 3.97×（§3.3、表 1、§6） | 同上；`e32_full_window_audit.json` | 3.33 / 3.14 / 3.97 |
| 9 | 最短箱 17.7% → 剔除后 12.8%（§3.3） | 同上 | 0.1768 / 0.1276 |
| 10 | 处方：5%→ε≥0.6，3%→1.6，2%→3.1，1.5%→4.8（§5.4） | `experiments/e12_min_window.csv` | 0.594 / 1.607 / 3.080 / 4.837 |
| 11 | 尾部非单调：ε>10 回升；体系间异质；某系统在 ε≥3 仅 5 条（§5.4、§6） | 我按 system×band 交叉表算过 | 1.39%→2.07%；bhrf1 在 [10,∞)=5.6%；pdl1_nb n=5 |
| 12 | 模拟器不建模 censoring（§6） | `e9_generate.py` 源码 | 成立：只输出点估计 + at_bound 标记 |

---

## 二、来自项目产物（B 级；#15/#16 已于 2026-12-22 实跑升级）

> 2026-12-22：下载公开 T200 文件（`rawdata/Example T200 Chip 1 Channel 2.txt`，1.0 MB，
> Zenodo 7998652 / GitHub `DukeCHSI/TitrationAnalysis` v1.0.0，CC-BY-4.0），
> 修正 `e2_controls.py` 的"每循环抽稀"口径后实跑，结果落在 `kdd/experiments/e2_controls.json`。
> 下面 #15、#16 两行已由 B 升 A；其余仍为 B。

| # | 断言 | 出处 | 风险 |
|---|---|---|---|
| 13 | T200：CI 放大 8.57×、点估计 2.23×（§5.1） | `05_结果_报告/verdict.json`（real_amp=8.5686） | 低——数值在 JSON 里，重跑即可 |
| 14 | 负控制 1.13×（§5.1） | 同上（neg_amp=1.1304） | 低 |
| 15 | 点数控制 1.6651、恒等式 1.6574、斜率 −1.003（§5.1） | **2026-12-22 实跑：`kdd/experiments/e2_controls.json`**；原脚本 `--target-points` 误按 8 循环总数解释，已改为每循环 2987 点 | **已升 A**。实跑：8 循环 × 8,206 点/循环，抽稀到 2,987 点/循环；observed **1.6654**、predicted **1.6575**、偏差 **+0.48%**、logVar–logN 斜率 **−1.009**。论文已同步为 8,206 / 0.48% / −1.01 |
| 16 | 失配：lag-1 = 0.98、最大残差 12.17 RU、8.9% R_max、尾斜率 5.76e-4→1.19e-4（§5.1、§6） | **2026-12-22 实跑：`kdd/experiments/e2_controls.json`** | **已升 A**。实跑：lag-1 = **0.9929**（论文改为 0.99）、max\|e\| = **12.1684 RU**（8.90% of Rmax）、最高浓度循环（C=200，raw）尾斜率 **5.761e-4 → 1.193e-4 /s**（60 s → 599.6 s），与论文一致；论文已注明"highest-concentration cycle" |
| 17 | 厂商：1.75×、14 条 Koff=0（§5.2） | `E4_bli_multisystem.md` | 中——"exactly zero" 这种强表述要能截图 |
| 18 | 已发表值回访：17/17、12/18、29/35（§5.3、图 4） | `E7_literature_audit.json` | 低——数字在 JSON 里，但**抽样框需在附录列出 18 条清单** |
| 19 | 9 条门、7→9 扩展、9 条注入全部被拒（§3.4） | `check_benchmark_gate.py`、`test_benchmark_gate.py` | 低——跑一次 `pytest` 即可 |
| 20 | 跨机 3.33× vs 3.21%（§3.4） | `KE03_当前状况大白话.md` | 中——只在 Q6000 上出现过，需保留原始对账输出 |

---

## 三、必须补或必须改（C 级）

| # | 断言 | 问题 | 处置 |
|---|---|---|---|
| 21 | ChEMBL 的 Ki / k_off / 字段数（§1） | ~~无可复现脚本~~ **已解决（2026-12-08）** | 新写 `experiments/chembl_census.py` 并实跑：Ki=887,151、Kd=213,575、IC50=3,623,879、**koff=121**、kon=826,356；activity 端点 **47** 个字段（原稿写 46，已改）；用正则扫全部字段名，**没有**任何记录观测时长的结构化字段 → 断言 HOLDS。查询时间戳写进 JSON，正文标注 2026-12-08 |
| 22 | "the error of any estimator"（§2.4 原文） | 过强：若 R₀ 已知则无此下界 | **已改为** "any unbiased estimator that must also estimate the dissociation-start amplitude" |
| 23 | "every curve is a real instrument recording, and no curve is invented"（§3.1 原文） | 与 Arm S 是重新生成的自相矛盾 | **已改为** "every underlying recording is real; Arm S curves are regenerated … and labelled as such" |
| 24 | "some systems were published precisely because they behaved well, others precisely because they did not"（§3.5 原文） | 对厂商动机的推测，不可验证 | **已改为** "we can establish neither why each was released nor in which direction the bias runs … the bias is unknown, not zero" |
| 25 | C2（信息地板） | ~~实验未做~~ **已改写并支撑（2026-12-08）** | 主张从"容量扫描"改为"估计器族"：MLE / 对数线性 / 两点 / 初斜率在 2000 条受控数据上比较。MLE 每一档都最好（0.381→0.061），平台在 0.05–0.06；没有任何估计器在窗口变长后追上 MLE。表 2 即证据。神经网络结果作为**负结果**写进 §4.4（最好 0.615，未达 0.119 地板），明确声明不据此下结论 |
| 26 | C3（排名反转） | ~~实验未做~~ **已实测（2026-12-08）** | 对数线性 vs 初斜率：合并 0.776 vs 0.869（对数线性赢），限制到 ε≥1 后 0.924 vs 0.314（初斜率赢，反向 3 倍）。§4.3 与图 3 |
| 27 | E10：R₀–k_off 混淆的归因 | **已实测（2026-12-08）** | oracle R₀（用生成器的真实解离起点）替换估计值：ε<0.03 时 1.89→0.48（4 倍改善），ε≈0.1 以上无差别（0.37→0.43、0.31→0.28、0.59→0.50）。结论：混淆真实存在、局限于短窗、且只解释短窗误差的一部分 |
| 28 | §6「两个体系在最大窗口处非单调」 | **原表述错误，已改** | 按 system×band 重算：Arm S 只有 6 个体系（T200 的 5 条记录全在 Arm R），其中**只有 pdl1_nb 一个**非单调（0.046→0.144），且该格只有 5 条。已改为"one of the six"，并新增表 3 逐体系明列 |

---

## 四、投稿前的三条硬要求

1. ~~**#21 必须先解决**~~ **已解决（2026-12-08）**：`chembl_census.py` 已实跑并写入 JSON。
2. **#17 应截图留证**；#15/#16 已于 2026-12-22 实跑升 A（`e2_controls.json`），#18 的 18 条清单已在附录 B。
3. **#20 的原始对账输出要保留**（跨机 3.33× vs 3.21%）。

---

## 五、给写作的一句话

这篇论文的卖点是"每个数字都带着它的适用范围"。那么它自己的数字，也必须每个都能被第三方在一台干净的机器上重算出来——否则它主张的东西和它做的事就是两回事。

---

## 六、2026-12-22 第三轮新增断言（全部 A 级：脚本实跑，且已进 `verify_numbers.py`）

| # | 断言（位置） | 产物 | 复算 |
|---|---|---|---|
| 29 | 表 2 MLE 各箱 95% bootstrap CI（§4.1） | `experiments/e16_ci.json` | 0.381 [0.264,0.584] … 0.061 [0.035,0.078]；按 replicate 重采样 2000 次 |
| 30 | 设计规则 CI：5% 0.59 [0.16,0.84]、3% 1.61 [0.88,2.40]、2% 3.08 [1.56, 未解]、1.5% 4.84 [2.95, 未解]（§5.4、表 3） | `e16_ci.json` | 按 curve 重采样 1000 次；2% 未达 3%、1.5% 未达 27% |
| 31 | Fisher 闭式：g(ε)=ε²e^{−2ε} 峰在 ε=1；G(∞)=1/4；W2 小 ε 为 ε⁵/720；与数值 FIM 相对误差 <0.4%（§4.2、附录 D） | `e15_fisher.json` | 闭式/数值比值 0.02–2.0 五个 ε 全部核对；T200 1.59/2.75/8.57 落在 G 与 W2 之间 |
| 32 | CRLB 在 ε=10 为 1.4–2.1% 相对标准误，观测中位 6.1%（§4.1、§4.2） | `e15_fisher.py` fim_numeric（σ=3% R0） | se(log k)=0.0135（R0 已知）/0.0186（仅 offset 已知）/0.0214（全自由） |
| 33 | 有效性门：base rate S 23.9% / R 54.7%；summary CV 0.958 / 迁移 0.815；无 CI 0.863 / 0.879；解析规则 0.959 / 0.819；trace 0.909（0.904/0.914）（§4.7） | `e14_validity_gate.json` | 5 折按 curve 分组；transfer 以 full-window 参考拟合为代理；trace 按 rep 划分 160/40，2 seeds |
| 34 | 排序影响：Arm R Spearman 0.995→0.409、慢 20% 重叠 1.00→0.18、pair-flip 35.8%、选中 100% censored；Arm S recall 0.927→0.773、k_off 比 1.02→1.30、选中 40.9% censored（§4.8） | `e13_ranking.json/.csv` | 排除 9 条下界曲线（R n=109，S n=108×5 rep）；保留全部曲线时 10% 窗选中 100% censored |
| 35 | 文献新增 14 条（§6、§1） | `references.bib` | 每条经 Crossref 核对 DOI/卷/期/页（2026-12-22）；`guo2017calibration` 为 ICML/PMLR，无 DOI |

**范围声明**：#33 的两道门只在模拟网格上有真值；Arm R 的 0.815 是对 full-window 参考拟合的代理；
#34 的 Arm R 没有真值，只有"相对全窗参考排序"的一致性；这些限定已写入 §4.7、§4.8 与 §7。


---

## 七、2026-12-22 第四轮新增断言（A 级，脚本实跑并进 `verify_numbers.py`）

| # | 断言（位置） | 产物 | 复算 |
|---|---|---|---|
| 36 | 71.5% 聚类 bootstrap CI [64.7, 78.0]；3.33× CI [2.38, 4.64]（§3.3） | `e18_robustness.json` | 按物理 curve 重采样 2000 次 |
| 37 | 逐体系：eps<1 份额 0.32–1.00；盲区比 0.82（pdl1_fab）–5.09（il3_nb）；排序 10% 窗 Arm R 0.00–0.50、Arm S 0.40–1.00（§4.8、§5.4、§7） | `e18_robustness.json` | 6 个 BLI 体系逐一计算 |
| 38 | LOSO 设计规则：5% 目标 eps* 0.14–0.71；3% 1.06–2.16（§5.4） | `e18_robustness.json` | 留一体系重算 crossing |
| 39 | CI-aware 排序不能救回：Arm R upper overlap 0.18；剔除 censored overlap 0.23、Arm S recall 0.62、选中 censored 0%（§4.8） | `e17_ci_ranking.json` | 三种打分同 E13 口径 |
| 40 | 门校准：S 内 Brier 0.068、ECE 0.020、阈值 0.5 precision 0.87/recall 0.70；迁移 R Brier 0.229、ECE 0.219（§4.7、§7） | `e19_gate_audit.json` | 5 折按 curve 分组 CV 分数 |
| 41 | 门消融：koff-only CV 0.778 / 迁移 0.842；去窗口特征 0.779 / 0.839；LOSO macro 0.951（0.880–0.984）；trace 5 折 0.902±0.033（§4.7） | `e19_gate_audit.json` | 同 E14 特征与标签定义 |
| 42 | 新增 `CITATION.cff`、`reproduce_all.py`；bib 删除未引用条目（31→30）（附录/仓库） | 仓库文件 | `verify_numbers.py` 当轮 55/55（现 254/254） |

---

## 八、2026-12-22 第六轮新增断言（A 级，真实数据实跑并进 `verify_numbers.py`）

| # | 断言（位置） | 产物 | 复算 |
|---|---|---|---|
| 43 | 真实截断曲线上的 trace gate：AUROC 0.822 [0.772, 0.868]，n=584（§4.7） | `experiments/e20_trace_real.json` | 单循环 CNN（2×50，峰值归一、无拟合输入），12 epochs × 2 seeds；2000 次按 curve 聚类 bootstrap |
| 44 | 同一批 584 条记录上 summary gate 0.822、解析 CI 规则 0.827（§4.7） | `e20_trace_real.json`（复用 `e14.gate_features`） | 同一 ids 子集上重算 |
| 45 | 模拟单循环基线 0.734（0.730/0.738），低于 8 循环面板 0.909（§4.7） | `e20_trace_real.json` | 按 replicate 160/40 划分 |
| 46 | 剔除 6/590 条：5 条 T200（Germinal 包无原始曲线）+ 1 条 10% 窗仅 49 点（<50 点规则） | `e20_trace_real.py` | `excluded` 字段 |
| 47 | 外部 SPR（Germinal SPR 两包 1000 nM，265 条）：盲区份额 0.567 [0.518, 0.614]、censored 0.337、盲区比 6.46 [4.87, 8.93]（§7） | `experiments/e21_external_pdl1.json`、`e21_external_il3.json`、`e22_external_spr.json` | PDL1 165 条 / IL3 100 条；按 curve 聚类 bootstrap 2000 次 |
| 48 | 对照：Arm R 盲区份额 0.717、盲区比 3.27（同口径重算，§7） | `e22_external_spr.json` → `benchmark_armR` | 590 条记录、426 条非 censored |
| 49 | 逐窗真实 AUROC：10% 0.900、25% 0.857、50% 0.637、75% 0.620、100% 0.743；逐体系 0.519–0.902 | `e20_trace_real.json` | 与主 AUROC 同一组分数 |

**范围声明**：#43–#45 的标签是 Arm R 的代理标签（censored 或相对全窗参考拟合 >20%），
不是真值；#47 的"盲区比"是 log 误差中位数之比（无真值，不能与 Arm S 的 3.33× 直接混用，
故 §7 明确写成 "log-error ratio"）；SPR 两包原始数据不随包分发，但 `e21_external_*.json`
含逐条 ladder，可复算 #47。

## 九、2026-12-22 第八轮新增断言（E23–E29，已进 `verify_numbers.py`）

| # | 断言（位置） | 产物 | 复算 |
|---|---|---|---|
| 50 | 五浓度外部 SPR（1,356 曲线 / 6,780 记录）：盲区份额 0.561 [0.524, 0.597]、盲区比 8.47 [7.21, 10.20]、censored 0.399（附录 F） | `experiments/e23_spr_all_conc.json` | 5 浓度 10–1000 nM；按 antibody 聚类 bootstrap 1000 次 |
| 51 | BLI 托盘示例（14 曲线 / 70 记录）：份额 0.814 [0.628, 1.000]、比 4.66 [1.53, 8.76]、censored 0.614（附录 F） | `experiments/e24_bli_tray.json` | 描述性，14 条 |
| 52 | 门重校准：Arm R ECE 0.219→0.134（k=5）→0.123（k=20）→0.076（k=20 isotonic，CV 上限 0.085）（附录 F） | `experiments/e25_gate_recalibration.json` | 50 draws；Arm S LOSO 不退化（0.037） |
| 53 | 代理标签：一致率 0.919、κ=0.781；盲区比 3.13→4.25（相对误差 3.33→4.90）；门 AUC 0.958→0.954（附录 F） | `experiments/e26_proxy_validation.json` | Arm S 585 条 frac=1.0 记录 |
| 54 | censoring 敏感性：S 2.70–4.32、R 3.10–18.10；error-only 门 AUC 0.916（附录 F） | `experiments/e27_censoring_sensitivity.json` | 四种处理 + 目标替换 |
| 55 | 失配电池：两成分 1.33/0.97/0.86，漂移 7.40/8.93；无场景跨 5%（附录 F） | `experiments/e28_misspec_battery.json/.csv` | 5 场景 × 10 eps × 100 reps |
| 56 | J 的 in-silico 预演：H1 0.942、H2 0.632、H4 0.998 通过；H3 0.706（重拟合 0.886）；3%/2%/1.5% 交点 1.21/3.49/4.64（附录 F） | `experiments/e29_prospective_in_silico.json` | 10 sessions × 72 曲线；明确标注为预演非验证 |

**范围声明**：E23 的"盲区比"是 log 误差中位数之比（无真值）；E24 仅 14 条描述性；
E29 是 in-silico 预演，不替代湿实验，其"通过"只说明方案功效与分析代码在规则成立时
给出正确结论。

## 十、2026-12-22 第九轮新增断言（E30–E31，已进 `verify_numbers.py`）

| # | 断言（位置） | 产物 | 复算 |
|---|---|---|---|
| 57 | 门零样本在 E29 标签 AUROC 0.706；少样本 refit（均值）n=96/192/384 → 0.741/0.849/0.925；pooled n=192 0.805（附录 F） | `experiments/e30_gate_deployment.json` | 三体系各 10 sessions 分 5/5，20 次按曲线重抽；pooled eval 0.51–0.94 |
| 58 | Platt-only 只修校准不修排序：ECE 0.384（n=8）→0.004（n=192），AUROC 0.534→0.689（均值）（附录 F） | `experiments/e30_gate_deployment.json` | 单调映射，AUROC 不变性检查 |
| 59 | 无训练回退规则（E29 / Arm S）：ε 规则 0.784/0.851；CI 规则 0.705/0.959；ε+CI 逻辑门 0.704/0.959；full gate 0.706/0.959（附录 F） | `experiments/e30_gate_deployment.json` | 规则方向：高分=更可能无效 |
| 60 | ε 规则阈值（eps_hat<1）在 E29：sens 0.430、spec 0.756（附录 F） | `experiments/e30_gate_deployment.json` | 训练自由阈值 |
| 61 | 下游筛选基线（108 曲线、k=22）：precision@20% 全窗 0.927、10% 窗 0.773；OOF 门 AUC 0.937（附录 F） | `experiments/e31_downstream_selection.json` | 同 E13 排除 9 条 bound-hit；5 折按曲线 |
| 62 | 丢弃 flagged 标签：10% 窗 precision 0.545、retention 0.672（附录 F） | `experiments/e31_downstream_selection.json` | 最慢候选正是被 flag 的 |
| 63 | 重测 flagged 候选：10% 窗 precision 0.873、成本 0.328；ε 触发重测 0.927、成本 0.907（附录 F） | `experiments/e31_downstream_selection.json` | 用同曲线全窗标签替换 |
| 64 | 权重审计（E32）：五档 71.5% / 全窗 59.0%（CI [49.6, 67.8]）；全窗比 3.97（CI [2.45, 5.78]）（§3.3） | `experiments/e32_full_window_audit.json` | curve 聚类 bootstrap 2000 次 |
| 65 | D&B 任务基线（§3.6/App G）：validity 0.958/0.816、HGB 0.955/0.837；error MAE 0.955/0.419；system-LOSO 0.956/0.948；ranking rule 0.182 → ridge 0.409 | `experiments/benchmark_tasks.json` | `verify_benchmark_tasks.py` 15/15 |
| 66 | 外部数据（App G）：486 抗体 Task S（364 labels, seen-target Spearman 0.805）；Dryad 8 曲线；外部 SPR 1,356 曲线/6,780 记录，4-feature gate AUROC 0.899 | `experiments/sequence_tasks.json`, `external_bli.json`, `external_spr_tasks.json` | `verify_external_tasks.py` 23/23；`verify_curves.py` 5/5 |

**范围声明**：E30 的标签来自 E29 的 in-silico 预演，"恢复"仅指在模拟新体系上；E31 在 Arm S（半合成，真值已知）上做，k=22/108 为唯一设定；两者均不改主文数字。
