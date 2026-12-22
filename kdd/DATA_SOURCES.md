# J/K/L 数据清单与获取地址

> **2026-12-22 更新：K 与 L 已完成。** 用户提供的四个包已用上：
> `Germinal_BLI.zip` → 放入 `rawdata/`，`e20_trace_real.py` 实跑（真实 AUROC **0.822**
> [0.772, 0.868]，n=584）；`PDL1_FAB_Germinal_data_package-3.zip` 与
> `Germinal_IL3_data_package.zip` → `e21_expand_spr.py` + `e22_external_spr.py`
> （265 条，盲区份额 **0.567**、盲区比 **6.46**）。`TitrationAnalysis-v1.0.0.zip`
> 未再用（BLI 托盘 14 条与 Carterra 作为备选保留）。**J 仍需湿实验**，见
> `PROSPECTIVE_VALIDATION_PLAN.md`。以下清单保留作存档与后续扩展示意。

> 最后更新：2026-12-22。给能访问外网/有仪器的机器用。
> 每一行都标了**本机实测是否可达**（2026-12-22 13:45 前后测的），以及拿到后跑哪条命令。

## 一览表

| 优先级 | 项 | 需要的东西 | 地址 | 大小 | 许可 | 本机可达 | 解锁 |
|---|---|---|---|---|---|---|---|
| **1** | K | `Germinal_BLI.zip` | https://zenodo.org/records/20221722/files/Germinal_BLI.zip?download=1 | ~10 MB | CC-BY-4.0 | ❌ 代理 502 / 直连 DNS 失败 | 真实截断曲线上的 trace gate（`e20_trace_real.py`） |
| **2** | L | `DukeCHSI/TitrationAnalysis` v1.0.0 整包 | https://codeload.github.com/DukeCHSI/TitrationAnalysis/zip/refs/tags/v1.0.0 | 55.8 MB | 数据 CC-BY-4.0 / 代码 MIT | ✅ **200，已实测下载** | BLI 托盘 14 条 + Carterra SPRi（第三台仪器） |
| 3 | L | `PDL1_FAB_Germinal_data_package-3.zip` | https://zenodo.org/records/20221722/files/PDL1_FAB_Germinal_data_package-3.zip?download=1 | ~85 MB | CC-BY-4.0 | ❌ 同上 | PDL1 Fab 更多曲线 |
| 3 | L | `Germinal_IL3_data_package.zip` | https://zenodo.org/records/20221722/files/Germinal_IL3_data_package.zip?download=1 | ~44 MB | CC-BY-4.0 | ❌ 同上 | IL3 更多曲线 |
| — | L | Zenodo 7998652（与第 2 行同一个包） | https://zenodo.org/records/7998652 | ~193 MB | CC-BY-4.0 | ❌ 同上 | 与 GitHub 包内容重复，**优先用 GitHub** |
| **4** | J | 3 个新抗体体系 + 一台 BLI/SPR 仪器 | 无公开来源，见 `PROSPECTIVE_VALIDATION_PLAN.md` | — | — | 不适用 | 设计规则的前瞻验证 |

DOI 引用：Zenodo 20221722 = `10.5281/zenodo.20221722`；Zenodo 7998652 = `10.5281/zenodo.7998652`；
GitHub 包 = `https://github.com/DukeCHSI/TitrationAnalysis`（tag `v1.0.0`）。

---

## 一、K：只要一个 10 MB 的 zip

**文件**：`Germinal_BLI.zip`（Zenodo 20221722 记录里的第一个文件）。这就是
`04_lib/build_koff_window_benchmark.py` 里 `ZIP = 'rawdata/germinal_bli.zip'` 读的那一个，
6 个体系 117 条真实 BLI 曲线都在里面。**不需要**另外两个大包。

**下载（有 Zenodo 权限的机器）**：

```bash
curl -L -o rawdata/germinal_bli.zip \
  "https://zenodo.org/records/20221722/files/Germinal_BLI.zip?download=1"
unzip -l rawdata/germinal_bli.zip | head        # 应看到 Germinal_BLI/<6 个体系>/*.txt
```

**放好之后**（在 `kdd/experiments/` 下）：

```bash
python e20_trace_real.py --zip ../../rawdata/germinal_bli.zip
```

约 1 分钟。训练单循环 CNN（模拟 12800 条样本，12 epochs × 2 seeds），再在
Arm R 的 590 条记录中可用的 **584 条**上算 AUROC（剔除 5 条无原始曲线的 T200 记录
与 1 条 10% 窗仅 49 点的记录），结果写进 `e20_trace_real.json` 的 `real` 字段
（**已完成：`status: ok`，AUROC 0.822 [0.772, 0.868]**）。换机器复跑时把 zip 放进
`rawdata/` 后跑上面那条命令即可。

**存档：当时为什么卡在这**：交接包只带了派生表 `kdd/data/benchmark.csv`（`k_off_hat`、CI、
`censored`），没带原始曲线；本机 `zenodo.org` 代理 502、绕代理 DNS 解析失败
（`api.crossref.org`、`github.com`、`ebi.ac.uk` 都正常），也没有找到 GitHub 镜像。

---

## 二、L：三档，从"现在就能下"到"要 Zenodo"

### 2.1 GitHub 整包（本机已实测可下，推荐先拿这个）

```bash
curl -L -o titr.zip \
  "https://codeload.github.com/DukeCHSI/TitrationAnalysis/zip/refs/tags/v1.0.0"
```

55.8 MB，解开后 `TitrationAnalysis-1.0.0/Example Files - */` 里是：

| 内容 | 文件 | 能干什么 |
|---|---|---|
| **BLI 示例托盘** | `Example Files - BLI/BLI Example Tray 1.zip`（0.83 MB，14 个 `*Results.txt`） | 14 条 Octet Red384 曲线（CH31/AE.A244 体系），**已实测能直接喂给 `e21_expand_spr.py`** |
| **Carterra LSA（SPRi）** | `Example Files - Carterra/Example Exported Data - Carterra.zip.001` + `.002`（26.2 + 24.7 MB，分卷） | 384 ROI × 13 浓度的 SPRi 曲线 —— **第三台仪器**，论文目前只有 BLI + 1 条 T200；解析要用 `04_lib/e4_carterra_multisystem.py` 的 xlsx 流程（需要 `openpyxl`），比 BLI 托盘麻烦 |
| T200 | `Example Files - T200/Example T200 Chip 1 Channel 2.txt`（1.02 MB） | 已有（`rawdata/` 里那份就是它），8 个浓度循环，benchmark 用了其中 5 条 |
| 厂商报告 | `Titration Analysis_*_Report_Example.csv` | 可做 `k_off` 交叉校验（E4 用过） |

**实测记录（2026-12-22）**：把 `BLI Example Tray 1.zip` 解出的 14 个 txt 放进一个
目录，直接跑 `e21_expand_spr.py`，31 秒完成、14/14 拟合成功：
`share(eps<1) = 0.79`、`median_amp_uncensored = 4.92`、10/14 条有 censored
（其中 7 条 5 档全 censored —— CH31 解离极慢，`k_off` 逼近 `1e-9` 下界）。
脚本自动选中了 `Data1`（原始数据）而不是 `Fit1`（厂商拟合）。**这批曲线与 T200
同属 CH31/AE.A244 体系，所以只扩仪器、不扩体系；没有并入 benchmark。**

**怎么用**：把 txt 放进 `rawdata/new_spr/<体系名>/`，然后
`python e21_expand_spr.py --dir ../../rawdata/new_spr`。
Carterra 的 SPRi 数据建议单独走 `04_lib/e4_carterra_multisystem.py`（它已经能解析
分卷 zip 里的 xlsx 并做 13 循环全局拟合），再决定要不要接入 benchmark。

### 2.2 Zenodo 20221722 的另外两个包（更多曲线，同一批体系）

- `PDL1_FAB_Germinal_data_package-3.zip`（~85 MB）
- `Germinal_IL3_data_package.zip`（~44 MB）

这两个是 PDL1 Fab / IL3 体系的**更多曲线**（与 benchmark 里已有的 pdl1_*/il3_* 同体系，
不是新体系）。下载地址见上表。拿到后可以按 Germinal 格式用 `ND.load_germinal` 读
（如果目录结构一致），否则用 `e21_expand_spr.py` 逐文件喂。

### 2.3 其他可能的公开来源（未找到，留作检索入口）

- Zenodo 搜索：https://zenodo.org/search?q=sensorgram+SPR / `?q=biolayer+interferometry+raw+data`
- 本次通过 WebSearch 与 GitHub 搜索**没有找到**另一份 CC-BY 的原始 SPR/BLI 传感图数据集
  （GitHub 未认证搜索额度耗尽，`raw.githubusercontent.com`、`huggingface.co` 不可达）。
- ChEMBL（https://www.ebi.ac.uk/chembl/）只有 `k_off` 数值、**没有传感图**，对 K/L 没用
  （论文 §1 已用它说明"121 条 k_off 无窗口记录"）。

---

## 三、J：公开数据替代不了，要的是实验

J 需要的是**新的抗体–抗原体系**的完整传感图 + 长解离窗口，公开库里没有现成的
（两个 Zenodo 来源的体系已经全在论文里，且都是同一批仪器/同一批实验室）。
最小需求：

- 3 个新体系（最好是快/中/慢三档 `k_off`，`1e-2 / 1e-3 / 1e-4 s^-1` 量级），
  每个体系 24 条抗体，共 72 条曲线；
- 一台 Octet BLI 或 Biacore SPR；每条曲线做长解离（`T_diss_full >= 10/k_off`）；
- 8 条重复（第二条传感器）。

试剂与仪器都是常规的；设计、样本量、判据、分析命令见 `PROSPECTIVE_VALIDATION_PLAN.md`。
**不需要买数据、也不需要公开数据库。**

---

## 四、如果你只能拿到一部分：建议顺序

1. ~~**先拿 `Germinal_BLI.zip`（10 MB）**~~ **已完成**——已实跑，§4.7/§7 的
   "trace gate 只在模拟网格上算过" 已换成有真实数字的句子（0.822，n=584）。
2. **再拿 GitHub 整包（55.8 MB）**——不用 Zenodo，本机现在就能下；BLI 托盘 14 条
   已实测可接入，Carterra SPRi 是第三台仪器（如果愿意处理 51 MB 分卷 + Excel）。
3. **PDL1/IL3 两个包**——只是加曲线数量，边际价值低于前两个。
4. **J 交给湿实验合作者**——赶不上 2027-01-25，留给 camera-ready（2027-05-17）。

---

## 五、2026-12-22 晚追加：D&B 外部数据

已下载并接入 `data/external/`：

1. **Dryad Mtb 抗体 BLI**：`doi:10.5061/dryad.dv41ns200`，
   来源论文 Ishida et al., *Communications Biology* 4:1181 (2021)。
   含 L1AM04、T1AM09 各 4 个浓度 + CS-35 对照；原始宽表、长表、
   1:1 重拟合窗口梯子都在 `data/external/mtb_bli_*`。
2. **486 抗体序列 + SPR kinetics**：Zenodo `15707494`（`00Library_Biophysics_486Abs(1).csv`），
   来源 Kothiwal et al., *Cell Systems* 2026。清洗表在
   `data/external/seq486.csv`；486 行中 364 行有 `kdis`，用于 Task S。

新增脚本：`experiments/sequence_tasks.py`、`experiments/external_bli.py`、
`experiments/verify_external_tasks.py`。当前外部任务合计 **23/23** 断言通过。
注意：486 的上游记录为 CC BY-NC 4.0（见 `data/external/README.md`）；
核心 3,515 条 benchmark 仍为 CC-BY-4.0。

外部 SPR arm 来自项目已有的 Zenodo 20221722（PDL1_FAB/IL3，CC-BY-4.0），
由 `experiments/build_external_spr.py` 生成
`data/external/external_spr.csv`（1,356 条曲线、6,780 条记录）；
`experiments/external_spr_tasks.py` 跑共同特征 transfer gate。
当前外部任务合计 **23/23** 断言，曲线覆盖 **5/5**。
