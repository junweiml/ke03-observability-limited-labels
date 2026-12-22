# 环境说明

## Python

打包时使用的版本：**Python 3.13.14**（Windows，x86-64；本轮实测）。

```
numpy      2.5.5
scipy      1.18.1     # 只有 e9_generate / e9_misspec / e2_controls 需要
pandas     3.0.1      # verify_numbers / e12_min_window 需要
scikit-learn 1.8.0    # D&B starter baselines (benchmark_tasks.py)
matplotlib 3.11.2     # 只有重画图需要
pymupdf    2.3        # 只有 check_submission 需要
torch      2.16.0+cpu # 只有 e14_validity_gate 的 trace gate 需要（--no-trace 可跳过）
```

复核环境（2026-12-22）：Python 3.11.9 + numpy 2.3.3 / scipy 1.16.3 / pandas 2.3.3
也跑通了 `verify_numbers.py`（254/254）与 `check_submission.py`（9/10，仅作者块占位）。
`requirements.txt` 对 Python < 3.12 使用这一组回退钉版，对 Python >= 3.12 使用论文环境。

安装：

```bash
pip install -r requirements.txt
```

**注意 numpy/scipy 的版本会影响逐条拟合数值**（聚合结论不变）。
论文的 data card 里已经声明了这一点：可以比聚合，不能逐条引用。

## 加载 ke03_lib 的路径约定

`kdd/experiments/e9_generate.py`、`e9_misspec.py`、`e2_controls.py` 通过
`--libdir`（默认 `../../04_lib`）加载 `ke03_lib.py`。

**所以目录层级不能动。** 如果你的运行目录不是 `kdd/experiments/`，请显式传：

```bash
python e9_generate.py --libdir /path/to/KE03_KDD_handover/04_lib ...
```

## TeX

本包**不含 TeX**（体积原因）。在装有 tectonic 或 TeX Live/MiKTeX 的机器上，
在 `kdd/` 目录编译；2026-12-23 的复核用 tectonic 0.17.0，14 页（正文 8 + 参考文献 + 附录 A–H），0 error / 0 Overfull：

```bash
cd kdd
tectonic -X compile ke03_kdd.tex
```

其他环境两种选择：

**A. tectonic（推荐，单文件，按需拉包）**

```bash
# 下载对应平台的 release：
# https://github.com/tectonic-typesetting/tectonic/releases
cd kdd
tectonic -X compile ke03_kdd.tex
```

首次编译约 4 分钟（拉 `acmart` 等包），之后约 80 秒。

**B. TeX Live / MiKTeX**

```bash
cd kdd
pdflatex ke03_kdd && bibtex ke03_kdd && pdflatex ke03_kdd && pdflatex ke03_kdd
```

### 两个必须知道的编译坑

1. **不要重复 `\usepackage{amssymb}`。** `acmart` 已加载
   `amsmath / amssymb / graphicx / url`；再写一遍会报
   `Command \Bbbk already defined` 并**零页输出**。preamble 里有一行注释说明这件事。
2. **改完 `references.bib` 后 PDF 可能没变。** tectonic 的 bibliography 有缓存。
   用 `--keep-intermediates` 生成 `.bbl`，确认内容更新后再看 PDF。

## 网络

打包环境里的实测结果：

| 主机 | 可达 | 用途 |
|---|---|---|
| `api.crossref.org` | ✅ | 核对参考文献卷/页/DOI |
| `api.semanticscholar.org` | ⚠️ 429 限流 | 备选 |
| `dblp.org` | ⚠️ 被 Anubis 挡 | — |
| `www.ebi.ac.uk`（ChEMBL API） | ✅ | `chembl_census.py` |
| `github.com` | ✅ | 下载 tectonic |
| **`zenodo.org`** | ❌ 直连 502（WebFetch 可读 API） | 原始仪器数据归档；T200 单文件已改从 GitHub 取（见下） |

> 2026-12-22 复查（J/K/L）：`zenodo.org` 经代理报 `CONNECT tunnel failed, response 502`，
> 绕开代理直连 DNS 解析失败；`github.com` 200，`api.github.com` 搜索额度耗尽；
> `raw.githubusercontent.com` / `huggingface.co` / `google.com` 均 000。
> 结论（当时）：`Germinal_BLI.zip`（Zenodo 20221722）与任何新 SPR 数据集在本机取不到，
> 详见 `kdd/DATA_EXTENSION_JKL.md`。
> **2026-12-22 后续**：用户从可访问 Zenodo 的机器提供了 `Germinal_BLI.zip` 与两个
> SPR 设计包，K/L 已实跑（`e20_trace_real.json`、`e21_external_*.json`、
> `e22_external_spr.json`）；网络表保留作存档。

## 不在包内的数据

| 数据 | 体积 | 为什么不在 | 怎么拿 |
|---|---|---|---|
| 完整原始数据归档 `rawdata/` | ~193 MB | 体积大且公开可下 | Zenodo **7998652**、Zenodo **20221722**（均 CC-BY-4.0） |
| 包内已含：`rawdata/Example T200 Chip 1 Channel 2.txt`（1.0 MB）、`rawdata/germinal_bli.zip`（10.8 MB） | — | E2 与 E20 需要 | 已随包 |
| 未随包：Germinal SPR 两包（PDL1_FAB ~85 MB、IL3 ~44 MB） | ~129 MB | 体积；派生输出已随包（`e21_external_*.json`、`e22_external_spr.json`、`e23_spr_all_conc.json`） | Zenodo **20221722** |
| 未随包：`TitrationAnalysis-v1.0.0.zip`（含 BLI 托盘与 Carterra 示例） | 55.8 MB | 体积；E24 派生输出已随包（`e24_bli_tray.json`） | GitHub `DukeCHSI/TitrationAnalysis` v1.0.0 |
| `_pylibs/` | ~180 MB | 依赖可重装 | `pip install -r requirements.txt` |
| `_tex/tectonic.exe` | 51 MB | 引擎可重下 | 本工作区已放在 `_tex/` |

> 2026-12-22：`e2_controls.py` 只需要单个 T200 文件（1.0 MB），已放入
> `rawdata/Example T200 Chip 1 Channel 2.txt`（取自 Zenodo 7998652 的
> `DukeCHSI/TitrationAnalysis-v1.0.0.zip`，与 GitHub v1.0.0 同源，CC-BY-4.0）。
> 其余实验全部跑在包内的派生数据上。

## 重新生成主数据集（如果 `main_curves.npz` 丢了）

包内已含 `kdd/experiments/main_curves.npz`（13 MB）与 `main_records.csv`。
若丢失：

```bash
cd kdd/experiments
python e9_generate.py --reps 200 --rel-noise 0.03 --workers 8 \
    --libdir ../../04_lib
```

约 30 秒（8 核）。**注意**：随机种子固定为 `20261208`，但不同
numpy/scipy 版本下逐条数值可能不同，聚合结论稳定。

## 运行时间参考（8 核 CPU）

| 命令 | 时间 |
|---|---|
| `verify_numbers.py` | < 5 s |
| `check_submission.py` | < 3 s |
| `e9_generate.py --reps 200` | ~30 s |
| `e9_estimators.py` | ~15 s |
| `e9_misspec.py --reps 100` | ~20 s |
| `e12_min_window.py` | < 5 s |
| `e11_bootstrap.py` | ~10 s |
| `e9_estimators.py --oracle-r0` | ~15 s |
| `e13_ranking.py` | ~3 s |
| `e14_validity_gate.py`（含 trace gate） | ~60 s（CPU） |
| `e14_validity_gate.py --no-trace` | ~3 s |
| `e15_fisher.py` | ~2 s |
| `e16_ci.py` | ~15 s |
| `e17_ci_ranking.py` | ~2 s |
| `e18_robustness.py` | ~5 min（2000 次聚类 bootstrap，pandas concat 较慢） |
| `e19_gate_audit.py`（含 5 折 trace） | ~20 s |
| `e20_trace_real.py`（含 `rawdata/germinal_bli.zip`） | ~55 s（12 epochs × 2 seeds + 真实臂） |
| `e21_expand_spr.py --dir ../../04_lib/kinetics-identifiability/data/minimal_test` | ~3 s（2 条曲线） |
| `e21_expand_spr.py`（PDL1 179 条 / IL3 131 条 1000 nM） | ~4 min / ~2 min |
| `e22_external_spr.py` | ~4 min（2000 次曲线聚类 bootstrap） |
| `e23_spr_all_conc.py`（两 SPR 包，16 workers） | ~6 min（1,356 曲线 × 5 档） |
| `e24_bli_tray.py`（TitrationAnalysis 包内 BLI 托盘） | ~10 s（14 曲线） |
| `e25_gate_recalibration.py` | ~15 s |
| `e26_proxy_validation.py` | ~10 s |
| `e27_censoring_sensitivity.py` | ~5 s |
| `e28_misspec_battery.py --reps 100 --workers 16` | ~1 min（5,000 次拟合） |
| `e29_prospective_in_silico.py --sessions 10 --workers 16` | ~4 min（2,880 标签，含 profile CI） |
| `e30_gate_deployment.py` | ~10 s（20 次重抽 × 8 档 × 3 体系） |
| `e31_downstream_selection.py` | ~3 s |
| `e32_full_window_audit.py` | ~10 s |
| `reproduce_all.py` | ~3 s（只跑 verify + compliance） |
| `e2_controls.py --which both` | ~40 s |
| `fig1/fig2/fig3/fig4` | 各 < 10 s |
| `tectonic -X compile`（首次） | ~4 min |
