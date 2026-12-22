# 图表清单

| 文件 | 用途 | 状态 |
|---|---|---|
| `fig1_eps_distribution.pdf` | §3 窗口分布（71.49% 在 ε<1） | ✅ 已出 |
| `fig2_floor.pdf` | 估计器族误差阶梯（附录备用） | ✅ 已出 |
| `fig3_protocol.pdf` | §4.3 排名反转（pooled vs ε≥1） | ✅ 已出，正文图 2 |
| `fig4_audit.pdf` | §5.3 已发表值回访（17/17、12/18） | ✅ 已出，正文图 3 |

生成（需要 matplotlib，装在 `ke03/_pylibs`）::

    set PYTHONPATH=...\ke03\_pylibs
    python fig1_eps_distribution.py --csv ...\KE03_数据集_koff_window_benchmark.csv
    python fig2_floor.py  --csv ..\experiments\e9_estimators.csv
    python fig3_protocol.py
    python fig4_audit.py --csv ...\05_结果_报告\literature_audit.csv

注：正文里误差阶梯用的是**表 2**而不是图，所以 fig2 目前只作附录/备份；
如果审稿人要求图形化，可以直接把表 2 换成这张图。
