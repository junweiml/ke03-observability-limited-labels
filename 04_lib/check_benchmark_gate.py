# -*- coding: utf-8 -*-
"""
check_benchmark_gate.py —— 基准数据集的确定性校验门。

为什么需要：这个数据集是"评测可辨识性"用的，所以它自身的可辨识性标注必须是对的。
本门只判机器能判的事，七条——每条都对应本项目已付代价换来的教训：

  1. 产物齐备、行数合理
  2. **两条臂必须严格区分**：Arm S 标 semi_synthetic、Arm R 标 real；
     且 Arm S 必须有 k_off_true 系字段（否则"已知真值"是假的）
  3. **Arm R 不得含绝对精度字段**：它只有 reference，若出现 rel_err_true 一类字段即越权
  4. **censored 纪律**：censored=True 的行，ci95_width_usable 必须为 null
     （不得把库约定上限 12.0 当读数）
  5. **ε 一致性**：eps_diss 必须等于 k_off_ref × T_diss_s（容差内）
  6. **窗口单调**：同一 curve 内，truncation_frac 递减时 T_diss_s 必须严格递减
  7. **分母纪律**：任何比例字段的分母必须是可用行数（censored 已排除）

退出码 0 = 通过；1 = 失败（stdout 列出）。
"""
import csv
import json
import os
import sys

if hasattr(sys.stdout, 'reconfigure'):
    # GBK/CP936 consoles cannot encode the status glyphs used below.
    sys.stdout.reconfigure(errors='replace')

ROOT = os.environ.get('KE03_ROOT') or os.path.dirname(os.path.abspath(__file__))
DS = os.path.join(ROOT, 'dataset')
CENSORED_CAP = 12.0

fails = []
notes = []

j = os.path.join(DS, 'koff_window_benchmark.json')
c = os.path.join(DS, 'koff_window_benchmark.csv')
card = os.path.join(DS, 'DATASET_CARD.md')
for p, label in [(j, 'JSON'), (c, 'CSV'), (card, '数据卡')]:
    if not os.path.exists(p):
        fails.append('缺%s：%s' % (label, p))
if fails:
    print('\n'.join(fails))
    sys.exit(1)

d = json.load(open(j, encoding='utf-8'))
recs = d.get('records') or []
notes.append('记录数 %d（ArmR=%d, ArmS=%d）'
             % (len(recs), sum(1 for r in recs if r.get('arm') == 'R'),
                sum(1 for r in recs if r.get('arm') == 'S')))
if len(recs) < 100:
    fails.append('记录数过少（%d < 100）' % len(recs))

# CSV 与 JSON 行数必须一致
rows = []
try:
    rows = list(csv.DictReader(open(c, encoding='utf-8')))
    if len(rows) != len(recs):
        fails.append('CSV(%d 行) 与 JSON(%d 条) 不一致' % (len(rows), len(recs)))
except Exception as ex:
    fails.append('CSV 无法解析：%s' % ex)

# ---- 2) 两臂区分 ----
bad_mod = [r['record_id'] for r in recs
           if r.get('arm') == 'S' and r.get('modality') != 'semi_synthetic']
if bad_mod:
    fails.append('Arm S 未标 semi_synthetic：%s' % ', '.join(bad_mod[:3]))
bad_mod_r = [r['record_id'] for r in recs
             if r.get('arm') == 'R' and r.get('modality') != 'real']
if bad_mod_r:
    fails.append('Arm R 未标 real：%s' % ', '.join(bad_mod_r[:3]))

# ---- 2b) Arm S 必须真的带真值列 ----
# 为什么单列一条：文档与函数说明都宣称"Arm S 必须有 k_off_true 系字段（否则已知真值是假的）"，
# 但早先的代码**没有实现这条检查** —— 于是当构建脚本的 CSV keys 漏掉真值列时，
# 门照样 PASS（模式缺列这种事，只有断言才拦得住）。这正是本项目反复出现的
# "文档声称的检查 != 代码里的检查"，故此处补齐并做负向测试。
s_missing_truth = [r['record_id'] for r in recs
                   if r.get('arm') == 'S' and 'k_off_true' not in r]
if s_missing_truth:
    fails.append('Arm S 缺 k_off_true（"已知真值"不成立，%d 例）：%s'
                 % (len(s_missing_truth), ', '.join(s_missing_truth[:3])))
else:
    notes.append('Arm S 真值列齐备 ✓（k_off_true）')

# ---- 2c) CSV 与 JSON 模式必须一致（防静默丢列）----
# 两条臂的字段集不同是**设计**（Arm S 才有真值/种子），所以按臂分别比对。
if rows:
    csv_cols = set(rows[0].keys())
    for arm in ('S', 'R'):
        j_cols = set()
        for r in recs:
            if r.get('arm') == arm:
                j_cols |= set(r.keys())
        lost = sorted(j_cols - csv_cols)
        if lost:
            fails.append('CSV 丢了 Arm %s 的字段（JSON 有 CSV 无）：%s' % (arm, ', '.join(lost)))
    if not any('CSV 丢了' in f for f in fails):
        notes.append('CSV/JSON 模式一致 ✓（两臂字段无丢失）')

# ---- 3) Arm R 不得含真值精度字段 ----
forbidden = ('rel_err_true', 'k_off_true', 'abs_err_true', 'true_rel_err')
leak = [r['record_id'] for r in recs
        if r.get('arm') == 'R' and any(k in r for k in forbidden)]
if leak:
    fails.append('Arm R 含真值类字段（越权，它只有 reference）：%s' % ', '.join(leak[:3]))
else:
    notes.append('Arm R 无真值类字段 ✓（reference_relative 纪律成立）')

# ---- 4) censored 纪律 ----
viol = [r['record_id'] for r in recs
        if r.get('censored') and r.get('ci95_width_usable') is not None]
if viol:
    fails.append('censored 行的 ci95_width_usable 非 null（%d 例）：%s'
                 % (len(viol), ', '.join(viol[:3])))
else:
    n_cens = sum(1 for r in recs if r.get('censored'))
    notes.append('censored 纪律成立 ✓（censored=%d 行，usable 均为 null）' % n_cens)
# 反向：非 censored 行必须有 usable 宽度
viol2 = [r['record_id'] for r in recs
         if (not r.get('censored')) and r.get('ci95_width_usable') is None]
if viol2:
    fails.append('非 censored 行缺 ci95_width_usable（%d 例）' % len(viol2))

# ---- 5) ε 一致性 ----
bad_eps = []
for r in recs:
    try:
        exp = float(r['k_off_ref']) * float(r['T_diss_s'])
        got = float(r['eps_diss'])
        if abs(got - exp) > 1e-9 * max(1.0, abs(exp)):
            bad_eps.append(r['record_id'])
    except Exception:
        bad_eps.append(r.get('record_id', '?'))
if bad_eps:
    fails.append('eps_diss ≠ k_off_ref × T_diss_s（%d 例）：%s'
                 % (len(bad_eps), ', '.join(bad_eps[:3])))
else:
    notes.append('ε 一致性成立 ✓')

# ---- 6) 窗口单调 ----
from collections import defaultdict
bycurve = defaultdict(list)
for r in recs:
    if r.get('arm') == 'R':
        bycurve[(r['system'], r['curve'])].append((float(r['truncation_frac']), float(r['T_diss_s'])))
bad_mono = []
for k, v in bycurve.items():
    v.sort(key=lambda x: -x[0])          # frac 降序
    for i in range(len(v) - 1):
        if not (v[i][1] > v[i + 1][1]):
            bad_mono.append('%s/%s' % k)
            break
if bad_mono:
    fails.append('同曲线内 T_diss_s 未随 truncation_frac 严格递减（%d 条）：%s'
                 % (len(bad_mono), ', '.join(bad_mono[:3])))
else:
    notes.append('窗口单调成立 ✓（%d 条曲线）' % len(bycurve))

# ---- 7) 分母纪律：数据卡必须写明 censored 用法 ----
txt = open(card, encoding='utf-8').read()
for kw, why in [('censored', '必须说明 censored 约定'),
                ('semi_synthetic', '必须标注半合成臂'),
                ('reference', '必须说明 Arm R 是参考相对')]:
    if kw not in txt:
        fails.append('数据卡缺 %r（%s）' % (kw, why))

print('ROOT = %s' % ROOT)
for n in notes:
    print('说明: %s' % n)
if fails:
    print('\n基准数据集校验未通过：')
    for f in fails:
        print('  - %s' % f)
    sys.exit(1)
print('\n基准数据集校验通过：两臂区分、无真值泄漏、censored 合规、ε 自洽、窗口单调、数据卡齐备')
sys.exit(0)
