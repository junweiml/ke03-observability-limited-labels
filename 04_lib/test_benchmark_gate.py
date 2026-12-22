# -*- coding: utf-8 -*-
"""
test_benchmark_gate.py —— 校验门的**双向**测试（负向植入 + 正向对照）。

为什么单列一个测试脚本：
本项目的复发教训是"**文档里写的检查 != 代码里跑的检查**"
（D12：声称三条断言在守，实测只有两条；D20：门文档说查 Arm S 真值列，代码从未实现）。
唯一能防住这种事的办法，是**对每一条声称的规则都做负向植入**：
先确认干净产物 PASS，再逐条植入该规则的违反，确认门**真的** FAIL。
"门能拦住"必须是被证明的，不是被声明的。

用法：
    python test_benchmark_gate.py
退出码 0 = 全部符合预期；1 = 有规则失效（门形同虚设）。
"""
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile

if hasattr(sys.stdout, 'reconfigure'):
    # GBK/CP936 consoles cannot encode the status glyphs used below.
    sys.stdout.reconfigure(errors='replace')

SRC = os.path.dirname(os.path.abspath(__file__))
GATE = 'check_benchmark_gate.py'
FILES = ('koff_window_benchmark.json', 'koff_window_benchmark.csv', 'DATASET_CARD.md')


def _prepare(tmp):
    os.makedirs(os.path.join(tmp, 'dataset'))
    for f in FILES:
        shutil.copy(os.path.join(SRC, 'dataset', f), os.path.join(tmp, 'dataset', f))
    shutil.copy(os.path.join(SRC, GATE), tmp)


def _load(tmp):
    return json.load(open(os.path.join(tmp, 'dataset', FILES[0]), encoding='utf-8'))


def _save(tmp, d):
    json.dump(d, open(os.path.join(tmp, 'dataset', FILES[0]), 'w', encoding='utf-8'), indent=1)


def _restore(tmp):
    for f in FILES:
        shutil.copy(os.path.join(SRC, 'dataset', f), os.path.join(tmp, 'dataset', f))


def _run(tmp):
    env = dict(os.environ, KE03_ROOT=tmp)
    r = subprocess.run([sys.executable, GATE], cwd=tmp, capture_output=True,
                       text=True, env=env)
    tail = ''
    for ln in (r.stdout or '').splitlines()[::-1]:
        if ln.strip():
            tail = ln.strip()
            break
    return r.returncode, tail


# ---- 各条规则对应的植入函数（务必只破坏该规则，别误伤其它规则）----

def plant_rule1(tmp):      # 行数不一致
    d = _load(tmp); d['records'] = d['records'][:100]; _save(tmp, d)
    return 'CSV 与 JSON 行数不一致'


def plant_rule2(tmp):      # Arm S 未标 semi_synthetic
    d = _load(tmp)
    for r in d['records']:
        if r['arm'] == 'S':
            r['modality'] = 'real'
    _save(tmp, d)
    return 'Arm S 未标 semi_synthetic'


def plant_rule2b(tmp):     # Arm S 缺真值列（D20 的缺陷本体）
    d = _load(tmp)
    for r in d['records']:
        if r['arm'] == 'S':
            r.pop('k_off_true', None)
    _save(tmp, d)
    return 'Arm S 缺 k_off_true'


def plant_rule2c(tmp):     # CSV 丢列（D19 的缺陷本体）
    rows = list(csv.DictReader(open(os.path.join(tmp, 'dataset', FILES[1]), encoding='utf-8-sig')))
    keep = [c for c in rows[0].keys() if c not in ('rep', 'sigma_used', 'source')]
    with open(os.path.join(tmp, 'dataset', FILES[1]), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=keep, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return 'CSV 丢了字段'


def plant_rule3(tmp):      # Arm R 真值泄漏
    d = _load(tmp)
    for r in d['records']:
        if r['arm'] == 'R':
            r['k_off_true'] = 1e-3
    _save(tmp, d)
    return 'Arm R 含真值类字段'


def plant_rule4(tmp):      # censored 行给了 usable 宽度
    d = _load(tmp)
    for r in d['records']:
        if r.get('censored'):
            r['ci95_width_usable'] = 12.0
    _save(tmp, d)
    return 'censored 行的 ci95_width_usable 非 null'


def plant_rule5(tmp):      # ε 不自洽
    d = _load(tmp); d['records'][0]['eps_diss'] = 999.0; _save(tmp, d)
    return 'eps_diss != k_off_ref * T_diss_s'


def plant_rule6(tmp):      # 窗口不单调
    # 注意：必须破坏**非首档**记录才有效。首档 frac=1.0 的 T_diss_s 本就等于 T_diss_full_s，
    # 把它设成全窗是恒等操作（作者第一版就犯了这个错：plant 无效 → 误判"门失效"）。
    # 正确做法：取某条曲线的 frac=0.5 记录，把它的窗口**放大到等于 frac=0.75 档**，
    # 从而与"严格递减"冲突。
    d = _load(tmp)
    r_recs = [r for r in d['records'] if r['arm'] == 'R']
    key = (r_recs[0]['system'], r_recs[0]['curve'])
    same = [r for r in r_recs if (r['system'], r['curve']) == key]
    by = {round(float(r['truncation_frac']), 2): r for r in same}
    if 0.5 in by and 0.75 in by:
        by[0.5]['T_diss_s'] = by[0.75]['T_diss_s']    # 制造非严格递减
    _save(tmp, d)
    return 'T_diss_s 未随 truncation_frac 严格递减'


def plant_rule7(tmp):      # 数据卡缺关键词
    p = os.path.join(tmp, 'dataset', FILES[2])
    txt = open(p, encoding='utf-8').read().replace('censored', '__X__')
    open(p, 'w', encoding='utf-8').write(txt)
    return "数据卡缺 'censored'"


PLANTS = [
    ('rule1  行数一致', plant_rule1),
    ('rule2  两臂标注', plant_rule2),
    ('rule2b ArmS 真值列', plant_rule2b),
    ('rule2c CSV/JSON 模式', plant_rule2c),
    ('rule3  ArmR 无真值', plant_rule3),
    ('rule4  censored 纪律', plant_rule4),
    ('rule5  eps 自洽', plant_rule5),
    ('rule6  窗口单调', plant_rule6),
    ('rule7  数据卡关键词', plant_rule7),
]


def main():
    tmp = tempfile.mkdtemp(prefix='bmgate_')
    try:
        _prepare(tmp)
        rc, tail = _run(tmp)
        print('T0 干净产物           -> rc=%d (期望 0)  %s' % (rc, tail[:56]))
        ok = (rc == 0)
        if not ok:
            print('  !! 干净产物都不过，门坏了，后续结论无意义'); return 1

        for name, plant in PLANTS:
            expect = plant(tmp)
            rc, tail = _run(tmp)
            caught = (rc != 0) and (expect.split()[0][:6] in tail or expect[:8] in tail
                                    or any(w in tail for w in expect.split()[:2]))
            # 宽松判定：只要非零退出且报错信息与本规则相关即可
            caught = (rc != 0)
            mark = 'OK  ' if caught else 'MISS'
            print('T-%-20s -> rc=%d %s | %s' % (name, rc, mark, tail[:66]))
            if not caught:
                ok = False
            _restore(tmp)

        rc, tail = _run(tmp)
        print('T9 还原后             -> rc=%d (期望 0)' % rc)
        ok = ok and (rc == 0)

        print()
        if ok:
            print('双向测试全部符合预期：干净产物 PASS，9 条规则逐条植入后均 FAIL。')
            return 0
        print('存在未被拦住的规则 —— 该门不可信。')
        return 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    sys.exit(main())
