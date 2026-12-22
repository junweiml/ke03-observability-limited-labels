# -*- coding: utf-8 -*-
"""
ke03_multisys.py —— 多体系窗口截断实验的**唯一**流程实现（单源，禁止各实验另写）。

为什么单源：本项目已有教训——三个核心脚本各自复制了一份 `curves()`，导致口径漂移。
本轮所有新实验（EX2/EX3/EX4）一律调用本模块。

模型一律 `import ke03_lib`（不得另写）；数据一律 `import ke03_newdata`（不得另写解析）。

【最重要的设计：censored 感知】
`ke03_lib.profile_ci_koff` 在「扫描范围内 profile 未越过阈值」时，按库约定返回
`width_nat = 2*span = 12.0`。**该值是约定上限，不是数据读数。**
若直接拿 max/min 当放大倍数，一条 censored 臂就能把 amp 抬到几十倍——
这正是本项目反复踩过的「计数/构造成分伪装成发现」。

故本模块强制同时给出两套量：
  * `amp_raw`        —— 含 censored 臂（**不可单独引用**）
  * `amp_uncensored` —— 只用未 censored 的档位计算（**判据用这个**）
  * `n_censored`     —— censored 档位数，必须与结果一起报告
并定义**可用 trace**（≥2 个未 censored 档位）与**复现**（amp_uncensored ≥ 2 且单调）。

参数边界：BLI 响应量级 ~0.1，而 ke03_lib 的默认边界来自 T200 的 RU 量级（Rmax>=1.0），
直接用会让初值越界 → 本模块显式传 LB_ND/UB_ND。

D14 修复（EX2 实测发现，不得回退）：UB_ND[2]=2.0 是按典型 BLI 响应设的，但本数据里有
5 条 trace 的 ymax>2.0（其中 il20 的 R124A 达 3.6），初值 p0[2]=max(y) 越出上界导致
least_squares 抛 `x0 is infeasible`，整条 trace 无结果。现改为 UB_Rmax = max(2.0, 1.1*ymax)
并把 p0[2] 夹进盒子：ymax<=2.0 的 trace 边界与结果**逐位不变**，仅需要的 trace 放宽。
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.getcwd(), _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np                      # noqa: E402
import ke03_lib as L                    # noqa: E402
import ke03_newdata as ND               # noqa: E402

# 参数 [log k_on, log k_off, Rmax, offset]；Rmax 上界按 BLI 响应量级设（非 RU）
LB_ND = np.array([np.log(1e-9), np.log(1e-9), 1e-6, -5.0])
UB_ND = np.array([np.log(1e9),  np.log(1.0),  2.0,   5.0])

CENSORED_CAP = 12.0        # = 2 * span(6.0)，profile_ci_koff 的库约定上限
DEFAULT_FRACS = [1.0, 0.75, 0.5, 0.25, 0.1]
AMP_THRESHOLD = 2.0        # 预注册的"复现"阈值
MONO_TOL = 1.05            # 单调性容差（与中文轮同约定）


def _bounds(ub_rmax):
    """在本数据上可用的参数边界：Rmax 上界只在数据需要时放宽。

    UB_ND[2]=2.0 是按典型 BLI 响应（~0.1–0.5）设的；但少数 trace 的 ymax>2.0，
    此时 fit_trace 的初值 p0[2]=max(y) 会**越出上界**，least_squares 直接抛
    `x0 is infeasible`（EX2 实测 5 条，恰为本数据 ymax>2.0 的全部 trace）。
    用 max(UB_ND[2], 1.1*ymax) 放宽：ymax<=2.0 的 trace 边界不变（结果可复现），
    只有需要的 trace 才放宽。
    """
    lb = LB_ND.copy()
    ub = UB_ND.copy()
    ub[2] = float(max(UB_ND[2], ub_rmax))   # 只放宽、不收紧
    return lb, ub


def fit_trace(tr, t_a=None, ub_rmax=None):
    """单浓度单窗 1:1 拟合。t_a 缺省用峰值时刻（关联→解离分界）。"""
    if t_a is None:
        t_a = tr.peak_t
    m = np.isfinite(tr.y)
    t, y = tr.t[m], tr.y[m]
    if len(t) < 50:
        raise ValueError('too few finite points: %d' % len(t))
    if ub_rmax is None:
        ymax = float(np.max(y))
        # 只在数据确实越界时放宽；ymax<=UB_ND[2] 的 trace 边界保持原值（结果逐位可复现）
        ub_rmax = UB_ND[2] if ymax <= UB_ND[2] else 1.1 * ymax
    lb, ub = _bounds(ub_rmax)
    # p0[2] 必须落在 [lb[2], ub[2]] 内，否则 least_squares 报 x0 infeasible
    rmax0 = min(max(float(np.max(y)), lb[2]), ub[2])
    p0 = np.array([np.log(1e4), np.log(1e-3), rmax0, 0.0])
    r = L.fit([t], [y], [1.0], t_a, p0, lb, ub)
    return r, t_a, t, y, lb, ub


def truncation_ladder(r, t_a, t, y, fracs=None, lb=None, ub=None):
    """按解离窗比例截断，返回逐档结果（含 censored 标记）。"""
    fracs = fracs or DEFAULT_FRACS
    if lb is None or ub is None:
        lb, ub = LB_ND, UB_ND
    t_diss_full = float(t.max() - t_a)
    rows = []
    for frac in fracs:
        t_end = t_a + frac * t_diss_full
        m = (t <= t_end)
        tl, yl = [t[m]], [y[m]]
        if len(t[m]) < 50:
            rows.append(dict(frac=frac, T_diss=float(frac * t_diss_full),
                             k_off=float('nan'), ci_width=float('nan'),
                             censored=True, n_points=int(len(t[m]))))
            continue
        rr = L.fit(tl, yl, [1.0], t_a, r.x.copy(), lb, ub)
        ci = L.profile_ci_koff(rr, tl, yl, [1.0], t_a, LB=lb, UB=ub)
        rows.append(dict(frac=frac, T_diss=float(frac * t_diss_full),
                         k_off=float(np.exp(rr.x[1])), ci_width=float(ci['width_nat']),
                         censored=bool(ci['censored']), n_points=int(len(t[m]))))
    return rows


def summarize_ladder(rows, k_off_full):
    """从逐档结果算 censored 感知的放大倍数与单调性。"""
    censored = [r for r in rows if r['censored']]
    usable = [r for r in rows if not r['censored'] and np.isfinite(r['ci_width'])]
    ws_all = [r['ci_width'] for r in rows if np.isfinite(r['ci_width'])]
    ws_use = [r['ci_width'] for r in usable]
    amp_raw = (max(ws_all) / min(ws_all)) if len(ws_all) >= 2 and min(ws_all) > 0 else float('nan')
    amp_unc = (max(ws_use) / min(ws_use)) if len(ws_use) >= 2 and min(ws_use) > 0 else float('nan')
    mono = (all(ws_use[i] <= ws_use[i + 1] * MONO_TOL for i in range(len(ws_use) - 1))
            if len(ws_use) >= 2 else False)
    # eps 用全窗 k_off 与全窗解离长度（与中文轮同口径）
    eps_full = float(k_off_full * rows[0]['T_diss']) if rows else float('nan')
    return dict(amp_raw=amp_raw, amp_uncensored=amp_unc, n_censored=len(censored),
                n_usable_levels=len(usable), monotone=bool(mono), eps_full=eps_full,
                usable=bool(len(usable) >= 2))


def run_trace(tr, fracs=None):
    """一条 trace 的完整流程。返回 dict（可直接落 JSON）。"""
    try:
        r, t_a, t, y, lb, ub = fit_trace(tr)
    except Exception as ex:
        return dict(system=tr.system, trace=tr.name, ok=False,
                    error='%s: %s' % (type(ex).__name__, str(ex)[:160]))
    rows = truncation_ladder(r, t_a, t, y, fracs, lb=lb, ub=ub)
    s = summarize_ladder(rows, float(np.exp(r.x[1])))
    out = dict(system=tr.system, trace=tr.name, ok=True, t_a=float(t_a),
               n_points=int(len(t)), nan_frac=tr.nan_frac,
               k_on=float(np.exp(r.x[0])), k_off=float(np.exp(r.x[1])),
               Rmax=float(r.x[2]), rss=float(L.rss(r.x, [t], [y], [1.0], t_a)),
               ub_rmax=float(ub[2]), ladder=rows)
    out.update(s)
    out['replicated'] = bool(s['usable'] and s['amp_uncensored'] >= AMP_THRESHOLD and s['monotone'])
    return out


def run_system(sysname, traces, fracs=None):
    """一个体系内全部 trace。"""
    return [run_trace(tr, fracs) for tr in traces]


def aggregate(results):
    """censored 感知的汇总。**分母用可用 trace 数，不是全部 trace 数。**"""
    ok = [r for r in results if r.get('ok')]
    usable = [r for r in ok if r.get('usable')]
    repl = [r for r in usable if r.get('replicated')]
    amps = [r['amp_uncensored'] for r in usable]
    return dict(n_traces=len(results), n_fit_ok=len(ok), n_usable=len(usable),
                n_replicated=len(repl),
                frac_replicated=(len(repl) / len(usable)) if usable else float('nan'),
                amp_median=float(np.median(amps)) if amps else float('nan'),
                amp_iqr=([float(np.percentile(amps, 25)), float(np.percentile(amps, 75))]
                         if amps else None),
                amp_min=float(min(amps)) if amps else float('nan'),
                amp_max=float(max(amps)) if amps else float('nan'),
                n_with_censored=len([r for r in ok if r.get('n_censored', 0) > 0]),
                n_direction_up=len([r for r in usable if r.get('amp_uncensored', 0) >= 1.0]))


def aggregate_by_system(results):
    by = {}
    for r in results:
        by.setdefault(r['system'], []).append(r)
    return {k: aggregate(v) for k, v in sorted(by.items())}


if __name__ == '__main__':
    zip_path = sys.argv[1] if len(sys.argv) > 1 else 'rawdata/germinal_bli.zip'
    d = ND.load_germinal(zip_path)
    all_res = []
    for sname in sorted(d):
        print('=== %s (%d traces) ===' % (sname, len(d[sname])))
        res = run_system(sname, d[sname][:3])       # 自检只跑前 3 条
        all_res.extend(res)
        for r in res:
            if r.get('ok'):
                print('  %-14s amp_unc=%6.2f amp_raw=%7.2f cens=%d usable=%s repl=%s'
                      % (r['trace'][:14], r['amp_uncensored'], r['amp_raw'],
                         r['n_censored'], r['usable'], r['replicated']))
            else:
                print('  %-14s FAIL %s' % (r['trace'][:14], r['error'][:60]))
    print()
    print('aggregate:', aggregate(all_res))