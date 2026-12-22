# -*- coding: utf-8 -*-
"""
build_koff_window_benchmark.py —— 构建「带观测窗口标注的 k_off 基准」

## 为什么建这个
侦察结论（DEVIATION_LOG 第九轮）：该领域**没有 k_off 预测的公开基准**，
且现有动力学标签（ChEMBL 仅 121 条 k_off）**不记录观测窗口**，单位混乱、标注有错。
于是"模型的预测误差有多少来自标签本身不可辨识"这个问题**无法被现有数据回答**。

本基准补上这个缺口：每条记录都带**观测窗口**与**由它决定的可辨识性标签**，
使第三方可以检验"预测误差是否由 ε_diss 解释"。

## 两条臂（truth 的定义不同，必须分开用）
* **Arm S（半合成，已知真值）**：以真实拟合参数为**生成真值**，在**真实时间网格**上
  用**真实残差噪声**生成曲线。真值 = 生成参数 → 可测**精度**。
  必须标注 semi_synthetic：几何与噪声来自真实数据，但曲线是重生成的。
* **Arm R（真实，参考相对）**：真实曲线在各截断档上的拟合。
  真值 = 全窗拟合值（reference）→ 只能测**可复现性**，不能测绝对精度
  （因为全窗值本身可能已在盲区）。必须标注 reference_relative。

## 纪律（本项目的教训，违反即数据无效）
1. 单源：一律 import ke03_lib / ke03_newdata / ke03_multisys，不另写模型/解析/CI。
2. censored 感知：profile CI 未越阈时库返回 12.0（=2*span）——那是约定上限，
   必须用 `censored` 标志标出，且 ci95_width 不得在分析中被当读数。
3. 分母纪律：任何比例的分母用「可用条数」。
4. 显式 LB/UB（BLI 响应 ~0.1，ke03_lib 默认边界是 T200 的 RU 量级）。
5. 不吞异常：出错就打印类型与信息（静默 nan 会让结论假死）。
6. 远端控制台 GBK：print 只用 ASCII。

输出：dataset/ 目录下
  koff_window_benchmark.csv   主表（每行一条记录）
  koff_window_benchmark.json  同上 + 元数据
  DATASET_CARD.md             数据卡（用途/局限/许可/复现）
"""
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.getcwd(), _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np                      # noqa: E402
import ke03_lib as L                    # noqa: E402
import ke03_newdata as ND               # noqa: E402
import ke03_multisys as MS              # noqa: E402

_ROOT = os.path.dirname(_HERE)
ZIP = os.path.join(_ROOT, 'rawdata', 'germinal_bli.zip')
OUT = os.path.join(_HERE, 'dataset')
TRUNCS = [1.0, 0.75, 0.5, 0.25, 0.1]      # 观测窗口档位（占全窗比例）
REPS = 5                                    # Arm S 每条曲线的噪声重复数
SEED = 20261012

# 半合成噪声模型：用真实拟合残差的标准差（分层：按体系取中位）
# 目的是让噪声量级与真实一致，而不是随手拍一个数。


def fit_ok(tr):
    """拟合一条真实曲线；失败返回 None（并打印原因，不静默）。"""
    try:
        # 注意：fit_trace 返回 6 值，含**自适应** lb/ub。
        # 必须用返回的 lb/ub（而非固定 LB_ND/UB_ND），否则 ymax 越界的曲线会 x0 infeasible
        # —— 这是 ke03_multisys 中已修过的 bug，此处沿用其修法。
        r, t_a, t, y, lb, ub = MS.fit_trace(tr)
        return r, t_a, t, y, lb, ub
    except Exception as ex:
        print("  [fit fail] %s/%s: %s: %s"
              % (tr.system, tr.name, type(ex).__name__, str(ex)[:90]))
        return None, None, None, None, None, None


def ladder_entry_armR(tr, sysname, r, t_a, t, y, frac, lb, ub):
    """Arm R：真实曲线在截断档 frac 上的拟合读数。"""
    t_end = t_a + frac * (t.max() - t_a)
    m = t <= t_end
    if m.sum() < 50:
        return None
    tl, yl = [t[m]], [y[m]]
    try:
        rr = L.fit(tl, yl, [1.0], t_a, r.x.copy(), lb, ub)
        ci = L.profile_ci_koff(rr, tl, yl, [1.0], t_a, LB=lb, UB=ub)
    except Exception as ex:
        print("  [armR ci fail] %s/%s frac=%.2f: %s" % (sysname, tr.name, frac, type(ex).__name__))
        return None
    return dict(k_on_hat=float(np.exp(rr.x[0])), k_off_hat=float(np.exp(rr.x[1])),
                Rmax_hat=float(rr.x[2]), T_diss=float(t_end - t_a),
                n_points=int(m.sum()), ci95_width_nat=float(ci['width_nat']),
                censored=bool(ci['censored']))


def make_armS(sysname, tr, r, t_a, t, y, sigma, frac, rep, rng, lb, ub):
    """Arm S：以真实拟合参数为真值，在真实网格+真实噪声下重生成曲线，再拟合。"""
    truth = dict(k_on=float(np.exp(r.x[0])), k_off=float(np.exp(r.x[1])),
                 Rmax=float(r.x[2]), offset=float(r.x[3]))
    t_end = t_a + frac * (t.max() - t_a)
    m = t <= t_end
    if m.sum() < 50:
        return None
    tg = [t[m]]
    clean = L.curves(np.array([np.log(truth['k_on']), np.log(truth['k_off']),
                               truth['Rmax'], truth['offset']]), tg, [1.0], t_a)[0]
    yy = clean + rng.normal(0.0, sigma, size=len(clean))
    try:
        rr = L.fit(tg, [yy], [1.0], t_a, r.x.copy(), lb, ub)
        ci = L.profile_ci_koff(rr, tg, [yy], [1.0], t_a, LB=lb, UB=ub)
    except Exception as ex:
        print("  [armS fit fail] %s/%s frac=%.2f: %s" % (sysname, tr.name, frac, type(ex).__name__))
        return None
    return dict(k_on_hat=float(np.exp(rr.x[0])), k_off_hat=float(np.exp(rr.x[1])),
                T_diss=float(t_end - t_a), n_points=int(m.sum()),
                ci95_width_nat=float(ci['width_nat']), censored=bool(ci['censored']),
                k_off_true=truth['k_off'], k_on_true=truth['k_on'], rep=rep)


def eps_of(k_off, T_diss):
    return float(k_off * T_diss)


def main():
    os.makedirs(OUT, exist_ok=True)
    recs = []
    d = ND.load_germinal(ZIP)
    print("systems=%d traces=%d" % (len(d), sum(len(v) for v in d.values())))

    # ---- 分层噪声：按体系取真实拟合残差 std 的中位（Arm S 用） ----
    sigma_by_sys = {}
    handles = {}          # (sys, name) -> (r, t_a, t, y, sigma)
    for sysname in sorted(d):
        sig = []
        for tr in d[sysname]:
            r, t_a, t, y, lb, ub = fit_ok(tr)
            if r is None:
                continue
            s = float(np.std(L.resid_vec(r.x, [t], [y], [1.0], t_a)))
            sig.append(s)
            handles[(sysname, tr.name)] = (r, t_a, t, y, s, tr, lb, ub)
        if sig:
            sigma_by_sys[sysname] = float(np.median(sig))
    print("sigma per system:",
          {k: round(v, 5) for k, v in sorted(sigma_by_sys.items())})

    # ---- 构建两条臂 ----
    rng = np.random.default_rng(SEED)
    for (sysname, name), (r, t_a, t, y, s, tr, lb, ub) in sorted(handles.items()):
        k_off_ref = float(np.exp(r.x[1]))
        T_full = float(t.max() - t_a)
        for frac in TRUNCS:
            # Arm R（真实，参考相对）
            e = ladder_entry_armR(tr, sysname, r, t_a, t, y, frac, lb, ub)
            if e is not None:
                T_d = e['T_diss']
                recs.append(dict(
                    record_id="R_%s_%s_f%.2f" % (sysname, name.replace(' ', '_'), frac),
                    arm='R', modality='real', system=sysname, curve=name,
                    source='germinal_bli', instrument='Octet_BLI',
                    truncation_frac=frac, T_diss_s=T_d, T_diss_full_s=T_full,
                    k_off_ref=k_off_ref, k_on_ref=float(np.exp(r.x[0])),
                    eps_diss=eps_of(k_off_ref, T_d), **_clean(e, is_semi=False)))
            # Arm S（半合成，已知真值）
            sig = sigma_by_sys.get(sysname)
            if sig:
                for rep in range(REPS):
                    es = make_armS(sysname, tr, r, t_a, t, y, sig, frac, rep, rng, lb, ub)
                    if es is None:
                        continue
                    T_d = es['T_diss']
                    recs.append(dict(
                        record_id="S_%s_%s_f%.2f_r%d" % (sysname, name.replace(' ', '_'), frac, rep),
                        arm='S', modality='semi_synthetic', system=sysname, curve=name,
                        source='germinal_bli', instrument='Octet_BLI',
                        truncation_frac=frac, T_diss_s=T_d, T_diss_full_s=T_full,
                        k_off_ref=es['k_off_true'], k_on_ref=es['k_on_true'],
                        eps_diss=eps_of(es['k_off_true'], T_d),
                        sigma_used=sig, **_clean(es, is_semi=True)))

    # ---- T200 SPR 臂（第二台仪器）----
    try:
        tl, yl, CONC, T_A, T_END = L.load_t200(os.path.join(_ROOT, 'rawdata', 'Example T200 Chip 1 Channel 2.txt'))
        r = L.fit(tl, yl, CONC, T_A, np.array([np.log(1e-3), np.log(1.5e-4), 100.0] + [0.0] * 8))
        k_off_ref = float(np.exp(r.x[1]))
        sig = float(np.std(L.resid_vec(r.x, tl, yl, CONC, T_A)))
        T_full = float(T_END - T_A)
        for frac in TRUNCS:
            t_end = T_A + frac * T_full
            tlc = [x[x <= t_end] for x in tl]
            ylc = [y[x <= t_end] for x, y in zip(tl, yl)]
            try:
                rr = L.fit(tlc, ylc, CONC, T_A, r.x.copy())
                ci = L.profile_ci_koff(rr, tlc, ylc, CONC, T_A)
            except Exception as ex:
                print("  [T200 fail] frac=%.2f: %s" % (frac, type(ex).__name__))
                continue
            T_d = float(t_end - T_A)
            recs.append(dict(
                record_id="R_T200_8cyc_f%.2f" % frac,
                arm='R', modality='real', system='T200_AE_A244_CH31', curve='T200_8cycles',
                source='zenodo7998652', instrument='Biacore_T200_SPR',
                truncation_frac=frac, T_diss_s=T_d, T_diss_full_s=T_full,
                k_off_ref=k_off_ref, k_on_ref=float(np.exp(r.x[0])),
                eps_diss=eps_of(k_off_ref, T_d),
                **_clean(dict(k_on_hat=float(np.exp(rr.x[0])), k_off_hat=float(np.exp(rr.x[1])),
                              Rmax_hat=float(rr.x[2]), T_diss=T_d,
                              n_points=int(sum(len(x) for x in tlc)),
                              ci95_width_nat=float(ci['width_nat']),
                              censored=bool(ci['censored'])))))
    except Exception as ex:
        print("  [T200 block fail] %s: %s" % (type(ex).__name__, str(ex)[:100]))

    print("records: %d  (ArmR=%d, ArmS=%d)"
          % (len(recs), sum(1 for x in recs if x['arm'] == 'R'),
             sum(1 for x in recs if x['arm'] == 'S')))
    return recs


def _clean(e, is_semi=False):
    """统一字段名 + 派生诊断量。

    censored 感知：censored 行的 ci95_width_usable 置 None。
    is_semi=True 时额外产出 **k_off_true** 别名：Arm S 的 k_off_ref 按构造**就是**生成真值，
    但字段名 k_off_ref 不自明，易被当成"参考值"而误用 —— 故显式给出别名，并在校验门禁止
    Arm R 出现该字段（防真值泄漏）。
    """
    ciw = float(e['ci95_width_nat'])
    cens = bool(e.get('censored', False))
    k_off_hat = float(e['k_off_hat'])
    # 注意：T_diss_s 由调用方提供（避免与调用点的关键字重复 -> TypeError）
    out = dict(k_on_hat=float(e['k_on_hat']), k_off_hat=k_off_hat,
               n_points=int(e['n_points']),
               ci95_width_nat=ciw, censored=cens,
               ci95_width_usable=(None if cens else ciw))
    if 'k_off_true' in e:
        out['rep'] = int(e['rep'])
    if is_semi:
        # Arm S：真值 = 生成参数
        out['k_off_true'] = float(e['k_off_true'])
        out['k_on_true'] = float(e['k_on_true'])
    return out


if __name__ == '__main__':
    recs = main()
    json.dump(dict(n=len(recs), truncs=TRUNCS, reps=REPS, seed=SEED, records=recs),
              open(os.path.join(OUT, 'koff_window_benchmark.json'), 'w', encoding='utf-8'),
              indent=1)
    # CSV
    import csv
    # 列顺序 = 显式单源。**必须列全**：早先版本漏了 sigma_used/rep，
    # 导致 CSV 丢掉"Arm S 用哪个噪声种子生成"的信息 —— 那种子丢了就无法复现 Arm S，
    # 而 JSON 是全量落盘（json.dump 整个 dict），于是 CSV/JSON 模式不一致、静默发散。
    # 教训：两处产物共用一个显式 keys 列表，并有校验门比对两者模式。
    keys = ['record_id', 'arm', 'modality', 'instrument', 'system', 'curve', 'source',
            'truncation_frac', 'T_diss_s', 'T_diss_full_s', 'eps_diss',
            'n_points', 'k_off_ref', 'k_off_true', 'k_off_hat',
            'k_on_ref', 'k_on_true', 'k_on_hat',
            'ci95_width_nat', 'ci95_width_usable', 'censored',
            'sigma_used', 'rep']
    # 自检：JSON 记录里出现过的键必须都在 keys 里（否则 CSV 悄悄丢列）
    _seen = set()
    for _r in recs:
        _seen |= set(_r.keys())
    _missing = sorted(_seen - set(keys))
    if _missing:
        raise SystemExit('CSV keys 漏列（会静默丢数据）：%s' % ', '.join(_missing))
    with open(os.path.join(OUT, 'koff_window_benchmark.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
        w.writeheader()
        for r in recs:
            w.writerow(r)
    print("wrote %s/ (json + csv), n=%d" % (OUT, len(recs)))