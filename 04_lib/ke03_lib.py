# -*- coding: utf-8 -*-
"""
KE03 共享动力学库 —— 所有实验必须通过本模块调用模型。

为什么存在：六个并行实验若各自重新实现 1:1 Langmuir 模型 / profile-likelihood /
Fisher 信息，实现分歧会让各实验的数字不可比，整个验证失效。本模块把**已经过判死实验
验证并修复**（见 DEVIATION_LOG.md D1）的实现固定下来，任何实验只调用、不重写。

关键修复（不得回退）：
  curves() 对所有 t 有定义；截断只通过"子集化数据+时间网格"实现，
  绝不把窗口外的模型值钳成 0（那会虚增残差、抬高 CI 阈值）。

单位约定：浓度用数据自带的表观单位；k_on 相应为表观单位，不影响 ε=λT_w 的无量纲结论。
"""
import numpy as np
from scipy.optimize import least_squares

__all__ = [
    "make_bounds", "curves", "resid_vec", "rss", "fit",
    "profile_ci_koff", "fim_full", "fim3", "fim_weighted", "jac_rows",
    "jac_rows_analytic", "schur_vkk", "fim_from_times", "d_optimal_times", "subset_cycles",
    "load_t200", "load_bli", "sigma_squared", "eps_diss", "ci_from_variance",
]


def make_bounds(n_offsets, rmax_max=1000.0, off_range=5.0, rmax_min=1.0):
    """参数顺序：[log k_on, log k_off, Rmax, offset_0 ... offset_{n-1}]

    rmax_min 默认 1.0，与 E2（T200，RU 量级）一致，故既有实验不受影响。
    E4 的 BLI 需要更小的 Rmax 下界（响应为 nm 量级），调用时传 rmax_min=1e-4。
    """
    LB = np.array([np.log(1e-9), np.log(1e-9), rmax_min] + [-off_range] * n_offsets)
    UB = np.array([np.log(1e2), np.log(1e0), rmax_max] + [off_range] * n_offsets)
    return LB, UB


def curves(params, tgrids, conc, t_a):
    """1:1 Langmuir + 每循环基线偏移，对**所有** t 有定义（无上钳）。

    t<0 基线；[0,t_a) 结合；t>=t_a 解离。截断由调用方对数据与网格做子集化实现。
    """
    k_on = np.exp(params[0]); k_off = np.exp(params[1])
    Rmax = params[2]; offs = params[3:]
    out = []
    for c, t in enumerate(tgrids):
        C = conc[c]
        lam = k_on * C + k_off
        Req = Rmax * k_on * C / lam
        Rta = Req * (1.0 - np.exp(-lam * t_a))
        R = np.zeros_like(t)
        ass = (t >= 0) & (t < t_a)
        dis = t >= t_a
        R[ass] = Req * (1.0 - np.exp(-lam * t[ass]))
        R[dis] = Rta * np.exp(-k_off * (t[dis] - t_a))
        out.append(R + offs[c])
    return out


def resid_vec(params, tgrids, ys, conc, t_a):
    return np.concatenate([m - y for m, y in zip(curves(params, tgrids, conc, t_a), ys)])


def rss(params, tgrids, ys, conc, t_a):
    r = resid_vec(params, tgrids, ys, conc, t_a)
    return float(r @ r)


def fit(tgrids, ys, conc, t_a, p0, LB=None, UB=None, max_nfev=8000):
    """全局最小二乘拟合。bounds 缺省时按 p0 长度推导。"""
    if LB is None or UB is None:
        LB, UB = make_bounds(len(p0) - 3)
    res = least_squares(lambda x: resid_vec(x, tgrids, ys, conc, t_a), p0,
                        bounds=(LB, UB), x_scale='jac', max_nfev=max_nfev)
    return res


def profile_ci_koff(res, tgrids, ys, conc, t_a, span=6.0, ngrid=49, LB=None, UB=None):
    """k_off (log 尺度) 的 profile-likelihood 95% CI，其余参数重新优化。

    返回 dict(width_nat, censored)。censored=True 表示扫描范围内 profile 未越过阈值，
    width 取 2*span——**所有实验臂用同一约定**，保证放大倍数可比。
    """
    if LB is None or UB is None:
        LB, UB = make_bounds(len(res.x) - 3)
    n = len(res.fun); p = len(res.x)
    rss_hat = rss(res.x, tgrids, ys, conc, t_a)
    s2 = rss_hat / (n - p)
    thr = rss_hat + 3.841 * s2
    free = [i for i in range(p) if i != 1]
    lb_f, ub_f = LB[free], UB[free]

    def prof(beta):
        def g(xf):
            x = res.x.copy(); x[1] = beta; x[free] = xf
            return resid_vec(x, tgrids, ys, conc, t_a)
        r = least_squares(g, res.x[free], bounds=(lb_f, ub_f), x_scale='jac', max_nfev=4000)
        x = res.x.copy(); x[1] = beta; x[free] = r.x
        return rss(x, tgrids, ys, conc, t_a)

    bhat = res.x[1]
    grid = np.linspace(bhat - span, bhat + span, ngrid)
    pv = np.array([prof(b) for b in grid])
    below = pv <= thr
    if not below.any():
        return dict(width_nat=2 * span, censored=True)
    li = int(np.where(below)[0][0]); hi = int(np.where(below)[0][-1])

    def bisect(a, b):
        fa = prof(a) - thr
        for _ in range(30):
            m = 0.5 * (a + b); fm = prof(m) - thr
            if fa * fm <= 0:
                b = m
            else:
                a, fa = m, fm
        return 0.5 * (a + b)

    lo = bisect(grid[max(li - 1, 0)], grid[li]) if li > 0 else grid[0]
    up = bisect(grid[hi], grid[min(hi + 1, ngrid - 1)]) if hi < ngrid - 1 else grid[-1]
    cens = (li == 0) or (hi == ngrid - 1)
    return dict(width_nat=float(up - lo) if not cens else 2 * span, censored=bool(cens))


def fim_full(params, tgrids, conc, t_a, h=1e-6):
    """完整 Fisher 信息（3+N 参数），返回 (F, eigvals, Var(k_off))。

    Var(k_off) = [F^-1]_{1,1} 是**数值稳定**的可辨识性度量；
    不要用 det F 做判据——det F = O(eps^6) 会下溢，出现 0 与负值（见 DEVIATION_LOG D3）。
    """
    nP = len(params); J = []
    for c, t in enumerate(tgrids):
        base = curves(params, tgrids, conc, t_a)[c]
        g = np.zeros((len(t), nP))
        for k in range(nP):
            pp = params.copy(); pp[k] += h
            g[:, k] = (curves(pp, tgrids, conc, t_a)[c] - base) / h
        J.append(g)
    Jm = np.vstack(J)
    F = Jm.T @ Jm
    ev = np.linalg.eigvalsh(F)
    try:
        v_kk = float(np.linalg.pinv(F, rcond=1e-14)[1, 1])
    except Exception:
        v_kk = float('nan')
    return F, ev, v_kk


def fim_weighted(params, tgrids, conc, t_a, weights, h=1e-6, rcond=1e-14):
    """**按采样密度加权的** Fisher 信息（E5 新增；不改动 fim_full 的任何数值路径）。

    动机：fim_full 把每个数据点等权相加，因此 F ∝ 1/dt——把同一物理窗口加密采样
    会人为抬高信息量。E5 要扫描"跨度很宽的窗口"（ε 从 0.05 到 5），若各 ε 用相同
    点数，则窗口越长采样越疏、F 被系统性压低，转折会被这个伪影盖住。
    正确做法：每个数据点带权重 w_i（通常取该时刻的实际采样间隔 Δt_i，矩形积分权重），
    F = Σ_i w_i · g_i g_iᵀ。这样 F 逼近**单位采样密度**下的连续 Fisher 信息，
    与时间网格的疏密无关（见 E5 报告的网格加密不变性检查）。

    参数：weights 为长度 = len(tgrids) 的序列，每个元素是该曲线各点的权重数组。
    返回 (F, eigvals, Var(k_off))，Var(k_off) = [F^-1]_{1,1} 单位是"每单位采样密度的
    方差"，乘 dt_ref 即得 dt_ref 采样间隔下的 Var(k_off)（单位 (log k_off)²）。
    """
    nP = len(params); Ft = None
    for c, t in enumerate(tgrids):
        base = curves(params, tgrids, conc, t_a)[c]
        g = np.zeros((len(t), nP))
        for k in range(nP):
            pp = params.copy(); pp[k] += h
            g[:, k] = (curves(pp, tgrids, conc, t_a)[c] - base) / h
        gw = g * np.asarray(weights[c], dtype=float)[:, None]
        blk = g.T @ gw
        Ft = blk if Ft is None else Ft + blk
    ev = np.linalg.eigvalsh(Ft)
    try:
        v_kk = float(np.linalg.pinv(Ft, rcond=rcond)[1, 1])
    except Exception:
        v_kk = float('nan')
    return Ft, ev, v_kk


def ci_from_variance(var_koff, sigma=1.0, dt_ref=0.1, z=1.959963985):
    """Var_weighted(log k_off) -> 95% CI 宽度（对数尺度）：CI = 2*z*sigma*sqrt(Var_w * dt_ref)。

    **量纲口径（两条路径殊途同归，勿只用一半）**
      * 路径 A（校正到 dt_ref 网格）：若用 fim_weighted（权重 = 各点采样间隔 Δt_i），
        得到的是"单位采样密度"的方差 Var_w，须乘回一个**参考采样间隔 dt_ref** 才等于
        dt_ref 网格上的方差：Var_dtref = Var_w · dt_ref。
      * 路径 B（直接用真实网格）：若用 fim_full（各点等权，无权重），得到的就是
        **该网格自身**的方差，**不要**再乘任何因子。

    两条路径在同一网格上彼此自洽：真实 T200 全窗（dt≈0.1024 s）上
    fim_full 给 CI=0.007955，fim_weighted 乘 dt_ref=0.1 给 CI=0.007936，
    而 profile-likelihood 实测 0.00797——三者一致到 0.5%。

    **重要**：dt_ref 不是"每点权重"，而是**把采样密度归一化后的绝对刻度**。
    跨臂比较绝对 CI 时必须让所有臂用同一个 dt_ref（本实验统一 dt_ref=0.1 s）；
    只看比值/斜率时 dt_ref 在单个扫描内是常数，不影响结论。
    """
    return float(2.0 * z * sigma * float((float(var_koff) * float(dt_ref)) ** 0.5))


def fim3(params, tgrids, conc, t_a, h=1e-5):
    """只对 (log k_on, log k_off, Rmax) 的 Fisher 信息（用于标度律扫描）。"""
    th = np.array([params[0], params[1], params[2]])
    J = []
    for c, t in enumerate(tgrids):
        base = curves(np.concatenate([th, params[3:]]), tgrids, conc, t_a)[c]
        g = np.zeros((len(t), 3))
        for k in range(3):
            thp = th.copy(); thp[k] += h
            mp = curves(np.concatenate([thp, params[3:]]), tgrids, conc, t_a)[c]
            g[:, k] = (mp - base) / h
        J.append(g)
    Jm = np.vstack(J)
    return Jm.T @ Jm


def jac_rows(params, tgrids, conc, t_a, h=1e-6):
    """逐数据点的雅可比行（与 fim_full 用**同一个** curves 差分），按目录顺序堆叠。

    返回 (J, row_owner)：J 形状 (n_total, n_params)，row_owner[i] 为该行所属曲线索引。
    E8 的 D-最优采样规划器需要"只取某些时刻"的 FIM，用本函数避免重复实现差分。
    """
    nP = len(params); Jl = []; owner = []
    for c, t in enumerate(tgrids):
        base = curves(params, tgrids, conc, t_a)[c]
        g = np.zeros((len(t), nP))
        for k in range(nP):
            pp = params.copy(); pp[k] += h
            g[:, k] = (curves(pp, tgrids, conc, t_a)[c] - base) / h
        Jl.append(g); owner.append(np.full(len(t), c))
    return np.vstack(Jl), np.concatenate(owner)


def jac_rows_analytic(params, tgrids, conc, t_a):
    """**解析**雅可比行（与 curves 的模型完全一致，无差分步长）。

    E6 新增。动机：D-最优采样时刻的优化器要调用 FIM 上万次；用 jac_rows 的中心/前向
    差分时 `curves` 是纯 Python 循环，单次 FIM 评估 ~1e-2 s，且 h=1e-6 的差分噪声会
    让 Nelder-Mead/DE 的线搜索失效（出现 NaN）。解析导数把单次 FIM 降到 ~1e-4 s 且无噪声。

    数学（记 u=exp(params[0])=k_on, k=exp(params[1])=k_off, R=Rmax）：
      λ = uC+k,  Req = R u C/λ,  ∂Req/∂log u = Req·k/λ,  ∂Req/∂log k = -Req·k/λ
      （两式之和为 0，因为 Req 只依赖 k/(uC) 的比值——这是一条可用的自检恒等式）
      结合相 (0<=t<t_a):  A(t)=1-exp(-λt)
          ∂R/∂log u = (∂Req/∂log u)·A + Req·t·exp(-λt)·uC
          ∂R/∂log k = (∂Req/∂log k)·A + Req·t·exp(-λt)·k
      解离相 (t>=t_a):  R = Rta·exp(-k(t-t_a)),  Rta=Req·A(t_a)
          ∂R/∂log u = (∂Req/∂log u)·A(t_a)·E + Req·t_a·exp(-λt_a)·uC·E
          ∂R/∂log k = [(∂Req/∂log k)·A(t_a) + Req·t_a·exp(-λt_a)·k]·E
                      - k(t-t_a)·Rta·E        （E=exp(-k(t-t_a))）
      基线外 (t<0) 全部为 0；∂R/∂Rmax = R/Rmax；∂R/∂offset_c = 1。

    返回 (J, row_owner)，与 jac_rows 同形状/同顺序，可直接互换。
    """
    u = float(np.exp(params[0])); k = float(np.exp(params[1])); Rm = float(params[2])
    nP = len(params); Jl = []; owner = []
    for c, t in enumerate(tgrids):
        C = float(conc[c]); lam = u * C + k
        Req = Rm * u * C / lam
        dReq_du = Req * k / lam
        dReq_dk = -Req * k / lam
        A = 1.0 - np.exp(-lam * t_a)
        Rta = Req * A
        dRta_du = dReq_du * A + Req * t_a * np.exp(-lam * t_a) * u * C
        dRta_dk = dReq_dk * A + Req * t_a * np.exp(-lam * t_a) * k
        t = np.asarray(t, dtype=float)
        g = np.zeros((len(t), nP))
        Rref = np.zeros_like(t)
        ass = (t >= 0) & (t < t_a); dis = t >= t_a
        if ass.any():
            ta_ = t[ass]; Ea = np.exp(-lam * ta_); Aa = 1.0 - Ea
            g[ass, 0] = dReq_du * Aa + Req * ta_ * Ea * u * C
            g[ass, 1] = dReq_dk * Aa + Req * ta_ * Ea * k
            Rref[ass] = Req * Aa
        if dis.any():
            td = t[dis]; E = np.exp(-k * (td - t_a))
            g[dis, 0] = dRta_du * E
            g[dis, 1] = dRta_dk * E - k * (td - t_a) * Rta * E
            Rref[dis] = Rta * E
        if Rm != 0:
            g[:, 2] = Rref / Rm
        g[:, 3 + c] = 1.0
        Jl.append(g); owner.append(np.full(len(t), c))
    return np.vstack(Jl), np.concatenate(owner)


def schur_vkk(F, nkin=3):
    """把基线 offset（后 n*n_offsets 个）**解析地剖面掉**后的 k_off 方差与诊断量。

    E6 新增。为什么必须剖面掉 offset：真实 T200 有 8 条曲线、每个循环一个自由基线，
    共 11 个参数。offset 在 FIM 里只与常数方向共线；直接对 11×11 求逆会因 offset 之间
    （以及 offset 与 Rmax）近似共线而放大数值噪声。剖面（Schur 补）后只剩 3 个动力学
    参数的 3×3 矩阵 S，`[S^-1]_{1,1}` 就是"其余参数自由重优化后 log k_off 的渐近方差"，
    与 profile-likelihood 的语义一致。

    返回 (v_kk, cond, lam_min)：cond/lam_min 是 S 的条件数与最小特征值。若 S 非正定或
    条件数 > 1e12（近奇异，多见于采样时刻退化重复），返回 (inf, inf, -inf)，
    调用方应把该设计当作**不可用**（这正是我们要避免的实测退化设计）。
    """
    nkin = int(nkin)
    A = F[:nkin, :nkin]; B = F[:nkin, nkin:]; C = F[nkin:, nkin:]
    try:
        S = A - B @ np.linalg.solve(C, B.T)
    except np.linalg.LinAlgError:
        return float('inf'), float('inf'), float('-inf')
    ev = np.linalg.eigvalsh(S)
    if ev[0] <= 0 or (ev[-1] / ev[0]) > 1e12 or not np.all(np.isfinite(ev)):
        return float('inf'), float('inf'), float(ev[0])
    try:
        v = float(np.linalg.inv(S)[1, 1])
    except np.linalg.LinAlgError:
        return float('inf'), float('inf'), float(ev[0])
    if not np.isfinite(v) or v <= 0:
        return float('inf'), float('inf'), float(ev[0])
    return v, float(ev[-1] / ev[0]), float(ev[0])


def subset_cycles(params, conc, cycles):
    """取参数向量/浓度向量的**子集循环**视图，用于单循环或部分循环的设计计算。

    E6 新增。`fim_from_times` 的 FIM 只在 (log k_on, log k_off, Rmax) + 每个传入循环的
    offset 上定义，所以必须保证 `len(params) == 3 + len(conc)`。直接传"全 8 循环的参数
    向量 + 只有 1 个元素的 conc"会留下 7 列全零的 offset 列，使 offset 块 C 奇异、
    Schur 补直接失败（实测返回 inf）——本函数就是为避免这个口径错误而加。
    """
    import numpy as _np
    cycles = list(cycles)
    conc = _np.asarray(conc, dtype=float)
    p = _np.concatenate([_np.asarray(params, dtype=float)[:3],
                         _np.asarray(params, dtype=float)[3:][cycles]])
    return p, conc[cycles]


def fim_from_times(params, times, conc, t_a, h=1e-6, analytic=True):
    """给定**任意采样时刻**（同一个 times 复用到每条曲线）的完整 FIM。

    E6 新增。E6 的自变量就是采样时刻本身，所以需要"任意时刻处的 FIM"，
    而不是 fim_full 那种"在每个现有数据点上累加"。返回 (F, n_rows_used)。

    要求 `len(params) == 3 + len(conc)`（否则 offset 列数不匹配，F 秩亏）。
    取部分循环请用 `subset_cycles`。analytic=True 走 jac_rows_analytic（解析、快、
    无差分噪声）；analytic=False 走 jac_rows（与既有实现完全相同的差分），用于自检对账。
    """
    if len(params) != 3 + len(conc):
        raise ValueError("fim_from_times: len(params)=%d != 3+len(conc)=%d（用 subset_cycles 取子集）"
                         % (len(params), 3 + len(conc)))
    times = np.sort(np.asarray(times, dtype=float))
    tg = [times] * len(conc)
    if analytic:
        Jm, _ = jac_rows_analytic(params, tg, conc, t_a)
    else:
        Jm, _ = jac_rows(params, tg, conc, t_a, h=h)
    return Jm.T @ Jm, Jm.shape[0]


def _weak_compositions(n, k):
    """把 n 个点分到 k 个**有序**且每个 ≥1 的组（成分/多重性枚举）。"""
    def rec(rem, parts):
        if len(parts) == k - 1:
            if rem >= 1:
                yield tuple(parts + [rem])
            return
        for m in range(1, rem - (k - len(parts) - 1)):
            yield from rec(rem - m, parts + [m])
    return list(rec(n, []))


def d_optimal_times(params, conc, t_a, t_max, budget=None, n_points=8,
                    k_supports=(1, 2, 3), n_starts=12, seed=0, min_gap=1e-3):
    """**最小 Var(log k_off) 的采样时刻设计器**（E6 新增）。

    问题（与 EXPERIMENT_PLAN.md E6 节逐字对应）：在 Σ_i t_i ≤ T_budget 下选
    n_points 个采样时刻 t_i ∈ [0, t_max]，使 profile（Schur 补）后的
    Var(log k_off) 最小。

    为什么目标不用 det F：det F = O(ε⁶) 会下溢成 0/负值（DEVIATION_LOG D3、
    KILL_TEST R1），故用数值稳定的 `schur_vkk`（把基线 offset 剖面掉后的
    Var(log k_off)）。这正是 plan E6 节"**优先用数值稳定的目标，如 Var(k_off)
    最小化**"的落地。

    为什么参数化成"支持点 + 多重性"而不是 N 个自由时刻：
      (a) 设计理论（Carathéodory）说最优设计至多需要 p 个支持点（动力学参数 p=3）；
      (b) 把多个采样时刻放在同一个坐标在物理上不可实现（那是同一次观测），而
          优化器**总会**把所有点挤到一个坐标（实测：jac 行完全相同 → Schur 矩阵
          秩亏，`min_gap=1e-3` 的防护把重复点变成几乎重复点，F 近奇异，数值噪声
          反而"赢"）。用互不相同的支持点 + 整数多重性（代表"在该时刻多平均几次"）
          既是最优设计的自然形式，又结构性地排除该退化。
    做法：枚举 k ∈ k_supports 的每一种成分 n_points = m_1+...+m_k，对支持时刻做
    多起点 SLSQP，约束 Σ m_j t_j ≤ budget。**完全确定性**（seed 固定），无随机全局
    搜索，故可复现。

    返回 dict: times（展开的 n_points 个时刻，含重复）、supports、multiplicities、
    v_koff、cond、budget_used、n_points、k、ok。
    """
    from scipy.optimize import minimize
    rng = np.random.default_rng(seed)
    conc = np.asarray(conc, dtype=float)
    if budget is None:
        budget = t_max * n_points
    span = max(float(t_max), 1.0)
    best = None
    for k in k_supports:
        if k > n_points:
            continue
        for mult in _weak_compositions(n_points, k):
            m = np.array(mult, dtype=float)

            def pack(x):
                s = np.sort(np.clip(np.asarray(x, dtype=float), 0.0, span))
                if k > 1:  # 保证支持点互不重合
                    s = np.maximum.accumulate(
                        s + np.concatenate([[0.0], np.full(k - 1, min_gap)]))
                    s = np.minimum(s, span)
                return s

            def obj(x):
                s = pack(x)
                if np.dot(m, s) > budget + 1e-9:
                    return 1e6
                ts = np.repeat(s, m.astype(int))
                F, _ = fim_from_times(params, ts, conc, t_a)
                v, c, _ = schur_vkk(F, 3)
                if not np.isfinite(v) or v <= 0:
                    return 1e6
                return float(np.log(v))

            cons = [dict(type='ineq', fun=lambda x: budget - np.dot(m, pack(x)))]
            for st in range(n_starts):
                if st == 0:
                    x0 = np.linspace(0.0, min(span, budget / n_points), k)
                else:
                    x0 = np.sort(rng.uniform(0.0, span * 0.9, size=k))
                try:
                    r = minimize(obj, x0, method='SLSQP',
                                 bounds=[(0.0, span)] * k,
                                 constraints=cons,
                                 options=dict(maxiter=500, ftol=1e-13))
                except Exception:
                    continue
                if not np.isfinite(r.fun) or r.fun >= 1e5:
                    continue
                if best is None or r.fun < best[0]:
                    best = (float(r.fun), pack(r.x).copy(), tuple(mult), k)
            # 确定性兜底：若所有随机起点都被判为不可行（预算过紧时常见），
            # 用"按当前支持点方向缩放到恰好可行"的构造解再试一次——
            # 保证求解器在可行域内总能返回一个可用设计，绝不返回 None。
            s_feas = pack(np.linspace(0.0, min(span, budget / n_points), k))
            if np.dot(m, s_feas) > budget + 1e-9:
                s_feas = pack(np.linspace(0.0, min(span, budget / n_points), k))
                # 以第一个支持点为锚，按比例缩到恰好满足预算
                need = budget - m[0] * s_feas[0]
                rem = m[1:].sum()
                s_feas = pack(np.concatenate([[s_feas[0]],
                                              np.full(k - 1, max(need / rem, min_gap))]))
            try:
                fb = obj(s_feas)
            except Exception:
                fb = 1e6
            if np.isfinite(fb) and fb < 1e5 and (best is None or fb < best[0]):
                best = (float(fb), s_feas.copy(), tuple(mult), k)
    if best is None:
        return dict(times=None, supports=None, multiplicities=None, v_koff=float('inf'),
                    cond=float('inf'), budget_used=None, n_points=n_points, k=None, ok=False)
    fun, s, mult, k = best
    ts = np.sort(np.repeat(s, np.array(mult)))
    F, _ = fim_from_times(params, ts, conc, t_a)
    v, c, _ = schur_vkk(F, 3)
    return dict(times=ts, supports=s, multiplicities=list(mult), v_koff=float(v),
                cond=float(c), budget_used=float(np.dot(np.array(mult, float), s)),
                n_points=n_points, k=int(k), ok=True)


def load_t200(path=None):
    """载入已验证的真实 T200 传感图。

    返回 (t_list, y_list, conc, t_a, t_end)，8 个浓度循环。
    原始文件：Zenodo 7998652 (Duke CHSI) 的 Example T200 Chip 1 Channel 2.txt
    """
    import os
    if path is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            'rawdata', 'Example T200 Chip 1 Channel 2.txt')
    lines = [l for l in open(path, encoding='utf-8', errors='replace').read().split('\n') if l.strip()]
    recs = []
    for r in lines[1:]:
        pv = r.split('\t')
        if len(pv) < 16:
            continue
        try:
            recs.append([float(x) for x in pv[:16]])
        except ValueError:
            continue
    A = np.array(recs)
    NC = 8
    CONC = np.array([1.562, 3.125, 6.25, 12.5, 25.0, 50.0, 100.0, 200.0])
    T_A = 180.4
    T_END = float(min(A[:, 2 * c].max() for c in range(NC)))
    t_list = [A[:, 2 * c] for c in range(NC)]
    y_list = [A[:, 2 * c + 1] for c in range(NC)]
    return t_list, y_list, CONC, T_A, T_END


def load_bli(path=None, sensors=None):
    """载入已验证的真实 BLI (ForteBio Octet Red384) 传感图，每个传感器一条 1:1 循环。

    E8 新增（不改变任何既有模型实现），供最小测试集与跨仪器检查使用。
    原始数据：Zenodo 7998652 (Duke CHSI, CC-BY-4.0) 的
    "Example Files - BLI/BLI Example Tray 1.zip"，每文件 A1..G2 一个传感器。

    返回 dict: name -> dict(t, y, conc_M, t_assoc_s, t_diss_s)
      t          : 时间轴（秒，仪器时间戳，关联起始 = t0）
      y         : 响应（nm，Octet 原始单位；**未做基线扣除**，README 说明）
      conc_M     : 分析物浓度（M），取自文件头 Conc1，例如 '1E-06' -> 1e-6
      t_assoc_s  : 关联相长度（Stop1-Start1 中关联结束时刻；此处为文件内关联相时长）
      t_diss_s   : 观测到的解离相长度（数据末点 - 关联结束时刻）

    文件头字段 Kobs/Koff 为厂商自带分析结果；本数据包中 Koff=0（厂商未给出有效
    k_off），恰好印证本工作的主张——该窗口下 k_off 本身未被确定。
    """
    import os, zipfile, re
    if path is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            'rawdata', 'bli_tray.zip')
    z = zipfile.ZipFile(path)
    names = sorted(n for n in z.namelist() if n.endswith('Results.txt'))
    if sensors is not None:
        names = [n for n in names
                 if os.path.basename(n).replace('Results.txt', '') in sensors]
    out = {}
    for n in names:
        key = os.path.basename(n).replace('Results.txt', '')
        raw = z.read(n).decode('utf-8', errors='replace')
        lines = [l for l in raw.split('\n') if l.strip()]
        hdr = {}
        body = []
        for l in lines:
            parts = [p for p in l.replace('\r', '').split('\t') if p != '']
            if len(parts) == 3 and parts[0] == 'Time1':
                continue
            if len(parts) == 3:
                body.append(parts)
            elif len(parts) == 2:
                hdr[parts[0]] = parts[1].strip()
        t = np.array([float(p[0]) for p in body])
        y = np.array([float(p[1]) for p in body])
        start = float(hdr.get('Start1', t.min()))
        stop = float(hdr.get('Stop1', t.max()))
        conc_M = float(hdr.get('Conc1', 'nan'))
        # BLI 示例数据在关联相结束后响应**缓慢**衰减（未见把响应打到 0 的强解离步骤），
        # 故数据中没有可直接读取的解离起点；关联相长度按数据包约定取为 300 s
        # （见 README「数据来源」：关联 300 s / 解离约 900 s，与同包 PDF 传感图一致）。
        # E8 的 BLI 检查只用解离窗口的 FIM/口径，因此该分界点仅影响窗口划分；
        # 最小测试集同时提供真实 T200 循环，供需要精确 t_a 的回归对照使用。
        t_assoc_s = 300.0
        out[key] = dict(t=t, y=y, conc_M=conc_M, t_assoc_s=t_assoc_s,
                        t_diss_s=float(t.max() - t.min() - t_assoc_s))
    return out


def sigma_squared(res, tgrids, ys, conc, t_a):
    """残差方差 s^2 = RSS/(n-p)，即经过 sigma^2 归一化的 FIM 的正确尺度。"""
    n = len(res.fun); p = len(res.x)
    return rss(res.x, tgrids, ys, conc, t_a) / (n - p)


def eps_diss(k_off, T_diss):
    """无量纲解离窗口数 ε_diss = k_off * T_diss。"""
    return float(k_off) * float(T_diss)