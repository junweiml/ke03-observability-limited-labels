# -*- coding: utf-8 -*-
"""
ke03_newdata.py —— Germinal BLI 新数据集（6 个独立分子体系，117 条真实痕迹）的**唯一**加载器。

为什么必须单源：本项目已有一次教训——三个核心脚本各自复制了一份 `curves()`，
导致口径漂移（DEVIATION_LOG 记录在案）。新增实验若各自写解析，同样会漂。
**所有新实验一律调用本模块，不得另写解析。**

数据：Zenodo 20221722「Raw BLI and SPR data」(CC-BY-4.0) 的 Germinal_BLI.zip。
与项目现用体系（Zenodo 7998652 的 AE.A244/CH31）**无关**。

两个已探明的坑，本模块负责处理：
  1. **-99999 哨兵值**：部分传感器通道恒为 -99999（失效/未用通道）。直接参与拟合会
     污染结果 → 本模块把 ≤-1e4 的值置为 NaN，并在列选择时排除。
  2. **列数不一（7/8/11 列）**：不同体系导出列数不同；列语义为「时间 + 若干通道」，
     其中部分通道是拟合曲线或参考通道。本模块**按行为自动选列**（选最像真实结合曲线
     的那一列），而不是硬编码列号。

用法：
    import ke03_newdata as ND
    sysd = ND.load_germinal('rawdata/germinal_bli.zip')   # {system: [Trace, ...]}
    tr = sysd['il3_nb_BLI'][0]
    tr.t, tr.y, tr.name, tr.system, tr.nan_frac
"""
import os
import zipfile

import numpy as np

SENTINEL = -1e4          # ≤ 此值视为哨兵（-99999），置 NaN
SENTINEL_VAL = -99999.0


def _parse_matrix(raw):
    """解析制表符/空白分隔的数值矩阵；非数值行跳过。返回 (t, channels) 或 (None, None)。"""
    rows = []
    for line in raw.split('\n'):
        if not line.strip():
            continue
        nums = []
        bad = False
        for p in line.replace('\r', '').split('\t'):
            p = p.strip()
            if p == '':
                continue
            try:
                nums.append(float(p))
            except ValueError:
                bad = True
                break
        if not bad and len(nums) >= 2:
            rows.append(nums)
    if not rows:
        return None, None
    w = min(len(r) for r in rows)
    A = np.array([r[:w] for r in rows], dtype=float)
    t = A[:, 0]
    ch = A[:, 1:].copy()
    ch[ch <= SENTINEL] = np.nan          # 哨兵 → NaN（坑 1）
    return t, ch


def _curve_score(t, y):
    """给一列打分：多像一条真实结合曲线（有上升的关联相 + 下降的解离相）。

    做法：以峰值位置为分界；关联相幅度 = 峰值 - 前段基线；
    解离相幅度 = 峰值 - 尾部均值。两者都显著为正才像真实结合曲线。
    """
    good = np.isfinite(y)
    if good.sum() < len(y) * 0.5:        # 过半是 NaN → 该列基本不可用
        return -np.inf, None
    yg = y.copy()
    # 用有限值的中位数填充缺口，仅用于选列（不用于拟合）
    yg[~good] = np.nanmedian(y[good])
    ipk = int(np.argmax(yg))
    if ipk < 5 or ipk > len(yg) - 5:
        return -np.inf, None
    base = np.median(yg[:max(5, ipk // 5)])
    tail = np.median(yg[-max(5, len(yg) // 10):])
    assoc = yg[ipk] - base
    diss = yg[ipk] - tail
    if assoc <= 0 or diss <= 0:
        return -np.inf, None
    # 偏好：关联幅度大、且解离明显（两者都像结合曲线）
    score = min(assoc, diss) + 0.1 * assoc
    return score, ipk


class Trace(object):
    """一条真实 BLI 痕迹。"""

    __slots__ = ('t', 'y', 'name', 'system', 'nan_frac', 'peak_t', 'channel')

    def __init__(self, t, y, name, system, channel):
        self.t = t
        self.y = y
        self.name = name
        self.system = system
        self.channel = channel
        self.nan_frac = float(np.mean(~np.isfinite(y)))
        ipk = int(np.argmax(np.where(np.isfinite(y), y, -np.inf)))
        self.peak_t = float(t[ipk])

    def __repr__(self):
        return ('Trace(%s/%s t=[%.0f,%.0f] n=%d peak_t=%.0f nan=%.1f%%)'
                % (self.system, self.name, self.t.min(), self.t.max(),
                   len(self.t), self.peak_t, 100 * self.nan_frac))


def load_germinal(zip_path, systems=None, min_points=200, max_nan=0.5):
    """载入 Germinal BLI。返回 {system: [Trace, ...]}。

    参数：
      systems  : 只要这些体系（None = 全部 6 个）
      min_points: 少于该点数的痕迹丢弃
      max_nan  : NaN 比例超过该值的痕迹丢弃（数据不可用）
    """
    if not os.path.exists(zip_path):
        raise IOError('missing %s' % zip_path)
    z = zipfile.ZipFile(zip_path)
    out = {}
    for name in sorted(z.namelist()):
        if not name.startswith('Germinal_BLI/') or not name.endswith('.txt'):
            continue
        if 'MACOSX' in name:
            continue
        parts = name.split('/')
        if len(parts) < 3:
            continue
        sysname = parts[1]
        if systems is not None and sysname not in systems:
            continue
        raw = z.read(name).decode('utf-8', 'replace')
        t, ch = _parse_matrix(raw)
        if t is None or len(t) < min_points:
            continue
        # 选最像结合曲线的一列（坑 2）
        best, bi, bipk = -np.inf, None, None
        for j in range(ch.shape[1]):
            s, ipk = _curve_score(t, ch[:, j])
            if s > best:
                best, bi, bipk = s, j, ipk
        if bi is None:
            continue
        y = ch[:, bi]
        tr = Trace(t, y, os.path.basename(name).replace('.txt', ''), sysname, bi + 1)
        if tr.nan_frac > max_nan:
            continue
        out.setdefault(sysname, []).append(tr)
    return out


def summarize(sysd):
    """给出口径自检用的摘要（ASCII，便于远端控制台打印）。"""
    lines = []
    for k in sorted(sysd):
        trs = sysd[k]
        tmaxs = sorted({round(float(tr.t.max()), 0) for tr in trs})
        nan = float(np.mean([tr.nan_frac for tr in trs]))
        lines.append('%-16s n=%3d tmax=%s mean_nan=%.1f%%'
                     % (k, len(trs), tmaxs[:3], 100 * nan))
    return '\n'.join(lines)


if __name__ == '__main__':
    import sys
    p = sys.argv[1] if len(sys.argv) > 1 else 'rawdata/germinal_bli.zip'
    d = load_germinal(p)
    print(summarize(d))
    tot = sum(len(v) for v in d.values())
    print('systems=%d traces=%d' % (len(d), tot))