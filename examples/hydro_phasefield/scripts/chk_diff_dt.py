"""chk_diff_dt.py —— 只算扩散场，标定时间步长（Δ√t 均匀 vs 均匀 dt）

背景：算例 4.1 用 backward Euler，dt = 2000/100 = 20 s 时 Fourier 数
Fo = D·dt/h² = 1.45e-6·20/2.5e-7 ≈ 116 ≫ 1，隐式欧拉会把前沿"抹"得太快，
导致 C(centre) 曲线远早于论文饱和。这里只解扩散（矩阵恒定，LU 复用），
用不同步长对比，选出既准又省的步长表。

输出：results/chk_diff_dt.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pfcore import Mesh, Phase, PFProblem          # noqa: E402

W = Hh = 0.02
RF = 0.005
CS = 7.45
RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def make(h=0.0005, l=0.001):
    m = Mesh(W, Hh, int(round(W / h)), int(round(Hh / h)))
    ph = dict(bulk_in=Phase(5100.0, 0.41, 2.1, 1.19e-6, 0.85,
                            alpha_z=1.06, E_ax=31500.0, nu_ax=0.28),
              bulk_out=Phase(3600.0, 0.4, 1.2, 1.45e-6, 0.6),
              inter=Phase(5100.0, 0.41, 0.213, 0.8e-6, 0.1,
                          alpha_z=0.1, E_ax=31500.0, nu_ax=0.28))
    p = PFProblem(m, ph, l=l, n_interp=2.0, circles=[(W / 2, Hh / 2, RF)], C0=0.0)
    icen = int(np.argmin(np.hypot(m.coords[:, 0] - W / 2, m.coords[:, 1] - Hh / 2)))
    return m, p, icen


def sched_sqrt_t(t0, t1, dsqrt):
    """按 Δ√t 均匀产生时间点（t 从 t0 到 t1）"""
    s0, s1 = np.sqrt(t0), np.sqrt(t1)
    s = s0
    ts = []
    while s < s1 - 1e-12:
        s = min(s + dsqrt, s1)
        ts.append(s * s)
    return ts


def run(ts_wet, ts_dry, h=0.0005, l=0.001, tag=""):
    m, p, icen = make(h, l)
    left = m.nodes_at(0, 0.0)
    cache = {}
    out = []
    t = 0.0
    for ts, cval in ((ts_wet, CS), (ts_dry, 0.0)):
        vals = np.full(left.size, cval)
        for tn in ts:
            p.solve_C(tn - t, left, vals, cache=cache)
            t = tn
            out.append((t, float(np.sqrt(t)), float(p.C[icen])))
    a = np.array(out)
    print(f"{tag:22s} nstep={len(a):5d}  "
          f"Ccen(√t=10/20/30/40)="
          f"{np.interp(10, a[:,1], a[:,2]):.3f} "
          f"{np.interp(20, a[:,1], a[:,2]):.3f} "
          f"{np.interp(30, a[:,1], a[:,2]):.3f} "
          f"{np.interp(40, a[:,1], a[:,2]):.3f}")
    return a


def main(h=0.0005):
    res = {}
    # 参考解：Δ√t = 0.05（极细）
    ref = run(sched_sqrt_t(0, 2000, 0.05), sched_sqrt_t(2000, 7000, 0.05),
              h, tag="ref d√t=0.05")
    res["ref"] = ref.tolist()
    for d in (1.0, 0.5, 0.25):
        a = run(sched_sqrt_t(0, 2000, d), sched_sqrt_t(2000, 7000, d),
                h, tag=f"d√t={d}")
        res[f"dsqrt{d}"] = a.tolist()
        e = np.interp(ref[:, 1], a[:, 1], a[:, 2]) - ref[:, 2]
        print(f"   vs ref: max|dC| = {np.abs(e).max():.4f} %")
    fp = os.path.join(RES, "chk_diff_dt.json")
    with open(fp, "w", encoding="utf-8") as f:
        json.dump(res, f)
    print("written", fp)


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 0.0005)
