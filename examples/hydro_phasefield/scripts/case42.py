"""case42.py —— 论文算例 4.2「微尺度多纤维」（Fig.6–8）复现

几何: H = W = 0.1 mm，36 根纤维 d = 0.01 mm（R=0.005）
      SA = 6×6 正方排布（间距 W/6）；RD = 随机（论文未给坐标/种子 → 固定种子，标反演）
BC  : 上下边界 uy=0，右边界 ux=0，左边界自由（与算例 4.1 相同，无外载）
湿  : 0–30000 s 左边界 C=7.45%；30000–90000 s 左边界 C=0；初始 C=0
对比: Fig.8 R_y–t（SA 与 RD 几乎不可区分）；
      干燥末含水量由 7.45% 降到 0.829%(SA) / 0.835%(RD)

用法: python case42.py --layout SA --h 0.001
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pfcore import Mesh, Phase, PFProblem          # noqa: E402

CS = 7.45
W = Hh = 0.1
RF = 0.005
RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def layout(kind, seed=2):
    if kind == "SA":
        g = (np.arange(6) + 0.5) * W / 6.0
        return [(x, y) for y in g for x in g]
    rng = np.random.default_rng(seed)
    cir, tries = [], 0
    while len(cir) < 36 and tries < 400000:
        tries += 1
        x = rng.uniform(RF * 1.05, W - RF * 1.05)
        y = rng.uniform(RF * 1.05, Hh - RF * 1.05)
        if any((x - a) ** 2 + (y - b) ** 2 < (2.02 * RF) ** 2 for a, b in cir):
            continue
        cir.append((x, y))
    return cir


def run(kind="SA", h=0.001, l=0.001, t_wet=30000.0, t_dry=90000.0,
        nwet=100, ndry=100, out="case42_SA", seed=2):
    t0 = time.time()
    nx = ny = int(round(W / h))
    m = Mesh(W, Hh, nx, ny)
    ph = dict(bulk_in=Phase(5100.0, 0.41, 2.1, 1.19e-6, 0.85, alpha_z=1.06,
                            E_ax=31500.0, nu_ax=0.28),
              bulk_out=Phase(3600.0, 0.4, 1.2, 1.45e-6, 0.6),
              inter=Phase(5100.0, 0.41, 0.213, 0.8e-6, 0.1, alpha_z=0.1,
                          E_ax=31500.0, nu_ax=0.28))
    cir = layout(kind, seed)
    p = PFProblem(m, ph, l=l, circles=[(x, y, RF) for x, y in cir], C0=0.0)

    top, bot, right = m.nodes_at(1, Hh), m.nodes_at(1, 0.0), m.nodes_at(0, W)
    left = m.nodes_at(0, 0.0)
    ry_dofs = 2 * top + 1
    fix_u = np.concatenate([2 * top + 1, 2 * bot + 1, 2 * right])
    uvals = np.zeros(fix_u.size)
    cache = {}

    hist, t = [], 0.0
    for (cval, nst, span) in ((CS, nwet, t_wet), (0.0, ndry, t_dry - t_wet)):
        dt = span / nst
        vals = np.full(left.size, cval)
        for _ in range(nst):
            t += dt
            p.solve_C(dt, left, vals, cache=cache)
            p.solve_u(fix_u, uvals, cache=cache)
            p.update_H()
            p.solve_phi()
            p.solve_u(fix_u, uvals, cache=cache)
            r = p.reactions()
            hist.append(dict(t=t, Ry=float(r[ry_dofs].sum()),
                             Cmax=float(p.C.max()), Cmean=float(p.C.mean()),
                             phimax=float(p.phi.max())))
            print(f"  [{kind}] t={t:8.0f} Ry={hist[-1]['Ry']:8.3f} N "
                  f"Cmean={p.C.mean():.3f} phimax={p.phi.max():.4f} "
                  f"({time.time() - t0:.0f}s)")

    pk = max(hist, key=lambda d: abs(d["Ry"]))
    rec = dict(case=f"42_{kind}", h=h, l=l, ncircles=len(cir), circles=cir,
               curve=hist, Ry_peak=pk["Ry"], t_peak=pk["t"],
               Ry_end=hist[-1]["Ry"], Cmean_end=hist[-1]["Cmean"],
               Cmax_end=hist[-1]["Cmax"], phimax=hist[-1]["phimax"])
    with open(os.path.join(RES, out + ".json"), "w", encoding="utf-8") as f:
        json.dump(rec, f)
    print(f"[{kind}] nelem={m.nelem} Ry_peak={rec['Ry_peak']:.3f} N @ {rec['t_peak']:.0f} s"
          f"  Cmean_end={rec['Cmean_end']:.3f}%  Cmax_end={rec['Cmax_end']:.3f}%"
          f"  ({time.time() - t0:.0f}s) -> {out}.json")
    return rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", default="SA")
    ap.add_argument("--h", type=float, default=0.001)
    ap.add_argument("--l", type=float, default=0.001)
    ap.add_argument("--nwet", type=int, default=100)
    ap.add_argument("--ndry", type=int, default=100)
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    run(kind=a.layout, h=a.h, l=a.l, nwet=a.nwet, ndry=a.ndry, seed=a.seed,
        out=a.out or f"case42_{a.layout}")
