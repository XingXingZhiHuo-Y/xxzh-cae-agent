"""case44.py —— 论文算例 4.4「细观铺层级」(Fig.11-12) 复现（1/4 模型）

几何: L = 10 mm, H = 1.5 mm；纤维 d = 0.24 mm（论文正文 d = H×Vf = 0.24，图中 0.48 存在差异，未进一步核验，
      本复现取正文值并在报告中记录差异（未进一步核验））；Vf = 32% → 正方形排布间距 s = 0.376 mm，26 根
对称: x = L/2 竖直边 ux = 0；y = 0 水平边 uy = 0（半厚对称）
湿  : x = 0（板端）与 y = H/2（板面）暴露 C = 7.45%，0–25e6 s；随后 C = 0，25e6–75e6 s
力学: 无外载，纯吸湿自由膨胀（左端、上表面自然边界）
对比: 论文 Fig.12e 吸湿曲线（mean C vs t）、Fig.12f 水平伸长 max 0.63 mm、
      D_eff 与 Célino 实测 2e-4 mm²/s 对比

用法: python case44.py --h 0.015 --nwet 40 --ndry 40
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
L = 10.0
Hh = 1.5
DF = 0.24                 # 纤维直径（正文值）
RF = DF / 2.0
VF = 0.32
S = np.sqrt(np.pi * RF ** 2 / VF)     # 正方形排布间距 = 0.376 mm
RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def layout(df=None):
    """1/4 模型内的纤维中心：x ∈ (0, L/2)，y ∈ (0, H/2)，正方形排布。
    df 允许覆盖纤维直径（论文正文 0.24 与 Fig.11a 图示 0.48 存在差异，未进一步核验，做敏感性用）。"""
    df = DF if df is None else df
    rf = df / 2.0
    s = np.sqrt(np.pi * rf ** 2 / VF)
    nx = int(np.floor((L / 2 - df) / s)) + 1
    ny = int(np.floor((Hh / 2 - df) / s)) + 1
    cir = []
    for j in range(ny):
        y = rf * 1.02 + j * s
        for i in range(nx):
            x = rf * 1.02 + i * s
            if x + rf < L / 2 and y + rf < Hh / 2:
                cir.append((x, y))
    return cir


def run(h=0.015, l=0.026, t_wet=25e6, t_dry=75e6, nwet=40, ndry=40, out="case44",
         df=None, l_int=None, t_end=None):
    t0 = time.time()
    dfv = DF if df is None else df
    rfv = dfv / 2.0
    nx = int(round(L / 2 / h))
    ny = int(round(Hh / 2 / h))
    hx, hy = L / 2 / nx, Hh / 2 / ny
    m = Mesh(L / 2, Hh / 2, nx, ny)
    ph = dict(bulk_in=Phase(5100.0, 0.41, 2.1, 1.19e-6, 0.85, alpha_z=1.06,
                            E_ax=31500.0, nu_ax=0.28),
              bulk_out=Phase(3600.0, 0.4, 1.2, 1.45e-6, 0.6),
              inter=Phase(5100.0, 0.41, 0.213, 0.8e-6, 0.1, alpha_z=0.1,
                          E_ax=31500.0, nu_ax=0.28))
    cir = layout(df)
    p = PFProblem(m, ph, l=l, circles=[(x, y, rfv) for x, y in cir], C0=0.0,
                  l_int=l_int)

    left = m.nodes_at(0, 0.0)                 # x = 0（板端，暴露）
    top = m.nodes_at(1, Hh / 2)               # y = H/2（板面，暴露）
    bot = m.nodes_at(1, 0.0)                  # y = 0 对称面
    right = m.nodes_at(0, L / 2)              # x = L/2 对称面
    wet_nodes = np.unique(np.concatenate([left, top]))

    fix_u = np.concatenate([2 * bot + 1, 2 * right])
    uvals = np.zeros(fix_u.size)
    cache = {}
    icen = int(np.argmin(np.hypot(m.coords[:, 0] - L / 4, m.coords[:, 1] - Hh / 4)))

    hist, t = [], 0.0
    snaps = {}
    snap_t = [1e6, 2.5e7]
    for (cval, nst, span) in ((CS, nwet, t_wet), (0.0, ndry, t_dry - t_wet)):
        dt = span / nst
        vals = np.full(wet_nodes.size, cval)
        for _ in range(nst):
            t += dt
            p.solve_C(dt, wet_nodes, vals, cache=cache)
            p.solve_u(fix_u, uvals, cache=cache)
            p.update_H()
            p.solve_phi()
            p.solve_u(fix_u, uvals, cache=cache)
            if snap_t and t >= snap_t[0] - 1e-9 * span:
                scap = snap_t.pop(0)
                s = p.stress()
                snaps[str(scap)] = dict(t=t, C=p.C.copy(), phi=p.phi.copy(),
                                        sxx=s[:, 0].copy(), syy=s[:, 1].copy())
            ux = p.u[2 * left]
            uy = p.u[2 * top + 1]
            hist.append(dict(t=t, Cmean=float(p.C.mean()), Cmax=float(p.C.max()),
                             Ccen=float(p.C[icen]),
                             elong_x=float(-2.0 * ux.mean()),
                             elong_x_max=float(-2.0 * ux.min()),
                             elong_y=float(2.0 * uy.mean()),
                             phimax=float(p.phi.max())))
            print(f"  t={t:11.0f} Cmean={p.C.mean():7.3f}% elong_x={hist[-1]['elong_x']*1000:7.3f}"
                  f" um elong_y={hist[-1]['elong_y']*1000:7.3f} um phimax={p.phi.max():.4f}"
                  f" ({time.time() - t0:.0f}s)", flush=True)

    rec = dict(case="4.4", h=h, l=l, l_int=(l if l_int is None else l_int),
               hx=hx, hy=hy, ncircles=len(cir), df=dfv,
               circles=[list(c) for c in cir], spacing=S, curve=hist,
               nelem=m.nelem, nnode=m.nnode,
               elong_x_end=hist[-1]["elong_x"], elong_x_peak=max(h["elong_x"] for h in hist),
               elong_y_peak=max(h["elong_y"] for h in hist),
               Cmean_end=hist[-1]["Cmean"], phimax=hist[-1]["phimax"])
    # 表观扩散系数（1D 双面吸湿：M/M∞ = 2*sqrt(D t /(pi h^2))，h = 半厚）
    cs = np.array([q["Cmean"] for q in hist[:nwet]])
    ts = np.array([q["t"] for q in hist[:nwet]])
    k = np.polyfit(np.sqrt(ts[:max(3, nwet // 4)]), cs[:max(3, nwet // 4)] / CS, 1)[0]
    rec["D_eff"] = (k * (Hh / 2) * np.sqrt(np.pi) / 2.0) ** 2
    with open(os.path.join(RES, out + ".json"), "w", encoding="utf-8") as f:
        json.dump(rec, f)
    np.savez_compressed(os.path.join(RES, out + "_fields.npz"),
                        coords=m.coords, conn=m.conn, **{f"{k}_{n}": v
                        for k, d in snaps.items() for n, v in d.items() if n != "t"},
                        snap_t=np.array([d["t"] for d in snaps.values()]))
    print(f"[4.4] nelem={m.nelem} nfib={len(cir)} elong_x_peak={rec['elong_x_peak']*1000:.1f} um"
          f" (= {rec['elong_x_peak']:.4f} mm) D_eff={rec['D_eff']:.3e} mm2/s"
          f"  ({time.time() - t0:.0f}s) -> {out}.json")
    return rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--h", type=float, default=0.015)
    ap.add_argument("--l", type=float, default=0.026)
    ap.add_argument("--nwet", type=int, default=40)
    ap.add_argument("--ndry", type=int, default=40)
    ap.add_argument("--out", default="case44")
    ap.add_argument("--df", type=float, default=None)
    ap.add_argument("--lint", type=float, default=None)
    a = ap.parse_args()
    run(h=a.h, l=a.l, nwet=a.nwet, ndry=a.ndry, out=a.out, df=a.df, l_int=a.lint)
