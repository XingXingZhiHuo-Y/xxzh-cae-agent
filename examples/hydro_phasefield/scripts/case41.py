"""case41.py —— 阶段 6：论文算例 4.1「微尺度单纤维」复现（Fig.4-5）

几何: H = W = 0.02 mm，纤维直径 d = 0.01 mm（R=0.005）居中
力学 BC: 上下边界 uy=0，右边界 ux=0，左边界自由（无外载，纯吸湿变形）
湿 BC : 0-2000 s 左边界 C=7.45%；2000-7000 s 左边界 C=0；初始 C=0
对比量: Fig.5f 竖向反力 R_y vs sqrt(t)，峰值≈5.35 N（√t≈43 → t≈1850 s），
        7000 s 末 ≈0.15 N；Fig.5c phi_max≈0.029；Fig.5d σxx ∈ [-136, 374] MPa

用法: python case41.py [--h 0.0005] [--l 0.001] [--out name]
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pfcore import Mesh, Phase, PFProblem          # noqa: E402

CS = 7.45          # 饱和含水量 %
W = Hh = 0.02      # mm
RF = 0.005         # 纤维半径 mm


def run(h=0.0005, l=0.001, t_wet=2000.0, t_dry=7000.0, nstep_wet=100,
        nstep_dry=100, out="case41", E_f=5100.0, nu_f=0.41,
        E_ax=31500.0, nu_ax=0.28, E_int=None, n_interp=2.0, ramp=False,
        dscale=1.0):
    nx = int(round(W / h))
    ny = int(round(Hh / h))
    t0 = time.time()
    m = Mesh(W, Hh, nx, ny)
    if E_int is None:                     # 论文未给界面 E/ν → 默认取纤维面内值
        E_int = E_f
    ph = dict(bulk_in=Phase(E_f, nu_f, 2.1, 1.19e-6, 0.85,          # 纤维：论文 Table 1
                            alpha_z=1.06, E_ax=E_ax, nu_ax=nu_ax),
              bulk_out=Phase(3600.0, 0.4, 1.2, 1.45e-6, 0.6),    # 环氧
              inter=Phase(E_int, nu_f, 0.213, 0.8e-6, 0.1,        # 界面（E/ν 论文未给，
                          alpha_z=0.1, E_ax=E_ax, nu_ax=nu_ax))  #  alpha 见 Table 1）
    if dscale != 1.0:        # 检验 Table 1 的 D 与 Fig.4b 时间尺度是否自洽
        for k in ("bulk_in", "bulk_out", "inter"):
            ph[k].D *= dscale
    p = PFProblem(m, ph, l=l, n_interp=n_interp, circles=[(W / 2, Hh / 2, RF)],
                  C0=0.0)

    # ---- 力学约束（全程固定，无外载）
    uy_bot = m.nodes_at(1, 0.0)
    uy_top = m.nodes_at(1, Hh)
    ux_r = m.nodes_at(0, W)
    fix_u = np.unique(np.concatenate([2 * uy_bot + 1, 2 * uy_top + 1, 2 * ux_r]))
    uvals = np.zeros(fix_u.size)
    ry_dofs = 2 * uy_bot + 1

    # ---- 湿边界：左边界
    left = m.nodes_at(0, 0.0)
    icen = int(np.argmin(np.hypot(m.coords[:, 0] - W / 2, m.coords[:, 1] - Hh / 2)))
    cache = {}

    hist = []
    t = 0.0
    snap = None
    C100 = None
    stages = [(0.0, t_wet, CS, nstep_wet), (t_wet, t_dry, 0.0, nstep_dry)]
    for (ta, tb, cval, nst) in stages:
        dt = (tb - ta) / nst
        vals = np.full(left.size, cval)
        for k in range(nst):
            t += dt
            if ramp and cval == 0.0:
                # 备选假设 H2：干燥段边界浓度线性下降 7.45%→0（Fig.4b 干燥支到 √t≈84
                # 才归零，纯 Fick + 阶跃边界空腔只需 ~µ00 s，故论文干燥 BC 可能为线性降湿）
                vals = np.full(left.size, CS * max(0.0, 1.0 - (t - ta) / (tb - ta)))
            p.solve_C(dt, left, vals, cache=cache)
            for _ in range(2):
                p.solve_u(fix_u, uvals, cache=cache)
                p.update_H()
            p.solve_phi()
            p.solve_u(fix_u, uvals, cache=cache)
            r = p.reactions()
            Ry = float(r[ry_dofs].sum())
            hist.append(dict(t=t, sqrt_t=float(np.sqrt(t)), Ry=Ry,
                             Cmax=float(p.C.max()), Ccen=float(p.C[icen]),
                             phimax=float(p.phi.max()),
                             uxmax=float(np.abs(p.u[0::2]).max())))
            if snap is None and t >= t_wet - 1e-9:
                sg = p.stress()
                snap = dict(sig_xx_min=float(sg[:, 0].min()),
                            sig_xx_max=float(sg[:, 0].max()),
                            sig_yy_min=float(sg[:, 1].min()),
                            sig_yy_max=float(sg[:, 1].max()),
                            ux_max=float(np.abs(p.u[0::2]).max()),
                            umag_max=float(np.hypot(p.u[0::2], p.u[1::2]).max()),
                            phimax=float(p.phi.max()),
                            umag_field=np.hypot(p.u[0::2], p.u[1::2]),
                            phi_field=p.phi.copy(), C_field=p.C.copy(),
                            sig_xx=sg[:, 0].copy(), sig_yy=sg[:, 1].copy())
            if C100 is None and t >= 100.0 - 1e-9:
                C100 = p.C.copy()
            if (k + 1) % 20 == 0 or k == nst - 1:
                print(f"  t={t:8.1f} sqrt(t)={np.sqrt(t):6.2f} Ry={Ry:8.4f} N "
                      f"Cmax={p.C.max():6.3f} phimax={p.phi.max():.4f} "
                      f"({time.time()-t0:.1f}s)", flush=True)

    # ---- 场量提取（t = t_wet 时）
    rec = dict(case="4.1 single fibre", h=h, l=l, nelem=m.nelem, nnode=m.nnode,
               R_fibre=RF, Cs=CS, t_wet=t_wet, t_dry=t_dry,
               Ry_peak=float(max(h_["Ry"] for h_ in hist)),
               t_peak=float(hist[int(np.argmax([h_["Ry"] for h_ in hist]))]["t"]),
               Ry_end=float(hist[-1]["Ry"]),
               phimax_t2000=float(snap["phimax"]),
               sig_xx_min=snap["sig_xx_min"], sig_xx_max=snap["sig_xx_max"],
               sig_yy_min=snap["sig_yy_min"], sig_yy_max=snap["sig_yy_max"],
               ux_max=snap["ux_max"],
               umag_max=snap["umag_max"],
               phi_field=snap["phi_field"].tolist(),
               C_field=snap["C_field"].tolist(),
               C100_field=(C100.tolist() if C100 is not None else []),
               umag_field=snap["umag_field"].tolist(),
               sig_xx_field=snap["sig_xx"].tolist(),
               sig_yy_field=snap["sig_yy"].tolist(), curve=hist)
    outdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "results")
    os.makedirs(outdir, exist_ok=True)
    fp = os.path.join(outdir, out + ".json")
    with open(fp, "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1)
    print(f"[case41] nelem={m.nelem} Ry_peak={rec['Ry_peak']:.4f} N "
          f"@ t={rec['t_peak']:.0f}s  Ry_end={rec['Ry_end']:.4f} N  "
          f"phi_max(t2000)={rec['phimax_t2000']:.4f}")
    print(f"[case41] sigma_xx=[{rec['sig_xx_min']:.1f},{rec['sig_xx_max']:.1f}] MPa "
          f"sigma_yy=[{rec['sig_yy_min']:.1f},{rec['sig_yy_max']:.1f}] MPa "
          f"ux_max={rec['ux_max']*1e6:.2f} nm ({time.time()-t0:.1f}s)")
    print(f"written {fp}")
    return rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--h", type=float, default=0.0005)
    ap.add_argument("--l", type=float, default=0.001)
    ap.add_argument("--out", default="case41")
    ap.add_argument("--nwet", type=int, default=100)
    ap.add_argument("--ndry", type=int, default=100)
    ap.add_argument("--eax", type=float, default=31500.0)
    ap.add_argument("--nuax", type=float, default=0.28)
    ap.add_argument("--eint", type=float, default=None)
    ap.add_argument("--nint", type=float, default=2.0)
    ap.add_argument("--ramp", action="store_true")
    ap.add_argument("--dscale", type=float, default=1.0)
    a = ap.parse_args()
    run(h=a.h, l=a.l, out=a.out, nstep_wet=a.nwet, nstep_dry=a.ndry,
        E_ax=a.eax, nu_ax=a.nuax, E_int=a.eint, n_interp=a.nint, ramp=a.ramp,
        dscale=a.dscale)
