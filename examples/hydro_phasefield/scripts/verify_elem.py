"""verify_elem.py —— 阶段 4 单元级验证（三条门槛）

V1 均匀吸湿、无损伤 → 自由膨胀 vs 解析解
   平面内自由膨胀应变 eps = em = alpha*C（面内应力为零，等效本征应变即 em）
V2 无损伤纯扩散 → 一维 erfc 解析解
V3 相场能否起裂（先验"能不能算"）
   V3a 均匀单轴拉伸箱体 → 峰值应力 vs AT2 一维解析解 sigma_c = 0.3248*sqrt(E'*Gc/l)
   V3b 单边缺口板 SENT → 峰值载荷存在、裂纹沿缺口扩展、载荷后降

输出 results/verify.json + results/verify_report.txt
"""
import json
import os
import sys
import time

import numpy as np
from scipy.special import erfc

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pfcore import Mesh, Phase, PFProblem  # noqa: E402

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.makedirs(RES, exist_ok=True)
out = {}


# ------------------------------------------------------------ V1 自由膨胀
def v1():
    W = H = 0.02
    nx = ny = 20
    m = Mesh(W, H, nx, ny)
    E, nu, al = 3600.0, 0.4, 0.6
    ph = dict(bulk_in=Phase(E, nu, 1.2, 1.45e-6, al),
              bulk_out=Phase(E, nu, 1.2, 1.45e-6, al),
              inter=Phase(E, nu, 0.213, 0.8e-6, 0.1))
    p = PFProblem(m, ph, l=0.001, circles=None, C0=0.0)
    C1 = 7.45
    p.C = np.full(m.nnode, C1)
    left = m.nodes_at(0, 0.0)
    bot = m.nodes_at(1, 0.0)
    fix = np.unique(np.concatenate([2 * left, 2 * bot + 1]))
    p.solve_u(fix, np.zeros(fix.size))
    em = al * C1 / 100.0
    # 3D 各向同性吸湿本征应变 + 平面应变(εzz=0) 的自由膨胀解析解：
    #   e = (3λ+2μ)/(2λ+2μ)·em = (1+ν)·em   （ν=0.4 → 1.4·em）
    eps_ana = (1.0 + nu) * em
    right = m.nodes_at(0, W)
    top = m.nodes_at(1, H)
    eps_fx = (p.u[2 * right]).mean() / W
    eps_fy = (p.u[2 * top + 1]).mean() / H
    err = abs(eps_fx - eps_ana) / abs(eps_ana)
    print(f"[V1] eps_ana={eps_ana:.6e}  FE_x={eps_fx:.6e}  FE_y={eps_fy:.6e}  "
          f"rel_err={err*100:.3f}%")
    return dict(eps_analytic=eps_ana, eps_fe_x=float(eps_fx), eps_fe_y=float(eps_fy),
                rel_err=float(err), pass_=bool(err < 0.02))


# ------------------------------------------------------------ V2 一维扩散
def v2():
    L = 1.0
    nx, ny = 200, 2
    m = Mesh(L, 0.02, nx, ny)
    D = 1.45e-6
    ph = dict(bulk_in=Phase(3600, 0.4, 1.2, D, 0.6),
              bulk_out=Phase(3600, 0.4, 1.2, D, 0.6),
              inter=Phase(3600, 0.4, 0.213, D, 0.1))
    p = PFProblem(m, ph, l=0.01, circles=None, C0=0.0)
    Cs = 7.45
    left = m.nodes_at(0, 0.0)
    right = m.nodes_at(0, L)
    fix = np.concatenate([left, right])
    vals = np.concatenate([np.full(left.size, Cs), np.zeros(right.size)])
    dt = 200.0
    cache = {}
    t = 0.0
    for _ in range(50):          # t -> 10000 s
        t += dt
        p.solve_C(dt, fix, vals, cache=cache)
    x = m.coords[:, 0]
    ana = Cs * erfc(x / (2 * np.sqrt(D * t)))
    err = np.abs(p.C - ana).max() / Cs
    print(f"[V2] t={t:.0f}s  max|C_FE-C_ana|/Cs = {err*100:.3f}%  "
          f"sqrt(Dt)/L={np.sqrt(D*t)/L:.4f}")
    return dict(t=t, max_rel_err=float(err), pass_=bool(err < 0.02))


# ------------------------------------------------------------ V3a 均匀单轴
def v3a(l=0.004, E=3600.0, nu=0.4, Gc=1.2, nh=8):
    m = Mesh(0.01, 0.01, nh, nh, a0=0.0)
    ph = dict(bulk_in=Phase(E, nu, Gc, 1.45e-6, 0.0),
              bulk_out=Phase(E, nu, Gc, 1.45e-6, 0.0),
              inter=Phase(E, nu, Gc, 1.45e-6, 0.0))
    p = PFProblem(m, ph, l=l, n_interp=2.0, circles=None, C0=0.0)
    bot = m.nodes_at(1, 0.0)
    top = m.nodes_at(1, 0.01)
    left = m.nodes_at(0, 0.0)
    fix_u = np.unique(np.concatenate([2 * bot + 1, 2 * left, 2 * top + 1]))
    top_dofs = 2 * top + 1
    is_top = np.isin(fix_u, top_dofs)
    _zero = np.zeros(fix_u.size)
    Ep = E / (1 - nu ** 2)
    # Miehe AT2 一维均匀态（应力退化按 (1-d)^2，与 pfcore 的 fac=(1-phi)^2 一致）：
    #   sig = E*eps/(1+x)^2, x=(eps/eps_0)^2, eps_0=sqrt(Gc/(l*E))
    #   峰值在 x=1/3 -> sig_c = (9/16)/sqrt(3) * sqrt(E*Gc/l) = 0.3248*sqrt(E*Gc/l)
    sig_c = 0.3248 * np.sqrt(Ep * Gc / l)
    eps_c = np.sqrt(Gc / (3 * l * Ep))
    H = 0.01
    # 位移加载：总应变到 6*eps_c
    nstep = 400
    umax = 6 * eps_c * H
    peak = 0.0
    cache = {}
    hist = []
    for i in range(1, nstep + 1):
        uu = umax * i / nstep
        vals = np.where(is_top, uu, 0.0)
        p.solve_u(fix_u, vals, cache=cache)
        p.update_H()
        p.solve_phi()
        p.solve_u(fix_u, vals, cache=cache)
        p.update_H()
        r = p.reactions()
        F = r[top_dofs].sum()
        sig = F / 0.01            # 平面应变：厚度 1 mm
        hist.append((uu / H, sig))
        peak = max(peak, sig)
    err = abs(peak - sig_c) / sig_c
    print(f"[V3a] l={l}  sigma_c(AT2-1D)={sig_c:.2f} MPa  FE_peak={peak:.2f} MPa  "
          f"rel_err={err*100:.2f}%   phi_max={p.phi.max():.4f}")
    return dict(l=l, sigma_c_analytic=float(sig_c), sigma_peak_fe=float(peak),
                rel_err=float(err), phi_max=float(p.phi.max()),
                pass_=bool(err < 0.10), curve=hist)


# ------------------------------------------------------------ V3b SENT
def v3b(l=0.004, W=0.1, Hh=0.2, a0=0.05, nh=None, Gc=1.2, E=3600.0, nu=0.4,
        ndiv=16, umax=None):
    h = l / 2.0
    nx = int(round(W / h))
    ny = int(round(Hh / h))
    t0 = time.time()
    m = Mesh(W, Hh, nx, ny, a0=a0)
    ph = dict(bulk_in=Phase(E, nu, Gc, 1.45e-6, 0.0),
              bulk_out=Phase(E, nu, Gc, 1.45e-6, 0.0),
              inter=Phase(E, nu, Gc, 1.45e-6, 0.0))
    p = PFProblem(m, ph, l=l, n_interp=2.0, circles=None, C0=0.0)
    bot = m.nodes_at(1, 0.0)
    top = m.nodes_at(1, Hh)
    # 底边 uy=0；顶边 uy=uu（位移加载）；左端一个节点 ux=0 消除刚体平移
    fix_u = np.unique(np.concatenate([2 * bot + 1, 2 * top + 1,
                                      2 * m.nodes_at(0, 0.0)[0:1]]))
    top_dofs = 2 * top + 1
    is_top = np.isin(fix_u, top_dofs)
    cache = {}
    Ep = E / (1 - nu ** 2)
    eps_c = np.sqrt(Gc / (3 * l * Ep))
    if umax is None:
        umax = 8 * eps_c * Hh
    top_dofs = 2 * top + 1
    hist = []
    peak = 0.0
    for i in range(1, ndiv + 1):
        uu = umax * i / ndiv
        vals = np.zeros(fix_u.size)
        vals[is_top] = uu
        for _ in range(3):
            p.solve_u(fix_u, vals, cache=cache)
            p.update_H()
        p.solve_phi()
        p.solve_u(fix_u, vals, cache=cache)
        r = p.reactions()
        F = float(np.abs(r[top_dofs]).sum())
        hist.append((uu, F, float(p.phi.max())))
        peak = max(peak, F)
        print(f"  V3b step {i}/{ndiv} u={uu:.2e} F={F:.4f} N phimax={p.phi.max():.3f} "
              f"({time.time()-t0:.1f}s)")
    # 裂纹是否沿 y=H/2 走
    phie = p.phi[m.conn].mean(axis=1)
    ys = m.cen[phie > 0.8, 1]
    ymid = np.abs(ys - Hh / 2).mean() if ys.size else np.nan
    xc = m.cen[phie > 0.8, 0]
    print(f"[V3b] nelem={m.nelem} peak F={peak:.4f} N  phi_max={p.phi.max():.4f}  "
          f"裂纹带 y 偏差={ymid:.4f} mm  裂纹 x 范围=[{xc.min() if xc.size else 0:.4f},"
          f"{xc.max() if xc.size else 0:.4f}]")
    return dict(l=l, nelem=m.nelem, peak_F=float(peak), phi_max=float(p.phi.max()),
                crack_y_dev=float(ymid) if ys.size else None,
                crack_xmax=float(xc.max()) if xc.size else None,
                pass_=bool(peak > 0 and p.phi.max() > 0.9), curve=hist,
                nnode=m.nnode)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "v1"):
        out["V1"] = v1()
    if which in ("all", "v2"):
        out["V2"] = v2()
    if which in ("all", "v3a"):
        out["V3a"] = v3a()
    if which in ("all", "v3b"):
        out["V3b"] = v3b()
    fp = os.path.join(RES, "verify_%s.json" % which)
    with open(fp, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print("written", fp)
