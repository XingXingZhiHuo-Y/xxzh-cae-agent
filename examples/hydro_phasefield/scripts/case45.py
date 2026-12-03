"""case45.py —— 论文算例 4.5「宏观层合板」(Fig.13-14) 复现（1/4 模型）

几何: L = 10 mm, H = 6 mm, 8 层 [0/90]2s（每层 0.75 mm）；1/4 模型 x∈[0,5], y∈[0,3]
      取 1/4 后自底向上 4 层：0° / 90° / 0° / 90°
材料: 层按混合律等效（Vf=0.32, Table 1 组分属性）—— 层内均质，面内正交各向异性
      Gc 取基体值 1.2 N/mm（层内开裂由基体/界面控制）
湿  : x=0（板端）与 y=3（板面）C = 7.45%，0–1e8 s；随后 C = 0，1e8–4e8 s
力学: 无外载（纯吸湿自由膨胀）；y=0 对称（uy=0）、x=5 对称（ux=0）
对比: 论文 Fig.14b 水平伸长最大 **0.61 mm**；Fig.14c 定性：纵向(0°)层损伤重于横向(90°)层

注意：论文 h = 0.013 mm（ℓ/2）；本机用自研 2D 有限元，h 取粗一档以保证可算，
      → 伸长量可定量比较，损伤场只作定性比较（报告中标注）。

用法: python case45.py --h 0.05 --nwet 10 --ndry 10
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pfcore import Mesh, Phase, PFProblem          # noqa: E402

L, H = 10.0, 6.0
NL = 8                      # 8 层 [0/90]2s
TL = H / NL                 # 每层 0.75 mm
VF = 0.32
CS = 7.45
RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")

# ---- 组分属性（Table 1）
EM, NUM, GCM, DM, ALM = 3600.0, 0.4, 1.2, 1.45e-6, 0.6
D_SCALE = 1.0        # 扩散系数标定系数（论文 Fig.14b 的特征时间与 Table 1 的 D 存在差异（未进一步核验），
                     # 用 <<1 的系数做标定对照算例；=1 即严格用 Table 1 值）
EF11, EF22, NUF12, GCF, DF, ALF11, ALF22 = 31500.0, 5100.0, 0.28, 2.1, 1.19e-6, 1.06, 0.85


def ply_phase(angle):
    """混合律等效层属性。angle=0 → 纤维沿 x；90 → 纤维沿 y。"""
    if angle == 0:
        Epar, Eper = EF11, EF22
        a_par, a_per = ALF11, ALF22
    else:
        Epar, Eper = EF22, EF11
        a_per, a_par = ALF11, ALF22
    E1 = VF * Epar + (1 - VF) * EM                       # 平行方向：混合律
    E2 = 1.0 / (VF / Eper + (1 - VF) / EM)               # 垂直方向：串联
    nu12 = VF * NUF12 + (1 - VF) * NUM
    nu21 = nu12 * E2 / E1
    a1 = (VF * a_par * Epar + (1 - VF) * ALM * EM) / E1
    a2 = VF * a_per + (1 - VF) * ALM
    D = 1.0 / (VF / DF + (1 - VF) / DM) * D_SCALE
    if angle == 0:                                       # 纤维沿 x
        return Phase(E=E2, nu=nu12, Gc=GCM, D=D, alpha=a2,
                     alpha_z=a1, E_ax=E1, nu_ax=nu12, axis=0, nu_t=NUM)
    return Phase(E=E2, nu=nu21, Gc=GCM, D=D, alpha=a2,
                 alpha_z=a1, E_ax=E1, nu_ax=nu21, axis=1, nu_t=NUM)


def zones_quarter(order=(90, 0, 90, 0), intf=0.0):
    """1/4 模型：y=0 为中面。铺层 [0/90]2s 自下而上 = 0,90,0,90 | 90,0,90,0，
    故中面以上（y: 0→H/2）依次为 90°, 0°, 90°, 0°。
    intf>0 → 在相邻层之间插入厚度=intf 的界面带（论文 Fig.14c 的层间长裂纹带），
    intf=0 → 纯层合，无界面带。"""
    ip = int_phase()
    out = []
    for i, ang in enumerate(order):
        y0 = i * TL
        y1 = (i + 1) * TL
        if intf and i > 0:                 # 除中面外，每个层界插一条界面带
            out.append((y0, y0 + intf, ip))
            y0 = y0 + intf
        out.append((y0, y1, ply_phase(ang)))
    return out


def int_phase():
    """层间界面：弱基体（Gc=0.213, D=0.8e-6, α=0.1），E/ν 论文未给 → 取基体值。"""
    return Phase(E=EM, nu=NUM, Gc=0.213, D=0.8e-6 * D_SCALE, alpha=0.1, alpha_z=0.1,
                 axis=2, nu_t=NUM)


def run(h=0.05, l=0.026, t_wet=1e8, t_dry=4e8, nwet=40, ndry=60, out="case45",
        plane_stress=True, intf=1.0):
    t0 = time.time()
    nx = int(round(L / 2 / h))
    ny = int(round(H / 2 / h))            # 1/4 模型：x∈[0,L/2]，y∈[0,H/2]
    m = Mesh(L / 2, H / 2, nx, ny)
    zs = zones_quarter(intf=intf * h)
    # 无 circles ⇒ d_e≡0、h≡1，ph["inter"] 仅在存在界面过渡时被加权，这里占位给顶层
    p = PFProblem(m, dict(inter=zs[0][2]), l=l, zones=zs, C0=0.0,
                  plane_stress=plane_stress)

    left = m.nodes_at(0, 0.0)                 # x = 0（板端，暴露）
    top = m.nodes_at(1, H / 2)                # y = H/2（上表面，暴露）
    bot = m.nodes_at(1, 0.0)                  # y = 0 中面对称
    right = m.nodes_at(0, L / 2)              # x = L/2 对称面
    wet_nodes = np.unique(np.concatenate([left, top]))
    print(f"nelem={m.nelem} nnode={m.nnode} 暴露侧节点 {wet_nodes.size}", flush=True)

    fix_u = np.concatenate([2 * bot + 1, 2 * right])
    uvals = np.zeros(fix_u.size)
    cache = {}

    # 层归属（单元）
    cy = m.cen[:, 1]
    lay = np.zeros(m.nelem, dtype=int)
    for i in range(4):
        lay[(cy >= i * TL) & (cy <= (i + 1) * TL)] = i
    lay_ang = np.array([90, 0, 90, 0])        # 中面以上：与 zones_quarter 顺序一致
    icen = int(np.argmin(np.hypot(m.coords[:, 0] - L / 4, m.coords[:, 1] - H / 4)))

    hist = []
    snaps = {}
    SNAP_T = (1e7, 1e8)
    t = 0.0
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
            for st in SNAP_T:                    # 论文图时刻的云图快照
                if t >= st - 1e-9 and str(st) not in snaps:
                    ss = p.stress()
                    snaps[str(st)] = dict(t=t, C=p.C.copy(), phi=p.phi.copy(),
                                          sxx=ss[:, 0].copy(), syy=ss[:, 1].copy())
            ux = p.u[2 * left]
            uy = p.u[2 * top + 1]
            phie = p.phi[m.conn].mean(axis=1)
            q = dict(t=t, Cmean=float(p.C.mean()), Cmax=float(p.C.max()),
                     Ccen=float(p.C[icen]),
                     elong_x=float(-2.0 * ux.mean()), elong_y=float(2.0 * uy.mean()),
                     phimax=float(p.phi.max()),
                     phi_0deg=float(phie[lay_ang[lay] == 0].mean()) if
                     np.any(lay_ang[lay] == 0) else 0.0,
                     phi_90deg=float(phie[lay_ang[lay] == 90].mean()) if
                     np.any(lay_ang[lay] == 90) else 0.0)
            hist.append(q)
            print(f"  t={t:10.2e} Cmean={q['Cmean']:6.3f}% elong_x={q['elong_x']:.4f} mm"
                  f" elong_y={q['elong_y']:.4f} phimax={q['phimax']:.3f}"
                  f" phi0={q['phi_0deg']:.4f} phi90={q['phi_90deg']:.4f}"
                  f" ({time.time() - t0:.0f}s)", flush=True)

    s = p.stress()
    phie = p.phi[m.conn].mean(axis=1)
    rec = dict(case="4.5", h=h, l=l, nelem=m.nelem, nnode=m.nnode, dscale=D_SCALE,
               ply_thk=TL, zones=[[float(a), float(b), float(getattr(z, "E_ax"))]
                                  for a, b, z in zs],
               curve=hist,
               elong_x_peak=max(q["elong_x"] for q in hist),
               elong_y_peak=max(q["elong_y"] for q in hist),
               phi_0deg_end=hist[-1]["phi_0deg"], phi_90deg_end=hist[-1]["phi_90deg"])
    with open(os.path.join(RES, out + ".json"), "w", encoding="utf-8") as f:
        json.dump(rec, f)
    np.savez_compressed(os.path.join(RES, out + "_fields.npz"),
                        coords=m.coords, conn=m.conn, phi=p.phi, C=p.C,
                        sxx=s[:, 0], syy=s[:, 1], lay=lay,
                        snaps=json.dumps(list(snaps.keys())),
                        **{f"{k}_{n}": v for k, d in snaps.items()
                           for n, v in d.items() if n != "t"})
    print(f"[4.5] nelem={m.nelem} elong_x_peak={rec['elong_x_peak']:.4f} mm "
          f"(paper 0.61 mm) phi_0deg={rec['phi_0deg_end']:.4f} "
          f"phi_90deg={rec['phi_90deg_end']:.4f}  ({time.time() - t0:.0f}s)", flush=True)
    return rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--h", type=float, default=0.05)
    ap.add_argument("--l", type=float, default=0.026)
    ap.add_argument("--nwet", type=int, default=40)
    ap.add_argument("--ndry", type=int, default=60)
    ap.add_argument("--out", default="case45")
    ap.add_argument("--pstrain", action="store_true", help="用平面应变代替平面应力")
    ap.add_argument("--intf", type=float, default=1.0,
                    help="层间界面带厚度（以 h 为单位，0=无界面带）")
    ap.add_argument("--dscale", type=float, default=1.0,
                    help="扩散系数标定系数（论文 Fig.14b 特征时间与 Table 1 D 存在差异，未进一步核验）")
    a = ap.parse_args()
    D_SCALE = a.dscale
    run(h=a.h, l=a.l, nwet=a.nwet, ndry=a.ndry, out=a.out,
        plane_stress=not a.pstrain, intf=a.intf)
