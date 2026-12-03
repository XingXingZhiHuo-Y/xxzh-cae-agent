"""case43.py —— 论文算例 4.3「微尺度单边缺口板」复现（Fig.9-10）

几何: W = 0.1 mm, H = 0.2 mm, 自左端 y=H/2 处几何裂纹 a0 = 0.05 mm (= W/2)
      纤维 d = 0.01 mm 随机分布，Vf≈30%（论文未给坐标/种子 → 自生成，固定种子，标反演）
力学: 下边全约束；上边 uy 由 0 线性加到 δ = 0.04 mm（准静态，位移控制）
湿工况: NM  C≡0
         MA  左边界 C=7.45%，30000 s，之后施加位移
         MD  初始 C=7.45%，左边界 C=0，60000 s，之后施加位移
顺序耦合: 先解扩散，再加力学（论文 p18 明确）
对比量: Fig.10d 力-位移曲线，峰值 ≈24–26 N（MA 略低），δ=0.04 mm 时 R_y→≈0
        Fig.10b 力学加载前 R_y–√t：MA 平台 ≈18.7 N，MD 峰值 ≈18.6 N 后降至≈0

用法: python case43.py --case NM --h 0.001 --l 0.001 --out case43_NM
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pfcore import Mesh, Phase, PFProblem          # noqa: E402

W, H = 0.1, 0.2
A0 = 0.05
D_F = 0.01
RF = D_F / 2
CS = 7.45
RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def fibre_layout(n, seed=1, h=0.001):
    """随机（非重叠）纤维坐标，个数 n；避开初始裂纹带，避免纤维跨裂纹面。"""
    rng = np.random.default_rng(seed)
    cir, tries = [], 0
    while len(cir) < n and tries < 500000:
        tries += 1
        x = rng.uniform(RF + 2 * h, W - RF - 2 * h)
        y = rng.uniform(RF + 2 * h, H - RF - 2 * h)
        # 不得跨过初始裂纹面 y=H/2（x<a0 段）
        if x < A0 + RF + 2 * h and abs(y - H / 2) < RF + 4 * h:
            continue
        if any((x - xc) ** 2 + (y - yc) ** 2 < (2 * RF + 2 * h) ** 2 for xc, yc in cir):
            continue
        cir.append((x, y))
    return cir


def make_phases(fibres, E_int=None, dscale=1.0, gc_int=0.213, a_int=0.6,
                gc_mat=1.2):
    if E_int is None:
        E_int = 5100.0
    ph = dict(bulk_in=Phase(5100.0, 0.41, 2.1, 1.19e-6, 0.85, alpha_z=1.06,
                            E_ax=31500.0, nu_ax=0.28),
              bulk_out=Phase(3600.0, 0.4, gc_mat, 1.45e-6, 0.6),
              inter=Phase(E_int, 0.41, gc_int, 0.8e-6, a_int, alpha_z=a_int,
                          E_ax=31500.0, nu_ax=0.28))
    if dscale != 1.0:
        for k in ph:
            ph[k].D *= dscale
    return ph


def run(case="NM", h=0.001, l=0.001, nfib=30, seed=1, delta=0.04, nmech=200,
        out="case43", dscale=1.0, t_wet=30000.0, t_dry=60000.0, ndiff=60,
        nstagger=2, gc_int=0.213, a_int=0.6, e_int=None, env_damage=0, l_int=None,
        gc_mat=1.2):
    t0 = time.time()
    nx, ny = int(round(W / h)), int(round(H / h))
    m = Mesh(W, H, nx, ny, a0=A0)
    cir = fibre_layout(nfib, seed=seed, h=h) if nfib else []
    C0 = 0.0            # 力学参考态=干态（论文 ε_h = α·C），MD 也是干态参考
    C_init = CS if case == "MD" else 0.0
    p = PFProblem(m, make_phases(cir, dscale=dscale, gc_int=gc_int, a_int=a_int,
                                 gc_mat=gc_mat), l=l,
                  l_int=l_int, circles=[(x, y, RF) for x, y in cir], C0=C0)
    p.C = np.full(m.nnode, C_init)

    bot = m.nodes_at(1, 0.0)
    top = m.nodes_at(1, H)
    ry_dofs = 2 * top + 1
    ry_bot = 2 * bot + 1
    left = m.nodes_at(0, 0.0)
    cache = {}

    hist = []
    # ---------------- 阶段 1：扩散（顺序耦合的第一步）
    if case == "MA":
        stages = [(CS, t_wet, ndiff)]
    elif case == "MD":
        stages = [(0.0, t_dry, ndiff)]
    else:
        stages = []
    t = 0.0
    fix_env = np.concatenate([ry_dofs, ry_bot, 2 * bot])   # 环境阶段：上下竖向固定 + 左下水平固定
    val_env = np.zeros(fix_env.size)
    for cval, ttot, nst in stages:
        dt = ttot / nst
        vals = np.full(left.size, cval)
        for k in range(nst):
            t += dt
            p.solve_C(dt, left, vals, cache=cache)
            p.solve_u(fix_env, val_env, cache=cache)
            if env_damage:
                p.update_H()
                p.solve_phi()
                p.solve_u(fix_env, val_env, cache=cache)
            r = p.reactions()
            hist.append(dict(phase="diffusion", t=t, sqrt_t=float(np.sqrt(t)),
                             Ry=float(r[ry_dofs].sum()), Cmax=float(p.C.max()),
                             Cmin=float(p.C.min()), phimax=float(p.phi.max()),
                             delta=0.0))
            if (k + 1) % 10 == 0:
                print(f"  [{case}] diff t={t:9.0f} sqrt(t)={np.sqrt(t):7.2f} "
                      f"Ry={hist[-1]['Ry']:8.3f} N Cmax={p.C.max():.3f} "
                      f"phimax={p.phi.max():.4f} ({time.time() - t0:.0f}s)")

    # ---------------- 阶段 2：位移加载（下边全约束，上边 uy = δ）
    fix_bot = np.concatenate([ry_bot, 2 * bot])
    val_bot = np.zeros(bot.size * 2)
    dstep = delta / nmech
    for k in range(nmech):
        d = (k + 1) * dstep
        for _ in range(nstagger):
            p.solve_u(np.concatenate([ry_bot, 2 * bot, ry_dofs]),
                      np.concatenate([val_bot, np.full(top.size, d)]), cache=cache)
            p.update_H()
            p.solve_phi()
        p.solve_u(np.concatenate([ry_bot, 2 * bot, ry_dofs]),
                  np.concatenate([val_bot, np.full(top.size, d)]), cache=cache)
        r = p.reactions()
        hist.append(dict(phase="mech", t=d, sqrt_t=float(np.sqrt(t + d)), delta=d,
                         Ry=float(r[ry_dofs].sum()), Cmax=float(p.C.max()),
                         Cmin=float(p.C.min()), phimax=float(p.phi.max())))
        if (k + 1) % 20 == 0:
            print(f"  [{case}] mech delta={d:.4f} Ry={hist[-1]['Ry']:8.3f} N "
                  f"phimax={p.phi.max():.4f} ({time.time() - t0:.0f}s)")

    peak = max(hist, key=lambda r: r["Ry"])
    sg = p.stress()
    rec = dict(case=f"4.3 {case}", h=h, l=l, necircles=len(cir), seed=seed,
               nelem=m.nelem, nnode=m.nnode, delta_end=delta,
               Ry_peak=peak["Ry"], delta_peak=peak.get("delta", 0.0),
               Ry_end=hist[-1]["Ry"], phimax=float(p.phi.max()),
               sig_xx_min=float(sg[:, 0].min()), sig_xx_max=float(sg[:, 0].max()),
               circles=[[float(a), float(b)] for a, b in cir],
               curve=hist,
               phi_field=[float(v) for v in p.phi],
               C_field=[float(v) for v in p.C],
               sig_xx_field=[float(v) for v in sg[:, 0]],
               ux_field=[float(v) for v in p.u[0::2]],
               uy_field=[float(v) for v in p.u[1::2]])
    fp = os.path.join(RES, out + ".json")
    with open(fp, "w", encoding="utf-8") as f:
        json.dump(rec, f)
    print(f"[{case}] nelem={m.nelem} nfibres={len(cir)} Rypeak={rec['Ry_peak']:.3f} N "
          f"@ delta={rec['delta_peak']:.4f} mm  Ry_end={rec['Ry_end']:.3f} N  "
          f"({time.time() - t0:.0f}s) -> {fp}")
    return rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="NM")
    ap.add_argument("--h", type=float, default=0.001)
    ap.add_argument("--l", type=float, default=0.001)
    ap.add_argument("--nfib", type=int, default=76)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--nmech", type=int, default=200)
    ap.add_argument("--ndiff", type=int, default=60)
    ap.add_argument("--dscale", type=float, default=1.0)
    ap.add_argument("--nstagger", type=int, default=2)
    ap.add_argument("--out", default="case43")
    ap.add_argument("--env_damage", type=int, default=0)
    ap.add_argument("--gc_int", type=float, default=0.213)
    ap.add_argument("--e_int", type=float, default=0.0)
    ap.add_argument("--lint", type=float, default=0.0)
    ap.add_argument("--gc_mat", type=float, default=1.2)
    a = ap.parse_args()
    run(case=a.case, h=a.h, l=a.l, nfib=a.nfib, seed=a.seed, nmech=a.nmech,
        ndiff=a.ndiff, out=a.out, dscale=a.dscale, nstagger=a.nstagger,
        env_damage=a.env_damage, gc_int=a.gc_int, gc_mat=a.gc_mat,
        l_int=(a.lint if a.lint > 0 else None),
        e_int=(a.e_int if a.e_int > 0 else None))
