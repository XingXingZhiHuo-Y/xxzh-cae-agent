"""lefm.py —— 用线弹性（phi≡0）核对几何裂纹是否复现 LEFM 柔度/能量释放率

做法：a = a0 ± 0.005 mm 两次线弹性求解（位移控制 δ=0.002 mm，底边固支），
C = δ/R_y，G = (R_y²/2)·dC/da（厚度 1 mm），K = sqrt(G·E')，E'=E/(1-ν²)。
与 Tada SENT 公式 K = σ√(πa)·F(a/W) 对比；再由 G = Gc 反推临界载荷 P_c。
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pfcore import Mesh, Phase, PFProblem          # noqa: E402

W, H, DELTA = 0.1, 0.2, 0.002
E, NU, GC = 3600.0, 0.4, 1.2
EP = E / (1.0 - NU ** 2)


def run(a0, h):
    nx, ny = int(round(W / h)), int(round(H / h))
    m = Mesh(W, H, nx, ny, a0=a0)
    ph = dict(bulk_in=Phase(E, NU, GC, 0.0, 0.0, "all"))
    ph = dict(bulk_in=ph["bulk_in"], bulk_out=ph["bulk_in"], inter=ph["bulk_in"])
    p = PFProblem(m, ph, l=0.001, circles=[], C0=0.0)
    p.phi = np.zeros(m.nnode)
    p._phi_stamp = 0
    bot = m.nodes_at(1, 0.0)
    top = m.nodes_at(1, H)
    # 裂纹面两侧不额外约束；右边界水平约束（与 case43 一致：下边全约束）
    fx = np.concatenate([2 * bot, 2 * bot + 1, 2 * top + 1])
    fv = np.concatenate([np.zeros(2 * bot.size), np.full(top.size, DELTA)])
    p.solve_u(fx, fv)
    R = p.reactions()[2 * top + 1].sum()
    return R


def Ffac(al):
    return 1.12 - 0.231 * al + 10.55 * al ** 2 - 21.72 * al ** 3 + 30.39 * al ** 4


h = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0005
a0 = 0.05
da = 0.005
R1, R2 = run(a0 - da, h), run(a0 + da, h)
C1, C2 = DELTA / R1, DELTA / R2
dCda = (C2 - C1) / (2 * da)
G = 0.5 * ((R1 + R2) / 2.0) ** 2 * dCda        # 在 a=0.05 处的 G，厚度 1 mm
K = np.sqrt(G * EP)
sig = 0.5 * (R1 + R2) / (W * 1.0)
K_sent = sig * np.sqrt(np.pi * a0) * Ffac(a0 / W)
Pc_energy = 0.5 * (R1 + R2) * np.sqrt(GC / G)
print(f"h={h:g}  R(a-da)={R1:.4f} N  R(a+da)={R2:.4f} N  sig={sig:.2f} MPa")
print(f"dC/da = {dCda:.5f} 1/N   G = {G:.3f} N/mm   K = {K:.2f} MPa*mm^0.5")
print(f"K_SENT(Tada) = {K_sent:.2f}   ratio K/K_sent = {K / K_sent:.3f}")
print(f"LEFM 临界载荷 P_c = {Pc_energy:.3f} N   (由 G=Gc 反推)")
print(f"material AT2 strength sigma_c = {(3/16)*np.sqrt(3*EP*GC/0.001):.1f} MPa "
      f"-> 全截面 {3/16*np.sqrt(3*EP*GC/0.001)*W:.1f} N")
