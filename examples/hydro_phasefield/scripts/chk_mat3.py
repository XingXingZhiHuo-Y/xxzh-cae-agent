"""chk_mat3.py —— 复刻 pfcore._set_props 的 3x3 柔度构造，检查正定性与平面应变系数

平面应变（ε_ax = 0）下：
  面内刚度直接用 3x3 C 的面内块 (C11, C12, G)
  本征应力 σ0 = (C11+C12)·em_in + C13·em_ax   ⇒  β = em_in + C13·em_ax/(C11+C12)
"""
import numpy as np


def build(E_in, nu_in, E_ax, nu_ax, a_in, a_ax, name):
    """E_in=E22, nu_in=nu23, E_ax=E11, nu_ax=nu13（轴向载荷引起面内收缩）"""
    S = np.zeros((3, 3))
    S[0, 0] = S[1, 1] = 1.0 / E_in
    S[2, 2] = 1.0 / E_ax
    S[0, 1] = S[1, 0] = -nu_in / E_in
    S[0, 2] = S[2, 0] = -nu_ax / E_ax
    S[1, 2] = S[2, 1] = -nu_ax / E_ax
    ev = np.linalg.eigvalsh(S)
    C = np.linalg.inv(S)
    C11, C12, C13 = C[0, 0], C[0, 1], C[0, 2]
    G = E_in / (2 * (1 + nu_in))
    beta = a_in + C13 * a_ax / (C11 + C12)
    print(f"[{name}] eig(S)={ev.min():.3e}..{ev.max():.3e} "
          f"({'SPD' if ev.min() > 0 else 'NOT SPD'})")
    print(f"   C11={C11:9.1f} C12={C12:9.1f} C13={C13:9.1f} C33={C[2,2]:9.1f} G={G:8.1f}")
    print(f"   E_ps(面内)={C11-C12**2/C11:8.1f}  beta={beta:.5f} k=beta/a_in={beta/a_in:.4f}")
    return C11, C12, G, beta


build(3600, 0.40, 3600, 0.40, 0.60, 0.60, "epoxy")
print("   参考：isotropic 理论 beta=(1+nu)em =", 1.4 * 0.6)
build(5100, 0.41, 5100, 0.41, 0.85, 1.06, "flax iso(E=E22, alpha_ax=1.06)")
build(5100, 0.41, 31500, 0.28, 0.85, 1.06, "flax TI(E11=31500, nu13=0.28)")
build(5100, 0.41, 31500, 0.28, 0.10, 0.10, "interface TI(E=fibre)")
