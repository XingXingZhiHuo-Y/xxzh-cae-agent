"""chk_mat2.py —— 纤维横观各向同性（轴 = 出平面 z）的平面应变缩并校核

Table 1: E11=31500(轴向), E22=5100(面内), ν12=0.28, ν23=0.41, α11=1.06(轴), α22=0.85(面内)
平面应变 ε_zz=0 ⇒ 面内 2x2 折减刚度 + 等效本征应变 β。
"""
import numpy as np


def red(E_in, nu_in, E_ax, nu_ax_in, a_in, a_ax, name):
    S = np.array([[1 / E_ax, -nu_ax_in / E_ax, -nu_ax_in / E_ax],
                  [-nu_ax_in / E_ax, 1 / E_in, -nu_in / E_in],
                  [-nu_ax_in / E_ax, -nu_in / E_in, 1 / E_in]])
    C = np.linalg.inv(S)
    Kin = C[1, 1] - C[1, 0] * C[0, 1] / C[0, 0]
    Lin = C[1, 2] - C[1, 0] * C[0, 2] / C[0, 0]
    G = E_in / (2 * (1 + nu_in))
    r = C[1, 0] / (Kin + Lin)
    beta = a_in + r * a_ax
    print(f"[{name}] E_in={E_in} nu_in={nu_in} E_ax={E_ax} nu_ax_in={nu_ax_in}")
    print(f"   Cax={C[0,0]:.0f}  K_in(=C11)={Kin:9.1f}  L_in(=C12)={Lin:9.1f}  G={G:8.1f}")
    print(f"   E_ps={Kin-Lin**2/Kin:8.1f}  C_ax-in/C_in-sum={r:.4f}  "
          f"beta={beta:.5f}  k=beta/a_in={beta/a_in:.4f}")
    return Kin, Lin, G, beta


red(5100, 0.41, 31500, 0.28, 0.85, 1.06, "flax TI")
red(5100, 0.41, 5100, 0.41, 0.85, 0.85, "flax iso(ignore TI)")
red(3600, 0.40, 3600, 0.40, 0.60, 0.60, "epoxy")
red(5100, 0.41, 31500, 0.28, 0.10, 0.10, "interface(TI, E=fibre)")
