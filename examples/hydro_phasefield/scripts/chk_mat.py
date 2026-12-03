"""chk_mat.py —— 校核各相材料矩阵 / 平面应变等效吸湿系数 β 与 k=β/α

对每个相建 3x3 柔度（1,2 面内；3 轴向），求 C=S^-1，打印
  C11 C12 C13 C33 G12, 自由膨胀面内应变 β, k=β/α,
以及各向同性相是否满足 β=(1+ν)α（理论值）。
"""
import numpy as np

def build(E_T, nu_T, E_A, nu_TA, alpha_T, alpha_A, name):
    """nu_TA: 轴向应变引起横向收缩的泊松比（Table 中 ν13 / ν12 那一列）；
    柔度对称要求 S13 = -nu_AT/E_A，其中 nu_AT = nu_TA*E_A/E_T。"""
    nu_AT = nu_TA * E_A / E_T
    S = np.zeros((3, 3))
    S[0, 0] = S[1, 1] = 1.0 / E_T
    S[2, 2] = 1.0 / E_A
    S[0, 1] = S[1, 0] = -nu_T / E_T
    S[0, 2] = S[2, 0] = -nu_AT / E_A
    S[1, 2] = S[2, 1] = -nu_AT / E_A
    C = np.linalg.inv(S)
    C11, C12, C13, C33 = C[0, 0], C[0, 1], C[0, 2], C[2, 2]
    beta = alpha_T + C13 * alpha_A / (C11 + C12)
    print(f"[{name}] E_T={E_T} E_A={E_A} nu_T={nu_T} nu_TA={nu_TA} nu_AT={nu_AT:.4f}")
    print(f"   C11={C11:9.1f} C12={C12:9.1f} C13={C13:9.1f} C33={C33:9.1f} "
          f"G12={E_T/(2*(1+nu_T)):8.1f}")
    print(f"   S13={S[0,2]:.4e}  (-nu_AT/E_A vs -nu_TA/E_T={-nu_TA/E_T:.4e})")
    print(f"   alpha_T={alpha_T} alpha_A={alpha_A}  beta={beta:.5f}  k=beta/alpha_T={beta/alpha_T:.4f}")
    # 平面应变等效模量（面内单轴、ε33=0）：E_ps = C11 - C12^2/C11
    print(f"   E_ps_inplane={C11 - C12**2/C11:8.1f}")
    return beta

# 环氧：各向同性
build(3600, 0.4, 3600, 0.4, 0.6, 0.6, "epoxy")
print("   理论 (1+nu)*alpha =", 1.4 * 0.6)
# 亚麻纤维：面内 transverse(E22, ν23)，轴向 E11, ν13
build(5100, 0.41, 31500, 0.28, 0.85, 1.06, "flax")
# 若忽略横观各向同性（全用 E22=5100）
build(5100, 0.41, 5100, 0.41, 0.85, 1.06, "flax-iso(alpha_z=1.06)")
build(5100, 0.41, 5100, 0.41, 0.85, 0.85, "flax-iso")
# 界面：α 均 0.1；E 未给，取纤维值
build(5100, 0.41, 31500, 0.28, 0.1, 0.1, "interface(E=fibre)")
