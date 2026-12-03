"""pfcore.py —— 吸湿-力-相场（u, phi, C）三场弱耦合有限元内核

2D 平面应变 Q4 单元，mm-MPa-N-s 单位制，浓度 C 以 % 计。
参考：Au-Yeung et al., Hygroscopic Phase Field Fracture Modelling of Composite Materials,
Eq.(1)-(33)。参数来源见 results/paper_extract.md，理论推导见 scripts/theory.md。

三场交替求解（staggered，对应论文 Eq.33）：
  (a) u  : 固定 phi, C  -> 线性弹性 + 吸湿本征应变
  (b) phi: 固定 u, C    -> AT2 线性方程 + 不可逆约束 phi >= phi_old（历史场 H）
  (c) C  : 固定 phi     -> 向后 Euler 扩散（界面指示场 d 决定 D）
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

SQ3 = 1.0 / np.sqrt(3.0)
GPL = [(-SQ3, -SQ3), (SQ3, -SQ3), (SQ3, SQ3), (-SQ3, SQ3)]


def shape(xi, eta):
    N = 0.25 * np.array([(1 - xi) * (1 - eta), (1 + xi) * (1 - eta),
                         (1 + xi) * (1 + eta), (1 - xi) * (1 + eta)])
    dNx = 0.25 * np.array([-(1 - eta), (1 - eta), (1 + eta), -(1 + eta)])
    dNy = 0.25 * np.array([-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)])
    return N, dNx, dNy


class Mesh:
    """结构化矩形网格；可选沿 y=H/2 引入一条几何裂纹（自左端，长 a0）。"""

    def __init__(self, W, H, nx, ny, a0=0.0):
        self.W, self.H, self.nx, self.ny = W, H, nx, ny
        self.hx, self.hy = W / nx, H / ny
        xs = np.linspace(0.0, W, nx + 1)
        ys = np.linspace(0.0, H, ny + 1)
        X, Y = np.meshgrid(xs, ys)
        self.coords = np.column_stack([X.ravel(), Y.ravel()])
        ng = np.arange((ny + 1) * (nx + 1)).reshape(ny + 1, nx + 1)
        I, J = np.meshgrid(np.arange(nx), np.arange(ny))
        conn = np.column_stack([ng[J, I].ravel(), ng[J, I + 1].ravel(),
                                ng[J + 1, I + 1].ravel(), ng[J + 1, I].ravel()])
        self.jrow = J.ravel()
        self.crack = a0 > 0.0
        self.slit = np.array([], dtype=int)
        if self.crack:
            assert ny % 2 == 0
            self.jc = ny // 2
            self.ia = int(round(a0 / self.hx))
            upper = ng[self.jc, 0:self.ia + 1]
            lower = np.arange(self.coords.shape[0], self.coords.shape[0] + self.ia + 1)
            self.coords = np.vstack([self.coords, self.coords[upper]])
            low = -np.ones(self.coords.shape[0], dtype=int)
            low[upper] = lower
            below = (self.jrow < self.jc)[:, None]
            m = below & (low[conn] >= 0)
            conn = np.where(m, low[conn], conn)
            self.slit = np.concatenate([upper, lower])
            self.slit_x = self.coords[upper, 0].copy()
        self.conn = conn
        self.nnode = self.coords.shape[0]
        self.nelem = conn.shape[0]
        self.wdet = self.hx * self.hy / 4.0
        self.cen = self.coords[conn].mean(axis=1)
        self.Bu = np.zeros((4, 3, 8))
        self.NN = np.zeros((4, 4, 4))
        self.BBt = np.zeros((4, 4, 4))
        self.Nm = np.zeros((4, 4))
        for g, (xi, eta) in enumerate(GPL):
            N, dNx, dNy = shape(xi, eta)
            dx = dNx * 2.0 / self.hx
            dy = dNy * 2.0 / self.hy
            B = np.zeros((3, 8))
            B[0, 0::2] = dx
            B[1, 1::2] = dy
            B[2, 0::2] = dy
            B[2, 1::2] = dx
            self.Bu[g] = B
            self.Nm[g] = N
            self.NN[g] = np.outer(N, N)
            self.BBt[g] = np.outer(dx, dx) + np.outer(dy, dy)
        self.uidx = np.empty((self.nelem, 8), dtype=int)
        self.uidx[:, 0::2] = 2 * conn
        self.uidx[:, 1::2] = 2 * conn + 1
        self.pidx = conn.copy()
        self.pi = np.repeat(self.pidx[:, :, None], 4, axis=2)   # (ne,4,4) 行
        self.pj = np.repeat(self.pidx[:, None, :], 4, axis=1)   # (ne,4,4) 列
        self.uI = np.repeat(self.uidx[:, :, None], 8, axis=2).ravel()
        self.uJ = np.repeat(self.uidx[:, None, :], 8, axis=1).ravel()

    def nodes_at(self, axis, val, tol=1e-9):
        tol = max(tol, 1e-9)
        return np.where(np.abs(self.coords[:, axis] - val) < tol)[0]

    def tri(self):
        c = self.conn
        t = np.vstack([c[:, [0, 1, 2]], c[:, [0, 2, 3]]])
        return t


class Phase:
    def __init__(self, E, nu, Gc, D, alpha, name="", alpha_z=None,
                 E_ax=None, nu_ax=None, axis=2, nu_t=None):
        """alpha: 横向（transverse）吸湿膨胀系数（%应变/1%含水量口径）；
        alpha_z: 轴向（axial，沿纤维）系数，None 表示与横向相同。
        E_ax / nu_ax: 轴向模量与 轴向-横向 泊松比；None 表示各向同性。
        axis: 纤维轴向索引，0 = x（面内 0° 层），1 = y（面内 90° 层），
              2 = z（出平面，微尺度圆截面纤维的默认情形）。
        nu_t: 两个横向方向之间的泊松比（如 ν23=0.41）；None 表示 = nu。"""
        self.E, self.nu, self.Gc, self.D, self.alpha, self.name = E, nu, Gc, D, alpha, name
        self.alpha_z = alpha if alpha_z is None else alpha_z
        self.E_ax = E if E_ax is None else E_ax
        self.nu_ax = nu if nu_ax is None else nu_ax
        self.axis = int(axis)
        self.nu_t = nu if nu_t is None else nu_t


def solve_dirichlet(A, b, fixed, vals, cache=None, stamp=None):
    """stamp: 矩阵签名。缓存键 = (自由度数, stamp, fixed 集合)，
    矩阵一变（dt 变、phi 变）就必须重分解，否则会静默复用旧 LU。"""
    n = A.shape[0]
    x = np.zeros(n)
    fixed = np.asarray(fixed, dtype=int)
    x[fixed] = vals
    mask = np.ones(n, dtype=bool)
    mask[fixed] = False
    free = np.where(mask)[0]
    A = A.tocsr()
    rhs = b[free] - A[free][:, fixed] @ x[fixed]
    Aff = A[free][:, free]
    key = (free.size, stamp, hash(fixed.tobytes()))
    if cache is not None and cache.get("key") == key and "lu" in cache:
        lu = cache["lu"]
    else:
        lu = splu(Aff.tocsc())
        if cache is not None:
            cache["lu"] = lu
            cache["key"] = key
    x[free] = lu.solve(rhs)
    return x


class PFProblem:
    """circles: [(xc, yc, R), ...]；phases: dict(bulk_in=, bulk_out=, inter=)"""

    def __init__(self, mesh, phases, l, l_int=None, n_interp=2.0, kappa=1e-7,
                 circles=None, C0=0.0, alpha_pct=True, zones=None,
                 plane_stress=False):
        """alpha_pct=True: Phase.alpha 以「每 1% 含水量的百分应变」给（论文口径，
        即 α=0.6 表示 0.6% strain / 1% moisture ⇒ em = α/100·C）。
        zones: [(y0, y1, Phase), ...] 分层模型（算例 4.5 铺层），按单元形心 y 归层，
               与 circles 互斥；None 表示走「圆截面纤维 + 界面」路径。"""
        self.m = mesh
        self.ph = phases
        self.zones = zones or []
        self.l = l
        self.ld = l if l_int is None else l_int
        self.n = n_interp
        self.kappa = kappa
        self.circles = circles or []
        self.C0 = C0
        self.alpha_pct = alpha_pct
        self.plane_stress = plane_stress
        self.DEAD = 0
        self._build_interface_field()
        self.phi = np.zeros(mesh.nnode)
        self.H = np.zeros(mesh.nnode)
        self.C = np.full(mesh.nnode, C0)
        self.u = np.zeros(2 * mesh.nnode)
        self._uN = 2 * mesh.nnode
        self._phi_stamp = 0

    # -------------------------------------------------- 界面指示场（Eq.17）
    def _build_interface_field(self):
        m = self.m
        dist_c = np.full(m.nelem, 1e30)
        for (xc, yc, R) in self.circles:
            r = np.hypot(m.cen[:, 0] - xc, m.cen[:, 1] - yc)
            dist_c = np.minimum(dist_c, r - R)
        self.inside = dist_c < 0.0
        if not self.circles:
            self.d_e = np.zeros(m.nelem)
            self._set_props()
            return
        dist = np.full(m.nnode, 1e30)
        for (xc, yc, R) in self.circles:
            r = np.hypot(m.coords[:, 0] - xc, m.coords[:, 1] - yc)
            dist = np.minimum(dist, np.abs(r - R))
        tol = 0.5 * np.sqrt(m.hx ** 2 + m.hy ** 2)
        fix = np.where(dist <= tol)[0]
        Ae = np.zeros((m.nelem, 4, 4))
        for g in range(4):
            Ae += m.wdet * m.NN[g] + (m.wdet * self.ld ** 2) * m.BBt[g]
        A = sp.coo_matrix((Ae.ravel(), (m.pi.ravel(), m.pj.ravel())),
                          shape=(m.nnode, m.nnode)).tocsr()
        d = solve_dirichlet(A, np.zeros(m.nnode), fix, np.ones(fix.size))
        self.d_node = d
        self.d_e = d[m.conn].mean(axis=1)
        self.ndir = fix.size
        self._set_props()

    def _set_props(self):
        m = self.m
        h = np.clip(1.0 - self.d_e, 0.0, 1.0) ** self.n
        it = self.ph["inter"]
        NAMES = ("Gc", "D", "alpha", "alpha_z", "E", "nu", "E_ax", "nu_ax",
                 "axis", "nu_t")
        base = {}
        if self.zones:                    # 分区/分层模型（算例 4.5：铺层沿 y 叠放）
            cy = m.cen[:, 1]
            for nm in NAMES:
                base[nm] = np.full(m.nelem,
                                   float(getattr(self.zones[0][2], nm)), dtype=float)
            for (y0, y1, zp) in self.zones:
                sel = (cy >= y0) & (cy <= y1)
                for nm in NAMES:
                    base[nm][sel] = float(getattr(zp, nm))
        else:                             # 圆截面纤维 + 界面指示场（4.1–4.4）
            bi, bo, ins = self.ph["bulk_in"], self.ph["bulk_out"], self.inside
            for nm in NAMES:
                base[nm] = np.where(ins, float(getattr(bi, nm)),
                                    float(getattr(bo, nm)))

        def interp(nm):
            return h * base[nm] + (1.0 - h) * float(getattr(it, nm))

        self.Gc_e = interp("Gc")
        self.D_e = interp("D")
        self.alpha_e = interp("alpha")
        self.alpha_z_e = interp("alpha_z")
        if self.alpha_pct:
            self.alpha_e = self.alpha_e / 100.0     # %/% -> 1/1，使 em = alpha*C 无量纲
            self.alpha_z_e = self.alpha_z_e / 100.0
        ne = m.nelem
        if self.plane_stress:
            # 面内正交各向异性 + 平面应力（算例 4.5 宏观层合板）：
            #   axis=0 纤维沿 x，axis=1 纤维沿 y，axis=2 各向同性面内
            axv = base["axis"]
            is0 = axv < 0.5
            is1 = (axv >= 0.5) & (axv < 1.5)
            Ex = np.where(is0, base["E_ax"], base["E"])
            Ey = np.where(is1, base["E_ax"], base["E"])
            # ν_xy：0° 层直接给 ν_ax；90° 层由 ν_yx=ν_ax 反推（对称性 ν_xy·Ex=ν_yx·Ey）
            nu_xy = np.where(is0, base["nu_ax"],
                             np.where(is1, base["nu_ax"] * Ex / np.maximum(Ey, 1e-12),
                                      base["nu"]))
            nuyx = nu_xy * Ey / np.maximum(Ex, 1e-12)
            a_x = np.where(is0, base["alpha_z"], base["alpha"])
            a_y = np.where(is1, base["alpha_z"], base["alpha"])
            if self.alpha_pct:
                a_x, a_y = a_x / 100.0, a_y / 100.0
            den = 1.0 - nu_xy * nuyx
            Gxy = np.minimum(Ex, Ey) / (2.0 * (1.0 + base["nu_t"]))
            self.Ce = np.zeros((ne, 3, 3))
            self.Ce[:, 0, 0] = Ex / den
            self.Ce[:, 1, 1] = Ey / den
            self.Ce[:, 0, 1] = self.Ce[:, 1, 0] = nu_xy * Ey / den
            self.Ce[:, 2, 2] = Gxy
            self.lam_e, self.mu_e = self.Ce[:, 0, 1], Gxy
            self.ex_e, self.ey_e = a_x, a_y          # 每 1% 含水量的本征应变
            self.alpha_e, self.alpha_z_e = a_x, a_y
            self.k_e = np.ones(ne)
            self.E_e, self.nu_e = Ex, nu_xy
            self.E_ax_e, self.nu_ax_e = Ey, nuyx
            return
        self.E_e = interp("E")
        self.nu_e = interp("nu")
        self.E_ax_e = interp("E_ax")
        self.nu_ax_e = interp("nu_ax")
        # ---- 材料力学：支持纤维横观各向同性（轴 = z = 出平面），平面应变缩并
        #   3x3 柔度（1,2 面内；3 轴向），C3 = S^-1
        ne = m.nelem
        E22, E11 = self.E_e, self.E_ax_e
        nu12, nu31 = self.nu_e, self.nu_ax_e
        S = np.zeros((ne, 3, 3))
        S[:, 0, 0] = S[:, 1, 1] = 1.0 / E22
        S[:, 2, 2] = 1.0 / E11
        S[:, 0, 1] = S[:, 1, 0] = -nu12 / E22
        S[:, 0, 2] = S[:, 2, 0] = -nu31 / E11
        S[:, 1, 2] = S[:, 2, 1] = -nu31 / E11
        C3 = np.linalg.inv(S)
        C11, C12, C13 = C3[:, 0, 0], C3[:, 0, 1], C3[:, 0, 2]
        G12 = E22 / (2.0 * (1.0 + nu12))
        self.Ce = np.zeros((ne, 3, 3))
        self.Ce[:, 0, 0] = C11
        self.Ce[:, 1, 1] = C11
        self.Ce[:, 0, 1] = C12
        self.Ce[:, 1, 0] = C12
        self.Ce[:, 2, 2] = G12
        # 平面应变等效面内本征应变 β：εzz=0 时
        #   σ0_ii = C_i1·em + C_i2·em + C_i3·em_z  ⇒  β = em + C13·em_z/(C11+C12)
        self.beta_e = self.alpha_e + C13 * self.alpha_z_e / (C11 + C12)
        self.lam_e, self.mu_e = C12, G12
        # 下游统一按 em_eff = k_e · alpha_e · ΔC 取值，故 k_e = β/α（无量纲比值）
        self.k_e = np.divide(self.beta_e, self.alpha_e,
                             out=np.ones_like(self.alpha_e),
                             where=np.abs(self.alpha_e) > 0)
        # 面内本征应变系数（每 1% 含水量）：平面应变下 x/y 相同
        self.ex_e = self.ey_e = self.k_e * self.alpha_e

    # -------------------------------------------------- 浓度（单元级）
    def C_elem(self):
        return self.C[self.m.conn].mean(axis=1)

    # -------------------------------------------------- 力学
    def assemble_u(self):
        m = self.m
        dC = self.C_elem() - self.C0
        emx, emy = self.ex_e * dC, self.ey_e * dC
        Ce_em = np.einsum('eij,ej->ei', self.Ce,
                          np.column_stack([emx, emy, np.zeros_like(emx)]))
        fe = np.zeros((m.nelem, 8))
        Ke = np.zeros((m.nelem, 8, 8))
        Bb = np.broadcast_to(m.Bu[None, :, :, :], (m.nelem,) + m.Bu.shape)
        for g in range(4):
            fac = (1.0 - self.phi[m.conn] @ m.Nm[g]) ** 2 + self.kappa
            B = Bb[:, g]
            w = m.wdet
            fe += (w * fac)[:, None] * (Ce_em[:, :, None] * B).sum(axis=1)
            CB = np.einsum('eij,ejl->eil', self.Ce, B)
            Ke += (w * fac)[:, None, None] * np.einsum('eik,eil->ekl', B, CB)
        K = sp.coo_matrix((Ke.ravel(), (m.uI, m.uJ)),
                          shape=(self._uN, self._uN)).tocsr()
        fvec = np.bincount(m.uidx.ravel(), weights=fe.ravel(), minlength=self._uN)
        return K, fvec

    def solve_u(self, fixed, vals, cache=None):
        # K 随损伤 phi 变化 → 复用 LU 会让解彻底错（静默失效）。
        # 用 phi 版本的"戳"作废缓存，只有 phi 不变时（同一步内的二次求解）才复用。
        if cache is not None and cache.get("phi_stamp") != self._phi_stamp:
            cache.clear()
            cache["phi_stamp"] = self._phi_stamp
        self._fixed = np.asarray(fixed, dtype=int)
        self._vals = np.asarray(vals, dtype=float)
        K, fvec = self.assemble_u()
        self.u = solve_dirichlet(K, fvec, fixed, vals, cache=cache)
        self._K, self._f = K, fvec
        return self.u

    def reactions(self):
        return self._K @ self.u - self._f

    # -------------------------------------------------- 相场
    def solve_phi(self, fixed=None, vals=None):
        m = self.m
        Hg = self.H[m.conn]
        Gcl = self.Gc_e / self.l
        Ae = np.zeros((m.nelem, 4, 4))
        for g in range(4):
            coef = m.wdet * (2.0 * Hg[:, g] + Gcl)
            Ae += coef[:, None, None] * m.NN[g]
            Ae += (m.wdet * self.Gc_e * self.l)[:, None, None] * m.BBt[g]
        A = sp.coo_matrix((Ae.ravel(), (m.pi.ravel(), m.pj.ravel())),
                          shape=(m.nnode, m.nnode)).tocsr()
        bnode = np.zeros(m.nnode)
        for g in range(4):
            contrib = 2.0 * Hg[:, g] * m.wdet
            for a in range(4):
                bnode += np.bincount(m.pidx[:, a], weights=contrib * m.Nm[g, a],
                                     minlength=m.nnode)
        if fixed is None:
            phi = splu(A.tocsc()).solve(bnode)
        else:
            phi = solve_dirichlet(A, bnode, fixed, vals)
        phi = np.clip(phi, 0.0, 1.0)
        self.phi = np.maximum(phi, self.phi)
        self._phi_stamp += 1
        return self.phi

    # -------------------------------------------------- 历史场
    def update_H(self):
        m = self.m
        em = self.k_e * self.alpha_e * (self.C_elem() - self.C0)
        lam = self.lam_e[:, None]
        mu = self.mu_e[:, None]
        hn = np.zeros(m.nnode)
        cnt = np.zeros(m.nnode)
        for g in range(4):
            eps = self.u[m.uidx] @ m.Bu[g].T
            ee = eps.copy()
            ee[:, 0] -= em
            ee[:, 1] -= em
            tr = ee[:, 0] + ee[:, 1]
            trp = np.maximum(tr, 0.0)
            dev2 = ((ee[:, 0] - tr / 3.0) ** 2 + (ee[:, 1] - tr / 3.0) ** 2
                    + (tr / 3.0) ** 2 + 2.0 * ee[:, 2] ** 2)
            # Amor 型拉压分解（体量项只取拉，偏量项恒驱动）：
            #   psi+ = K/2 <tr>_+^2 + mu*dev2,  K = lam + 2mu/3
            # 该式在纯拉伸时严格等于 3D 弹性能（含 eps_zz=0 的谱），
            # 若用 lam 代替 K 会低估驱动力 ~1/3，峰值应力偏高。
            Kbulk = lam[:, 0] + 2.0 * mu[:, 0] / 3.0
            psi_p = 0.5 * Kbulk * trp ** 2 + mu[:, 0] * dev2
            if g == 0:
                self.psi_p_e = np.zeros((m.nelem, 4))
            self.psi_p_e[:, g] = psi_p
            for a in range(4):
                idx = m.pidx[:, a]
                hn += np.bincount(idx, weights=psi_p, minlength=m.nnode)
                cnt += np.bincount(idx, minlength=m.nnode)
        self.H = np.maximum(self.H, hn / np.maximum(cnt, 1))

    # -------------------------------------------------- 扩散（D 固定 → 只装一次）
    def assemble_C(self):
        m = self.m
        if getattr(self, "_CMK", None) is not None:
            return self._CMK
        mc = np.zeros((m.nelem, 4, 4))     # ∫ N N dV
        kc = np.zeros((m.nelem, 4, 4))     # ∫ ∇N·∇N dV
        for g in range(4):
            mc += m.wdet * m.NN[g]
            kc += m.wdet * m.BBt[g]
        mc = mc / self.D_e[:, None, None]
        mv = np.empty((m.nelem, 4, 4))
        kv = np.empty((m.nelem, 4, 4))
        mv[:] = mc
        kv[:] = kc
        n = m.nnode
        M = sp.coo_matrix((mv.ravel(), (m.pi.ravel(), m.pj.ravel())), shape=(n, n)).tocsr()
        K = sp.coo_matrix((kv.ravel(), (m.pi.ravel(), m.pj.ravel())), shape=(n, n)).tocsr()
        self._CMK = (M, K)
        return M, K

    def solve_C(self, dt, fixed, vals, cache=None):
        M, K = self.assemble_C()
        A = K + M / dt
        b = M @ self.C / dt
        # 缓存键带 dt：dt 变了矩阵就变了（曾因只按自由度数缓存而静默错用旧 LU）
        self.C = solve_dirichlet(A, b, fixed, vals, cache=cache,
                                 stamp=("C", dt))
        return self.C

    # -------------------------------------------------- 交错循环
    def stagger(self, ufixed, uvals, phifixed=None, phivals=None, niter=4, tol=1e-4,
                ucache=None):
        for it in range(niter):
            self.solve_u(ufixed, uvals, cache=ucache)
            self.update_H()
            phin = self.solve_phi(phifixed, phivals)
            dphi = np.max(np.abs(self.phi - phin)) if it > 0 else None
            if dphi is not None and dphi < tol:
                break
        return it

    # -------------------------------------------------- 单元应力（含吸湿本征应变与退化）
    def stress(self):
        m = self.m
        dC = self.C_elem() - self.C0
        emx, emy = self.ex_e * dC, self.ey_e * dC
        fac = (1.0 - self.phi[m.conn].mean(axis=1)) ** 2
        s = np.zeros((m.nelem, 3))
        for g in range(4):
            eps = self.u[m.uidx] @ m.Bu[g].T
            ee = eps.copy()
            ee[:, 0] -= emx
            ee[:, 1] -= emy
            s += np.einsum("eij,ej->ei", self.Ce, ee)
        s *= 0.25 * fac[:, None]
        return s


def nodal_to_tri(mesh, val):
    return mesh.tri()
