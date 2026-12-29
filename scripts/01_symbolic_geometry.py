#!/usr/bin/env python3
"""
01_symbolic_geometry.py

Complete standalone symbolic verification of all analytical theorems and
propositions in the manuscript:
  1. Untruncated limit (T -> inf, p > 1):
     - Exact derivation of Fisher-Rao metric g_ij(c, p) from score moments
     - Six Levi-Civita Christoffel symbols Gamma^l_{mk}
     - Exact Ricci scalar R^(0)_inf(p) = -2p(2p-1)/(p+1)^2 (Christoffel & Brioschi)
     - Exact Killing equation L_xi g_ij = 0 for xi = c d/dc
     - Exact Jacobian pullback J^T g J = diag(1, 1/(2 e^rho - 1)) in (rho, y)
     - Exact Amari-Chentsov tensor T_ijk, ||T||^2(p), lim_{p->1+}(p-1)||T||^2 = 8/9
     - Exact dual alpha-scalar curvatures R^(alpha)(p) and R^(+1) = R^(-1)
  2. Finite-horizon manifold (T < inf, p > 0):
     - Exact metric g_ij(L, 1) at p = 1 and factor-of-2 jump in g_xp
     - Proof that O(L^-1) off-diagonal g_{L,zeta} cancels identically at O(1)
     - Exact universal boundary-layer curvature R_BL(zeta) and Taylor series at zeta=0
     - Exact rational 1/L expansion of R(L, 1) = -1/2 - 1/L + 3/(2L^2) + 16/L^3 + O(L^-4)
"""

import sympy as sp


def compute_ricci_brioschi(g: sp.Matrix, coords: list[sp.Symbol], do_simplify: bool = True) -> sp.Expr:
    """Compute 2D Ricci scalar R = 2K via the Brioschi determinant formula."""
    u, v = coords
    E, F, G = g[0, 0], g[0, 1], g[1, 1]
    Eu, Ev = sp.diff(E, u), sp.diff(E, v)
    Fu, Fv = sp.diff(F, u), sp.diff(F, v)
    Gu, Gv = sp.diff(G, u), sp.diff(G, v)
    Evv, Guu, Fuv = sp.diff(Ev, v), sp.diff(Gu, u), sp.diff(Fu, v)
    M1 = sp.Matrix([
        [-sp.Rational(1, 2) * Evv + Fuv - sp.Rational(1, 2) * Guu, sp.Rational(1, 2) * Eu, Fu - sp.Rational(1, 2) * Ev],
        [Fv - sp.Rational(1, 2) * Gu, E, F],
        [sp.Rational(1, 2) * Gv, F, G],
    ])
    M2 = sp.Matrix([
        [0, sp.Rational(1, 2) * Ev, sp.Rational(1, 2) * Gu],
        [sp.Rational(1, 2) * Ev, E, F],
        [sp.Rational(1, 2) * Gu, F, G],
    ])
    expr = 2 * (M1.det() - M2.det()) / (E * G - F**2) ** 2
    return sp.simplify(expr) if do_simplify else expr


def main() -> None:
    c, p = sp.symbols("c p", positive=True)
    alpha = sp.Symbol("alpha", real=True)

    # 1. Derive untruncated metric g_ij from score moments E[Y^m S^k]
    def E_YS(m: int, k: int) -> sp.Expr:
        return (p - 1) * sp.factorial(k) / (p - 1 + m) ** (k + 1)

    g_cc = sp.simplify(((p - 1) ** 2 - 2 * (p - 1) * p * E_YS(1, 0) + p**2 * E_YS(2, 0)) / c**2)
    g_cp = sp.simplify((1 - p * E_YS(1, 0) / (p - 1) - (p - 1) * E_YS(0, 1) + p * E_YS(1, 1)) / c)
    g_pp = sp.simplify(1 / (p - 1) ** 2 - 2 * E_YS(0, 1) / (p - 1) + E_YS(0, 2))
    g = sp.Matrix([[g_cc, g_cp], [g_cp, g_pp]])
    ginv = sp.simplify(g.inv())
    assert sp.simplify(g_cc - (p - 1) / (c**2 * (p + 1))) == 0
    assert sp.simplify(g_cp + 1 / (c * p)) == 0
    assert sp.simplify(g_pp - 1 / (p - 1) ** 2) == 0

    # 2. Christoffel symbols & Ricci scalar (Christoffel vs Brioschi)
    coords = [c, p]
    Gam0 = [[[sp.Integer(0)] * 2 for _ in range(2)] for _ in range(2)]
    for l in range(2):
        for m in range(2):
            for k in range(2):
                Gam0[l][m][k] = sp.simplify(
                    sum(
                        sp.Rational(1, 2)
                        * ginv[l, s]
                        * (sp.diff(g[s, m], coords[k]) + sp.diff(g[s, k], coords[m]) - sp.diff(g[m, k], coords[s]))
                        for s in range(2)
                    )
                )
    assert sp.simplify(Gam0[0][0][0] + (p**2 + 1) / (c * (p + 1))) == 0
    assert sp.simplify(Gam0[0][0][1] - p**2 / (p**2 - 1)) == 0
    assert sp.simplify(Gam0[0][1][1] + c * (p + 1) / (p - 1) ** 2) == 0
    assert sp.simplify(Gam0[1][0][0] + p**2 * (p - 1) ** 2 / (c**2 * (p + 1) ** 2)) == 0
    assert sp.simplify(Gam0[1][0][1] - p * (p - 1) / (c * (p + 1))) == 0
    assert sp.simplify(Gam0[1][1][1] + (p**2 + p - 1) / (p * (p - 1))) == 0

    R_brioschi = sp.factor(compute_ricci_brioschi(g, coords))
    assert sp.simplify(R_brioschi + 2 * p * (2 * p - 1) / (p + 1) ** 2) == 0

    # 3. Exact Killing equation L_xi g = 0 for xi = c d/dc
    xi = [c, sp.Integer(0)]
    K_eq = sp.Matrix([
        [
            sp.simplify(
                sum(
                    xi[k] * sp.diff(g[i, j], coords[k])
                    + g[k, j] * sp.diff(xi[k], coords[i])
                    + g[i, k] * sp.diff(xi[k], coords[j])
                    for k in range(2)
                )
            )
            for j in range(2)
        ]
        for i in range(2)
    ])
    assert K_eq == sp.Matrix.zeros(2, 2)

    # 4. Exact Jacobian pullback J^T g J = diag(1, 1/(2 e^rho - 1))
    rho = sp.Symbol("rho", positive=True)
    y = sp.Symbol("y", real=True)
    p_rho = 1 / (1 - sp.exp(-rho))
    c_ry = sp.exp(y - 2 * rho) / (1 - sp.exp(-rho))
    assert sp.simplify(c_ry - sp.exp(y) * (p_rho - 1) ** 2 / p_rho) == 0
    J = sp.Matrix([[sp.diff(c_ry, rho), sp.diff(c_ry, y)], [sp.diff(p_rho, rho), sp.diff(p_rho, y)]])
    g_pullback = sp.simplify(J.T * g.subs({c: c_ry, p: p_rho}) * J)
    assert sp.simplify(g_pullback - sp.Matrix([[1, 0], [0, 1 / (2 * sp.exp(rho) - 1)]])) == sp.Matrix.zeros(2, 2)

    # 5. Amari-Chentsov tensor T_ijk, ||T||^2(p), and dual alpha-curvatures
    T_ccc = sp.factor(((p - 1) ** 3 - 3 * (p - 1) ** 2 * p * E_YS(1, 0) + 3 * (p - 1) * p**2 * E_YS(2, 0) - p**3 * E_YS(3, 0)) / c**3)
    T_ccp = sp.factor(
        ((1 / (p - 1)) * ((p - 1) ** 2 - 2 * (p - 1) * p * E_YS(1, 0) + p**2 * E_YS(2, 0))
         - ((p - 1) ** 2 * E_YS(0, 1) - 2 * (p - 1) * p * E_YS(1, 1) + p**2 * E_YS(2, 1))) / c**2
    )
    T_cpp = sp.factor(
        ((p - 1) * (1 / (p - 1) ** 2 - 2 / (p - 1) * E_YS(0, 1) + E_YS(0, 2))
         - p * (1 / (p - 1) ** 2 * E_YS(1, 0) - 2 / (p - 1) * E_YS(1, 1) + E_YS(1, 2))) / c
    )
    T_ppp = sp.factor(1 / (p - 1) ** 3 - 3 / (p - 1) ** 2 * E_YS(0, 1) + 3 / (p - 1) * E_YS(0, 2) - E_YS(0, 3))
    assert sp.simplify(T_ccc - 2 * (p - 2) * (p - 1) / (c**3 * (p + 1) * (p + 2))) == 0
    assert sp.simplify(T_ccp + 2 * (p**2 - p - 1) / (c**2 * p * (p + 1) ** 2)) == 0
    assert sp.simplify(T_cpp - 2 / (c * p**2)) == 0
    assert sp.simplify(T_ppp + 2 / (p - 1) ** 3) == 0
    T = [[[[T_ccc, T_ccp, T_cpp, T_ppp][i + j + k] for k in range(2)] for j in range(2)] for i in range(2)]

    T_norm2 = sp.factor(
        sum(
            ginv[i, a] * ginv[j, b] * ginv[k, d] * T[i][j][k] * T[a][b][d]
            for i in range(2) for j in range(2) for k in range(2)
            for a in range(2) for b in range(2) for d in range(2)
        )
    )
    expected_T_norm2 = 4 * p * (41 * p**4 - 11 * p**3 - 58 * p**2 + 12 * p + 24) / ((p - 1) * (p + 1) ** 2 * (p + 2) ** 2)
    assert sp.simplify(T_norm2 - expected_T_norm2) == 0
    assert sp.limit((p - 1) * T_norm2, p, 1, "+") == sp.Rational(8, 9)
    assert sp.limit(T_norm2, p, sp.oo) == 164

    Gam_a = [
        [
            [sp.simplify(Gam0[l][m][k] - (alpha / 2) * sum(ginv[l, s] * T[s][m][k] for s in range(2))) for k in range(2)]
            for m in range(2)
        ]
        for l in range(2)
    ]
    Ric_a = sp.Matrix([
        [
            sp.simplify(
                sum(
                    sp.diff(Gam_a[r][k][m], coords[r])
                    - sp.diff(Gam_a[r][r][m], coords[k])
                    + sum(Gam_a[r][r][l] * Gam_a[l][k][m] - Gam_a[r][k][l] * Gam_a[l][r][m] for l in range(2))
                    for r in range(2)
                )
            )
            for k in range(2)
        ]
        for m in range(2)
    ])
    R_alpha = sp.factor(sum(ginv[m, k] * Ric_a[m, k] for m in range(2) for k in range(2)))
    expected_R_alpha = 2 * p * (2 * alpha**2 * p**2 - alpha**2 * p - 2 * alpha**2 - 2 * p**2 - 3 * p + 2) / ((p + 1) ** 2 * (p + 2))
    assert sp.simplify(R_alpha - expected_R_alpha) == 0
    assert sp.simplify(R_alpha.subs(alpha, 1) + 8 * p**2 / ((p + 1) ** 2 * (p + 2))) == 0
    assert sp.simplify(R_alpha.subs(alpha, 1) - R_alpha.subs(alpha, -1)) == 0
    assert sp.simplify(R_alpha.subs(alpha, 0) - R_brioschi) == 0

    # 5b. Full (+1)/(-1) curvature tensor norm ||R^(+/-1)||^2(p) -> 288 != 0 (non-flat!)
    for sign_a in (1, -1):
        G_s = [[[Gam_a[l][m][k].subs(alpha, sign_a) for k in range(2)] for m in range(2)] for l in range(2)]
        R_tens = [[[[sp.Integer(0)] * 2 for _ in range(2)] for _ in range(2)] for _ in range(2)]
        for lam in range(2):
            for sig in range(2):
                for mu in range(2):
                    for nu in range(2):
                        R_tens[lam][sig][mu][nu] = sp.simplify(
                            sp.diff(G_s[lam][nu][sig], coords[mu])
                            - sp.diff(G_s[lam][mu][sig], coords[nu])
                            + sum(G_s[lam][mu][et] * G_s[et][nu][sig] - G_s[lam][nu][et] * G_s[et][mu][sig] for et in range(2))
                        )
        R_norm2 = sp.factor(
            sum(
                g[l1, l2] * ginv[s1, s2] * ginv[m1, m2] * ginv[n1, n2]
                * R_tens[l1][s1][m1][n1] * R_tens[l2][s2][m2][n2]
                for l1 in range(2) for l2 in range(2)
                for s1 in range(2) for s2 in range(2)
                for m1 in range(2) for m2 in range(2)
                for n1 in range(2) for n2 in range(2)
            )
        )
        expected_R_norm2 = 32 * p**5 * (9 * p**3 + 24 * p**2 + 11 * p - 8) / ((p + 1) ** 4 * (p + 2) ** 4)
        assert sp.simplify(R_norm2 - expected_R_norm2) == 0
        assert sp.limit(R_norm2, p, sp.oo) == 288

    # 6. Finite-horizon boundary-layer off-diagonal cancellation proof (including O(L^-3)/O(L^-2) remainders)
    L_s, eps = sp.symbols("L eps", positive=True)
    z_s = sp.Symbol("z", real=True)
    A_f, e2_f, e3_f, C_f, f2_f, B_f, v1_f, v2_f = [
        sp.Function(nm)(z_s) for nm in ("A", "e2", "e3", "C", "f2", "B", "v1", "v2")
    ]
    g_bl_gen = sp.Matrix([
        [A_f / L_s + e2_f / L_s**2 + e3_f / L_s**3, C_f / L_s + f2_f / L_s**2],
        [C_f / L_s + f2_f / L_s**2, B_f + v1_f / L_s + v2_f / L_s**2],
    ])
    E_g, F_g, G_g = g_bl_gen[0, 0], g_bl_gen[0, 1], g_bl_gen[1, 1]
    u_g, v_g = L_s, z_s
    M1_g = sp.Matrix([
        [-sp.Rational(1, 2) * sp.diff(E_g, v_g, 2) + sp.diff(F_g, u_g, v_g) - sp.Rational(1, 2) * sp.diff(G_g, u_g, 2),
         sp.Rational(1, 2) * sp.diff(E_g, u_g), sp.diff(F_g, u_g) - sp.Rational(1, 2) * sp.diff(E_g, v_g)],
        [sp.diff(F_g, v_g) - sp.Rational(1, 2) * sp.diff(G_g, u_g), E_g, F_g],
        [sp.Rational(1, 2) * sp.diff(G_g, v_g), F_g, G_g],
    ])
    M2_g = sp.Matrix([
        [0, sp.Rational(1, 2) * sp.diff(E_g, v_g), sp.Rational(1, 2) * sp.diff(G_g, u_g)],
        [sp.Rational(1, 2) * sp.diff(E_g, v_g), E_g, F_g],
        [sp.Rational(1, 2) * sp.diff(G_g, u_g), F_g, G_g],
    ])
    num_poly = sp.expand(2 * (M1_g.det() - M2_g.det()).subs(L_s, 1 / eps))
    den_poly = sp.expand(((E_g * G_g - F_g**2) ** 2).subs(L_s, 1 / eps))
    assert num_poly.coeff(eps, 0) == 0 and num_poly.coeff(eps, 1) == 0
    assert den_poly.coeff(eps, 0) == 0 and den_poly.coeff(eps, 1) == 0
    R_bl_lead = sp.simplify(num_poly.coeff(eps, 2) / den_poly.coeff(eps, 2))
    R_bl_diag = sp.simplify(-(1 / sp.sqrt(A_f * B_f)) * sp.diff(sp.diff(A_f, z_s) / sp.sqrt(A_f * B_f), z_s))
    assert sp.simplify(R_bl_lead - R_bl_diag) == 0

    # 7. Exact closed-form equality and Taylor series of R_BL(z) around z = 0
    ez = sp.exp(z_s)
    A_ex = z_s / (2 * (1 - sp.exp(-z_s)))
    B_ex = 1 / z_s**2 - ez / (ez - 1) ** 2
    R_BL_from_AB = sp.simplify(-(1 / sp.sqrt(A_ex * B_ex)) * sp.diff(sp.diff(A_ex, z_s) / sp.sqrt(A_ex * B_ex), z_s))
    D_z = z_s**2 * ez - (1 - ez) ** 2
    R_BL = (
        z_s * (2 * z_s - (1 - ez) * (z_s - 2)) * D_z
        - sp.Rational(1, 2) * (z_s - ez + 1) * (z_s**3 * ez * (1 + ez) + (1 + z_s - ez) * D_z + 2 * (1 - ez) ** 3)
    ) / D_z**2
    assert sp.simplify(R_BL_from_AB - R_BL) == 0
    taylor_bl = sp.series(R_BL, z_s, 0, 4).removeO()
    expected_taylor = -sp.Rational(1, 2) + sp.Rational(1, 5) * z_s - sp.Rational(1, 15) * z_s**2 + sp.Rational(11, 1050) * z_s**3
    assert sp.simplify(taylor_bl - expected_taylor) == 0
    assert sp.limit(R_BL, z_s, sp.oo) == -sp.Rational(1, 2)
    assert sp.limit(R_BL, z_s, -sp.oo) == -sp.oo

    # 8. Exact rational 1/L expansion of R(L, 1) neglecting O(e^-L)
    a_s = sp.Symbol("a", real=True)
    p_s = 1 - a_s
    Z_a = L_s + a_s * L_s**2 / 2 + a_s**2 * L_s**3 / 6 + a_s**3 * L_s**4 / 24
    I1_a = L_s**2 / 2 + a_s * L_s**3 / 3 + a_s**2 * L_s**4 / 8 + a_s**3 * L_s**5 / 30
    I2_a = L_s**3 / 3 + a_s * L_s**4 / 4 + a_s**2 * L_s**5 / 10 + a_s**3 * L_s**6 / 36
    em1_a, em2_a, esm1_a = (1 / (1 - a_s)) / Z_a, (1 / (2 - a_s)) / Z_a, (1 / (1 - a_s) ** 2) / Z_a
    es_a, es2_a = I1_a / Z_a, I2_a / Z_a
    E1, F1, G1 = p_s**2 * (em2_a - em1_a**2), p_s * (esm1_a - em1_a * es_a), es2_a - es_a**2
    EL1, Ea1 = sp.diff(E1, L_s).subs(a_s, 0), sp.diff(E1, a_s).subs(a_s, 0)
    FL1, Fa1 = sp.diff(F1, L_s).subs(a_s, 0), sp.diff(F1, a_s).subs(a_s, 0)
    GL1, Ga1 = sp.diff(G1, L_s).subs(a_s, 0), sp.diff(G1, a_s).subs(a_s, 0)
    Eaa1, GLL1, FLa1 = sp.diff(E1, a_s, 2).subs(a_s, 0), sp.diff(G1, L_s, 2).subs(a_s, 0), sp.diff(F1, L_s, a_s).subs(a_s, 0)
    E0, F0, G0 = E1.subs(a_s, 0), F1.subs(a_s, 0), G1.subs(a_s, 0)
    M1_1 = sp.Matrix([[-sp.Rational(1, 2) * Eaa1 + FLa1 - sp.Rational(1, 2) * GLL1, sp.Rational(1, 2) * EL1, FL1 - sp.Rational(1, 2) * Ea1],
                      [Fa1 - sp.Rational(1, 2) * GL1, E0, F0],
                      [sp.Rational(1, 2) * Ga1, F0, G0]])
    M2_1 = sp.Matrix([[0, sp.Rational(1, 2) * Ea1, sp.Rational(1, 2) * GL1],
                      [sp.Rational(1, 2) * Ea1, E0, F0],
                      [sp.Rational(1, 2) * GL1, F0, G0]])
    R_p1_rat = sp.factor(2 * (M1_1.det() - M2_1.det()) / (E0 * G0 - F0**2) ** 2)
    expected_rat = -L_s**2 * (L_s**2 - 9 * L_s + 24) * (L_s**2 - 5 * L_s + 8) / (2 * (L_s - 2) ** 2 * (L_s**2 - 6 * L_s + 12) ** 2)
    assert sp.simplify(R_p1_rat - expected_rat) == 0
    laurent = sp.series(R_p1_rat.subs(L_s, 1 / eps), eps, 0, 5).removeO()
    expected_laurent = -sp.Rational(1, 2) - eps + sp.Rational(3, 2) * eps**2 + 16 * eps**3 + 40 * eps**4
    assert sp.simplify(laurent - expected_laurent) == 0

    # 9. High-precision numerical checks cited in Remark 1, Theorem 2, and Section 3
    import mpmath as mp

    def ricci_mp(u_val: float, p_val: float, dps: int = 50, h_str: str = "1e-10") -> mp.mpf:
        mp.mp.dps = dps
        cv = mp.mpf(1) / mp.mpf(u_val)
        pv = mp.mpf(p_val)
        hc = cv * mp.mpf(h_str)
        hp = mp.mpf(h_str)

        def Ik(a, Lv, k):
            xv = a * Lv
            if abs(xv) < mp.mpf("1e-5"):
                s = mp.mpf(0); term = Lv ** (k + 1)
                for n in range(30):
                    s += term / (n + k + 1); term *= xv / (n + 1)
                return s
            if k == 0: return mp.expm1(xv) / a
            if k == 1: return (Lv * mp.exp(xv) * a - mp.expm1(xv)) / (a**2)
            return ((xv**2 - 2 * xv + 2) * mp.exp(xv) - 2) / (a**3)

        def m_mp(c_v, p_v):
            Lv = mp.log(1 + 1 / c_v); a0 = 1 - p_v; Z = Ik(a0, Lv, 0)
            em1, em2 = Ik(a0 - 1, Lv, 0) / Z, Ik(a0 - 2, Lv, 0) / Z
            es, es2, esm1 = Ik(a0, Lv, 1) / Z, Ik(a0, Lv, 2) / Z, Ik(a0 - 1, Lv, 1) / Z
            return (p_v / c_v) ** 2 * (em2 - em1**2), (p_v / c_v) * (esm1 - em1 * es), es2 - es**2

        E, F, G = m_mp(cv, pv)
        Ep_c, Fp_c, Gp_c = m_mp(cv + hc, pv); Em_c, Fm_c, Gm_c = m_mp(cv - hc, pv)
        Ep_p, Fp_p, Gp_p = m_mp(cv, pv + hp); Em_p, Fm_p, Gm_p = m_mp(cv, pv - hp)
        Epp, Fpp, Gpp = m_mp(cv + hc, pv + hp); Epm, Fpm, Gpm = m_mp(cv + hc, pv - hp)
        Emp, Fmp, Gmp = m_mp(cv - hc, pv + hp); Emm, Fmm, Gmm = m_mp(cv - hc, pv - hp)
        Eu, Ev = (Ep_c - Em_c) / (2 * hc), (Ep_p - Em_p) / (2 * hp)
        Fu, Fv = (Fp_c - Fm_c) / (2 * hc), (Fp_p - Fm_p) / (2 * hp)
        Gu, Gv = (Gp_c - Gm_c) / (2 * hc), (Gp_p - Gm_p) / (2 * hp)
        Evv = (Ep_p - 2 * E + Em_p) / (hp**2)
        Guu = (Gp_c - 2 * G + Gm_c) / (hc**2)
        Fuv = (Fpp - Fpm - Fmp + Fmm) / (4 * hc * hp)
        M1 = mp.matrix([[-mp.mpf("0.5") * Evv + Fuv - mp.mpf("0.5") * Guu, mp.mpf("0.5") * Eu, Fu - mp.mpf("0.5") * Ev],
                        [Fv - mp.mpf("0.5") * Gu, E, F], [mp.mpf("0.5") * Gv, F, G]])
        M2 = mp.matrix([[0, mp.mpf("0.5") * Ev, mp.mpf("0.5") * Gu],
                        [mp.mpf("0.5") * Ev, E, F], [mp.mpf("0.5") * Gu, F, G]])
        return 2 * (mp.det(M1) - mp.det(M2)) / ((E * G - F**2) ** 2)

    R_neg_p = ricci_mp(10.0, -0.5, dps=50, h_str="1e-10")
    assert abs(float(R_neg_p) - 2.62180) < 1e-5
    R_p07_10 = ricci_mp(10.0, 0.7, dps=50, h_str="1e-10")
    R_p07_1e7 = ricci_mp(1e7, 0.7, dps=50, h_str="1e-10")
    assert abs(float(R_p07_10) - (-0.960)) < 1e-3
    assert abs(float(R_p07_1e7) - (-6.857)) < 1e-3
    mp.mp.dps = 120
    R_L40 = ricci_mp(float(mp.expm1(40)), 1.0, dps=120, h_str="1e-22")
    R_L40_rat = float(expected_rat.subs(L_s, 40).evalf(20))
    assert abs(float(R_L40) - R_L40_rat) < 1e-10

    print("All Section 2 and Section 3 symbolic theorems and high-precision checks verified identically.")


if __name__ == "__main__":
    main()
