import sympy as sp
import sys
sys.path.insert(0, r"D:\Desktop\AI数学研究_Agent交接包\01_斜五角星映射_Weinreich\d-codex-2026-11-11-ban-5\work")
from explore_c2k import extract_c2k_symbolic_z, U, V, W, z

u, v, m, t = sp.symbols("u v m t")

def inspect_t0125_all_z():
    print("=" * 76)
    print("PART A: T_{0,1,2,5} FACTORS, VERTEX EVALUATIONS, AND R_9 OVER Q[z,U,V,W]")
    fz, _, _, _ = extract_c2k_symbolic_z(0, 1, 2, 5)
    all_facs = []
    for idx, fi in enumerate(fz):
        c, fl = sp.factor_list(fi)
        print(f"  F_{idx}: const={c}, factors={fl}")
        for fac, _ in fl:
            if sp.Poly(fac, U, V, W).total_degree() >= 1 and fac not in all_facs:
                all_facs.append(fac)

    print("\nEvaluations & coefficients of all factors of T_{0,1,2,5}:")
    for fac in all_facs:
        p_uvw = sp.Poly(fac, U, V, W)
        print(f"  fac (deg {p_uvw.total_degree()}): {fac}")
        for mon, coeff in p_uvw.terms():
            print(f"    mon {mon}: {sp.factor(coeff)}")
        e1 = sp.factor(fac.subs({U: 0, V: 0, W: 1}))
        e2 = sp.factor(fac.subs({U: 0, V: 1, W: 0}))
        e3 = sp.factor(fac.subs({U: 1, V: 0, W: 0}))
        print(f"    at p1: {e1} | at p2: {e2} | at p3: {e3}")

    J_z = sp.expand(sp.Matrix([[sp.diff(fi, var) for var in (U, V, W)] for fi in fz]).det())
    g01 = sp.gcd(fz[0], fz[1])
    g02 = sp.gcd(fz[0], fz[2])
    g12 = sp.gcd(fz[1], fz[2])
    rem_J = J_z
    for pg in (g01, g02, g12):
        _, pfacs = sp.factor_list(pg)
        for pf, _ in pfacs:
            if sp.Poly(pf, U, V, W).total_degree() >= 1:
                while True:
                    q, r = sp.div(rem_J, pf, U, V, W, z)
                    if r == 0:
                        rem_J = q
                    else:
                        break
    c_r, r_facs = sp.factor_list(rem_J)
    print(f"\nFactors of R_9 for T_{{0,1,2,5}} over Q[z, U, V, W]: const={c_r}, count={len(r_facs)}")
    for rf, rm in r_facs:
        print(f"  deg_UVW={sp.Poly(rf, U, V, W).total_degree()}, deg_z={sp.Poly(rf, z).total_degree()}, mult={rm}")
        if sp.Poly(rf, U, V, W).total_degree() <= 6:
            print(f"    expr = {rf}")

    # Check R_9 at k=4 (z = I) in UVW coordinates!
    r9_k4 = sp.Poly(sp.expand(rem_J.subs(z, sp.I)), U, V, W, domain="QQ_I")
    print("\nAt k=4 (z = I), R_9 factors over Q(i)[U,V,W]:")
    for f4, m4 in r9_k4.factor_list()[1]:
        print(f"  deg={f4.total_degree()}, mult={m4}: {f4.as_expr()}")

    # Check if T_{0,1,2,5} has any special behavior at k=6 (z^2 - z + 1 = 0) or k=5!
    phi6 = z**2 - z + 1
    def red6(expr):
        return sp.rem(sp.Poly(sp.expand(expr), z).as_expr(), phi6, z)
    f6 = [red6(fi) for fi in fz]
    charts = [
        ("p1=[0:0:1]", "E_1", {U: u, V: u * m, W: 1}, {U: u, V: v, W: 1}),
        ("p2=[0:1:0]", "E_2", {U: u, V: 1, W: u * m}, {U: u, V: 1, W: v}),
        ("p3=[1:0:0]", "E_3", {U: 1, V: u, W: u * m}, {U: 1, V: u, W: v}),
    ]
    print("\nChecking T_{0,1,2,5} at k=6:")
    for pname, ename, blow_sub, aff_sub in charts:
        mults = [min(sum(mon) for mon in sp.Poly(red6(fi.subs(aff_sub)), u, v).monoms()) for fi in f6]
        sub_e = [red6(fi.subs(blow_sub)) for fi in f6]
        ords_u = [min(mon[0] for mon in sp.Poly(se, u).monoms()) for se in sub_e]
        m_u = min(ords_u)
        img_p2 = [red6(sp.quo(se, u**m_u, u).subs(u, 0)) for se in sub_e]
        print(f"  {pname} / {ename}: mults={mults} (min={min(mults)}), u-ords={ords_u}, img={img_p2}")

def check_all_contracted_via_resultant():
    """
    Find ALL (z, alpha, beta) in (C^*)^3 such that F_0 - alpha*F_2 and F_1 - beta*F_2
    share a positive-degree common factor in (U, V) on W = 1!
    Wait: Even faster! Evaluate Res_U(F_0 - alpha*F_2, F_1 - beta*F_2) at 4 concrete integer values V = 2, 3, 5, 7!
    No — wait: if F_0 - alpha*F_2 and F_1 - beta*F_2 share a common factor G(U, V) with deg_U(G) >= 1,
    then for EVERY V0 in Z, G(U, V0) has deg_U >= 1 UNLESS the leading U-coefficient of G vanishes at V0
    OR one of the leading U-coefficients of (F_0 - alpha*F_2), (F_1 - beta*F_2) vanishes at V0!
    Wait: in fact, we can ALSO check when ANY curve C is contracted by checking rank of DF or checking over F_p
    using univariate slices: an irreducible curve C subset P^2 of degree d intersects a generic line L in d points;
    Wait — why did K_+ and K_- appear in T_{0,1,2,5} at k=4?! Let's see what R_9 factors into first!
    """
    pass

if __name__ == "__main__":
    inspect_t0125_all_z()
