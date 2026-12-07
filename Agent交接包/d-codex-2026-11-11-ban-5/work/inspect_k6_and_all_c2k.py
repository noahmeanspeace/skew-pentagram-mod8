import sympy as sp
import sys
sys.path.insert(0, r"D:\Desktop\AI数学研究_Agent交接包\01_斜五角星映射_Weinreich\d-codex-2026-11-11-ban-5\work")
from explore_c2k import extract_c2k_symbolic_z, U, V, W, z

u, v, m, t = sp.symbols("u v m t")

def check_t0124_k6_and_general():
    print("=" * 76)
    print("PART 1: EXACT ANALYSIS OF T_{0,1,2,4} AT k=6 AND ALL k >= 3")
    fz, _, _, _ = extract_c2k_symbolic_z(0, 1, 2, 4)
    # 1. Check all z-factors of coefficients and vertex evaluations of factors of F_0, F_1, F_2
    print("Factors of F_0, F_1, F_2 over Q[z, U, V, W]:")
    all_facs = []
    for idx, fi in enumerate(fz):
        c, fl = sp.factor_list(fi)
        print(f"  F_{idx}: const={c}, factors={fl}")
        for fac, _ in fl:
            if sp.Poly(fac, U, V, W).total_degree() >= 1 and fac not in all_facs:
                all_facs.append(fac)

    print("\nEvaluations of factors at p1=[0:0:1], p2=[0:1:0], p3=[1:0:0]:")
    for fac in all_facs:
        e1 = sp.factor(fac.subs({U: 0, V: 0, W: 1}))
        e2 = sp.factor(fac.subs({U: 0, V: 1, W: 0}))
        e3 = sp.factor(fac.subs({U: 1, V: 0, W: 0}))
        print(f"  fac = {fac}")
        print(f"    at p1: {e1} | at p2: {e2} | at p3: {e3}")

    # 2. Specialize to k = 6 via QuotientRing / Poly reduction mod (z^2 - z + 1)!
    phi6 = z**2 - z + 1
    def red6(expr):
        # Reduce polynomial in z modulo z^2 - z + 1
        p = sp.Poly(sp.expand(expr), z)
        return sp.rem(p.as_expr(), phi6, z)

    f6 = [red6(fi) for fi in fz]
    print("\n--- Specialization at k = 6 (z^2 - z + 1 = 0, so z^3 = -1) ---")
    for idx, fi in enumerate(f6):
        print(f"  F_{idx}(k=6) =", fi)

    # Check multiplicities at p1, p2, p3 at k=6:
    charts = [
        ("p1=[0:0:1]", "E_1", {U: u, V: u * m, W: 1}, {U: u, V: v, W: 1}),
        ("p2=[0:1:0]", "E_2", {U: u, V: 1, W: u * m}, {U: u, V: 1, W: v}),
        ("p3=[1:0:0]", "E_3", {U: 1, V: u, W: u * m}, {U: 1, V: u, W: v}),
    ]
    for pname, ename, blow_sub, aff_sub in charts:
        mults = []
        for fi in f6:
            pl = sp.Poly(red6(fi.subs(aff_sub)), u, v)
            mults.append(min(sum(mon) for mon in pl.monoms()))
        print(f"  At {pname} (k=6): mult(F_0,F_1,F_2) = {mults} -> min = {min(mults)}")
        sub_e = [red6(fi.subs(blow_sub)) for fi in f6]
        ords_u = [min(mon[0] for mon in sp.Poly(se, u).monoms()) for se in sub_e]
        m_u = min(ords_u)
        img_p2 = [red6(sp.quo(se, u**m_u, u).subs(u, 0)) for se in sub_e]
        print(f"  On {ename} (k=6): u-orders = {ords_u} (min={m_u}), image in P^2 = {img_p2}")
        # Also compute target blowup local coordinate u' and m' along E_i!
        if ename == "E_1":
            # target p1=[0:0:1], local coords u' = U'/W' = F_0/F_2, m' = V'/U' = F_1/F_0
            # Wait: what is vanishing order of u' = F_0/F_2 vs v' = F_1/F_2?
            # Recall on target X near E_1: chart 1 has u1' = U'/W', m1' = V'/U' (where E_1 is u1'=0),
            # chart 2 has v1' = V'/W', n1' = U'/V' (where E_1 is v1'=0).
            # At generic m on E_1, m1' = lim_{u->0} F_1/F_0:
            n0 = red6(sp.quo(sub_e[0], u**ords_u[0], u).subs(u, 0))
            n1 = red6(sp.quo(sub_e[1], u**ords_u[1], u).subs(u, 0))
            n2 = red6(sp.quo(sub_e[2], u**ords_u[2], u).subs(u, 0))
            print(f"    E_1 -> E_1: ord_u(F_0/F_2) = {ords_u[0] - ords_u[2]}, ratio F_1/F_0 at u=0: ({n1}) / ({n0})")
            # Simplify ratio over Q(z6):
            K6 = sp.QQ.algebraic_field(sp.Rational(1, 2) + sp.I * sp.sqrt(3) / 2)
            z6_val = sp.Rational(1, 2) + sp.I * sp.sqrt(3) / 2
            p_n1 = sp.Poly(n1.subs(z, z6_val), m, domain=K6)
            p_n0 = sp.Poly(n0.subs(z, z6_val), m, domain=K6)
            g10 = sp.gcd(p_n1, p_n0)
            print(f"    Reduced slope map m -> m' on E_1 at k=6: ({p_n1.quo(g10).as_expr()}) / ({p_n0.quo(g10).as_expr()})")
        elif ename == "E_2":
            # target p2=[0:1:0], E_2 eq u2' = U'/V' = F_0/F_1 or w2' = W'/V' = F_2/F_1, slope m2' = W'/U' = F_2/F_0
            n0 = red6(sp.quo(sub_e[0], u**ords_u[0], u).subs(u, 0))
            n2 = red6(sp.quo(sub_e[2], u**ords_u[2], u).subs(u, 0))
            K6 = sp.QQ.algebraic_field(sp.Rational(1, 2) + sp.I * sp.sqrt(3) / 2)
            z6_val = sp.Rational(1, 2) + sp.I * sp.sqrt(3) / 2
            p_n2 = sp.Poly(n2.subs(z, z6_val), m, domain=K6)
            p_n0 = sp.Poly(n0.subs(z, z6_val), m, domain=K6)
            g20 = sp.gcd(p_n2, p_n0)
            print(f"    E_2 -> E_2: ord_u(F_0/F_1) = {ords_u[0] - ords_u[1]}, reduced slope map m -> W'/U': ({p_n2.quo(g20).as_expr()}) / ({p_n0.quo(g20).as_expr()})")

    # Check strict transform of C_1 (L_1 = U - V = 0) at k=6!
    print("\n  Checking strict transform of L_1 = U - V = 0 at k=6:")
    # On chart (u, m) -> U = u, V = u*m, W = 1, L_1 = u*(1 - m), so strict transform C_1_hat is m = 1 (u arbitrary)!
    # Substitute m = 1 into sub_e (where U = u, V = u, W = 1):
    c1_hat_sub = [red6(fi.subs({U: u, V: u, W: 1})) for fi in f6]
    print("    On C_1_hat (U=u, V=u, W=1):", c1_hat_sub)
    # Wait: along m - 1 = 0 (let m = 1 + s, U = u, V = u*(1+s), W = 1), compute vanishing order in s of u' = F_0/F_2 and image as s -> 0!
    s = sp.symbols("s")
    c1_s = [red6(fi.subs({U: u, V: u * (1 + s), W: 1})) for fi in f6]
    ords_s = [min(mon[0] for mon in sp.Poly(se, s).monoms()) for se in c1_s]
    print(f"    Along C_1_hat (s = m - 1 -> 0): s-orders of (F_0,F_1,F_2) = {ords_s}")
    lim_s0_0 = red6(sp.quo(c1_s[0], s**ords_s[0], s).subs(s, 0))
    lim_s0_1 = red6(sp.quo(c1_s[1], s**ords_s[1], s).subs(s, 0))
    print(f"    Image of C_1_hat on E_1 (slope V'/U' = (F_1/s)/(F_0/s) as s->0, parameterized by u): ({sp.factor(lim_s0_1)}) / ({sp.factor(lim_s0_0)})")
    # Also check Q_2 at k=6: Q_2 = -z^2*U - z*V = -z*(z*U + V). On V = -z*U (i.e. [1 : -z : t]), check F_0, F_1, F_2!
    q2_line = [red6(fi.subs({U: 1, V: -z, W: t})) for fi in f6]
    print("    On factor z*U + V = 0 of Q_2 at k=6 ([1 : -z : t]): F =", q2_line)

def check_all_contracted_curves_over_Qz():
    print("\n" + "=" * 76)
    print("PART 2: COMPLETE CLASSIFICATION OF CONTRACTED CURVES FOR T_{0,1,2,4} AND T_{0,1,2,5} FOR ALL k")
    for params in [(0, 1, 2, 4), (0, 1, 2, 5)]:
        print(f"\n=== Map T_{params} ===")
        fz, _, _, _ = extract_c2k_symbolic_z(*params)
        J_z = sp.expand(sp.Matrix([[sp.diff(fi, var) for var in (U, V, W)] for fi in fz]).det())
        # Divide out gcd(F_0,F_1), gcd(F_0,F_2), gcd(F_1,F_2)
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
        print("  Degree of residual Jacobian R_9 in (U,V,W):", sp.Poly(rem_J, U, V, W).total_degree())
        # Factor rem_J over Q[z, U, V, W]!
        c_r, r_facs = sp.factor_list(rem_J)
        print(f"  Factors of R_9 over Q[z, U, V, W]: const={c_r}, count={len(r_facs)}")
        for rf, rm in r_facs:
            print(f"    deg_UVW={sp.Poly(rf, U, V, W).total_degree()}, deg_z={sp.Poly(rf, z).total_degree()}, mult={rm}: {rf}")

        # WAIT: Can R_9 become reducible or have a contracted component at SPECIFIC roots of unity z = zeta_k?!
        # Let's test over F_p (or exact cyclotomic fields) for k = 3..24 whether ANY component of det(DF)
        # other than V(g01), V(g02), V(g12) is contracted!!
        # How to test if an irreducible curve C subset P^2 is contracted by f?
        # Pick 2 or 3 points on C (e.g. intersect C with generic lines) or test modulo prime p equiv 1 mod k (with p large)!
        p = 60481  # 60480 = 2^6 * 3^3 * 5 * 7; wait let's pick p equiv 1 mod lcm(1..24) = 27720!
        p = 27720 + 1
        while not sp.isprime(p):
            p += 27720
        g_prim = sp.primitive_root(p)
        print(f"  Testing all k = 3..24 over F_{p} (where primitive k-th roots exist for all k<=12,14,15,18,20,21,22,24):")
        for k in range(3, 25):
            if (p - 1) % k != 0:
                continue
            zk = pow(g_prim, (p - 1) // k, p)
            f_mod = [sp.Poly(sp.expand(fi.subs(z, zk)), U, V, W, modulus=p) for fi in fz]
            gall = sp.gcd(sp.gcd(f_mod[0], f_mod[1]), f_mod[2])
            if gall.total_degree() > 0:
                print(f"    k={k:2d}: DEGENERATE gcd deg = {gall.total_degree()}")
                continue
            rem_mod = sp.Poly(sp.expand(rem_J.subs(z, zk)), U, V, W, modulus=p)
            _, mfacs = rem_mod.factor_list()
            extra_contr = []
            for mf, mm in mfacs:
                if mf.total_degree() == 0:
                    continue
                # Find up to 3 points on mf(U, V, 1) = 0 in F_p^2 (or F_{p^2}) by scanning V = 1, 2, ...
                imgs = set()
                for v_try in range(1, 200):
                    uni = sp.Poly(mf.as_expr().subs({V: v_try, W: 1}), U, modulus=p)
                    if uni.degree() <= 0:
                        continue
                    # find roots in F_p of uni if any
                    _, ufacs = uni.factor_list()
                    for uf, _ in ufacs:
                        if uf.degree() == 1:
                            u_root = (-int(uf.nth(0)) * pow(int(uf.nth(1)), p - 2, p)) % p
                            vals = [int(fm.as_expr().subs({U: u_root, V: v_try, W: 1})) % p for fm in f_mod]
                            if any(vals):
                                # normalize projectively
                                for nz in vals:
                                    if nz != 0:
                                        inv_nz = pow(nz, p - 2, p)
                                        vals = tuple((v_c * inv_nz) % p for v_c in vals)
                                        break
                                imgs.add(vals)
                    if len(imgs) >= 2:
                        break
                if len(imgs) <= 1:
                    extra_contr.append((mf.total_degree(), len(imgs), mf.as_expr()))
            if extra_contr:
                print(f"    k={k:2d}: EXTRA CONTRACTED OR UNRESOLVED FACTORS OF R_9: {[(d_c, l_c) for d_c, l_c, _ in extra_contr]}")
            else:
                print(f"    k={k:2d}: R_9 factors degs {[mf.total_degree() for mf, _ in mfacs]} -> NONE contracted!")

if __name__ == "__main__":
    check_t0124_k6_and_general()
    check_all_contracted_curves_over_Qz()
