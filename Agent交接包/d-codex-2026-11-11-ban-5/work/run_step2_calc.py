import sympy as sp
from explore_c2k import extract_c8_xyz, extract_c2k_symbolic_z, U, V, W, z, X, Y, Z

u, v, m, t = sp.symbols("u v m t")

def inspect_blowup_for_family(params):
    print("=" * 76)
    print(f"BLOWUP & PULLBACK EXACT SYMBOLIC ANALYSIS FOR T_{params} ON C_{{2k,RS}}")
    fz, _, _, _ = extract_c2k_symbolic_z(*params)
    d = sp.Poly(fz[0], U, V, W).total_degree()
    print(f"Homogeneous degree in (U,V,W): d = {d}")
    for idx, fi in enumerate(fz):
        print(f"  F_{idx} =", sp.factor(fi))

    # 1. Local multiplicities at p1=[0:0:1], p2=[0:1:0], p3=[1:0:0] for generic z (and check no drop for primitive zeta_k, k>=4)
    charts = [
        ("p1=[0:0:1]", "E_1", {U: u, V: u * m, W: 1}, {U: u, V: v, W: 1}),
        ("p2=[0:1:0]", "E_2", {U: u, V: 1, W: u * m}, {U: u, V: 1, W: v}),
        ("p3=[1:0:0]", "E_3", {U: 1, V: u, W: u * m}, {U: 1, V: u, W: v}),
    ]
    print("\n1) Multiplicities at p1, p2, p3 and images of exceptional divisors E_1, E_2, E_3:")
    for pname, ename, blow_sub, aff_sub in charts:
        mults = []
        for fi in fz:
            pl = sp.Poly(sp.expand(fi.subs(aff_sub)), u, v)
            mults.append(min(sum(mon) for mon in pl.monoms()))
        min_m = min(mults)
        print(f"  At {pname}: mult(F_0, F_1, F_2) = {mults} -> mult(f^* H) = {min_m}")

        # Image of E_i: substitute blow_sub, divide by u**min_m, set u = 0!
        sub_e = [sp.expand(fi.subs(blow_sub)) for fi in fz]
        ords_u = [min(mon[0] for mon in sp.Poly(se, u).monoms()) for se in sub_e]
        m_u = min(ords_u)
        img_p2 = [sp.factor(sp.quo(se, u**m_u, u).subs(u, 0)) for se in sub_e]
        print(f"  On {ename}: u-orders = {ords_u} (min={m_u}), image in P^2 = [{img_p2[0]} : {img_p2[1]} : {img_p2[2]}]")
        # Check if image in P^2 is a point (two zeros or constant ratios) or a curve!
        zeros = [idx for idx, expr in enumerate(img_p2) if expr == 0]
        if len(zeros) == 2:
            # Maps to one of {p1, p2, p3}! Compute induced map on target exceptional divisor!
            # Target coordinate point has non-zero index nz_idx:
            nz_idx = [i for i in range(3) if i not in zeros][0]
            i0, i1 = zeros
            # Blowup slope at target point is (F_{i1} / F_{i0})|_{u->0}!
            # Wait: check u-orders of sub_e[i0] and sub_e[i1]!
            print(f"    -> Maps to coordinate vertex (nonzero slot {nz_idx})! Target blowup ratio F_{i1}/F_{i0} at u=0:")
            o0, o1 = ords_u[i0], ords_u[i1]
            assert o0 == o1, f"Different u-orders {o0} vs {o1}!"
            num_r = sp.quo(sub_e[i1], u**o1, u).subs(u, 0)
            den_r = sp.quo(sub_e[i0], u**o0, u).subs(u, 0)
            g_r = sp.gcd(num_r, den_r, m)
            print(f"       slope(m) = ({sp.factor(sp.quo(num_r, g_r, m))}) / ({sp.factor(sp.quo(den_r, g_r, m))})")
        else:
            # Cancel common factor in m among img_p2!
            g_m = sp.gcd(sp.gcd(img_p2[0], img_p2[1]), img_p2[2])
            clean_img = [sp.factor(sp.quo(expr, g_m, m)) for expr in img_p2]
            print(f"    -> Reduced image in P^2 as function of m: [{clean_img[0]} : {clean_img[1]} : {clean_img[2]}]")

    # 2. Check strict transforms of contracted curves of f on P^2!
    print("\n2) Images of strict transforms of contracted curves in X:")
    g01 = sp.gcd(fz[0], fz[1])
    g02 = sp.gcd(fz[0], fz[2])
    g12 = sp.gcd(fz[1], fz[2])
    for cname, cgcd, target_name, zero_pair in [
        ("C_1 (to p1=[0:0:1])", g01, "E_1", (0, 1)),
        ("C_2 (to p2=[0:1:0])", g02, "E_2", (0, 2)),
        ("C_3 (to p3=[1:0:0])", g12, "E_3", (1, 2)),
    ]:
        print(f"  {cname}: equation {sp.factor(cgcd)} = 0")
        # Check vanishing orders at p1, p2, p3:
        p_mults = []
        for _, _, _, aff_sub in charts:
            pl = sp.Poly(sp.expand(cgcd.subs(aff_sub)), u, v)
            p_mults.append(min(sum(mon) for mon in pl.monoms()))
        deg_c = sp.Poly(cgcd, U, V, W).total_degree()
        print(f"    deg = {deg_c}, mults at (p1,p2,p3) = {p_mults} -> strict transform class = {deg_c}*H - {p_mults[0]}*E1 - {p_mults[1]}*E2 - {p_mults[2]}*E3")
        # Check multiplicity of cgcd in F_{zero_pair[0]} and F_{zero_pair[1]}:
        i0, i1 = zero_pair
        q0 = sp.quo(fz[i0], cgcd, U, V, W)
        q1 = sp.quo(fz[i1], cgcd, U, V, W)
        assert sp.rem(q0, cgcd, U, V, W) != 0 and sp.rem(q1, cgcd, U, V, W) != 0
        # Parametrize cgcd = 0 rationally (it has degree 1 in at least one variable!)
        for var in (U, V, W):
            if sp.Poly(cgcd, var).degree() == 1:
                B = sp.expand(sp.diff(cgcd, var))
                A = sp.expand(cgcd.subs(var, 0))
                rem = [x for x in (U, V, W) if x != var]
                psub = {var: -A.subs({rem[0]: 1, rem[1]: t}), rem[0]: B.subs({rem[0]: 1, rem[1]: t}), rem[1]: t * B.subs({rem[0]: 1, rem[1]: t})}
                assert sp.expand(cgcd.subs(psub)) == 0
                s_num = sp.expand(q1.subs(psub))
                s_den = sp.expand(q0.subs(psub))
                g_s = sp.gcd(s_num, s_den)
                s_num_c = sp.factor(sp.quo(s_num, g_s, t))
                s_den_c = sp.factor(sp.quo(s_den, g_s, t))
                print(f"    Target {target_name} slope F_{i1}/F_{i0} on strict transform: ({s_num_c}) / ({s_den_c})")
                break

    # Special check for T_{0,1,2,5} at k=4 (z = I), where C_1 splits into W=0 and a line!
    if params == (0, 1, 2, 5):
        print("\n  [Special check at k=4 (z = I) where Q_1 splits into two lines]:")
        fz_i = [sp.expand(fi.subs(z, sp.I)) for fi in fz]
        g01_i = sp.Poly(sp.gcd(fz_i[0], fz_i[1]), U, V, W, domain="QQ_I")
        print("    At z=I, gcd(F_0, F_1) factors:", g01_i.factor_list())
        for lfac, _ in g01_i.factor_list()[1]:
            lexpr = lfac.as_expr()
            q0 = sp.quo(fz_i[0], lexpr, U, V, W)
            q1 = sp.quo(fz_i[1], lexpr, U, V, W)
            if lexpr == W:
                psub = {U: 1, V: t, W: 0}
            else:
                sol_u = sp.solve(lexpr, U)[0]
                psub = {U: sol_u.subs({V: t, W: 1}), V: t, W: 1}
            sn = sp.Poly(sp.expand(q1.subs(psub)), t, domain="QQ_I")
            sd = sp.Poly(sp.expand(q0.subs(psub)), t, domain="QQ_I")
            gs = sp.gcd(sn, sd)
            print(f"    Line {lexpr}=0 -> slope F_1/F_0 on E_1 = ({sn.quo(gs).as_expr()}) / ({sd.quo(gs).as_expr()})")

if __name__ == "__main__":
    inspect_blowup_for_family((0, 1, 2, 4))
    inspect_blowup_for_family((0, 1, 2, 5))
