import json
import sympy as sp
from explore_c2k import extract_c8_xyz, extract_c2k_symbolic_z, poly_quo_list, X, Y, Z, U, V, W, z

t, w = sp.symbols("t w")

def colength_2d_lex(polys, x_sym, y_sym, dom="QQ"):
    gb = sp.groebner(polys, x_sym, y_sym, order="lex", domain=dom)
    if len(gb) == 1 and gb[0] == 1:
        return 0
    lms = [sp.Poly(g, x_sym, y_sym, domain=dom).LM(order="lex") for g in gb]
    mx = min(m[0] for m in lms if m[1] == 0)
    my = min(m[1] for m in lms if m[0] == 0)
    cnt = 0
    for ix in range(mx):
        for iy in range(my):
            if not any(ix >= a and iy >= b for a, b in lms):
                cnt += 1
    return cnt

def analyze_c8_map_exact(params):
    f, vp1, vp2, P = extract_c8_xyz(*params)
    d = sp.Poly(f[0], X, Y, Z).total_degree()
    assert sp.gcd(sp.gcd(f[0], f[1]), f[2]) == 1

    H1 = sp.expand(5 * f[0] - 3 * f[1])
    H2 = sp.expand(7 * f[0] - 3 * f[2])
    assert sp.gcd(H1, H2) == 1

    h1_z1 = sp.expand(H1.subs(Z, 1))
    h2_z1 = sp.expand(H2.subs(Z, 1))
    f2_z1 = sp.expand(f[2].subs(Z, 1))
    if params == (0, 1, 2, 5):
        assert sp.expand(f[0].subs(Z, 0)) == 0 and sp.expand(f[1].subs(Z, 0)) == 0
    else:
        assert sp.expand(f[2].subs(Z, 0)) == 0

    gb_sat = sp.groebner([h1_z1, h2_z1, 1 - w * f2_z1], w, X, Y, order="lex", domain="QQ")
    fib_polys = [g for g in gb_sat if w not in g.free_symbols]
    deg_top = colength_2d_lex(fib_polys, X, Y, dom="QQ")
    aff_colen = colength_2d_lex([h1_z1, h2_z1], X, Y, dom="QQ")

    indet_orbits = []
    f_z0 = [sp.expand(fi.subs(Z, 0)) for fi in f]
    g_z0 = sp.gcd(sp.gcd(f_z0[0], f_z0[1]), f_z0[2])
    _, z0_facs = sp.factor_list(g_z0)
    for fac, _ in z0_facs:
        deg_orb = sp.Poly(fac, X, Y).total_degree()
        fac_x1 = sp.expand(fac.subs(X, 1))
        h1_x1 = sp.expand(H1.subs(X, 1))
        h2_x1 = sp.expand(H2.subs(X, 1))
        c_k1 = colength_2d_lex([h1_x1, h2_x1, Z**7, fac_x1**7], Y, Z, dom="QQ")
        c_k2 = colength_2d_lex([h1_x1, h2_x1, Z**8, fac_x1**8], Y, Z, dom="QQ")
        assert c_k1 == c_k2 and c_k1 % deg_orb == 0
        indet_orbits.append({
            "chart": "Z=0",
            "defining_equations_Q": ["Z = 0", f"{fac} = 0"],
            "orbit_size": deg_orb,
            "multiplicity_per_point": c_k1 // deg_orb,
            "orbit_multiplicity_sum": c_k1,
        })

    f_aff = [sp.expand(fi.subs(Z, 1)) for fi in f]
    gb_ind = sp.groebner(f_aff, X, Y, order="lex", domain="QQ")
    y_poly = gb_ind[-1]
    _, y_facs = sp.factor_list(y_poly)
    for yfac, _ in y_facs:
        gb_sub = sp.groebner(f_aff + [yfac], X, Y, order="lex", domain="QQ")
        rad_gens = list(gb_sub)
        deg_y = sp.Poly(yfac, Y).degree()
        tot_pts_y = colength_2d_lex(rad_gens, X, Y, dom="QQ")
        if deg_y == 1:
            y_val = sp.solve(yfac, Y)[0]
            g_x = sp.gcd(sp.gcd(f_aff[0].subs(Y, y_val), f_aff[1].subs(Y, y_val)), f_aff[2].subs(Y, y_val))
            _, x_facs = sp.factor_list(g_x)
            for xfac, _ in x_facs:
                deg_orb = sp.Poly(xfac, X).degree()
                c1 = colength_2d_lex([h1_z1, h2_z1, xfac**7, yfac**7], X, Y, dom="QQ")
                c2 = colength_2d_lex([h1_z1, h2_z1, xfac**8, yfac**8], X, Y, dom="QQ")
                assert c1 == c2 and c1 % deg_orb == 0
                indet_orbits.append({
                    "chart": "Z=1",
                    "defining_equations_Q": [f"{xfac} = 0", f"{yfac} = 0", "Z = 1"],
                    "orbit_size": deg_orb,
                    "multiplicity_per_point": c1 // deg_orb,
                    "orbit_multiplicity_sum": c1,
                })
        else:
            # Note: gb_ind had Y^2*... so gb_sub = groebner(f_aff + [yfac]) is already zero-dimensional!
            # Wait: check radical of gb_sub! Take last two generators where first is linear in X!
            x_lin = [g for g in gb_sub if sp.Poly(g, X).degree() == 1]
            assert len(x_lin) >= 1, f"No linear X relation for {yfac}: {gb_sub}"
            x_rel = sp.primitive(x_lin[-1])[1]
            c1 = colength_2d_lex([h1_z1, h2_z1, x_rel**5, yfac**5], X, Y, dom="QQ")
            c2 = colength_2d_lex([h1_z1, h2_z1, x_rel**6, yfac**6], X, Y, dom="QQ")
            assert c1 == c2 and c1 % deg_y == 0
            indet_orbits.append({
                "chart": "Z=1",
                "defining_equations_Q": [f"{x_rel} = 0", f"{yfac} = 0", "Z = 1"],
                "orbit_size": deg_y,
                "multiplicity_per_point": c1 // deg_y,
                "orbit_multiplicity_sum": c1,
            })

    total_pts = sum(o["orbit_size"] for o in indet_orbits)
    total_ind_mult = sum(o["orbit_multiplicity_sum"] for o in indet_orbits)
    assert total_ind_mult + deg_top == d**2, f"Bezout mismatch: {total_ind_mult} + {deg_top} != {d**2}"

    J = sp.expand(sp.Matrix([[sp.diff(fi, v) for v in (X, Y, Z)] for fi in f]).det())
    c_j, j_facs = sp.factor_list(J)
    jacobian_factors = []
    contracted_curves = []
    for fac, mult in j_facs:
        deg_f = sp.Poly(fac, X, Y, Z).total_degree()
        jacobian_factors.append({"degree": deg_f, "multiplicity": mult, "polynomial_Q": str(fac)})
        if deg_f <= 4:
            sub_facs = sp.Poly(fac, X, Y, Z, domain="QQ_I").factor_list()[1]
            sub_exprs = [sf.as_expr() for sf, _ in sub_facs]
        else:
            sub_exprs = [fac]
        for sfac in sub_exprs:
            ds = sp.Poly(sfac, X, Y, Z, domain="QQ_I").total_degree()
            is_contr = False
            img_pt = None
            if sfac == Z:
                is_contr = True
                img_pt = "[0 : 0 : 1]"
            elif ds == 1:
                sol_x = sp.solve(sfac, X)[0]
                vals = [sp.expand(fi.subs({X: sol_x, Y: t, Z: 1})) for fi in f]
                g_v = sp.gcd(sp.gcd(vals[0], vals[1]), vals[2])
                simp = [sp.simplify(v / g_v) for v in vals]
                if all(t not in s.free_symbols for s in simp):
                    is_contr = True
                    for nz in simp:
                        if nz != 0:
                            simp = [sp.simplify(s / nz) for s in simp]
                            break
                    img_pt = f"[{simp[0]} : {simp[1]} : {simp[2]}]"
            elif ds == 2 and sp.Poly(sfac, Z).degree() == 1:
                sol_z = sp.solve(sfac, Z)[0]
                vals = [sp.expand(fi.subs({Z: sol_z, X: 1, Y: t})) for fi in f]
                if vals[2] == 0:
                    p0 = sp.Poly(vals[0], t, domain="QQ_I")
                    p1 = sp.Poly(vals[1], t, domain="QQ_I")
                    q_rat, r_rat = p1.div(p0)
                    if r_rat.is_zero and q_rat.degree() == 0:
                        is_contr = True
                        img_pt = f"[1 : {q_rat.as_expr()} : 0]"
            if is_contr:
                contracted_curves.append({
                    "degree": ds,
                    "equation": f"{sfac} = 0",
                    "image_point": img_pt,
                })

    return {
        "parameters": list(params),
        "z_symmetry_class_distinct_from_baseline": params != (0, 2, 1, 4),
        "algebraic_degree": d,
        "generic_topological_degree": deg_top,
        "homogeneous_polynomials_XYZ": [str(fi) for fi in f],
        "homogeneous_polynomials_XYZ_factored_Q": [str(sp.factor(fi)) for fi in f],
        "jacobian_lead_const": str(c_j),
        "jacobian_Q_factors": jacobian_factors,
        "contracted_curves_over_C": contracted_curves,
        "indeterminacy_point_count": total_pts,
        "indeterminacy_multiplicity_sum": total_ind_mult,
        "bezout_identity_check": f"{total_ind_mult} + {deg_top} = {d**2}",
        "indeterminacy_orbits_Q": indet_orbits,
    }

def analyze_c2k_family_exact():
    out = {}
    for params in [(0, 1, 2, 4), (0, 1, 2, 5)]:
        fz, vp1, vp2, D = extract_c2k_symbolic_z(*params)
        d = sp.Poly(fz[0], U, V, W).total_degree()
        facs_str = [str(sp.factor(fi)) for fi in fz]
        J_z = sp.expand(sp.Matrix([[sp.diff(fi, var) for var in (U, V, W)] for fi in fz]).det())
        # Pairwise GCDs of (F_0, F_1), (F_0, F_2), (F_1, F_2) give the exact curves mapped to [0:0:1], [0:1:0], [1:0:0]!
        g01 = sp.gcd(fz[0], fz[1])
        g02 = sp.gcd(fz[0], fz[2])
        g12 = sp.gcd(fz[1], fz[2])
        contr_z = []
        rem_J = J_z
        known_factors = []
        for pair_g, target_pt in [(g01, "[0 : 0 : 1]"), (g02, "[0 : 1 : 0]"), (g12, "[1 : 0 : 0]")]:
            _, pfacs = sp.factor_list(pair_g)
            for pf, _ in pfacs:
                deg_u = sp.Poly(pf, U, V, W).total_degree()
                if deg_u >= 1:
                    # divide out from rem_J as many times as possible
                    m_cnt = 0
                    while True:
                        q_try, r_try = sp.div(rem_J, pf, U, V, W, z)
                        if r_try == 0:
                            rem_J = q_try
                            m_cnt += 1
                        else:
                            break
                    known_factors.append({"degree_UVW": deg_u, "multiplicity_in_detDF": m_cnt, "factor": str(pf)})
                    contr_z.append({"degree": deg_u, "equation": f"{pf} = 0", "image_point_UVW": target_pt})

        rem_deg_uvw = sp.Poly(rem_J, U, V, W).total_degree()
        # Factor remaining Jacobian at z = 2 (or check over Q(z) if small degree):
        rem_at_z2 = [ str(fac) + f"^{m}" for fac, m in sp.factor_list(rem_J.subs(z, 2))[1] ]

        out[str(params)] = {
            "parameters": list(params),
            "valid_k_range": "all k >= 4 (also k=3 on R_zeta-normalized hexagons for (0,1,2,4))",
            "eigen_coordinates_definition": "R_zeta([U:V:W]) = [zeta*U : zeta^(-1)*V : W], v_{2j+1}=[zeta^j:zeta^(-j):1], v_{2j+2}=[zeta^j*U:zeta^(-j)*V:W]",
            "algebraic_degree_UVW": d,
            "homogeneous_polynomials_UVW_factored": facs_str,
            "jacobian_contracted_factors_QzUVW": known_factors,
            "jacobian_residual_degree_UVW": rem_deg_uvw,
            "jacobian_residual_z2_specialization_factors": rem_at_z2,
            "contracted_curves_UVW": contr_z,
        }
    return out

if __name__ == "__main__":
    print("Running Step 1 exact symbolic extraction...")
    res_0214 = analyze_c8_map_exact((0, 2, 1, 4))
    print("  Done C_{8,RS} baseline (0,2,1,4): Ind pts =", res_0214["indeterminacy_point_count"], "deg_top =", res_0214["generic_topological_degree"])
    res_0124 = analyze_c8_map_exact((0, 1, 2, 4))
    print("  Done C_{8,RS} (0,1,2,4): Ind pts =", res_0124["indeterminacy_point_count"], "deg_top =", res_0124["generic_topological_degree"])
    res_0125 = analyze_c8_map_exact((0, 1, 2, 5))
    print("  Done C_{8,RS} (0,1,2,5): Ind pts =", res_0125["indeterminacy_point_count"], "deg_top =", res_0125["generic_topological_degree"])
    c2k_res = analyze_c2k_family_exact()
    print("  Done uniform C_{2k,RS} symbolic family!")

    payload = {
        "C8_RS_maps": {
            "T_0_2_1_4_baseline": res_0214,
            "T_0_1_2_4": res_0124,
            "T_0_1_2_5": res_0125,
        },
        "C2k_RS_uniform_family": c2k_res,
    }
    with open(r"work\step1_maps.json", "w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2, ensure_ascii=False)
    print("Saved work\\step1_maps.json successfully!")
