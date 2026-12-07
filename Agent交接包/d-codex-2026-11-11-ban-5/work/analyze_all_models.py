import sympy as sp

X, Y, Z, t = sp.symbols("X Y Z t")
U, V, W, z = sp.symbols("U V W z")
u, v = sp.symbols("u v")

from explore_c2k import extract_c8_xyz, extract_c2k_symbolic_z, poly_quo_list

def analyze_t0125_c8():
    print("=" * 72)
    print("ANALYZING T_{0,1,2,5} ON C_{8,RS}")
    f, vp1, vp2, P = extract_c8_xyz(0, 1, 2, 5)
    for i, fi in enumerate(f):
        print(f"f_{i} =", sp.factor(fi))

    # Convert to eigen-coordinates X = (U+V)/2, Y = (U-V)/(2*I), Z = W
    # Equivalently U = X + I*Y, V = X - I*Y, W = Z -> X = (U+V)/2, Y = -I*(U-V)/2
    fz, _, _, _ = extract_c2k_symbolic_z(0, 1, 2, 5)
    f_uvw = [sp.expand(e.subs(z, sp.I)) for e in fz]
    g = sp.gcd(sp.gcd(f_uvw[0], f_uvw[1]), f_uvw[2])
    f_uvw = poly_quo_list(f_uvw, g, (U, V, W))
    print("\nIn eigen-coordinates [U:V:W] (where p1=[0:0:1], p2=[0:1:0], p3=[1:0:0]):")
    for i, fi in enumerate(f_uvw):
        print(f"F_{i} =", sp.factor(fi, extension=[sp.I]))

    J_uvw = sp.expand(sp.Matrix([[sp.diff(fi, var) for var in (U, V, W)] for fi in f_uvw]).det())
    print("\ndet(DF_uvw) factored over Q(i):")
    # Factor first over Q(i) by factoring over Q if possible? Wait: F_i has I in coefficients!
    # Notice we already factored det(Df) in [X:Y:Z]! Let's check which curves in det(Df) are contracted:
    J_xyz = sp.expand(sp.Matrix([[sp.diff(fi, var) for var in (X, Y, Z)] for fi in f]).det())
    _, flist = sp.factor_list(J_xyz)
    print("\nChecking all irreducible components of det(Df) in [X:Y:Z]:")
    for fac, mult in flist:
        d = sp.Poly(fac, X, Y, Z).total_degree()
        if d == 3:
            # Find two points on cubic: at Y=0, Z=1: X^3 - 4*X^2 - X = X*(X^2 - 4*X - 1)
            # Check X=0,Y=0,Z=1 (indet), try Z=1, X=1 -> 1 - Y - 4 + Y^2 - 2Y - 1 - Y^3 - 4Y^2 + Y = -Y^3 - 3Y^2 - 2Y - 4
            # Better: plug Z=0 -> X^3 - X^2*Y + X*Y^2 - Y^3 = (X-Y)(X^2+Y^2). At [1:1:0], check f:
            print("  deg 3 at [1:1:0]:", [fi.subs({X:1, Y:1, Z:0}) for fi in f])
            # Try Y = X on deg 3: Z*( -4X^2 - 2X^2 - 4X^2 ) = -10*X^2*Z -> Z=0 or X=0!
            # Wait! On Y = -X: X^3 + X^3 - 4X^2 Z + X^3 + 2X^2 Z - X Z^2 + X^3 - 4X^2 Z - X Z^2 = 4X^3 - 6X^2 Z - 2X Z^2 = 2X(2X^2 - 3XZ - Z^2) = 2X(2X+Z)(X-Z)!
            # Let's check points [1:-1:2] (where 2X+Z=0 -> 2-2=0? Wait: X=1,Y=-1,Z=-2 -> 2X+Z=0) and [1:-1:1] (where X-Z=0)!
            for pt in [(1, -1, 1), (1, -1, -2)]:
                val_c = fac.subs({X:pt[0], Y:pt[1], Z:pt[2]})
                val_f = [fi.subs({X:pt[0], Y:pt[1], Z:pt[2]}) for fi in f]
                print(f"  deg 3 at {pt}: fac={val_c}, f={val_f}")
        elif d == 6:
            # Plug Y=0, Z=1 -> X^6 - 2X^4 + X^2 = X^2(X-1)^2(X+1)^2; plug X=2, Z=1 or Y=X:
            # On Y=X: 16 X^6 - 4 X^4 Z^2 + 4 X^2 Z^4? Let's test Y=2*X, Z=1:
            print("  deg 6 factored over Q(i)? Let's check univariate slices:")
            s1 = sp.factor(fac.subs({Y: 2, Z: 1}), extension=[sp.I])
            print("    at Y=2, Z=1:", s1)
            # Notice deg 6 in U,V,W! Convert fac to U,V,W:
            fac_uvw = sp.expand(fac.subs({X: (U+V)/2, Y: -sp.I*(U-V)/2, Z: W}))
            print("    deg 6 in U,V,W:", sp.factor(fac_uvw, extension=[sp.I]))

    # Now test blowup of P^2 at p1=[0:0:1], p2=[0:1:0], p3=[1:0:0] in [U:V:W] coordinates!
    print("\n--- Testing Blowup of P^2 at p1=[0:0:1], p2=[0:1:0], p3=[1:0:0] for T_{0,1,2,5} ---")
    # Multiplicities of F_0, F_1, F_2 at p1=[0:0:1], p2=[0:1:0], p3=[1:0:0]:
    for name, subs_aff, vars_aff in [
        ("p1=[0:0:1]", {U: u, V: v, W: 1}, (u, v)),
        ("p2=[0:1:0]", {U: u, V: 1, W: v}, (u, v)),
        ("p3=[1:0:0]", {U: 1, V: u, W: v}, (u, v)),
    ]:
        mults = []
        for fi in f_uvw:
            poly_loc = sp.Poly(sp.expand(fi.subs(subs_aff)), *vars_aff)
            min_d = min(sum(mon) for mon in poly_loc.monoms())
            mults.append(min_d)
        print(f"  Multiplicities of (F_0, F_1, F_2) at {name}: {mults} -> min = {min(mults)}")

    # Check images of E_1, E_2, E_3 and strict transforms of contracted curves!
    # 1) E_1: chart (u, m) -> U = u, V = u*m, W = 1 as u -> 0
    m = sp.symbols("m")
    e1_sub = [sp.expand(fi.subs({U: u, V: u*m, W: 1})) for fi in f_uvw]
    ords_e1 = [sp.Poly(e, u).monoms()[-1][0] for e in e1_sub] # lowest power of u
    min_ord_e1 = min(ords_e1)
    e1_lim = [sp.simplify(sp.expand(e / u**min_ord_e1).subs(u, 0)) for e in e1_sub]
    print(f"  Image of E_1 (ords={ords_e1}): {e1_lim}")

    # 2) E_2: chart (u, m) -> U = u, V = 1, W = u*m as u -> 0
    e2_sub = [sp.expand(fi.subs({U: u, V: 1, W: u*m})) for fi in f_uvw]
    ords_e2 = [min(mon[0] for mon in sp.Poly(e, u).monoms()) for e in e2_sub]
    min_ord_e2 = min(ords_e2)
    e2_lim = [sp.simplify(sp.expand(e / u**min_ord_e2).subs(u, 0)) for e in e2_sub]
    print(f"  Image of E_2 (ords={ords_e2}): {e2_lim}")

    # 3) E_3: chart (u, m) -> U = 1, V = u, W = u*m as u -> 0
    e3_sub = [sp.expand(fi.subs({U: 1, V: u, W: u*m})) for fi in f_uvw]
    ords_e3 = [min(mon[0] for mon in sp.Poly(e, u).monoms()) for e in e3_sub]
    min_ord_e3 = min(ords_e3)
    e3_lim = [sp.simplify(sp.expand(e / u**min_ord_e3).subs(u, 0)) for e in e3_sub]
    print(f"  Image of E_3 (ords={ords_e3}): {e3_lim}")

    # Check contracted curves of f_uvw on P^2:
    # C_1a: W = 0 -> parametrize [1 : t : 0], target is p1=[0:0:1], blowup coord V'/U' = F_1 / F_0!
    print("  On C_1a (W=0), [1:t:0]: target U'/W' and V'/U':")
    # Wait: W=0 vanishes to order 1 in F_0 and F_1, and order 0 in F_2!
    # So U'/W' = 0, V'/W' = 0, and direction on E_1 is [F_0/W : F_1/W]|_{W=0}!
    dir_c1a = [sp.factor(sp.quo(f_uvw[0], W, U, V, W).subs({U:1, V:t, W:0}), extension=[sp.I]),
               sp.factor(sp.quo(f_uvw[1], W, U, V, W).subs({U:1, V:t, W:0}), extension=[sp.I])]
    print("    Direction on E_1 from W=0:", dir_c1a, "ratio =", sp.simplify(dir_c1a[1]/dir_c1a[0]))

    # C_1b: X - Y - Z = 0 -> in UVW: (1-I)/2 * U + (1+I)/2 * V - W = 0 -> W = (1-I)/2 * U + (1+I)/2 * V
    w_c1b = (1 - sp.I)/2 * U + (1 + sp.I)/2 * V
    L_c1b = U * (1 - sp.I) + V * (1 + sp.I) - 2 * W
    dir_c1b = [sp.simplify(sp.quo(f_uvw[0], L_c1b, U, V, W).subs({W: w_c1b, U: 1, V: t})),
               sp.simplify(sp.quo(f_uvw[1], L_c1b, U, V, W).subs({W: w_c1b, U: 1, V: t}))]
    print("    Direction on E_1 from X-Y-Z=0: ratio =", sp.simplify(dir_c1b[1]/dir_c1b[0]))

    # Conics Q_2 and Q_3 in F_2:
    # Look at factors of F_2:
    # F_2 has two quadratic factors! Let's inspect them directly from f_uvw[2]
    _, f2_facs = sp.factor_list(f_uvw[2], extension=[sp.I])
    for qfac, _ in f2_facs:
        print("  Factor of F_2:", qfac)
        # Check which point it contracts to: plug a generic parameterization!
        # Notice in UVW, each conic passes through some coordinate vertices!
        for vname, pt in [("p1=[0:0:1]", {U:0,V:0,W:1}), ("p2=[0:1:0]", {U:0,V:1,W:0}), ("p3=[1:0:0]", {U:1,V:0,W:0})]:
            if sp.simplify(qfac.subs(pt)) == 0:
                print(f"    passes through {vname}")
        # Solve linear variable in qfac to parametrize rationally:
        for var in (U, V, W):
            if sp.Poly(qfac, var).degree() == 1:
                sol_v = sp.solve(qfac, var)[0]
                rem = [x for x in (U, V, W) if x != var]
                sub_dict = {var: sol_v, rem[0]: 1, rem[1]: t}
                vals = [sp.simplify(fi.subs(sub_dict)) for fi in f_uvw]
                print(f"    Parametrized via {var}={sol_v}, ({rem[0]}=1,{rem[1]}=t): F = {vals}")
                # Check blowup direction at target point!
                if vals[0] == 0 and vals[2] == 0:
                    # contracts to p2 = [0:1:0]! Blowup direction at p2 is [F_0/qfac : F_2/qfac]
                    r_dir = sp.simplify(sp.quo(f_uvw[0], qfac, U, V, W).subs(sub_dict) / sp.quo(f_uvw[2], qfac, U, V, W).subs(sub_dict))
                    print("    -> Contracts to p2=[0:1:0]! Direction U'/W' on E_2:", r_dir)
                elif vals[1] == 0 and vals[2] == 0:
                    # contracts to p3 = [1:0:0]! Blowup direction at p3 is [F_1/qfac : F_2/qfac]
                    r_dir = sp.simplify(sp.quo(f_uvw[1], qfac, U, V, W).subs(sub_dict) / sp.quo(f_uvw[2], qfac, U, V, W).subs(sub_dict))
                    print("    -> Contracts to p3=[1:0:0]! Direction V'/W' on E_3:", r_dir)
                break

if __name__ == "__main__":
    analyze_t0125_c8()
