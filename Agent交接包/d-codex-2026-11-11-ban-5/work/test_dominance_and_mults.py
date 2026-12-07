import sympy as sp
from explore_c2k import extract_c8_xyz, extract_c2k_symbolic_z, cross, X, Y, Z, U, V, W, z

def local_inter_mult_affine(f_poly, g_poly, x0, y0, x_sym, y_sym):
    """
    Exact local intersection multiplicity of two plane curves f_poly=0, g_poly=0 at (x0, y0)
    using univariate resultant + Newton-Puiseux / ideal colength, or exact Groebner basis of (f, g, m^K)
    Wait: for exact algebraic points over Q(i) or number fields, how to compute exact intersection multiplicity
    sum_{q in Ind(f)} (f^* H_1 . f^* H_2)_q WITHOUT floating point?
    """
    pass

def compute_exact_indet_degree_sum(f_homog, vars_xyz):
    """
    By Bezout's theorem on P^2, for generic linear combinations H_1 = a0*f0 + a1*f1 + a2*f2
    and H_2 = b0*f0 + b1*f1 + b2*f2 of degree d:
      d^2 = deg_top(f) + sum_{q in Ind(f)} (f^* H_1 . f^* H_2)_q,
    PROVIDED f has no fixed components (gcd(f0,f1,f2)=1) and H_1, H_2 are generic!
    Even better: we can compute BOTH:
      1) Exact colength of ideal (H_1, H_2) localized at Ind(f) via saturation / quotient ideal!
         Wait: In affine chart Z=1 (after checking Z=0 points in X=1 or Y=1 charts):
         Let I_base = <f0, f1, f2> and J = <H_1, H_2>.
         For ANY zero-dimensional ideal J, dim_Q(Q[x,y]/J) = total affine intersections (counted with multiplicity).
         And the ideal quotient J_nonbase = J : I_base^infty cuts out ONLY the non-indeterminacy preimages!
         WAIT A SECOND!! THAT'S PURE LINEAR ALGEBRA / GROEBNER BASIS OVER Q!!
         dim_Q(Q[x,y] / (J : I_base^infty)) IS LITERALLY deg_top(f) (when fiber has no points on Z=0),
         AND dim_Q(Q[x,y]/J_loc) at each primary component of Rad(I_base) gives the EXACT sum of multiplicities
         over each Q-conjugacy orbit of Ind(f)!!
    """
    X0, Y0, Z0 = vars_xyz
    d = sp.Poly(f_homog[0], X0, Y0, Z0).total_degree()
    # Choose a generic target point P_target = [p0 : p1 : p2] in P^2(Q) not in image of contracted curves
    # and whose fiber is disjoint from Z=0!
    # Take P_target = [3 : 5 : 7]:
    # H_1 = 5*f0 - 3*f1, H_2 = 7*f0 - 3*f2 (cuts out f(q) = [3:5:7] union Ind(f)!)
    H1 = sp.expand(5 * f_homog[0] - 3 * f_homog[1])
    H2 = sp.expand(7 * f_homog[0] - 3 * f_homog[2])
    # Check points on Z = 0:
    h1_z0 = sp.expand(H1.subs(Z0, 0))
    h2_z0 = sp.expand(H2.subs(Z0, 0))
    print(f"Degree d = {d}, d^2 = {d**2}")
    print("On Z=0, gcd(H1, H2) =", sp.factor(sp.gcd(h1_z0, h2_z0)))
    # Compute affine colength on Z = 1:
    h1_aff = sp.expand(H1.subs(Z0, 1))
    h2_aff = sp.expand(H2.subs(Z0, 1))
    gb_aff = sp.groebner([h1_aff, h2_aff], X0, Y0, order="grevlex", domain="QQ")
    # Vector space dimension of Q[X,Y] / <h1_aff, h2_aff>:
    # Using leading monomials of grevlex/lex Groebner basis!
    gb_lex = sp.groebner([h1_aff, h2_aff], X0, Y0, order="lex", domain="QQ")
    # Count standard monomials under gb_lex:
    lms = [sp.Poly(g, X0, Y0, domain="QQ").LM(order="lex") for g in gb_lex]
    # Find max x-deg and y-deg
    max_x = min(m[0] for m in lms if m[1] == 0)
    max_y = min(m[1] for m in lms if m[0] == 0)
    std_mons = []
    for ix in range(max_x):
        for iy in range(max_y):
            if not any(ix >= mx and iy >= my for mx, my in lms):
                std_mons.append((ix, iy))
    print(f"Affine Z=1 colength of <H1, H2>: {len(std_mons)}")

    # Also check Z=0 points in chart X=1 (setting X0=1, vars Y0, Z0):
    h1_x1 = sp.expand(H1.subs(X0, 1))
    h2_x1 = sp.expand(H2.subs(X0, 1))
    # Isolate Z0 = 0 primary part by computing colength in X=1 chart minus overlap with Z!=0!
    # Even simpler: total Bezout count on P^2 is ALWAYS d^2 = {d^2} (since gcd(H1,H2)=1), so
    # multiplicity on Z=0 is literally d^2 - len(std_mons)!!
    g_h12 = sp.gcd(H1, H2)
    print("gcd(H1, H2) on P^2 =", g_h12)
    print(f"Total multiplicity on Z=0: {d**2 - len(std_mons)}")

    # Now saturate <h1_aff, h2_aff> wrt base ideal <f0, f1, f2> via Rabinowitsch trick!
    # A point (x,y) with Z=1 has f(x,y,1) != (0,0,0) and [f0:f1:f2] = [3:5:7]
    # iff h1_aff(x,y) = 0, h2_aff(x,y) = 0, and 1 - w * f2_aff(x,y) = 0 (since f2 != 0 when [f0:f1:f2]=[3:5:7])!
    w = sp.symbols("w")
    f2_aff = sp.expand(f_homog[2].subs(Z0, 1))
    gb_sat = sp.groebner([h1_aff, h2_aff, 1 - w * f2_aff], w, X0, Y0, order="lex", domain="QQ")
    # Intersect with Q[X0, Y0]: take polynomials in gb_sat not containing w!
    fiber_polys = [g for g in gb_sat if w not in g.free_symbols]
    gb_fib = sp.groebner(fiber_polys, X0, Y0, order="lex", domain="QQ")
    lms_fib = [sp.Poly(g, X0, Y0, domain="QQ").LM(order="lex") for g in gb_fib]
    mx_f = min(m[0] for m in lms_fib if m[1] == 0)
    my_f = min(m[1] for m in lms_fib if m[0] == 0)
    std_fib = [(ix, iy) for ix in range(mx_f) for iy in range(my_f) if not any(ix >= mx and iy >= my for mx, my in lms_fib)]
    print(f"Exact generic topological degree deg_top(f) = {len(std_fib)} !!")
    for g in gb_fib:
        print("  Fiber Groebner generator:", sp.factor(g))

if __name__ == "__main__":
    for params in [(0, 2, 1, 4), (0, 1, 2, 4), (0, 1, 2, 5)]:
        print("=" * 70)
        print("Testing exact Bezout + Rabinowitsch saturation for T_", params)
        f, _, _, _ = extract_c8_xyz(*params)
        compute_exact_indet_degree_sum(f, (X, Y, Z))
