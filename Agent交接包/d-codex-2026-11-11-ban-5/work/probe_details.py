import sympy as sp
from sympy.polys.matrices import DomainMatrix

X, Y, Z, t = sp.symbols("X Y Z t")
U, V, W, z = sp.symbols("U V W z")

from explore_c2k import extract_c8_xyz, extract_c2k_symbolic_z, cross, poly_quo_list

def fast_deg_seq_uvw(f_uvw, z_val_mod_p, prime=65537, max_iter=4):
    K = sp.GF(prime)
    f_sub = [sp.expand(fi.subs(z, z_val_mod_p)) for fi in f_uvw]
    g = sp.gcd(sp.gcd(f_sub[0], f_sub[1]), f_sub[2])
    # reduce mod prime
    f_polys = [sp.Poly(fi, U, V, W, modulus=prime) for fi in f_sub]
    compiled = [
        [(i, j, k, int(coeff) % prime) for (i, j, k), coeff in fp.terms()]
        for fp in f_polys
    ]
    def eval_map(pt):
        u, v, w = pt
        out = []
        for terms in compiled:
            s = 0
            for i, j, k, c in terms:
                s = (s + c * pow(u, i, prime) * pow(v, j, prime) * pow(w, k, prime)) % prime
            out.append(s)
        return out

    deg1 = max(fp.total_degree() for fp in f_polys)
    degs = []
    for m in range(1, max_iter + 1):
        bound = deg1**m
        if bound > 300:
            break
        n_pts = 2 * bound + 8
        xs, r0, r1 = [], [], []
        tv = 23
        while len(xs) < n_pts:
            tv += 1
            pt = [(3 * tv + 5) % prime, (7 * tv + 11) % prime, (13 * tv + 17) % prime]
            ok = True
            for _ in range(m):
                pt = eval_map(pt)
                if pt[0] == 0 and pt[1] == 0 and pt[2] == 0:
                    ok = False
                    break
            if not ok or pt[2] == 0:
                continue
            inv_w = pow(pt[2], prime - 2, prime)
            xs.append(tv % prime)
            r0.append((pt[0] * inv_w) % prime)
            r1.append((pt[1] * inv_w) % prime)
        lo, hi = 0, bound
        while lo < hi:
            mid = (lo + hi) // 2
            need = 2 * mid + 3
            ok_both = True
            for vals in (r0, r1):
                rows = []
                for idx in range(need):
                    xv = xs[idx]
                    vv = vals[idx]
                    xpows = [K(1)]
                    for _ in range(mid):
                        xpows.append(xpows[-1] * K(xv))
                    rows.append(xpows + [-K(vv) * pw for pw in xpows])
                dm = DomainMatrix(rows, (need, 2 * mid + 2), K)
                if dm.nullspace().shape[0] == 0:
                    ok_both = False
                    break
            if ok_both:
                hi = mid
            else:
                lo = mid + 1
        degs.append(lo)
    return degs

def check_c8_contracted_and_indet(params):
    print("=" * 72)
    print(f"Detailed C_{{8,RS}} analysis for T_{params}")
    f, vp1, vp2, P = extract_c8_xyz(*params)
    J = sp.expand(sp.Matrix([[sp.diff(fi, v) for v in (X, Y, Z)] for fi in f]).det())
    _, flist = sp.factor_list(J)
    print("1) Checking candidate contracted curves over Q(i):")
    for fac, mult in flist:
        deg_fac = sp.Poly(fac, X, Y, Z).total_degree()
        if deg_fac <= 4:
            sub_facs = sp.factor_list(fac, extension=[sp.I])[1]
        else:
            sub_facs = [(fac, 1)]
        for sfac, _ in sub_facs:
            d_s = sp.Poly(sfac, X, Y, Z).total_degree()
            print(f"  Component (deg {d_s}): {sfac} = 0")
            # Test image on curve
            if sfac == Z:
                sub_f = [sp.expand(fi.subs(Z, 0)) for fi in f]
                g = sp.gcd(sp.gcd(sub_f[0], sub_f[1]), sub_f[2])
                print("    Image on Z=0:", [sp.simplify(e / g) for e in sub_f])
            elif d_s == 1:
                # linear in X
                sol_x = sp.solve(sfac, X)[0]
                sub_f = [sp.expand(fi.subs(X, sol_x)) for fi in f]
                g = sp.gcd(sp.gcd(sub_f[0], sub_f[1]), sub_f[2])
                print("    Image on line:", [sp.simplify(e / g) for e in sub_f])
            elif d_s == 2:
                # conic: check if it passes through [0:0:1], [1:0:1], etc. to parametrize rationally!
                # Notice at [X:Y:Z] = [0:0:1], Z^2 term?
                print("    Value at [0,0,1]:", sfac.subs({X:0, Y:0, Z:1}))
                # Solve for Z if linear in Z!
                deg_z = sp.Poly(sfac, Z).degree()
                print("    Degree in Z:", deg_z)
                if deg_z == 1:
                    sol_z = sp.solve(sfac, Z)[0]
                    sub_f = [sp.simplify(fi.subs(Z, sol_z)) for fi in f]
                    print("    Ratio f0:f1:f2 on conic:", [sp.simplify(sub_f[0]/sub_f[1]) if sub_f[1]!=0 else None, sub_f[2]])
            else:
                # higher degree: plug in Z=1 and find two points or check non-constancy
                for test_y in [0, 1, -1, 2]:
                    univ = sp.Poly(sfac.subs({Y: test_y, Z: 1}), X)
                    print(f"    At Y={test_y}, Z=1: poly={univ.as_expr()}")
                    break

    print("\n2) Indeterminacy locus V(f_0, f_1, f_2):")
    # On Z = 0:
    f_z0 = [sp.factor(fi.subs(Z, 0), extension=[sp.I]) for fi in f]
    print("  On Z=0:", f_z0)
    # On Z = 1: Groebner basis over Q!
    f_aff = [sp.expand(fi.subs(Z, 1)) for fi in f]
    gb = sp.groebner(f_aff, X, Y, order="lex")
    print("  Groebner basis on Z=1 (lex X, Y):")
    for g in gb:
        print("   ", sp.factor(g))
    sols_aff = sp.solve(f_aff, [X, Y], dict=True)
    print(f"  Affine solutions count: {len(sols_aff)}")
    for s in sols_aff:
        print("   ", s)

if __name__ == "__main__":
    check_c8_contracted_and_indet((0, 1, 2, 4))
    check_c8_contracted_and_indet((0, 1, 2, 5))

    # Check degree sequences on C_{2k,RS} using prime=65537 (since 65537 - 1 = 65536 = 2^16,
    # wait: 65536 has 2-power roots of unity; use prime = 1 + 2*3*4*5*7*8*... e.g., p = 60481 or find 1 mod 2520 prime!)
    p = 2520 * 24 + 1  # 60481: check primality
    while not sp.isprime(p):
        p += 2520
    print("\nUsing prime =", p, "(p-1 divisible by 2520, so primitive k-th roots exist for k=3,4,5,6,7,8,9,10,12)")
    g_prim = sp.primitive_root(p)
    for params in [(0, 2, 1, 4), (0, 1, 2, 4), (0, 1, 2, 5)]:
        fz, _, _, _ = extract_c2k_symbolic_z(*params)
        print(f"\nUniform C_{{2k,RS}} degree sequences for T_{params}:")
        for k in [3, 4, 5, 6, 7, 8, 9, 10, 12]:
            zeta_k = pow(g_prim, (p - 1) // k, p)
            max_it = 3 if params != (0, 1, 2, 5) else 3
            degs = fast_deg_seq_uvw(fz, zeta_k, prime=p, max_iter=max_it)
            print(f"  k={k:2d} (2k={2*k:2d}-gons): deg(f^1..f^{len(degs)}) = {degs}")
