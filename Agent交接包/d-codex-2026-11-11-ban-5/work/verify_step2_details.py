import sympy as sp
from explore_c2k import extract_c2k_symbolic_z, U, V, W, z

m, t = sp.symbols("m t")

def check_cyclotomic_nondegeneracy():
    print("=== 1. Cyclotomic Nondegeneracy Check for All Primitive k-th Roots (k >= 4) ===")
    for params in [(0, 1, 2, 4), (0, 1, 2, 5)]:
        fz, _, _, _ = extract_c2k_symbolic_z(*params)
        print(f"\nMap T_{params}:")
        # Check if gcd(fz[0], fz[1], fz[2]) can become nontrivial in C[U,V,W] at z = zeta_k (k >= 4):
        # Since F_0, F_1, F_2 are products of explicit deg-1 and deg-2 polynomials in (U,V,W),
        # first check if ANY factor vanishes identically in (U,V,W) for some root of unity z:
        for idx, fi in enumerate(fz):
            _, facs = sp.factor_list(fi)
            for fac, _ in facs:
                p_uvw = sp.Poly(fac, U, V, W)
                if p_uvw.total_degree() >= 1:
                    g_coeffs = sp.Integer(0)
                    for c in p_uvw.coeffs():
                        g_coeffs = sp.gcd(g_coeffs, c)
                    print(f"  F_{idx} factor (deg {p_uvw.total_degree()}): content in Q[z] = {sp.factor(g_coeffs)}")

        # Next check pairwise common factors! We know:
        # gcd(F_0, F_1) = C_1, gcd(F_0, F_2) = C_2, gcd(F_1, F_2) = C_3 over Q(z).
        # Divide out known pairwise factors and check if remaining parts can share a factor at ANY root of unity!
        # Even simpler and 100% rigorous: evaluate at two generic points or compute resultant!
        # Specifically, if F_0, F_1, F_2 shared a common factor G(U,V,W) of positive degree at z = zeta_k:
        # Since any curve in P^2 meets the generic line V = 2*U + 3*W (or check resultant wrt U of F_0/g01 and F_1/g01!),
        # Wait: F_0 = g01 * A_0, F_1 = g01 * A_1, F_2 = B_2. If gcd(F_0, F_1, F_2) != 1 at z = zeta_k:
        # Either zeta_k makes g01 and F_2 share a factor, OR zeta_k makes A_0, A_1, F_2 share a factor!
        g01 = sp.gcd(fz[0], fz[1])
        A0 = sp.quo(fz[0], g01, U, V, W, z)
        A1 = sp.quo(fz[1], g01, U, V, W, z)
        # Check resultant wrt U of g01 and fz[2] on affine slice W=1, V=t, and take content in z!
        res_g01_f2 = sp.Poly(sp.resultant(g01.subs(W, 1), fz[2].subs(W, 1), U), V)
        cont_1 = sp.Integer(0)
        for c in res_g01_f2.coeffs():
            cont_1 = sp.gcd(cont_1, c)
        res_A0_A1 = sp.Poly(sp.resultant(A0.subs(W, 1), A1.subs(W, 1), U), V)
        cont_2 = sp.Integer(0)
        for c in res_A0_A1.coeffs():
            cont_2 = sp.gcd(cont_2, c)
        # Also check U=0, W=0 components (i.e. W divides all three? No, check at W=0: F_0(U,V,0), F_1(U,V,0), F_2(U,V,0)):
        res_w0_02 = sp.resultant(fz[0].subs(W, 0), fz[2].subs(W, 0), U)
        res_w0_12 = sp.resultant(fz[1].subs(W, 0), fz[2].subs(W, 0), U)
        print("  Resultant z-content of (g01, F_2) on W=1:", sp.factor(cont_1))
        print("  Resultant z-content of (A0, A1) on W=1:", sp.factor(cont_2))
        print("  On W=0: gcd of (res(F0,F2), res(F1,F2)) =", sp.factor(sp.gcd(res_w0_02, res_w0_12)))

def check_pullback_matrices_and_eigenvectors():
    print("\n=== 2. Pullback Matrices on Num(X), Eigenvalues, Degree Sequences & Question 7.21 ===")
    # Basis of Num(X): e_0 = pi^*[H], e_1 = [E_1], e_2 = [E_2], e_3 = [E_3]
    # Intersection form J_form = diag(1, -1, -1, -1)
    J_form = sp.diag(1, -1, -1, -1)
    K_anti = sp.Matrix([3, -1, -1, -1])  # -K_X = 3*pi^*[H] - E_1 - E_2 - E_3
    H_vec = sp.Matrix([1, 0, 0, 0])

    M_0124 = sp.Matrix([
        [5, 1, 1, 1],
        [-1, 1, 0, 0],
        [-1, 0, 1, 0],
        [-1, 0, 0, 1],
    ])
    M_0125 = sp.Matrix([
        [6, 2, 2, 2],
        [-2, 0, -1, -1],
        [-2, -1, 0, -1],
        [-2, -1, -1, 0],
    ])
    for name, M in [("T_{0,1,2,4} (and baseline T_{0,2,1,4})", M_0124), ("T_{0,1,2,5}", M_0125)]:
        print(f"\n--- {name} ---")
        lam = sp.symbols("lam")
        cp = sp.factor(M.charpoly(lam).as_expr())
        print("  Characteristic polynomial:", cp)
        print("  Eigenvalues:", M.eigenvals())
        print("  M * [-K_X] - 4*[-K_X] =", (M * K_anti - 4 * K_anti).T)
        # Pushforward f_* on Num(X) is adjoint wrt intersection form: J_form * M^T * J_form!
        M_push = J_form * M.T * J_form
        print("  Pushforward f_* matrix equals M?", M_push == M)
        print("  f_* [-K_X] - 4*[-K_X] =", (M_push * K_anti - 4 * K_anti).T)
        # Compute exact degree sequence deg(f^m) = ((M^m * H_vec) . H_vec)_X = (M^m * H_vec)[0] for m=1..6:
        degs = [(M**step * H_vec)[0] for step in range(1, 7)]
        print("  Exact predicted deg(f^1..f^6):", degs)

def check_periodic_dominance_jacobian():
    """
    Test whether T^{(n)}_{0,1,2,4} and T^{(n)}_{0,1,2,5} are dominant on (P^2)^n for ALL n >= 5 (or n = 2k >= 6)
    using exact integer Jacobian rank at a random integer configuration!
    And find an analytical tangent-basis proof if needed!
    """
    print("\n=== 3. Exact Dominance Check of T^{(n)} on (P^2)^n ===")
    for params in [(0, 1, 2, 4), (0, 1, 2, 5)]:
        a, b, c, d = params
        dom_res = []
        for n in range(5, 17):
            if len({a % n, b % n, c % n, d % n}) < 4:
                continue
            # Affine chart z_i = 1: variables x_0..x_{n-1}, y_0..y_{n-1}
            xs = sp.symbols(f"x0:{n}")
            ys = sp.symbols(f"y0:{n}")
            pts = [[xs[i], ys[i], sp.Integer(1)] for i in range(n)]
            # Evaluate Jacobian at an explicit deterministic rational point p_i = [i+1, (i+1)^2 + (-1)^i * (i+2)^3, 1]
            sub_pt = {}
            for i in range(n):
                sub_pt[xs[i]] = sp.Integer(2 * i + 1)
                sub_pt[ys[i]] = sp.Integer((i + 1)**2 + ((-1)**i) * (i + 2)**3)
            rows = []
            all_vars = list(xs) + list(ys)
            for i in range(n):
                pa, pb, pc, pd = pts[(i+a)%n], pts[(i+b)%n], pts[(i+c)%n], pts[(i+d)%n]
                l1 = [pa[1]*pb[2]-pa[2]*pb[1], pa[2]*pb[0]-pa[0]*pb[2], pa[0]*pb[1]-pa[1]*pb[0]]
                l2 = [pc[1]*pd[2]-pc[2]*pd[1], pc[2]*pd[0]-pc[0]*pd[2], pc[0]*pd[1]-pc[1]*pd[0]]
                vp = [l1[1]*l2[2]-l1[2]*l2[1], l1[2]*l2[0]-l1[0]*l2[2], l1[0]*l2[1]-l1[1]*l2[0]]
                # Differentiate vp[0]/vp[2] and vp[1]/vp[2] at sub_pt using quotient rule:
                v0 = vp[0].subs(sub_pt)
                v1 = vp[1].subs(sub_pt)
                v2 = vp[2].subs(sub_pt)
                assert v2 != 0
                r0, r1 = [], []
                for var in all_vars:
                    dv0 = sp.diff(vp[0], var).subs(sub_pt)
                    dv1 = sp.diff(vp[1], var).subs(sub_pt)
                    dv2 = sp.diff(vp[2], var).subs(sub_pt)
                    r0.append(dv0 * v2 - v0 * dv2)
                    r1.append(dv1 * v2 - v1 * dv2)
                rows.append(r0)
                rows.append(r1)
            rk = sp.Matrix(rows).rank()
            dom_res.append((n, rk == 2 * n))
        print(f"  T_{params} full Jacobian rank (2n) on (P^2)^n for n=5..16:", dom_res)

if __name__ == "__main__":
    check_cyclotomic_nondegeneracy()
    check_pullback_matrices_and_eigenvectors()
    check_periodic_dominance_jacobian()
