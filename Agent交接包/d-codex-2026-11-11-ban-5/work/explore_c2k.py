import sympy as sp

X, Y, Z = sp.symbols("X Y Z")
U, V, W, z = sp.symbols("U V W z")

def cross(u, v):
    return [
        sp.expand(u[1] * v[2] - u[2] * v[1]),
        sp.expand(u[2] * v[0] - u[0] * v[2]),
        sp.expand(u[0] * v[1] - u[1] * v[0]),
    ]

def poly_quo_list(exprs, g, vars_list):
    if g in (1, -1):
        return [sp.expand(e * g) for e in exprs]
    return [sp.Integer(0) if e == 0 else sp.quo(e, g, *vars_list) for e in exprs]

def extract_c8_xyz(a, b, c, d):
    # Weinreich's indexing: v_1=(1,0,1), v_2=(X,Y,Z), v_3=(0,1,1), v_4=(-Y,X,Z), ...
    # Zero-indexed verts[0..7] = v_1..v_8
    verts = [
        [1, 0, 1],
        [X, Y, Z],
        [0, 1, 1],
        [-Y, X, Z],
        [-1, 0, 1],
        [-X, -Y, Z],
        [0, -1, 1],
        [Y, -X, Z],
    ]
    vp1 = cross(cross(verts[a % 8], verts[b % 8]), cross(verts[c % 8], verts[d % 8]))
    vp2 = cross(cross(verts[(1 + a) % 8], verts[(1 + b) % 8]), cross(verts[(1 + c) % 8], verts[(1 + d) % 8]))
    g1 = sp.gcd(sp.gcd(vp1[0], vp1[1]), vp1[2])
    g2 = sp.gcd(sp.gcd(vp2[0], vp2[1]), vp2[2])
    vp1 = poly_quo_list(vp1, g1, (X, Y, Z))
    vp2 = poly_quo_list(vp2, g2, (X, Y, Z))
    A, B, C = vp1
    # Matrix M taking vp1=[A:B:C] to v_1=[1:0:1] commuting with R([X:Y:Z])=[-Y:X:Z]:
    # M = [[P1, -P2, 0], [P2, P1, 0], [0, 0, P3]]
    # M * [A,B,C]^T = [P1*A - P2*B, P2*A + P1*B, P3*C]^T ~ [1, 0, 1]^T
    # Take P1 = A*C, P2 = -B*C, P3 = A^2 + B^2 -> M*[A,B,C]^T = [(A^2+B^2)C, 0, (A^2+B^2)C]^T!
    # Wait: M_row0 = [P1, -P2, 0] -> P1*v0 - P2*v1; M_row1 = [P2, P1, 0] -> P2*v0 + P1*v1
    P1 = sp.expand(A * C)
    P2 = sp.expand(-B * C)
    P3 = sp.expand(A**2 + B**2)
    gM = sp.gcd(sp.gcd(P1, P2), P3)
    P1, P2, P3 = poly_quo_list((P1, P2, P3), gM, (X, Y, Z))
    f = [
        sp.expand(P1 * vp2[0] - P2 * vp2[1]),
        sp.expand(P2 * vp2[0] + P1 * vp2[1]),
        sp.expand(P3 * vp2[2]),
    ]
    gf = sp.gcd(sp.gcd(f[0], f[1]), f[2])
    f = poly_quo_list(f, gf, (X, Y, Z))
    return f, vp1, vp2, (P1, P2, P3)

def extract_c2k_symbolic_z(a, b, c, d):
    """
    Symbolic extraction on C_{2k,RS} in eigen-coordinates [U:V:W] where
    R([U:V:W]) = [z*U : z^(-1)*V : W], z = exp(2*pi*i/k).
    For any index m:
      if m = 2*q (corresponding to v_{2q+1}): [z^q, z^(-q), 1] -> homogeneous [z^(2q), 1, z^q] or keep Laurent in z.
      if m = 2*q + 1 (corresponding to v_{2q+2}): [z^q * U, z^(-q) * V, W].
    Works simultaneously for ALL k such that 0..max_idx don't wrap inappropriately, or modulo 2k!
    """
    def vert(m):
        q, r = divmod(m, 2)
        if r == 0:
            return [z**(2*q), sp.Integer(1), z**q]
        else:
            return [z**(2*q) * U, V, z**q * W]

    vp1 = cross(cross(vert(a), vert(b)), cross(vert(c), vert(d)))
    vp2 = cross(cross(vert(a + 1), vert(b + 1)), cross(vert(c + 1), vert(d + 1)))
    # Normalize vp1 = [A : B : C] to v_1 = [1 : 1 : 1] via diagonal matrix diag(B*C, A*C, A*B)!
    g1 = sp.gcd(sp.gcd(vp1[0], vp1[1]), vp1[2])
    g2 = sp.gcd(sp.gcd(vp2[0], vp2[1]), vp2[2])
    vp1 = poly_quo_list(vp1, g1, (U, V, W, z))
    vp2 = poly_quo_list(vp2, g2, (U, V, W, z))
    A, B, C = vp1
    D0, D1, D2 = sp.expand(B * C), sp.expand(A * C), sp.expand(A * B)
    gD = sp.gcd(sp.gcd(D0, D1), D2)
    D0, D1, D2 = poly_quo_list((D0, D1, D2), gD, (U, V, W, z))
    f = [sp.expand(D0 * vp2[0]), sp.expand(D1 * vp2[1]), sp.expand(D2 * vp2[2])]
    gf = sp.gcd(sp.gcd(f[0], f[1]), f[2])
    f = poly_quo_list(f, gf, (U, V, W, z))
    return f, vp1, vp2, (D0, D1, D2)

if __name__ == "__main__":
    for params in [(0, 2, 1, 4), (0, 1, 2, 4), (0, 1, 2, 5)]:
        print("=" * 70)
        print("C_{8,RS} in [X:Y:Z] for", params)
        f, vp1, vp2, P = extract_c8_xyz(*params)
        degs = [sp.Poly(fi, X, Y, Z).total_degree() for fi in f]
        print("Degrees:", degs)
        for idx, fi in enumerate(f):
            print(f"  f_{idx} factored over Q:", sp.factor(fi))
        J = sp.Matrix([[sp.diff(fi, v) for v in (X, Y, Z)] for fi in f]).det()
        J_exp = sp.expand(J)
        print("  det(Df) != 0?", J_exp != 0)
        c_j, flist = sp.factor_list(J_exp)
        print("  det(Df) Q-factors (deg, mult, expr):")
        for fac, mult in flist:
            deg_fac = sp.Poly(fac, X, Y, Z).total_degree()
            print(f"    deg={deg_fac}, mult={mult}: {fac}")
            if deg_fac <= 4:
                print(f"      over Q(i): {sp.factor(fac, extension=[sp.I])}")

        print("-" * 50)
        print("Uniform C_{2k,RS} in [U:V:W] with symbolic z for", params)
        fz, vp1z, vp2z, Dz = extract_c2k_symbolic_z(*params)
        degs_z = [sp.Poly(fi, U, V, W).total_degree() for fi in fz]
        print("Degrees in (U,V,W) for generic z:", degs_z)
        for idx, fi in enumerate(fz):
            print(f"  fz_{idx} =", sp.factor(fi))
