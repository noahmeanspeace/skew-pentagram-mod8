import sympy as sp

X, Y, Z, t = sp.symbols('X Y Z t')

def cross(u, v):
    return [u[1]*v[2] - u[2]*v[1], u[2]*v[0] - u[0]*v[2], u[0]*v[1] - u[1]*v[0]]

def get_c8_map(a, b, c, d):
    verts = [
        [1, 0, 1], [X, Y, Z], [0, 1, 1], [-Y, X, Z],
        [-1, 0, 1], [-X, -Y, Z], [0, -1, 1], [Y, -X, Z]
    ]
    vp0 = [sp.expand(e) for e in cross(cross(verts[a%8], verts[b%8]), cross(verts[c%8], verts[d%8]))]
    vp1 = [sp.expand(e) for e in cross(cross(verts[(1+a)%8], verts[(1+b)%8]), cross(verts[(1+c)%8], verts[(1+d)%8]))]
    g0 = sp.gcd(sp.gcd(vp0[0], vp0[1]), vp0[2])
    g1 = sp.gcd(sp.gcd(vp1[0], vp1[1]), vp1[2])
    vp0 = [sp.quo(e, g0) for e in vp0]
    vp1 = [sp.quo(e, g1) for e in vp1]
    A, B, C = vp0
    P1, P2, P3 = sp.expand(A*C), sp.expand(-B*C), sp.expand(A**2 + B**2)
    gM = sp.gcd(sp.gcd(P1, P2), P3)
    P1, P2, P3 = [sp.quo(p, gM) for p in (P1, P2, P3)]
    f = [sp.expand(P1*vp1[0] - P2*vp1[1]), sp.expand(P2*vp1[0] + P1*vp1[1]), sp.expand(P3*vp1[2])]
    gf = sp.gcd(sp.gcd(f[0], f[1]), f[2])
    return [sp.quo(e, gf) for e in f]

MOD = 1000003
def deg_seq_modp(f, steps=4):
    # Restrict to generic affine line X = 2*t + 3, Y = 5*t + 7, Z = 11*t + 13 over GF(MOD)
    pt = [sp.Poly(2*t + 3, t, modulus=MOD), sp.Poly(5*t + 7, t, modulus=MOD), sp.Poly(11*t + 13, t, modulus=MOD)]
    f_polys = [sp.Poly(fi, X, Y, Z, modulus=MOD) for fi in f]
    degs = []
    for _ in range(steps):
        # evaluate homogeneous f(pt[0], pt[1], pt[2]) in GF(MOD)[t]
        nxt = []
        for fp in f_polys:
            acc = sp.Poly(0, t, modulus=MOD)
            for (i, j, k), coeff in fp.terms():
                acc += coeff * (pt[0]**i) * (pt[1]**j) * (pt[2]**k)
            nxt.append(acc)
        g = sp.gcd(sp.gcd(nxt[0], nxt[1]), nxt[2])
        pt = [sp.quo(c, g) for c in nxt]
        degs.append(max(c.degree() for c in pt))
    return degs

for params in [(0,2,1,4), (0,1,2,4), (0,1,2,5), (0,1,3,5), (0,3,1,5), (0,4,1,3), (0,1,2,7)]:
    f = get_c8_map(*params)
    seq = deg_seq_modp(f, steps=4)
    ratios = [round(seq[i]/seq[i-1], 4) for i in range(1, len(seq))]
    print(f"T_{params} (Z-lens {abs(params[1]-params[0])},{abs(params[3]-params[2])}): deg(f^1..f^4) = {seq}, ratios = {ratios}")
