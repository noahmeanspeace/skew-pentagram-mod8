import sympy as sp

# Test exact homogeneous degree sequence on C_{8,RS} and C_{6,RS} and C_5 for truly skew pentagram maps!
X, Y, Z = sp.symbols('X Y Z')

def cross(u, v):
    return [u[1]*v[2] - u[2]*v[1], u[2]*v[0] - u[0]*v[2], u[0]*v[1] - u[1]*v[0]]

def simplify_proj(pt):
    g = sp.gcd(sp.gcd(pt[0], pt[1]), pt[2])
    return [sp.cancel(c / g) for c in pt]

# On C_{8,RS}: v_1=[1,0,1], v_3=[0,1,1], v_5=[-1,0,1], v_7=[0,-1,1]
# v_2=[X,Y,Z], v_4=[-Y,X,Z], v_6=[-X,-Y,Z], v_8=[Y,-X,Z]
def get_c8_verts(pt):
    x, y, z = pt
    return [
        [1, 0, 1],       # v0 (index 0 mod 8 -> Weinreich's v1)
        [x, y, z],       # v1 (v2)
        [0, 1, 1],       # v2 (v3)
        [-y, x, z],      # v3 (v4)
        [-1, 0, 1],      # v4 (v5)
        [-x, -y, z],     # v5 (v6)
        [0, -1, 1],      # v6 (v7)
        [y, -x, z],      # v7 (v8)
    ]

def test_c8_map(a, b, c, d):
    verts = get_c8_verts([X, Y, Z])
    # v'_0 = line(v_a, v_b) cap line(v_c, v_d)
    vp0 = cross(cross(verts[a%8], verts[b%8]), cross(verts[c%8], verts[d%8]))
    vp1 = cross(cross(verts[(1+a)%8], verts[(1+b)%8]), cross(verts[(1+c)%8], verts[(1+d)%8]))
    vp0 = [sp.expand(e) for e in vp0]
    vp1 = [sp.expand(e) for e in vp1]
    if all(e == 0 for e in vp0) or all(e == 0 for e in vp1):
        return None
    vp0 = simplify_proj(vp0)
    vp1 = simplify_proj(vp1)
    # Normalize so M * vp0 = [1, 0, 1] and M commutes with R([X,Y,Z])=[-Y,X,Z]
    # M = [[P1, -P2, 0], [P2, P1, 0], [0, 0, P3]]
    # P1*vp0[0] - P2*vp0[1] = P3*vp0[2] and P2*vp0[0] + P1*vp0[1] = 0
    # => P1 = vp0[0]*vp0[2], P2 = -vp0[1]*vp0[2], P3 = vp0[0]**2 + vp0[1]**2
    A, B, C = vp0
    if C == 0 or (A**2 + B**2) == 0:
        return None
    P1 = sp.expand(A * C)
    P2 = sp.expand(-B * C)
    P3 = sp.expand(A**2 + B**2)
    gM = sp.gcd(sp.gcd(P1, P2), P3)
    P1, P2, P3 = [sp.quo(p, gM) for p in (P1, P2, P3)]
    f0 = sp.expand(P1 * vp1[0] - P2 * vp1[1])
    f1 = sp.expand(P2 * vp1[0] + P1 * vp1[1])
    f2 = sp.expand(P3 * vp1[2])
    if f2 == 0 and f0 == 0 and f1 == 0:
        return None
    f = simplify_proj([f0, f1, f2])
    deg = sp.Poly(f[0], X, Y, Z).total_degree() if f[0] != 0 else 0
    # Check dominance via Jacobian
    J = sp.Matrix([[sp.diff(fi, v) for v in (X, Y, Z)] for fi in f])
    detJ = sp.expand(J.det())
    if detJ == 0:
        return (deg, "NON-DOMINANT", f)
    facs = sp.factor_list(detJ)
    fac_summary = [(sp.Poly(p, X, Y, Z).total_degree(), exp) for p, exp in facs[1]]
    return (deg, fac_summary, f)

# Enumerate truly skew maps (0, b, c, d) mod 8
seen = {}
for b in range(1, 8):
    for c in range(1, 8):
        for d in range(c+1, 8):
            if len({0, b, c, d}) < 4:
                continue
            l1 = min(b, 8-b)
            l2 = min(d-c, 8-(d-c))
            # Note: on Z, lengths are |b-0| and |d-c|, we want truly skew on Z AND check mod 8
            res = test_c8_map(0, b, c, d)
            if res and res[1] != "NON-DOMINANT":
                print(f"T_(0,{b},{c},{d}) [mod8 chord lens {l1},{l2}]: deg(f)={res[0]}, det(Df) factors={res[1]}")
