import sympy as sp

X, Y, Z = sp.symbols('X Y Z')
from probe_skew import test_c8_map

for params in [(0,2,1,4), (0,1,2,4), (0,1,2,5), (0,1,3,5), (0,3,1,5), (0,4,1,3)]:
    deg, facs, f = test_c8_map(*params)
    print(f"=== T_{params} (Z-lengths: {abs(params[1]-params[0])}, {abs(params[3]-params[2])}) ===")
    print("deg(f) =", deg)
    # compute deg(f^2) over Q by substituting f into f and taking gcd!
    f2_raw = [fi.subs({X: f[0], Y: f[1], Z: f[2]}) for fi in f]
    # evaluate univariate slice Z=1, Y=3*X+2 or exact multivariate Poly degree via random line!
    t, u, v = sp.symbols('t u v')
    line_pt = [t + 2*u, 3*t - u, 5*t + 7*u]
    p1 = [sp.expand(fi.subs({X: line_pt[0], Y: line_pt[1], Z: line_pt[2]})) for fi in f]
    g1 = sp.gcd(sp.gcd(p1[0], p1[1]), p1[2])
    p1 = [sp.quo(c, g1) for c in p1]
    p2 = [sp.expand(fi.subs({X: p1[0], Y: p1[1], Z: p1[2]})) for fi in f]
    g2 = sp.gcd(sp.gcd(p2[0], p2[1]), p2[2])
    p2 = [sp.quo(c, g2) for c in p2]
    p3 = [sp.expand(fi.subs({X: p2[0], Y: p2[1], Z: p2[2]})) for fi in f]
    g3 = sp.gcd(sp.gcd(p3[0], p3[1]), p3[2])
    p3 = [sp.quo(c, g3) for c in p3]
    d1 = sp.Poly(p1[0], t, u).total_degree()
    d2 = sp.Poly(p2[0], t, u).total_degree()
    d3 = sp.Poly(p3[0], t, u).total_degree()
    print(f"Generic line degree sequence deg(f^1, f^2, f^3) = ({d1}, {d2}, {d3}), ratios = ({d2/d1:.3f}, {d3/d2:.3f})")
