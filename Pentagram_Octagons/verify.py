"""Exact certificates for the accompanying manuscript. Run with Python and SymPy.
No data files, floating point arithmetic, random choices or network access are used.
"""
import sys
from itertools import product

import sympy as sp
from sympy.polys.rings import ring

x, y, z, u, v = sp.symbols("x y z u v")
xyz = (x, y, z)


def require(condition, message):
    if not condition:
        raise ArithmeticError(message)


def cross(p, q):
    return tuple(sp.expand(p[(j+1) % 3] * q[(j+2) % 3] -
                           p[(j+2) % 3] * q[(j+1) % 3]) for j in range(3))


def primitive(triple):
    divisor = sp.gcd_list(triple)
    return tuple(sp.cancel(f / divisor).expand() for f in triple)


def proportional(p, q):
    return all(c == 0 for c in cross(p, q))


def normalization(p, q):
    a, b, c = p
    d, e, h = q
    return primitive((c*(a*d+b*e), c*(a*e-b*d), h*(a*a+b*b)))


def shift(p):
    a, b, c = p
    return primitive((b*c, a*c, a*a+b*b))


def construct():
    pts = [(1,0,1),(x,y,z),(0,1,1),(-y,x,z),(-1,0,1),(-x,-y,z),
           (0,-1,1),(y,-x,z)]
    def output(j):
        a,b,c,d = (pts[(j+k) % 8] for k in (0,1,2,5))
        return cross(cross(a,b), cross(c,d))
    p, q = output(0), output(1)
    require(p == (x*x+x*y-x*z, x*y+y*y+y*z, -x*z+y*z+z*z), "P")
    require(q == (-2*x*y, x*x+x*z-y*y+y*z, x*x+x*z+y*y-y*z), "Q")
    f, g = normalization(p,q), normalization(q,output(2))
    for triple in (f,g):
        require(sp.gcd_list(triple) == 1, "unexpected common factor")
        require(all(sp.Poly(h,*xyz).is_homogeneous and
                    sp.Poly(h,*xyz).total_degree() == 6 for h in triple), "sextics")
    require(proportional(shift(f),g), "second graph projection")
    print("1. Cross products give two coprime sextic triples. G = S o F.")
    return f,g


def fibers(f):
    a,b,c = (p.subs(z,1) for p in f)
    h, k = a-u*c, b-v*c
    require(all(sp.Poly(p,x).degree() == 6 for p in (h,k)), "fiber degrees")
    require(sp.Poly(h,x).LC() in (u,-u) and sp.Poly(k,x).LC() in (v,-v),
            "leading coefficients")
    resultant = sp.Poly(sp.resultant(h,k,x), y, domain=sp.QQ[u,v])
    fixed = y**10*(y-1)*(y+1)**4*(y*y+y+1)*(y**4+6*y**3+11*y*y-6*y+1)
    residual = resultant.exquo(sp.Poly(fixed,y,domain=sp.QQ[u,v]))
    require(residual.degree() == 3, "residual degree")
    at_point = sp.Poly(residual.as_expr().subs({u:7,v:11}),y)
    expected = sp.Poly(213498*y**3-211296*y**2-25870*y+203,y)
    require(at_point.monic() == expected.monic(), "special cubic")
    require(at_point.gcd(at_point.diff()).degree()==0, "squarefree cubic")
    require(at_point.gcd(sp.Poly(fixed,y)).degree()==0, "fixed-root collision")
    # Content with respect to the target variables excludes all other fixed y-roots.
    coefficients = sp.Poly(residual.as_expr(), u, v).coeffs()
    require(sp.Poly(sp.gcd_list(coefficients), y).degree()==0, "constant y-root")
    print("2. Generic resultant has the specified fixed factors and residual cubic.")
    print("   At (7,11) its primitive part is", expected.as_expr())


def order_at_vertex(triple, coordinates):
    t = sp.symbols("t")
    chart = dict(zip(xyz, coordinates))
    orders = []
    for h in triple:
        polynomial = sp.Poly(h.subs(chart,simultaneous=True).expand(),t)
        if not polynomial.is_zero:
            orders.append(min(m[0] for m in polynomial.monoms()))
    return min(orders)


def critical_curves(f,g):
    rad = sp.sqrt(-3)
    e = x*x+y*y-z*z
    residual = (x-y)*e-(4*x*x+2*x*y+4*y*y)*z
    branches = [(x+y)*e+sign*2*rad*x*y*z for sign in (1,-1)]
    sextic = sp.expand(branches[0]*branches[1])
    jf,jg = (sp.det(sp.Matrix(t).jacobian(xyz)).expand() for t in (f,g))
    monic = lambda h: sp.Poly(h,*xyz,domain=sp.QQ).monic()
    require(monic(sp.gcd(jf,jg))==monic(residual*sextic), "common critical curves")
    b = residual.subs(z,1)
    a,_,c = (h.subs(z,1) for h in f)
    def tangent(h):
        return b.diff(y)*h.diff(x)-b.diff(x)*h.diff(y)
    require(sp.gcd(b,sp.expand(c*tangent(a)-a*tangent(c))) == 1,
            "residual cubic could be contracted")
    require(sp.Poly(sp.gcd(f[2],sextic),*xyz).total_degree()==0,
            "branch in f2=0")
    extension_poly = lambda h: sp.Poly(h,*xyz,extension=rad)
    for sign,branch in zip((1,-1),branches):
        aa,bb = (-1+sign*rad)/2, (1+sign*rad)/2
        for h,target in zip(f[:2],(aa,bb)):
            require(extension_poly(h-target*f[2]).rem(extension_poly(branch)).is_zero,
                    "cubic image")
        image = [sp.expand(h.subs({x:aa,y:bb,z:1})) for h in f]
        require(image[-1]!=0 and all(sp.simplify(h/image[-1]-sp.conjugate(q))==0
                for h,q in zip(image[:2],(aa,bb))), "regular two-cycle")
    for line in (z, x+sp.I*y, x-sp.I*y):
        require(not sp.Poly(sextic,*xyz,extension=sp.I).rem(
            sp.Poly(line,*xyz,extension=sp.I)).is_zero, "boundary component")
    # Symbolic slope m catches the lowest nonzero homogeneous term in each local jet.
    t,m = sp.symbols("t m")
    for chart in ((t,m*t,1),(1,sp.I+t,m*t),(1,-sp.I+t,m*t)):
        require(order_at_vertex(f,chart)==2, "base multiplicity")
    print("3. gcd(J_F,J_G) = B K_+ K_- up to scalar. Tangent gcd on B is 1.")
    print("   Both conjugate cubics land on the regular two-cycle.")
    print("   All three multiplicities are 2. No coordinate side divides K_+ K_-.")


def residue_orbit(seed):
    orbit = set()
    for t,r in product(range(8),(1,3,5,7)):
        a,b,c,d = ((t+r*s)%8 for s in seed)
        for p,q in product(((a,b),(b,a)),((c,d),(d,c))):
            orbit.update((p+q,q+p))
    return orbit


def congruences():
    orbit = residue_orbit((0,1,2,5))
    old = residue_orbit((0,2,1,4))
    require(len(orbit)==128 and orbit.isdisjoint(old), "residue-class count")
    require(all(len(set(row))==4 and (row[1]-row[0])%2 and
                (row[3]-row[2])%2 for row in orbit), "parities")
    print("4. The orbit contains 128 ordered residue classes, disjoint from the old orbit.")
    print("   Density among all integer quadruples: 128/4096 = 1/32.")


def periodic_example(n, offsets, prime=101):
    """Differential in affine charts at a repeated eight-vertex configuration."""
    points = [(0,0),(1,2),(3,7),(6,1),(2,5),(9,4),(5,8),(8,3)]
    rows = [[0]*(2*n) for _ in range(2*n)]
    def rule(quad):
        return cross(cross(quad[0],quad[1]),cross(quad[2],quad[3]))
    for j in range(n):
        ids = [(j+offset)%n for offset in offsets]
        quad = [(*points[k%8],1) for k in ids]
        image = rule(quad)
        denom = int(image[2]) % prime
        require(denom != 0, "image outside test chart")
        for slot, idx in enumerate(ids):
            for col, vec in enumerate(((1,0,0),(0,1,0))):
                perturbed = quad.copy()
                perturbed[slot] = vec
                deriv = rule(perturbed)
                for row in range(2):
                    num = int(deriv[row]*image[2]-image[row]*deriv[2])
                    rows[2*j+row][2*idx+col] = num*pow(denom,-2,prime)%prime
    matrix = sp.Matrix(rows).to_DM().convert_to(sp.GF(prime))
    return int(matrix.det()) % prime


def iterated_line_degrees():
    """Restrict the plane dynamics to one line over F_1009 and cancel each time."""
    _, t = ring("t",sp.GF(1009))
    a,b,c = 3+2*t, 5+7*t, 11+19*t
    degrees = []
    for _ in range(4):
        p,q,r = a*a+a*b-a*c, a*b+b*b+b*c, -a*c+b*c+c*c
        d,e,h = -2*a*b, a*a+a*c-b*b+b*c, a*a+a*c+b*b-b*c
        triple = r*(p*d+q*e), r*(p*e-q*d), h*(p*p+q*q)
        divisor = triple[0].gcd(triple[1]).gcd(triple[2])
        a,b,c = (entry.exquo(divisor) for entry in triple)
        degrees.append(max(entry.degree() for entry in (a,b,c)))
    require(degrees == [6,24,96,384], "direct degree check on a line")
    return degrees


if __name__ == "__main__":
    print("Python",sys.version.split()[0],"/ SymPy",sp.__version__)
    first,second = construct()
    fibers(first)
    critical_curves(first,second)
    congruences()
    print("5. Periodic differentials at the rational test configuration:")
    for n, offsets, expected in ((8,(0,1,2,5),81),(16,(0,1,2,13),90),
                                 (24,(0,1,2,13),91)):
        det = periodic_example(n,offsets)
        require(det == expected, "periodic Jacobian certificate")
        print(f"   n={n}, offsets={offsets}, det(dT) mod 101 = {det}.")
    print("6. Direct iteration on a line over F_1009:",iterated_line_degrees())
    print("ALL EXACT CERTIFICATES PASSED")

