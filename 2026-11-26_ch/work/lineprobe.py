from sympy.polys.rings import ring
from sympy import GF
ringp, t = ring("t",GF(1009))
for initial in [ (3+2*t,5+7*t,11+19*t) ]:
 a,b,c=initial
 for m in range(1,5):
    p=a*a+a*b-a*c
    q=a*b+b*b+b*c
    r=-a*c+b*c+c*c
    d=-2*a*b
    e=a*a+a*c-b*b+b*c
    h=a*a+a*c+b*b-b*c
    aa,bb,cc=r*(p*d+q*e),r*(p*e-q*d),h*(p*p+q*q)
    common=aa.gcd(bb).gcd(cc)
    a,b,c=(poly.exquo(common) for poly in (aa,bb,cc))
    print(m,max(poly.degree() for poly in (a,b,c)),flush=True)

