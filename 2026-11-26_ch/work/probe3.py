from probe import *
U,V,W=affine(F)
B=(x-y)*(x*x+y*y-1)-(4*(x*x+y*y)+2*x*y)
D=lambda u: B.diff(y)*u.diff(x)-B.diff(x)*u.diff(y)
print('tangent gcd',s.gcd(B,s.expand(W*D(U)-U*D(W))))
r=s.sqrt(-3)
for sign in [1,-1]:
 h=(x+y)*(x*x+y*y-z*z)+sign*2*r*x*y*z
 for eps in [1,-1]:
    P=[(-1+eps*r)/2,(1+eps*r)/2]
    print(sign,eps,[s.Poly(e-p*F[2],x,y,z,extension=r).rem(s.Poly(h,x,y,z,extension=r)).is_zero for e,p in zip(F,P)])
from itertools import permutations
orbit=set()
for u in (1,3,5,7):
 for c in range(8):
    A,B,C,D=[(c+u*t)%8 for t in (0,1,2,5)]
    for i in [(A,B),(B,A)]:
     for j in [(C,D),(D,C)]:
      orbit.update([i+j,j+i])
print('orbit',len(orbit))

