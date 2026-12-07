from probe import *
J,K=[s.det(s.Matrix(h).jacobian([x,y,z])).expand() for h in [F,G]]
common=s.gcd(J,K)
print('common',s.factor(common),flush=True)
for h,e in s.factor_list(common)[1]:
 print('factor',s.Poly(h,x,y,z).total_degree(),e)
print('g(1,2,0)',[p.subs({x:1,y:2,z:0}) for p in G])
for vv in ([0,0,1],[1,s.I,0],[1,-s.I,0]):
 t,m=s.symbols('t m')
 coords=[t,m*t,1] if vv[2] else [1,vv[1]+t,m*t]
 q=[s.Poly(p.subs(dict(zip((x,y,z),coords)),simultaneous=True).expand(),t) for p in F]
 n=min(min(k[0] for k,c in p.terms()) for p in q if not p.is_zero)
 print('order',vv,n,'degree2 jet',[s.factor(p.nth(n)) for p in q])
print('cycle candidate')
d=s.sqrt(-3)
for sign in [1,-1]:
 X=(-1+sign*d)/2;Y=(1+sign*d)/2
 print([s.simplify(h.subs({x:X,y:Y,z:1})) for h in F])
U,V,W=affine(F)
R=s.resultant(U-a*W,V-b*W,x)
C=next(p for p,e in s.factor_list(R)[1] if p.has(a) and s.degree(p,y)==3)
print('special cubic',s.factor(C.subs({a:7,b:11})),flush=True)

