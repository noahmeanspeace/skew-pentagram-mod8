import sympy as s
from math import gcd
x,y,z,a,b=s.symbols("x y z a b")
def wedge(u,v):
    return tuple(s.expand(u[(j+1)%3]*v[(j+2)%3]-u[(j+2)%3]*v[(j+1)%3]) for j in range(3))
def primitive(t):
    g=s.gcd_list(t)
    return tuple(s.cancel(c/g).expand() for c in t)
def normalize(t,u):
    A,B,C=t; D,E,H=u
    return primitive([C*(A*D+B*E),C*(A*E-B*D),H*(A*A+B*B)])
vertices=[(1,0,1),(x,y,z),(0,1,1),(-y,x,z),(-1,0,1),(-x,-y,z),(0,-1,1),(y,-x,z)]
def vertex(j):
    A,B,C,D=[vertices[(j+k)%8] for k in [0,1,2,5]]
    return wedge(wedge(A,B),wedge(C,D))
F=normalize(vertex(0),vertex(1))
G=normalize(vertex(1),vertex(2))
def affine(triple):
    return tuple(p.subs(z,1) for p in triple)
if __name__=='__main__':
 print('vertex',vertex(0),vertex(1),flush=True)
 print('F/G',[[s.factor(p) for p in v] for v in [F,G]],flush=True)
 J=s.factor_list(s.det(s.Matrix(F).jacobian([x,y,z])).expand())
 print('J',[(s.Poly(k,x,y,z).total_degree(),str(k)[:90]) for k,e in J[1]],flush=True)
 U,V,W=affine(F)
 R=s.resultant(U-a*W,V-b*W,x)
 cs=s.factor_list(R)
 print('R',[(s.degree(p,y),s.degree(p,a),s.degree(p,b),e,str(p)[:320]) for p,e in cs[1]],flush=True)

