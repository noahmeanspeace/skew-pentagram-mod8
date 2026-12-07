import sympy as sp

w, xi, eps1, eps2 = sp.symbols("w xi eps1 eps2")

def cross(u, v):
    return [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ]

def compute_fourier_symbol(a, b, c, d):
    """
    Regular n-gon in eigen-coordinates:
      R_w([U : V : W]) = [w * U : w^(-1) * V : W], where w = exp(2*pi*i / n).
      Base vertex p_j = R_w^j([1 : 1 : 1]) = [w^j : w^(-j) : 1] = [w^(2j) : 1 : w^j].
    Perturb in R_w-equivariant tangent frame at p_j:
      p_j(eps) = R_w^j( [1 + eps1 * xi^j : 1 + eps2 * xi^j : 1] ),
    where xi (with xi^n = 1) is the Bloch/Fourier multiplier!
    Since T commutes with R_w and shifts, (dT_p)(mode xi) maps mode xi to mode xi
    via a 2x2 matrix M(w, xi) computed at j = 0 ONLY!!
    """
    def pt(k):
        # R_w^k applied to [1 + eps1*xi^k, 1 + eps2*xi^k, 1], cleared of negative powers by multiplying w^k:
        # Wait: keep positive powers of w by shifting indices if needed (here a,b,c,d >= 0)!
        u_k = w**(2 * k) * (1 + eps1 * xi**k)
        v_k = 1 + eps2 * xi**k
        w_k = w**k
        return [u_k, v_k, w_k]

    pa, pb, pc, pd = pt(a), pt(b), pt(c), pt(d)
    l1 = cross(pa, pb)
    l2 = cross(pc, pd)
    vp = cross(l1, l2)

    # Unperturbed output at j = 0:
    vp0 = [sp.expand(e.subs({eps1: 0, eps2: 0})) for e in vp]
    print(f"\n=== Fourier Jacobian Analysis for T_{(a,b,c,d)} at Regular n-gon ===")
    print("Unperturbed output vp0 =", [sp.factor(e) for e in vp0])
    # Notice vp0 = [A0, B0, C0]. In local chart (U/W, V/W) at vp0:
    # Let u_out = vp[0] / vp[2], v_out = vp[1] / vp[2].
    # Up to nonzero scalar 1 / C0^2, the 2x2 Jacobian wrt (eps1, eps2) at eps1=eps2=0 has entries:
    #   J_{0, r} = d(vp[0])/d(eps_r)*C0 - A0*d(vp[2])/d(eps_r)
    #   J_{1, r} = d(vp[1])/d(eps_r)*C0 - B0*d(vp[2])/d(eps_r)
    # And C0 != 0 ensures p in Dom(T) AND vp0 lies in the affine chart W != 0!
    A0, B0, C0 = vp0
    M = sp.zeros(2, 2)
    for r, ep in enumerate((eps1, eps2)):
        dv0 = sp.expand(sp.diff(vp[0], ep).subs({eps1: 0, eps2: 0}))
        dv1 = sp.expand(sp.diff(vp[1], ep).subs({eps1: 0, eps2: 0}))
        dv2 = sp.expand(sp.diff(vp[2], ep).subs({eps1: 0, eps2: 0}))
        M[0, r] = sp.expand(dv0 * C0 - A0 * dv2)
        M[1, r] = sp.expand(dv1 * C0 - B0 * dv2)

    det_M = sp.expand(M.det())
    print("C0 factored =", sp.factor(C0))
    print("det(M(w, xi)) factored =", sp.factor(det_M))
    # Check for which roots of unity (w = primitive n-th root, xi^n = 1) det_M can vanish!!
    _, facs = sp.factor_list(det_M)
    print("Irreducible factors of det(M(w, xi)) over Q:")
    for fac, mult in facs:
        print(f"  mult={mult}: {fac}")

if __name__ == "__main__":
    compute_fourier_symbol(0, 2, 1, 4)
    compute_fourier_symbol(0, 1, 2, 4)
    compute_fourier_symbol(0, 1, 2, 5)
