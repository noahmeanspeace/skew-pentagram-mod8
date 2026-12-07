import sympy as sp
from explore_c2k import extract_c8_xyz, extract_c2k_symbolic_z, poly_quo_list, X, Y, Z, U, V, W, z

t, u, v, m = sp.symbols("t u v m")

def poly1d_mul(a, b, p):
    res = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai:
            for j, bj in enumerate(b):
                res[i + j] = (res[i + j] + ai * bj) % p
    return res

def poly1d_pow(a, e, p):
    res = [1]
    base = a
    while e > 0:
        if e & 1:
            res = poly1d_mul(res, base, p)
        e >>= 1
        if e:
            base = poly1d_mul(base, base, p)
    return res

def poly1d_gcd(a, b, p):
    def strip(x):
        while len(x) > 1 and x[-1] == 0:
            x.pop()
        return x
    a = strip(a[:])
    b = strip(b[:])
    while len(b) > 1 or b[0] != 0:
        inv_lead = pow(b[-1], p - 2, p)
        while len(a) >= len(b) and (len(a) > 1 or a[0] != 0):
            shift = len(a) - len(b)
            fac = (a[-1] * inv_lead) % p
            if fac:
                for idx in range(len(b)):
                    a[shift + idx] = (a[shift + idx] - fac * b[idx]) % p
            strip(a)
        a, b = b, a
    return a

def poly1d_quo(a, g, p):
    a = a[:]
    while len(a) > 1 and a[-1] == 0:
        a.pop()
    while len(g) > 1 and g[-1] == 0:
        g.pop()
    if len(g) == 1:
        inv = pow(g[0], p - 2, p)
        return [(c * inv) % p for c in a]
    out = [0] * (len(a) - len(g) + 1)
    inv_lead = pow(g[-1], p - 2, p)
    for shift in range(len(out) - 1, -1, -1):
        c = (a[shift + len(g) - 1] * inv_lead) % p
        out[shift] = c
        if c:
            for j in range(len(g)):
                a[shift + j] = (a[shift + j] - c * g[j]) % p
    return out

def check_generic_line_degrees():
    print("=== Checking Exact Symbolic Degree on Generic Line for C_{2k,RS} ===")
    p = 65521
    g_prim = sp.primitive_root(p)
    for params in [(0, 2, 1, 4), (0, 1, 2, 4), (0, 1, 2, 5)]:
        fz, _, _, _ = extract_c2k_symbolic_z(*params)
        print(f"\nParams {params}:")
        for k in [3, 4, 5, 6, 7, 8, 9, 10, 12]:
            zk = pow(g_prim, (p - 1) // k, p)
            fp_list = [sp.Poly(sp.expand(e.subs(z, zk)), U, V, W, modulus=p) for e in fz]
            g_uvw = sp.gcd(sp.gcd(fp_list[0], fp_list[1]), fp_list[2])
            fp_clean = [fp.quo(g_uvw) for fp in fp_list]
            terms_list = [[(i, j, l_e, int(c) % p) for (i, j, l_e), c in fp.terms()] for fp in fp_clean]
            cur = [[2, 1], [5, 3], [19, 7]]  # 2 + t, 5 + 3t, 19 + 7t (generic line missing [1:0:0],[0:1:0],[0:0:1] at t=inf)
            degs_exact = []
            for step in range(1, 5):
                d_cur = max(len(c) - 1 for c in cur)
                # precompute powers of cur[0], cur[1], cur[2]
                max_exp = fp_clean[0].total_degree()
                if d_cur * max_exp > 1500:
                    break
                pows = [[ [1] ] for _ in range(3)]
                for idx_c in range(3):
                    pows[idx_c] = [[1]]
                    for _ in range(max_exp):
                        pows[idx_c].append(poly1d_mul(pows[idx_c][-1], cur[idx_c], p))
                nxt = []
                for tms in terms_list:
                    acc = [0] * (d_cur * max_exp + 1)
                    for i, j, l_e, coeff in tms:
                        prod = poly1d_mul(poly1d_mul(pows[0][i], pows[1][j], p), pows[2][l_e], p)
                        for idx_p, val_p in enumerate(prod):
                            acc[idx_p] = (acc[idx_p] + coeff * val_p) % p
                    # pad to homogeneous degree d_cur * max_exp (in case t=inf had cancellation, track homogenizing power of s!)
                    nxt.append(acc)
                # Check cancellation at s=0 (leading terms in t):
                top_deg = d_cur * max_exp
                s_cancel = 0
                while s_cancel <= top_deg and all((len(nx) <= top_deg - s_cancel or nx[top_deg - s_cancel] == 0) for nx in nxt):
                    s_cancel += 1
                g_t = poly1d_gcd(poly1d_gcd(nxt[0], nxt[1], p), nxt[2], p)
                cur = [poly1d_quo(nx, g_t, p) for nx in nxt]
                true_d = top_deg - s_cancel - (len(g_t) - 1)
                # ensure cur arrays have exact length true_d + 1
                for idx_c in range(3):
                    if len(cur[idx_c]) < true_d + 1:
                        cur[idx_c] += [0] * (true_d + 1 - len(cur[idx_c]))
                    else:
                        cur[idx_c] = cur[idx_c][:true_d + 1]
                degs_exact.append(true_d)
            print(f"  k={k:2d} (2k={2*k:2d}): gcd_UVW_deg={g_uvw.total_degree()}, exact deg(f^1..f^{len(degs_exact)}) = {degs_exact}")

def analyze_blowups_symbolic():
    print("\n=== Analyzing Blowup & Pullback for T_{0,1,2,4} and T_{0,1,2,5} on C_{8,RS} ===")
    for params in [(0, 1, 2, 4), (0, 1, 2, 5)]:
        print("\n" + "=" * 68)
        print(f"CASE T_{params} on C_{{8,RS}}")
        fz, _, _, _ = extract_c2k_symbolic_z(*params)
        f_uvw = [sp.Poly(sp.expand(e.subs(z, sp.I)), U, V, W, domain="QQ_I") for e in fz]
        g_all = sp.gcd(sp.gcd(f_uvw[0], f_uvw[1]), f_uvw[2])
        f_uvw = [p.quo(g_all).as_expr() for p in f_uvw]
        for idx, fi in enumerate(f_uvw):
            print(f"  F_{idx}(U,V,W) =", sp.Poly(fi, U, V, W, domain="QQ_I").factor_list())

        # Check multiplicities at coordinate points p1=[0:0:1], p2=[0:1:0], p3=[1:0:0]
        pts = [
            ("p1=[0:0:1] ([0:0:1] in XYZ)", {U: u, V: v, W: 1}),
            ("p2=[0:1:0] ([1:i:0] in XYZ)", {U: u, V: 1, W: v}),
            ("p3=[1:0:0] ([1:-i:0] in XYZ)", {U: 1, V: u, W: v}),
        ]
        for pname, psub in pts:
            ms = []
            for fi in f_uvw:
                pl = sp.Poly(sp.expand(fi.subs(psub)), u, v, domain="QQ_I")
                ms.append(min(sum(mon) for mon in pl.monoms()))
            print(f"  mult at {pname}: {ms} -> min = {min(ms)}")

        # Check images of E1, E2, E3:
        charts = [
            ("E1 at p1=[0:0:1]", {U: u, V: u*m, W: 1}),
            ("E2 at p2=[0:1:0]", {U: u, V: 1, W: u*m}),
            ("E3 at p3=[1:0:0]", {U: 1, V: u, W: u*m}),
        ]
        for cname, csub in charts:
            subbed = [sp.Poly(sp.expand(fi.subs(csub)), u, m, domain="QQ_I") for fi in f_uvw]
            ords = [min(mon[0] for mon in pl.monoms()) for pl in subbed]
            m_ord = min(ords)
            rem_u0 = [sp.simplify((pl.as_expr() / u**m_ord).subs(u, 0)) for pl in subbed]
            print(f"  {cname}: vanishing orders in u = {ords} (min={m_ord}), image in P^2 = {rem_u0}")
            # If image is a coordinate point (two zeros), compute blowup coordinate!
            zero_idx = [idx for idx, val in enumerate(rem_u0) if val == 0]
            if len(zero_idx) == 2:
                i0, i1 = zero_idx
                # ratio of the two vanishing coordinates at u=0!
                # Wait: check their orders in u!
                print(f"    -> maps into exceptional divisor! Ratio F_{i0}/F_{i1} at u->0:")
                rat = sp.simplify((subbed[i0].as_expr() / subbed[i1].as_expr()).subs(u, 0))
                print(f"       ratio = {rat}")

if __name__ == "__main__":
    check_generic_line_degrees()
    analyze_blowups_symbolic()
