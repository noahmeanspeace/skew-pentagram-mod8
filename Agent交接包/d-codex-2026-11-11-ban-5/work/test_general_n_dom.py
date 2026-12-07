import sympy as sp

# Wait: In Lemma 4.8, for T_{0,b,c,d}, p_{i+d} = p_i made v'_i = p_i!
# What if for T_{0,1,2,4}, we have spans |4-0|=4, |2-0|=2, |4-1|=3, |2-1|=1!
# What if for T_{0,1,2,5}, we have spans |5-0|=5 AND |5-1|=4!!
# WAIT A SECOND!! LOOK AT T_{0,1,2,5}!!
# T_{0,1,2,5} has BOTH span d - a = 5 AND span d - b = 5 - 1 = 4!!
# Every integer n >= 12 (and for 2k: 2k = 8 has 4|8; 2k = 10 has 5|10; 2k = 12 has 4|12; 2k = 14... wait: 4 and 5 only divide multiples of 4 or 5, what about n = 14?)
# Can we glue 4-blocks and 5-blocks, OR test a polygon with vertices on TWO lines / generic rational points?
# Wait: Let's check what happens if p = (p_1, ..., p_n) has p_1, p_2, p_3, p_4 in GLP and p_5 = p_1, p_6 = p_2, ..., what happens at the seam?

def check_seam_polygon(params, block_seq):
    """
    Construct an n-gon by concatenating cycles of lengths in block_seq, e.g. [4, 3, 3] for n=10,
    using generic integer points for each cycle, and check if p in Dom(T) and det(dT_p) != 0!
    """
    a, b, c, d = params
    pts = []
    seed = 1
    for L in block_seq:
        cyc = []
        for j in range(L):
            x = seed + j
            y = (seed + j)**2 + 3 * (j + 1)**3
            cyc.append([sp.Integer(x), sp.Integer(y), sp.Integer(1)])
        seed += 10
        pts.extend(cyc)
    n = len(pts)
    xs = sp.symbols(f"x0:{n}")
    ys = sp.symbols(f"y0:{n}")
    sym_pts = [[xs[i], ys[i], sp.Integer(1)] for i in range(n)]
    sub_pt = {}
    for i in range(n):
        sub_pt[xs[i]] = pts[i][0]
        sub_pt[ys[i]] = pts[i][1]

    # Fast evaluation of Jacobian WITHOUT building symbolic expressions first!
    # Differentiate numerically-exact over Q via dual numbers (x + eps * dx)!
    def cross(u, v):
        return [u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0]]

    rows = [[sp.Integer(0)] * (2 * n) for _ in range(2 * n)]
    for i in range(n):
        idxs = [(i+a)%n, (i+b)%n, (i+c)%n, (i+d)%n]
        pa, pb, pc, pd = [pts[k] for k in idxs]
        l1 = cross(pa, pb)
        l2 = cross(pc, pd)
        if all(v == 0 for v in l1) or all(v == 0 for v in l2):
            return False, f"undefined line at i={i}"
        vp = cross(l1, l2)
        if vp[2] == 0:
            if vp[0] == 0 and vp[1] == 0:
                return False, f"coincident lines at i={i}"
            return False, f"infinity output at i={i}"
        # Derivative wrt each of the 4 input vertices only!
        for slot, k_idx in enumerate(idxs):
            for coord_idx in (0, 1):
                d_vec = [sp.Integer(0), sp.Integer(0), sp.Integer(0)]
                d_vec[coord_idx] = sp.Integer(1)
                if slot == 0:
                    dl1, dl2 = cross(d_vec, pb), [0, 0, 0]
                elif slot == 1:
                    dl1, dl2 = cross(pa, d_vec), [0, 0, 0]
                elif slot == 2:
                    dl1, dl2 = [0, 0, 0], cross(d_vec, pd)
                else:
                    dl1, dl2 = [0, 0, 0], cross(pc, d_vec)
                dvp = [
                    dl1[1]*l2[2] + l1[1]*dl2[2] - dl1[2]*l2[1] - l1[2]*dl2[1],
                    dl1[2]*l2[0] + l1[2]*dl2[0] - dl1[0]*l2[2] - l1[0]*dl2[2],
                    dl1[0]*l2[1] + l1[0]*dl2[1] - dl1[1]*l2[0] - l1[1]*dl2[0],
                ]
                col = 2 * k_idx + coord_idx
                rows[2 * i][col] += (dvp[0] * vp[2] - vp[0] * dvp[2])
                rows[2 * i + 1][col] += (dvp[1] * vp[2] - vp[1] * dvp[2])
    M = sp.Matrix(rows)
    return M.det() != 0, f"rank={M.rank()}/{2*n}"

if __name__ == "__main__":
    for params in [(0, 1, 2, 4), (0, 1, 2, 5)]:
        print(f"Fast exact dual-number Jacobian test for T_{params}:")
        for n in range(5, 22):
            if len({p % n for p in params}) < 4:
                continue
            ok, msg = check_seam_polygon(params, [n])
            print(f"  n={n:2d}: dominant={ok} ({msg})")
