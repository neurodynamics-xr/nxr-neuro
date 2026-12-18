"""Golden generator for nxr::geometry::nested_shells (repairShells, checkShells; library row L-M29).

The prototype is the generalised gap repair for N nested closed surfaces: each shell's self-intersections removed, then, for every neighbouring pair
(inner, outer), the inner shell's vertices that are not at least `gap` inside the outer moved along the outer's normal at their closest point until
they are, and the outer's vertices not `gap` outside the inner likewise; passes until one moves nothing. It is written here in Python from the
single-surface functions of the installed nxr_neuro (removeSelfIntersections, closestPoints, outside, selfIntersections), as the orchestration the C++
function ports, so the golden is the prototype's and the C++ is held to it.

The shells are synthetic: three radial shells on icospheres (a smooth radius, 80 mm +- 3, a skull 6 +- 1 mm thick, a scalp 7 +- 1.5 mm thick), with
planted defects: the inner shell pushed through the next (a poke), the third shell pulled to ~1 mm of the second (a thin place) and a fold in the third.

Run (needs numpy and nxr_neuro):   python3 gen_nested_shells.py > nested_shells_golden.txt
Format: the golden_io.h reader's, `name rows cols` then the values.
"""
import numpy as np
import nxr_neuro.compute.geometry as G

GAP = 2.0
LEVELS = (3, 4, 4)
MM = (80.0, 6.0, 7.0)


def icosphere(n):
    t = (1 + 5 ** .5) / 2
    v = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
    f = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
                  [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]], np.int32)
    v /= np.linalg.norm(v, axis=1)[:, None]
    for _ in range(n):
        edges = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
        uniq, inv = np.unique(edges, axis=0, return_inverse=True)
        mid = v[uniq[:, 0]] + v[uniq[:, 1]]
        mid /= np.linalg.norm(mid, axis=1)[:, None]
        m = len(v) + np.arange(len(uniq))
        inv = inv.reshape(3, -1).T
        a, b, c = f[:, 0], f[:, 1], f[:, 2]
        ab, bc, ca = m[inv[:, 0]], m[inv[:, 1]], m[inv[:, 2]]
        f = np.concatenate([np.stack([a, ab, ca], 1), np.stack([b, bc, ab], 1), np.stack([c, ca, bc], 1), np.stack([ab, bc, ca], 1)]).astype(np.int32)
        v = np.concatenate([v, mid])
    return v, f


class Waves:
    def __init__(self, rng, kmin, kmax, n):
        self.w = rng.normal(size=(n, 3))
        self.w /= np.linalg.norm(self.w, axis=1)[:, None]
        self.k = rng.uniform(kmin, kmax, n)
        self.p = rng.uniform(0, 2 * np.pi, n)

    def __call__(self, u):
        return np.cos(self.k * (u @ self.w.T) + self.p).sum(1) / np.sqrt(len(self.k) / 2)


def clean_shells(seed=3):
    rng = np.random.default_rng(seed)
    f1, f2, f3 = Waves(rng, 1, 5, 12), Waves(rng, 2, 6, 10), Waves(rng, 2, 6, 10)
    r_in = lambda u: MM[0] + 3.0 * np.tanh(f1(u) / 2)
    r_out = lambda u: r_in(u) + MM[1] + 1.0 * np.tanh(f2(u) / 2)
    r_sc = lambda u: r_out(u) + MM[2] + 1.5 * np.tanh(f3(u) / 2)
    out = []
    for lev, r in zip(LEVELS, (r_in, r_out, r_sc)):
        u, f = icosphere(lev)
        out.append((r(u)[:, None] * u, f))
    return out


def near(x, direction, radius_mm):
    """the vertex nearest to the point of the given direction at the given distance from the origin"""
    p = np.array(direction, float)
    p = p * radius_mm / np.linalg.norm(p)
    return int(np.argmin(np.linalg.norm(x - p, axis=1)))


def bump(x, f, i, amount, radius):
    """the vertices within 2.4 radius of vertex i (by straight distance) moved along their normals by amount x a Gaussian weight"""
    d = np.linalg.norm(x - x[i], axis=1)
    w = np.exp(-(d / radius) ** 2) * (d < 2.4 * radius)
    return x + amount * w[:, None] * G.vertexNormals(x, f)


def fold(x, f, i, contract, lift, radius):
    d = np.linalg.norm(x - x[i], axis=1)
    w = np.exp(-(d / radius) ** 2) * (d < 2.4 * radius)
    n = G.vertexNormals(x, f)
    nc, c = n[i], x[i]
    dd = x - c
    d_par = (dd @ nc)[:, None] * nc
    d_perp = dd - d_par
    return c + d_par + d_perp * (1 - contract * w)[:, None] + lift * w[:, None] * nc


def planted(shells):
    (xi, fi), (xo, fo), (xs, fs) = [(x.copy(), f.copy()) for x, f in shells]
    c = near(xi, [55, 30, 45], 80)
    xi = bump(xi, fi, c, 10.0, 9.0)                                   # the inner shell pushed 10 mm through the 6 mm skull
    c = near(xs, [-60, -50, 30], 95)
    gap_here = G.closestPoints(xo, fo, xs[c:c + 1])["distance"][0]
    d = np.linalg.norm(xs - xs[c], axis=1)
    w = np.exp(-(d / 10.0) ** 2) * (d < 24)
    xs = xs - (gap_here - 1.0) * w[:, None] * G.vertexNormals(xs, fs)  # the third shell pulled to ~1 mm of the second
    c = near(xs, [0, -20, 92], 95)
    xs = fold(xs, fs, c, 1.8, 5.0, 11.0)                              # the third shell folded over on itself
    return [(xi, fi), (xo, fo), (xs, fs)]


def signed_to(x, tx, tf):
    c = G.closestPoints(tx, tf, x)
    out = np.asarray(G.outside(x, tx, tf), bool)
    return np.where(out, c["distance"], -c["distance"]), c


def counts(sh, gap):
    """per shell self-crossing faces; per pair crossing faces between the shells, inner not inside, outer not outside, vertices within the gap"""
    out = {"self": [int(np.sum(G.selfIntersections(x, f))) for x, f in sh], "pairs": []}
    for k in range(len(sh) - 1):
        (xa, fa), (xb, fb) = sh[k], sh[k + 1]
        sa, _ = signed_to(xa, xb, fb)
        sb, _ = signed_to(xb, xa, fa)
        U = np.vstack([xa, xb])
        F = np.vstack([fa, fb + len(xa)]).astype(np.int32)
        su = np.asarray(G.selfIntersections(U, F), bool)
        own = np.concatenate([np.asarray(G.selfIntersections(xa, fa), bool), np.asarray(G.selfIntersections(xb, fb), bool)])
        out["pairs"].append(dict(crossing=int(np.sum(su & ~own)), inner_not_inside=int(np.sum(sa > 0)), outer_not_outside=int(np.sum(sb < 0)),
                                 within_gap=int(np.sum(sa > -gap + 1e-6) + np.sum(sb < gap - 1e-6)), least=float(min((-sa).min(), sb.min()))))
    return out


def repair_gap(shells, gap, max_passes=8, max_rounds=100):
    """the prototype: removeSelfIntersections on every shell, then each pair's vertices moved along the other's normal at their closest point"""
    sh = [(x.copy(), f) for x, f in shells]
    passes = 0
    for _ in range(max_passes):
        moved = 0
        passes += 1
        for i, (x, f) in enumerate(sh):
            r = G.removeSelfIntersections(x, f, max_rounds=max_rounds)
            moved += int(r["crossing_before"])
            sh[i] = (np.asarray(r["positions"]), f)
        for k in range(len(sh) - 1):
            (xa, fa), (xb, fb) = sh[k], sh[k + 1]
            sa, ca = signed_to(xa, xb, fb)
            m = sa > -gap + 1e-6
            xa = xa.copy()
            xa[m] -= (sa[m] + gap)[:, None] * ca["normal"][m]
            sb, cb = signed_to(xb, xa, fa)
            m2 = sb < gap - 1e-6
            xb = xb.copy()
            xb[m2] += (gap - sb[m2])[:, None] * cb["normal"][m2]
            sh[k], sh[k + 1] = (xa, fa), (xb, fb)
            moved += int(m.sum() + m2.sum())
        if moved == 0:
            break
    return sh, passes


def displacement(sh, given):
    out = []
    for (x, _), (g, _) in zip(sh, given):
        d = np.linalg.norm(x - g, axis=1)
        out.append((float(d.mean()), float(np.percentile(d, 95)), float(d.max())))
    return out


def emit(name, a, digits=17):
    a = np.atleast_2d(np.asarray(a, float))
    print(name, a.shape[0], a.shape[1])
    for row in a:
        print(" ".join(("%." + str(digits) + "g") % v for v in row))


if __name__ == "__main__":
    given = planted(clean_shells())
    given = [(np.round(x, 9), f) for x, f in given]          # the golden's own digits: the C++ test starts from exactly these numbers
    before = counts(given, GAP)
    rep, passes = repair_gap(given, GAP)
    after = counts(rep, GAP)
    disp = displacement(rep, given)
    emit("gap", [GAP])
    emit("shell_count", [len(given)])
    for i, (x, f) in enumerate(given):
        emit("given_positions_%d" % i, x, 12)
        emit("faces_%d" % i, f, 9)
    emit("passes", [passes])
    emit("self_before", before["self"])
    emit("self_after", after["self"])
    for k in range(len(given) - 1):
        for tag, c in (("before", before), ("after", after)):
            p = c["pairs"][k]
            emit("pair_%d_%s" % (k, tag), [p["crossing"], p["inner_not_inside"], p["outer_not_outside"], p["within_gap"], p["least"]])
    for i, (x, _) in enumerate(rep):
        emit("repaired_sum_%d" % i, [x.sum(0)])
        emit("displacement_%d" % i, [disp[i]])
