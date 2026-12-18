"""Golden generator for repairWhitePial's smoothing fallback (nxr::geometry::surface_repair, library row L-M29).

The prototype (2026-12-17, the barrier study's round 2): repairWhitePial left white-pial crossings in two of four cases, every vertex on its right side and no face
crossing its own surface; a smoothing start embedded them. Here the smoothing acts on the CROSSING PATCHES only: the vertices of the faces that cross (a face
crossing its own surface or the other surface) and the vertices on the wrong side, grown by `rings` rings; an implicit umbrella-Laplacian smoothing of the patch
(I + t L) x = x0 with L = I - D^-1 A, the vertices outside the patch fixed, for t in `times` in turn, each time from the passes' result and followed by the
passes again; the first time that leaves nothing is kept.

The synthetic pair is the study's clean pair (R = 60 mm, a smooth fold of 3.6 mm, a pial 2 to 3.4 mm out along the vertex normals) on an icosphere of level 3,
with Gaussian noise on both surfaces: the study's case 3 (its noise case); the heavier noise stands in for its case 2, whose grooves are not reproduced.

Run (needs numpy, scipy and nxr_neuro):   python3 gen_repair_smoothing.py > repair_smoothing_golden.txt
Format: the golden_io.h reader's, `name rows cols` then the values.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
import nxr_neuro.compute.geometry as G
from gen_nested_shells import icosphere

GAP = 0.1
RINGS = 2
TIMES = (0.001, 1.0, 4.0)     # the first leaves the crossings: a time that is too small is passed over
CASES = ((0.8, 7), (1.5, 8))  # (noise in mm per coordinate, seed)


def smooth_field(u, rng, kmin, kmax, nwaves=24):
    out = np.zeros(len(u))
    for _ in range(nwaves):
        w = rng.normal(size=3)
        w /= np.linalg.norm(w)
        out += np.cos(rng.uniform(kmin, kmax) * (u @ w) + rng.uniform(0, 2 * np.pi))
    return out / out.std()


def clean_pair(level, seed=1, R=60.0, a=0.06):
    rng = np.random.default_rng(seed)
    u, faces = icosphere(level)
    white = R * (1 + a * smooth_field(u, rng, 6, 14))[:, None] * u
    thick = 3.0 + np.clip(smooth_field(u, rng, 1, 3, 6) / 1.8, -1, 1)
    return white, white + thick[:, None] * G.vertexNormals(white, faces), faces


def adjacency(nv, f):
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = np.concatenate([e, e[:, ::-1]])
    A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(nv, nv)).tocsr()
    A.data[:] = 1
    return A


def crossing_state(w, p, f):
    """the faces that cross (their own surface, or the other surface), the vertices on the wrong side; the counts"""
    nf = len(f)
    U = np.vstack([w, p])
    UF = np.vstack([f, f + len(w)]).astype(np.int32)
    sw = np.asarray(G.selfIntersections(w, f), bool)
    sp_ = np.asarray(G.selfIntersections(p, f), bool)
    su = np.asarray(G.selfIntersections(U, UF), bool)
    white_faces, pial_faces = su[:nf] & ~sw, su[nf:] & ~sp_   # a face of either surface that crosses the other and not its own
    between = white_faces | pial_faces
    wout = np.asarray(G.outside(w, p, f), bool)
    pin = ~np.asarray(G.outside(p, w, f), bool)
    bad = sw | sp_ | between
    vertices = np.zeros(len(w), bool)
    vertices[f[bad].ravel()] = True
    vertices |= wout | pin
    counts = [int(sw.sum()), int(sp_.sum()), int(white_faces.sum() + pial_faces.sum()), int(wout.sum()), int(pin.sum())]
    return vertices, counts


def patch_smooth(x, A, patch, t):
    d = np.asarray(A.sum(1)).ravel()
    L = sp.eye(len(x)) - sp.diags(1 / d) @ A
    M = (sp.eye(len(x)) + t * L).tocsr()
    inside, outside = np.where(patch)[0], np.where(~patch)[0]
    out = x.copy()
    out[inside] = spl.spsolve(M[inside][:, inside].tocsc(), x[inside] - M[inside][:, outside] @ x[outside])
    return out


def repair(w, p, f):
    r = G.repairWhitePial(w, p, f, GAP, 100, 4)
    return np.asarray(r["white"]), np.asarray(r["pial"]), len(r["passes"])


def with_fallback(w, p, f):
    w1, p1, passes = repair(w, p, f)
    vertices, counts = crossing_state(w1, p1, f)
    after_passes = counts
    if sum(counts) == 0:
        return w1, p1, passes, 0.0, 0, after_passes, counts
    A = adjacency(len(w), f)
    patch = vertices.copy()
    for _ in range(RINGS):
        patch = patch | ((A @ patch.astype(float)) > 0)
    for t in TIMES:
        w2, p2, again = repair(patch_smooth(w1, A, patch, t), patch_smooth(p1, A, patch, t), f)
        _, counts2 = crossing_state(w2, p2, f)
        if sum(counts2) == 0:
            return w2, p2, passes + again, t, int(patch.sum()), after_passes, counts2
    raise RuntimeError("no time in the list leaves the pair embedded")


def emit(name, a, digits=17):
    a = np.atleast_2d(np.asarray(a, float))
    print(name, a.shape[0], a.shape[1])
    for row in a:
        print(" ".join(("%." + str(digits) + "g") % v for v in row))


if __name__ == "__main__":
    w, p, f = clean_pair(3)
    emit("gap", [GAP])
    emit("rings", [RINGS])
    emit("times", [TIMES])
    emit("case_count", [len(CASES)])
    emit("faces", f, 9)
    for k, (sigma, seed) in enumerate(CASES):
        rng = np.random.default_rng(seed)
        wn = np.round(w + rng.normal(0, sigma, w.shape), 9)
        pn = np.round(p + rng.normal(0, sigma, p.shape), 9)
        _, before = crossing_state(wn, pn, f)
        ww, pp, passes, t, patch, after_passes, after = with_fallback(wn, pn, f)
        emit("white_%d" % k, wn, 12)
        emit("pial_%d" % k, pn, 12)
        emit("before_%d" % k, [before])            # white self, pial self, between, white outside, pial inside
        emit("after_passes_%d" % k, [after_passes])
        emit("time_%d" % k, [t])
        emit("patch_%d" % k, [patch])
        emit("after_%d" % k, [after])
        emit("white_sum_%d" % k, [ww.sum(0)])
        emit("pial_sum_%d" % k, [pp.sum(0)])
