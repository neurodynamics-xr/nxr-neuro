"""Golden generator of the generative surface fit's operations (nxr::geometry::nonuniform_fourier, the lattice gains of nxr::geometry::lattice_spectrum, the
fit of nxr::geometry::surface_fit; the pipeline `anatomy/surface_fit`): the prototype's forward model and shape derivative written with numpy only, on a
synthetic phantom (a bumpy closed surface inside another, on a 24^3 lattice of 1 mm voxels). Prints the golden text to stdout:

    python3 gen_surface_fit.py > surface_fit_golden.txt

THE FORWARD MODEL. On a lattice of N points a side, spacing h, origin o (box side L = N h), the image of the interiors of closed surfaces is
    I(x) = B(x) (c0 + c1 X_P(x) + c2 X_W(x)),   X_S = F^-1[ K(k) chi_S(k) ],
chi_S(k) = integral of the interior's indicator times e^(-2 pi i k.x): by the divergence theorem chi_S(k) = sum_a (i k_a / |k|) (1 / (2 pi |k|)) J_a(k), J the
Fourier transform of the surface measure n dA, chi_S(0) = the volume. J is the spectrum of the quadrature points (each face's area-weighted normal at the
points of a triangle rule) computed by a type-1 nonuniform FFT: Gaussian spreading onto an oversampled lattice (M points a side, at least `os` N), one FFT
an axis component, division by the Gaussian's transform, the bins of the N lattice kept. K is the acquisition gain: a Gaussian point spread
e^(-2 pi^2 sigma^2 |k|^2) (the heat gain at lambda = (2 pi |k|)^2, t = sigma^2 / 2), times the voxel box prod_a sinc(k_a h_a) when asked.

THE SHAPE DERIVATIVE. For E = 1/2 sum_j w_j (I_j - Y_j)^2, the derivative with respect to a normal displacement of vertex v is a_v (A^T R)(x_v), R = B w r and
A^T R the band-limited function with spectrum K R_hat read at the vertex by the type-2 transform (the same Gaussian, one inverse FFT on the oversampled lattice).

Everything here is in mm in the lattice's own frame (point j at o + j h). The C++ test reads the mesh, the frequencies and the values below.
"""
import math
import sys
import numpy as np

N = 24                # lattice points a side (1 mm)
H = 1.0
ORIGIN = np.array([-11.5, -11.5, -11.5])
SIGMA_PSF = 0.5       # mm
BOX = False
LEVELS = (0.20, 0.42, 0.38)   # c0 (outside), c1 (grey step), c2 (white step)
BIAS = (1.0, 0.05, -0.03, 0.02, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)   # Legendre coefficients, degree <= 2, the order of bias_terms(2)
QUAD3 = (np.array([[2 / 3, 1 / 6, 1 / 6], [1 / 6, 2 / 3, 1 / 6], [1 / 6, 1 / 6, 2 / 3]]), np.array([1 / 3] * 3))
QUAD1 = (np.array([[1 / 3, 1 / 3, 1 / 3]]), np.array([1.0]))


# ---------------------------------------------------------------- the phantom
def icosphere(level):
    t = (1 + 5 ** 0.5) / 2
    V = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    F = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6),
         (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    V = [np.array(v, float) / np.linalg.norm(v) for v in V]
    for _ in range(level):
        mid = {}
        def m(a, b):
            k = (min(a, b), max(a, b))
            if k not in mid:
                p = V[a] + V[b]; V.append(p / np.linalg.norm(p)); mid[k] = len(V) - 1
            return mid[k]
        G = []
        for a, b, c in F:
            ab, bc, ca = m(a, b), m(b, c), m(c, a)
            G += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        F = G
    return np.array(V), np.array(F, np.int64)


def bumpy(U, radius, amplitude):
    """a sphere of `radius` with a smooth bump: r = radius (1 + amplitude (x y + 0.5 z^2 - 0.3 x))"""
    x, y, z = U[:, 0], U[:, 1], U[:, 2]
    return U * (radius * (1 + amplitude * (x * y + 0.5 * z * z - 0.3 * x)))[:, None]


def phantom():
    U, F = icosphere(3)
    return bumpy(U, 6.0, 0.08), bumpy(U, 8.5, 0.08), F    # white, pial (one topology), faces (outward)


# ---------------------------------------------------------------- closed form
def exact_ft(V, F, K):
    """the closed-form Fourier transform of the interior of a closed oriented polyhedron at frequencies K [m, 3] (cycles/mm)"""
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    an = 0.5 * np.cross(b - a, c - a); A2 = 2 * np.linalg.norm(an, axis=1)
    out = np.zeros(len(K), complex)
    for j, k in enumerate(K):
        u = -2j * np.pi * k
        al, be, ga = a @ u, b @ u, c @ u
        with np.errstate(all="ignore"):
            I = np.exp(al) / ((al - be) * (al - ga)) + np.exp(be) / ((be - al) * (be - ga)) + np.exp(ga) / ((ga - al) * (ga - be))
        small = (np.abs(al - be) < 1e-3) | (np.abs(be - ga) < 1e-3) | (np.abs(ga - al) < 1e-3)
        if small.any():   # Dunavant degree 8 is overkill; the 16-point rule below, on the few near-degenerate faces
            bary, wq = dunavant()
            pts = [l[0] * a[small] + l[1] * b[small] + l[2] * c[small] for l in bary]
            I[small] = sum(w * np.exp(p @ u) for w, p in zip(wq, pts)) * 0.5
        tri = A2 * I
        out[j] = 1j / (2 * np.pi * (k @ k)) * np.sum((an @ k) / (A2 / 2) * tri)
    return out


def dunavant():
    """a symmetric triangle rule of degree 5 (7 points)"""
    a1, b1 = 0.059715871789770, 0.470142064105115
    a2, b2 = 0.797426985353087, 0.101286507323456
    bary = [[1 / 3, 1 / 3, 1 / 3], [a1, b1, b1], [b1, a1, b1], [b1, b1, a1], [a2, b2, b2], [b2, a2, b2], [b2, b2, a2]]
    w = [0.225] + [0.132394152788506] * 3 + [0.125939180544827] * 3
    return np.array(bary), np.array(w)


# ---------------------------------------------------------------- the type-1 and type-2 transforms (Gaussian gridding)
def smooth_count(n):
    """the smallest integer >= n whose prime factors are 2, 3 and 5"""
    m = int(math.ceil(n - 1e-9))
    while True:
        r = m
        for p in (2, 3, 5):
            while r % p == 0:
                r //= p
        if r == 1:
            return m
        m += 1


class Plan:
    def __init__(self, counts, spacing, origin, oversampling, width, support):
        self.N = np.array(counts); self.h = np.array(spacing, float); self.o = np.array(origin, float)
        self.L = self.N * self.h
        self.M = np.array([smooth_count(oversampling * n) for n in self.N]); self.f = self.L / self.M
        self.s = width * self.f         # the Gaussian's width a axis (mm)
        self.W = support
        self.k = [np.fft.fftfreq(self.N[0], self.h[0]), np.fft.fftfreq(self.N[1], self.h[1]), np.fft.rfftfreq(self.N[2], self.h[2])]
        self.ix = [np.round(self.k[a] * self.L[a]).astype(int) % self.M[a] for a in range(2)] + [np.round(self.k[2] * self.L[2]).astype(int)]
        g = [np.sqrt(2 * np.pi) * self.s[a] * np.exp(-2 * np.pi ** 2 * self.s[a] ** 2 * self.k[a] ** 2) for a in range(3)]
        self.ghat = g[0][:, None, None] * g[1][None, :, None] * g[2][None, None, :]

    def _kernel(self, P):
        u = (P - self.o) / self.f
        c = np.round(u).astype(int)
        off = np.arange(self.W) - self.W // 2
        idx = c[:, :, None] + off[None, None, :]
        w = np.exp(-((idx - u[:, :, None]) * self.f[None, :, None]) ** 2 / (2 * self.s[None, :, None] ** 2))
        ii = idx % self.M[None, :, None]
        return ii, w

    def spectrum(self, P, Q):
        """type 1: sum_p Q_p e^(-2 pi i k.(x_p - o)) on the N lattice's half spectrum, Q [n, c] -> [c, N0, N1, N2/2+1]"""
        ii, w = self._kernel(P)
        out = []
        for comp in range(Q.shape[1]):
            G = np.zeros(self.M)
            for a in range(self.W):
                for b in range(self.W):
                    for c in range(self.W):
                        np.add.at(G, (ii[:, 0, a], ii[:, 1, b], ii[:, 2, c]), Q[:, comp] * w[:, 0, a] * w[:, 1, b] * w[:, 2, c])
            Gh = np.fft.rfftn(G)
            out.append(Gh[np.ix_(self.ix[0], self.ix[1], self.ix[2])] * np.prod(self.f) / self.ghat)
        return np.array(out)

    def read(self, F, P):
        """type 2: (1 / prod L) sum_k F(k) e^(2 pi i k.(y - o)) at the points P, F the N lattice's half spectrum"""
        big = np.zeros((self.M[0], self.M[1], self.M[2] // 2 + 1), complex)
        big[np.ix_(self.ix[0], self.ix[1], self.ix[2])] = F / self.ghat
        G = np.fft.irfftn(big, s=tuple(self.M))   # (1 / prod M) sum_k; the Gaussian sum gives the 1 / prod f: together 1 / prod L
        ii, w = self._kernel(P)
        out = np.zeros(len(P))
        for a in range(self.W):
            for b in range(self.W):
                for c in range(self.W):
                    out += G[ii[:, 0, a], ii[:, 1, b], ii[:, 2, c]] * w[:, 0, a] * w[:, 1, b] * w[:, 2, c]
        return out


def measure_points(V, F, rule):
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    an = 0.5 * np.cross(b - a, c - a)
    bary, wq = rule
    P = np.concatenate([l[0] * a + l[1] * b + l[2] * c for l in bary])
    Q = np.concatenate([w * an for w in wq])
    return P, Q


def volume(V, F):
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    return np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0


def indicator(plan, V, F, rule=QUAD3):
    P, Q = measure_points(V, F, rule)
    J = plan.spectrum(P, Q)
    kx, ky, kz = plan.k
    K = [kx[:, None, None], ky[None, :, None], kz[None, None, :]]
    k2 = K[0] ** 2 + K[1] ** 2 + K[2] ** 2
    with np.errstate(all="ignore"):
        chi = 1j * (K[0] * J[0] + K[1] * J[1] + K[2] * J[2]) / (2 * np.pi * k2)
    chi[0, 0, 0] = volume(V - plan.o, F)
    return chi


def gain(plan, sigma, box):
    kx, ky, kz = plan.k
    k2 = kx[:, None, None] ** 2 + ky[None, :, None] ** 2 + kz[None, None, :] ** 2
    g = np.exp(-2 * np.pi ** 2 * sigma ** 2 * k2)
    if box:
        g = g * np.sinc(kx * plan.h[0])[:, None, None] * np.sinc(ky * plan.h[1])[None, :, None] * np.sinc(kz * plan.h[2])[None, None, :]
    return g


def image(plan, chi, K):
    return np.fft.irfftn(chi * K, s=tuple(plan.N)) / np.prod(plan.h)


def adjoint_read(plan, R, K, P):
    return plan.read(np.fft.rfftn(R) * K, P)


# ---------------------------------------------------------------- the bias basis and the model image
def bias_terms(deg):
    return [(i, j, k) for i in range(deg + 1) for j in range(deg + 1 - i) for k in range(deg + 1 - i - j)]


def legendre(u, d):
    return [np.ones_like(u), u, 1.5 * u * u - 0.5][d]


def bias_image(N, coef, deg=2):
    u = [np.linspace(-1, 1, n) for n in N]
    out = np.zeros(tuple(N))
    for c, (i, j, k) in zip(coef, bias_terms(deg)):
        out += c * legendre(u[0], i)[:, None, None] * legendre(u[1], j)[None, :, None] * legendre(u[2], k)[None, None, :]
    return out


def main():
    white, pial, F = phantom()
    out = sys.stdout
    out.write(f"# the golden of the generative surface fit: gen_surface_fit.py (numpy {np.__version__})\n")
    out.write(f"# lattice {N} spacing {H} origin {ORIGIN[0]} {ORIGIN[1]} {ORIGIN[2]} sigma {SIGMA_PSF} box {int(BOX)}\n")
    out.write(f"mesh {len(white)} {len(F)}\n")
    for p, q in zip(white, pial):
        out.write("v %.17g %.17g %.17g %.17g %.17g %.17g\n" % (*p, *q))
    for f in F:
        out.write("f %d %d %d\n" % tuple(f))
    # 1. the indicator spectrum at chosen bins against the closed form, for two oversamplings
    rng = np.random.default_rng(7)
    picks = [(0, 0, 1), (1, 0, 0), (0, 1, 0), (1, 2, 3), (3, 1, 2), (5, 4, 2), (N - 2, 3, 4), (7, N - 5, 6), (11, 11, 11), (2, N - 1, 9)] + [
        tuple(rng.integers(0, N, 2)) + (int(rng.integers(0, N // 2 + 1)),) for _ in range(30)]
    freqs = np.fft.fftfreq(N, H)
    kz = np.fft.rfftfreq(N, H)
    Kp = np.array([[freqs[i], freqs[j], kz[k]] for i, j, k in picks])
    exact = exact_ft(pial - ORIGIN, F, Kp)
    out.write(f"volume {volume(pial - ORIGIN, F):.17g}\n")
    for os_, width, support in ((2.0, 0.8, 7), (1.5, 0.7, 7)):
        plan = Plan((N, N, N), (H, H, H), ORIGIN, os_, width, support)
        chi = indicator(plan, pial, F)
        out.write(f"plan {os_} {width} {support} {plan.M[0]}\n")
        for (i, j, k), e in zip(picks, exact):
            s = chi[i, j, k]
            out.write("chi %d %d %d %.17g %.17g %.17g %.17g\n" % (i, j, k, e.real, e.imag, s.real, s.imag))
    # 2. the model image and the adjoint read at the vertices (oversampling 1.5), the finite difference of the energy along the normal
    plan = Plan((N, N, N), (H, H, H), ORIGIN, 1.5, 0.7, 7)
    K = gain(plan, SIGMA_PSF, BOX)
    XP, XW = image(plan, indicator(plan, pial, F), K), image(plan, indicator(plan, white, F), K)
    Bv = bias_image(plan.N, BIAS)
    I = Bv * (LEVELS[0] + LEVELS[1] * XP + LEVELS[2] * XW)
    for idx in ((3, 4, 5), (12, 12, 12), (12, 5, 17), (20, 11, 2), (6, 18, 12)):
        out.write("image %d %d %d %.17g %.17g\n" % (*idx, XP[idx], I[idx]))
    # a residual against a target image (the pial grown by 0.3 mm): R = B (I - Y)
    a, b, c = pial[F[:, 0]], pial[F[:, 1]], pial[F[:, 2]]
    an = 0.5 * np.cross(b - a, c - a)
    n = np.zeros_like(pial); np.add.at(n, F.ravel(), np.repeat(an, 3, axis=0)); area = np.zeros(len(pial))
    np.add.at(area, F.ravel(), np.repeat(np.linalg.norm(an, axis=1) / 3, 3))
    n /= np.linalg.norm(n, axis=1)[:, None]
    Y = Bv * (LEVELS[0] + LEVELS[1] * image(plan, indicator(plan, pial + 0.3 * n, F), K) + LEVELS[2] * XW)
    R = Bv * (I - Y)
    read = adjoint_read(plan, R, K, pial)
    E = lambda Vp: 0.5 * np.sum((Bv * (LEVELS[0] + LEVELS[1] * image(plan, indicator(plan, Vp, F), K) + LEVELS[2] * XW) - Y) ** 2)
    for v in (0, 17, 100, 333, 641):
        eps = 0.02
        d = np.zeros_like(pial)
        # the normal displacement of one vertex moves the volume of its fan: the derivative is c1 * a_v * read (a_v the vertex area)
        d[v] = eps * n[v]
        fd = (E(pial + d) - E(pial - d)) / (2 * eps)
        out.write("adjoint %d %.17g %.17g %.17g\n" % (v, read[v], LEVELS[1] * area[v] * read[v], fd))
    out.write(f"kappa {np.sum(K[:, 0, 0] ** 2) / (N * H * H ** 3):.17g}\n")


if __name__ == "__main__":
    main()
