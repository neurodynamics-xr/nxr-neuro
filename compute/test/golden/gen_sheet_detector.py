"""Golden generator of the sheet detector (nxr::geometry::lattice_sheets, the pipeline `sheet_detection`): the gap-width prototype's formulas (gw.py monogenic_bank, hessian_bank, ridge_mask,
run.py mass_lookup and the width at the reference scale) written on a synthetic phantom of a curved dark sheet, with numpy and scipy only. Prints the golden text to stdout:

    python3 gen_sheet_detector.py > sheet_detector_golden.txt

The phantom (a plane of cerebrospinal fluid of width W between grey matter, bent along y, seen through a Gaussian blur and a voxel box, on a 24^3 lattice of 1 mm voxels) is the same formula
as the C++ test's. Every value is stated here and nowhere else; the C++ test reads them from the golden's header.
"""
import numpy as np
import scipy.fft as sfft
from scipy import ndimage as ndi
from scipy.special import erf

N, UP = 24, 48                     # lattice points a side, read lattice points a side (0.5 mm voxels)
I_GM, I_CSF = 0.62, 0.20
W = 1.0                            # the sheet's width (mm)
CENTRE, BEND = 11.7, 1.2           # the sheet's mean position along axis 0 and the amplitude of its bend along axis 1 (mm)
SIGMA_B = np.sqrt(0.35 ** 2 + 1.0 / 12.0)    # the blur of the volume: point spread and voxel box
WAVELENGTHS = [2.0, 2.5, 3.2, 4.0, 5.0, 6.3]
KAPPA = 0.55
NOISE_SIGMA, NOISE_MULTIPLE = 0.003, 3.0
REGULARISATION, TIE_BREAK = 1e-3, 1e-3
STRUCTURE_SIGMA, SUPPRESSION_STEP, THRESHOLD = 1.0, 0.5, 0.02
SIGMAS = np.geomspace(0.45, 1.6, 8)
REFERENCE_SIGMA = SIGMAS[4]
LOWPASS_SIGMA, PROBE, MIN_CONTRAST, LOOKUP = 0.6, 1.6, 1e-3, 400
OUTSIDE_RATIO = I_CSF / I_GM


def phantom():
    x = np.arange(N, dtype=float)
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    c = CENTRE + BEND * np.sin(2 * np.pi * Y / N)
    a, b = c - W / 2, c + W / 2
    s = np.sqrt(2) * SIGMA_B
    return I_GM + (I_CSF - I_GM) * 0.5 * (erf((X - a) / s) - erf((X - b) / s))


def embed_matrix():
    E = np.zeros((UP, N))
    for n in range(N):
        m = n if n < N // 2 else n - N
        if m == -N // 2:
            E[(N // 2) % UP, n] += 0.5
            E[(-N // 2) % UP, n] += 0.5
        else:
            E[m % UP, n] = 1.0
    return E


def upsample(V):
    E = embed_matrix()
    F = sfft.fftn(V)
    F = np.einsum("ia,ajk->ijk", E, F)
    F = np.einsum("jb,ibk->ijk", E, F)
    F = np.einsum("kc,ijc->ijk", E, F)
    return sfft.ifftn(F).real * (UP / N) ** 3


def main():
    V = phantom()
    U = np.minimum(upsample(V), I_GM)                       # clipped at the read lattice, at the grey-matter level
    Uf = sfft.rfftn(U)
    fx = sfft.fftfreq(UP, d=0.5)
    fz = sfft.rfftfreq(UP, d=0.5)
    kx, ky, kz = fx[:, None, None], fx[None, :, None], fz[None, None, :]
    k2 = kx ** 2 + ky ** 2 + kz ** 2
    kn = np.sqrt(k2)
    f1 = sfft.fftfreq(N, d=1.0)
    k1 = np.sqrt(f1[:, None, None] ** 2 + f1[None, :, None] ** 2 + f1[None, None, :] ** 2)
    read = lambda gain: sfft.irfftn(Uf * gain, s=(UP,) * 3)
    k = np.maximum(kn, 1e-9)
    ka = [kx, ky, kz]
    D = np.zeros((UP,) * 3)
    A = np.zeros((UP,) * 3)
    T = np.zeros((6, UP, UP, UP))
    for lam in WAVELENGTHS:
        k0 = 1.0 / lam
        G = np.exp(-(np.log(k / k0) ** 2) / (2 * np.log(KAPPA) ** 2)); G[0, 0, 0] = 0
        f = read(G)
        R = [read(G * 1j * ka[a] / k) for a in range(3)]
        o = np.sqrt(R[0] ** 2 + R[1] ** 2 + R[2] ** 2)
        g1 = np.exp(-(np.log(np.maximum(k1, 1e-9) / k0) ** 2) / (2 * np.log(KAPPA) ** 2)); g1[0, 0, 0] = 0
        tn = NOISE_MULTIPLE * NOISE_SIGMA * np.sqrt(np.mean(g1 ** 2))
        D += np.maximum(-f - o - tn, 0)
        A += np.sqrt(f ** 2 + o ** 2)
        for c, (a, b) in enumerate([(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]):
            T[c] += R[a] * R[b]
    Gs = np.exp(-2 * np.pi ** 2 * STRUCTURE_SIGMA ** 2 * k2)
    Ts = [sfft.irfftn(sfft.rfftn(T[c]) * Gs, s=(UP,) * 3) for c in range(6)]
    PC = D / (A + REGULARISATION)
    score = PC + TIE_BREAK * D / D.max()
    M = np.empty(PC.shape + (3, 3))
    M[..., 0, 0], M[..., 1, 1], M[..., 2, 2] = Ts[0], Ts[1], Ts[2]
    M[..., 0, 1] = M[..., 1, 0] = Ts[3]; M[..., 0, 2] = M[..., 2, 0] = Ts[4]; M[..., 1, 2] = M[..., 2, 1] = Ts[5]
    w, v = np.linalg.eigh(M)
    normal = v[..., :, 2]                                    # [UP, UP, UP, 3]
    idx = np.indices(PC.shape).reshape(3, -1).astype(float)
    step = SUPPRESSION_STEP / 0.5                            # voxels of the read lattice
    ahead = ndi.map_coordinates(score, idx + step * normal.reshape(-1, 3).T, order=1, mode="nearest").reshape(PC.shape)
    behind = ndi.map_coordinates(score, idx - step * normal.reshape(-1, 3).T, order=1, mode="nearest").reshape(PC.shape)
    position = (PC > THRESHOLD) & (score > 0) & (score >= ahead) & (score >= behind)
    # width at the reference scale: the Hessian's largest eigenvalue (un-normalised) over the contrast, through the mass table
    s = REFERENCE_SIGMA
    G = np.exp(-2 * np.pi ** 2 * s ** 2 * k2) * (-(2 * np.pi) ** 2)
    comps = [read(G * ka[a] * ka[b]) for a, b in [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]]
    H = np.empty(PC.shape + (3, 3))
    H[..., 0, 0], H[..., 1, 1], H[..., 2, 2] = comps[0], comps[1], comps[2]
    H[..., 0, 1] = H[..., 1, 0] = comps[3]; H[..., 0, 2] = H[..., 2, 0] = comps[4]; H[..., 1, 2] = H[..., 2, 1] = comps[5]
    l1 = np.linalg.eigvalsh(H)[..., 2]
    lowpass = read(np.exp(-2 * np.pi ** 2 * LOWPASS_SIGMA ** 2 * k2))
    probe = PROBE / 0.5
    g1 = ndi.map_coordinates(lowpass, idx + probe * normal.reshape(-1, 3).T, order=1, mode="nearest").reshape(PC.shape)
    g2 = ndi.map_coordinates(lowpass, idx - probe * normal.reshape(-1, 3).T, order=1, mode="nearest").reshape(PC.shape)
    dI = np.maximum(0.5 * (g1 + g2) * (1 - OUTSIDE_RATIO), MIN_CONTRAST)
    st = np.sqrt(s ** 2 + SIGMA_B ** 2)
    ww = np.linspace(0, 2 * st, LOOKUP)
    val = ww / st ** 2 * np.exp(-ww ** 2 / (8 * st ** 2)) / (st * np.sqrt(2 * np.pi))
    width = np.interp(np.maximum(l1, 0) / dI, val, ww)
    print("# the golden of the sheet detector: nxr gen_sheet_detector.py (numpy %s, scipy %s)" % (np.__version__, __import__("scipy").__version__))
    print("# counts %d read %d width %.17g centre %.17g bend %.17g sigma_b %.17g reference_sigma %.17g" % (N, UP, W, CENTRE, BEND, SIGMA_B, REFERENCE_SIGMA))
    pts = np.argwhere(position)
    print("positions %d" % len(pts))
    for i, j, k in pts:
        print("p %d %d %d %.12e %.12e %.12e" % (i, j, k, PC[i, j, k], score[i, j, k], width[i, j, k]))
    for j, k in [(0, 0), (12, 5), (30, 41)]:
        print("line %d %d" % (j, k))
        print(" ".join("%.12e" % PC[i, j, k] for i in range(UP)))
        print(" ".join("%.12e" % width[i, j, k] for i in range(UP)))


main()
