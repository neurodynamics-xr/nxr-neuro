"""Golden of the multi-shell sphere's EEG potential (nxr::meeg eegSphereGain, EegApproximation::Series; library row L-M32), from synthetic data only.

The coefficients f_n of the shells' transfer-matrix recursion are MNE-Python's (mne.bem._fwd_eeg_get_multi_sphere_model_coeffs); the potential is the series of
Legendre polynomials (Zhang, Phys. Med. Biol. 40:335-349, 1995) summed here with SciPy's associated Legendre functions:

    V(r) = 1 / (4 pi sigma_N R^2) sum_n (2n+1)/n (b/R)^(n-1) f_n [ n (Q . q) P_n(c) + (Q . (e - c q)) P_n'(c) ]

for a dipole Q at b q (q a unit vector) and an electrode at R e on the outer sphere, c = q . e, P_n'(c) = -P_n^1(c) / sqrt(1 - c^2) (SciPy's P_n^1 carries the
Condon-Shortley phase). Checked against the closed form of one homogeneous sphere (Frank 1952) before it is written.

The cases are the conforming-mesh comparison's: three shells (74.8, 79.05, 85 mm; 0.33, 0.0042, 0.33 S/m) and four shells (MNE-Python's default relative radii
0.90, 0.92, 0.97, 1 of 90 mm; 0.33, 1.0, 0.004, 0.33 S/m); two dipoles each; 60 electrodes on the outer sphere spread by the golden angle over its upper part.

Run (with MNE-Python and SciPy): python gen_multishell_series_golden.py multishell_series_golden.txt
"""
import sys

import numpy as np
from scipy.special import lpmv, eval_legendre

from mne.bem import _fwd_eeg_get_multi_sphere_model_coeffs as multi_sphere_coeffs

TERMS = 400


def cap(n, radius):
    k = np.arange(n) + 0.5
    z = 1 - 1.2 * k / n
    r = np.sqrt(1 - z * z)
    phi = (k - 0.5) * 2.399963229728653
    return radius * np.column_stack([r * np.cos(phi), r * np.sin(phi), z])


def series(radii, sigmas, dipole, moment, electrodes):
    R = radii[-1]
    f = multi_sphere_coeffs(dict(layers=[dict(rel_rad=r / R, sigma=s) for r, s in zip(radii, sigmas)]), TERMS + 1)   # f_1 .. f_TERMS (1 for one shell)
    f = np.broadcast_to(np.asarray(f, float), (TERMS,))
    b = np.linalg.norm(dipole)
    q = dipole / b
    n = np.arange(1, TERMS + 1)
    out = np.zeros(len(electrodes))
    for k, x in enumerate(electrodes):
        e = x / np.linalg.norm(x)
        c = float(np.clip(q @ e, -1, 1))
        P = eval_legendre(n, c)
        dP = -lpmv(1, n, c) / np.sqrt(1 - c * c)
        w = (2 * n + 1) / n * (b / R) ** (n - 1) * f[:TERMS]
        out[k] = np.sum(w * (n * (moment @ q) * P + (moment @ (e - c * q)) * dP))
    return out / (4 * np.pi * sigmas[-1] * (R * 1e-3) ** 2)


def homogeneous(R, sigma, dipole, moment, electrodes):
    """Frank's closed form for one sphere (the potential's gradient as nxr::meeg's homogeneousPotentialGradient writes it)"""
    out = []
    for x in electrodes:
        rd, e = dipole * 1e-3, x * 1e-3
        r2, r = e @ e, np.sqrt(e @ e)
        av = e - rd
        a = np.linalg.norm(av)
        rrd, rd2 = rd @ e, rd @ rd
        F = a * (r * a + r2 - rrd)
        c1 = 2 / a ** 3 * (rrd - rd2) + 1 / a - 1 / r
        c2 = 2 / a ** 3 + (a + r) / (r * F)
        g = ((c1 - c2 * rrd) * rd + c2 * rd2 * e) / rd2
        out.append(moment @ g / (4 * np.pi * sigma))
    return np.array(out)


def main(path):
    electrodes3, electrodes4 = cap(60, 85.0), cap(60, 90.0)
    # the series against the closed form of one sphere
    check = series([85.0], [0.33], np.array([18.0, -9.0, 41.0]), np.array([12e-9, 5e-9, 4e-9]), electrodes3)
    want = homogeneous(85.0, 0.33, np.array([18.0, -9.0, 41.0]), np.array([12e-9, 5e-9, 4e-9]), electrodes3)
    err = np.abs(check - want).max() / np.abs(want).max()
    assert err < 1e-9, err
    cases = [
        ("three_shells_deep", [74.8, 79.05, 85.0], [0.33, 0.0042, 0.33], [18.0, -9.0, 41.0], electrodes3),
        ("three_shells_superficial", [74.8, 79.05, 85.0], [0.33, 0.0042, 0.33], [21.0, 30.0, 58.0], electrodes3),
        ("four_shells_deep", [81.0, 82.8, 87.3, 90.0], [0.33, 1.0, 0.004, 0.33], [18.0, -9.0, 41.0], electrodes4),
        ("four_shells_superficial", [81.0, 82.8, 87.3, 90.0], [0.33, 1.0, 0.004, 0.33], [22.0, 31.0, 62.0], electrodes4),
    ]
    moment = np.array([12e-9, 5e-9, 4e-9])
    with open(path, "w") as out:
        out.write("# the multi-shell sphere's EEG potential (V) at 60 electrodes, MNE-Python's f_n and the Legendre series of 400 terms; one line a case:\n")
        out.write("# name, then the 60 potentials; the dipole moment (A.m) 12e-9 5e-9 4e-9; positions in mm (see gen_multishell_series_golden.py)\n")
        for name, radii, sigmas, dipole, electrodes in cases:
            v = series(radii, sigmas, np.array(dipole), moment, electrodes)
            out.write(name + " " + " ".join(f"{x:.17g}" for x in v) + "\n")
    print(f"wrote {path}; one-sphere check {err:.1e}")


if __name__ == "__main__":
    main(sys.argv[1])
