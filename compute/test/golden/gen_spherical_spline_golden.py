"""Writes spherical_spline_golden.txt: MNE-Python's spherical spline interpolation matrix (mne.channels.interpolation._make_interpolation_matrix, after Perrin, Pernier,
Bertrand and Echallier 1989: stiffness 4, 50 Legendre terms), the reference of nxr::meeg::sphericalSplineMatrix. The generator only CALLS MNE; its output is the golden. Synthetic
sensors only: points drawn on a sphere of radius 0.09 m about the origin (a fixed seed), and target points drawn the same way. Two regularisations (MNE's default 1e-5 and 1e-2).
Run:  uv run --with mne python compute/test/golden/gen_spherical_spline_golden.py compute/test/golden/spherical_spline_golden.txt"""
import sys

import mne
import numpy as np
from mne.channels.interpolation import _make_interpolation_matrix

out = sys.argv[1]
rng = np.random.default_rng(20261219)


def on_sphere(n, radius):
    v = rng.normal(size=(n, 3))
    v[:, 2] = np.abs(v[:, 2]) + 0.2   # the upper cap, as a sensor array covers
    return radius * v / np.linalg.norm(v, axis=1, keepdims=True)


sensors = on_sphere(24, 0.09)
targets = on_sphere(40, 0.09)
lines = [f"# MNE-Python {mne.__version__} _make_interpolation_matrix(sensors, targets, alpha); stiffness 4, 50 Legendre terms; sensors 24, targets 40, radius 0.09 m about the origin"]
lines.append("sensors " + " ".join("%.17g" % v for v in sensors.ravel()))
lines.append("targets " + " ".join("%.17g" % v for v in targets.ravel()))
for alpha in (1e-5, 1e-2):
    w = _make_interpolation_matrix(sensors, targets, alpha=alpha)
    lines.append(f"matrix {alpha:g} " + " ".join("%.17g" % v for v in w.ravel()))
open(out, "w").write("\n".join(lines) + "\n")
print(sensors.shape, targets.shape, out)
