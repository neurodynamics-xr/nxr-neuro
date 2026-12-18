"""Writes sample_at_points_golden.txt: the reference of the description form `sample_at_points` (L-M25), torch's grid_sample (trilinear, align_corners=True) on
SYNTHETIC random volumes (a fixed seed). Run:
  <python with torch> session/test/golden/gen_sample_at_points.py session/test/golden/sample_at_points_golden.txt
Lines are `<case> <key> <numbers...>`; keys: input_shape (D H W), channels, outside (0 clamp = padding_mode border, 1 zero = padding_mode zeros), x (values [D H W C],
channels fastest), points (normalised, [V, 3] = x y z, x along the LAST axis as torch's grid; the C++ test derives the voxel indices and the millimetres from them),
target_shape (the lattice case: D' H' W'), affine (the lattice case: target voxel -> source voxel, 4 x 4 row-major), y (values [V or D' H' W', C]).
Where `zero` is stated a position outside the lattice [0, n - 1] on any axis reads 0 (nxr::geometry::lattice::Outside::fill); torch's zero padding differs
only for positions less than one voxel beyond an edge, so none is placed there."""
import sys

import numpy as np
import torch
import torch.nn.functional as F


def f32(a):
    return np.asarray(a, dtype=np.float32).astype(np.float64)


def to_normalised(voxel, shape):
    """voxel (i, j, k) positions [V, 3] -> torch's grid [V, 3] = (x along k, y along j, z along i) in [-1, 1]"""
    n = np.array(shape, dtype=np.float64)
    scale = np.where(n > 1, 2.0 / np.maximum(n - 1, 1), 0.0)
    g = voxel * scale - 1.0
    return g[:, ::-1]


def read(x, grid, padding):
    """x [D, H, W, C]; grid [V, 3] -> [V, C]"""
    xt = torch.from_numpy(x).permute(3, 0, 1, 2).unsqueeze(0)
    gt = torch.from_numpy(np.ascontiguousarray(grid)).reshape(1, -1, 1, 1, 3)
    y = F.grid_sample(xt, gt, mode="bilinear", padding_mode=padding, align_corners=True)
    return y[0, :, :, 0, 0].permute(1, 0).numpy()


def row(name, key, values):
    return f"{name} {key} " + " ".join(repr(float(v)) for v in np.asarray(values).ravel())


def points_case(name, shape, channels, outside, rng):
    n = np.array(shape, dtype=np.float64)
    x = f32(rng.standard_normal((*shape, channels)))
    inside = rng.uniform(0, 1, (40, 3)) * (n - 1)
    out = []
    for _ in range(24):   # beyond the lattice by more than a voxel on some axes (and back inside on the others)
        p = rng.uniform(0, 1, 3) * (n - 1)
        axes = rng.choice(3, size=rng.integers(1, 3), replace=False)
        for a in axes:
            p[a] = -1.2 - rng.uniform(0, 3) if rng.random() < 0.5 else n[a] - 1 + 1.2 + rng.uniform(0, 3)
        out.append(p)
    voxel = np.vstack([inside, np.array(out)])
    voxel[0] = 0.001   # the corners, a hair inside (a position found again through millimetres must not leave the lattice)
    voxel[1] = n - 1 - 0.001
    grid = to_normalised(voxel, shape)
    y = read(x, grid, "zeros" if outside else "border")
    return [row(name, "input_shape", shape), row(name, "channels", [channels]), row(name, "outside", [outside]), row(name, "x", x), row(name, "points", grid), row(name, "y", y)]


def lattice_case(name, shape, target, channels, rng):
    n = np.array(shape, dtype=np.float64)
    x = f32(rng.standard_normal((*shape, channels)))
    idx = np.stack(np.meshgrid(*[np.arange(t) for t in target], indexing="ij"), axis=-1).reshape(-1, 3).astype(np.float64)
    while True:   # a rotation by a few degrees, a scale, a shift: some target voxels fall well outside, none within a voxel of an edge
        a, b = rng.uniform(-0.3, 0.3, 2)
        rot = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]]) @ np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
        A = np.eye(4)
        A[:3, :3] = rot * rng.uniform(0.8, 1.4, 3)
        A[:3, 3] = rng.uniform(-2.5, 2.0, 3)
        src = idx @ A[:3, :3].T + A[:3, 3]
        ambiguous = ((src > -1.0) & (src < 0.0)) | ((src > n - 1) & (src < n))
        outside_any = ((src < 0) | (src > n - 1)).any(axis=1)
        if not ambiguous.any() and 0.1 < outside_any.mean() < 0.6:
            break
    y = read(x, to_normalised(src, shape), "zeros")
    return [row(name, "input_shape", shape), row(name, "channels", [channels]), row(name, "outside", [1]), row(name, "x", x), row(name, "target_shape", target),
            row(name, "affine", A), row(name, "y", y)]


rng = np.random.default_rng(20261217)
lines = []
lines += points_case("points_border_2ch", (5, 4, 6), 2, 0, rng)
lines += points_case("points_zero_3ch", (5, 4, 6), 3, 1, rng)
lines += points_case("points_thin_axis", (1, 5, 4), 2, 0, rng)
lines += lattice_case("patch_affine_zero", (6, 5, 7), (4, 5, 3), 2, rng)
open(sys.argv[1], "w").write("\n".join(lines) + "\n")
