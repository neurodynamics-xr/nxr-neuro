"""nn.compute.geometry: the volume operations (sample, resample, head, registerAffine) and the surface measures (closestPoints, thickness, outside,
selfIntersections, surfaceDistance), and the head frame from landmarks. Synthetic data only."""

import numpy as np

import nxr_neuro as nn

from test_manifold import icosphere

G = nn.compute.geometry


def linear(i, j, k):
    return 2 * i - j + 0.5 * k + 3


def lattice(shape):
    i, j, k = np.meshgrid(*[np.arange(n, dtype=float) for n in shape], indexing="ij")
    return linear(i, j, k)


def test_sample_reproduces_a_linear_field():
    values = lattice((7, 8, 9))
    points = np.random.default_rng(0).uniform(0, 6, size=(50, 3))
    got = G.sample(values, points)
    assert np.allclose(got, linear(*points.T), atol=1e-12)
    assert G.sample(values, [[-3.0, 1, 1]], outside="fill", fill=-7)[0] == -7


def test_resample_by_a_shift():
    values = lattice((10, 10, 10))
    shift = np.eye(4)
    shift[:3, 3] = [1.5, 0, -2]
    got = G.resample(values, (5, 6, 4), shift)
    assert got.shape == (5, 6, 4)
    i, j, k = np.meshgrid(np.arange(5.0), np.arange(6.0), np.arange(2.0, 4.0), indexing="ij")
    assert np.allclose(got[:, :, 2:], linear(i + 1.5, j, k - 2), atol=1e-12)


def test_head_keeps_enclosed_dark():
    i, j, k = np.meshgrid(*[np.arange(21.0)] * 3, indexing="ij")
    r = np.sqrt((i - 10) ** 2 + (j - 10) ** 2 + (k - 10) ** 2)
    head = G.head(((r >= 6) & (r <= 8)).astype(float), level=0.05)
    assert head.dtype == bool and head[10, 10, 10] and not head[0, 0, 0]


def ellipsoids(points):
    centres = np.array([[0.0, 0, 0], [25, 10, -5], [-20, -15, 15]])
    radii = np.array([[45.0, 35, 30], [12, 8, 10], [10, 14, 8]])
    out = np.zeros(len(points))
    for c, rad, level in zip(centres, radii, [1.0, 2.0, 0.5]):
        out += level / (1 + np.exp((np.linalg.norm((points - c) / rad, axis=1) - 1) * 12))
    return out


def volume(shape, origin, inverse=np.eye(4)):
    A = np.diag([2.0, 2, 2, 1])
    A[:3, 3] = origin
    ijk = np.stack(np.meshgrid(*[np.arange(n) for n in shape], indexing="ij"), -1).reshape(-1, 3)
    mm = ijk @ A[:3, :3].T + A[:3, 3]
    return ellipsoids(mm @ inverse[:3, :3].T + inverse[:3, 3]).reshape(shape), A


def test_register_affine_recovers_a_shift():
    truth = np.eye(4)
    truth[:3, 3] = [6, -4, 9]
    template, At = volume((48, 48, 48), [-47, -47, -47])
    moving, Am = volume((52, 52, 52), [-50, -52, -49], np.linalg.inv(truth))
    r = G.registerAffine(moving, Am, template, At, template > 0.5)
    assert set(r) >= {"template_to_moving", "loss", "start_pitch", "start_rise", "cut_fraction"}
    assert np.abs(r["template_to_moving"] - truth).max() < 0.05
    assert r["cut_fraction"] < 0.01


def sphere(radius, dx=0.0):
    v, f = icosphere(3)
    v = v / np.linalg.norm(v, axis=1, keepdims=True) * radius
    v[:, 0] += dx
    return v, f.astype(np.int32)


def test_closest_points_on_a_sphere():
    v, f = sphere(10.0)
    c = G.closestPoints(v, f, [[0, 0, 13.0]])
    assert abs(c["distance"][0] - 3) < 0.1 and c["normal"][0, 2] > 0.99 and c["point"].shape == (1, 3)


def test_thickness_outside_and_distance():
    w, f = sphere(10.0)
    p, _ = sphere(12.5)
    assert abs(G.thickness(w, p, f).mean() - 2.5) < 0.1
    assert not G.outside(w, p, f).any() and G.outside(p, w, f).all()
    d = G.surfaceDistance(w, f, *sphere(10.0, 0.1), points=20000)
    assert abs(d["assd"] - 0.05) < 0.02


def test_self_intersections():
    v = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0], [0.5, 0.5, -1], [0.5, 0.5, 1], [1.5, -1, 0]], float)
    assert G.selfIntersections(v, np.array([[0, 1, 2], [3, 4, 5]])).all()


def test_repairs():
    v, f = sphere(10.0)
    v[np.argmax(v[:, 2]), 2] = -12.0                # a vertex pushed through the far side
    u = G.removeSelfIntersections(v, f)
    assert u["crossing_before"] > 0 and u["crossing_after"] == 0 and not G.selfIntersections(u["positions"], f).any()
    w, _ = sphere(10.0)
    p, _ = sphere(12.0)
    w[[0, 9]] *= 1.3                                # white through the pial
    r = G.repairWhitePial(w, p, f, gap=0.1)
    assert not G.outside(r["white"], r["pial"], f).any() and r["white_outside_before"] == 2 and r["white_outside_after"] == 0
    assert r["white_pial_crossing_after"] == 0 and np.array_equal(r["white"], w)   # the white is kept, the pial regrown outside it
    clean, _ = sphere(10.0)
    both, both_faces = np.vstack([clean, p]), np.vstack([f, f + len(clean)])
    step = np.zeros_like(both)
    step[: len(clean)] = 0.4 * clean                # the white pushed out through the pial: the barrier stops it short
    b = G.limitStep(both, both_faces, step, separation=0.5)
    assert b["held"] == 0 and 0 < b["scale"][: len(clean)].max() < 1 and not G.selfIntersections(both + b["step"], both_faces).any()


def test_big_endian_and_float32_inputs():
    w, f = sphere(10.0)
    p, _ = sphere(12.5)
    t = G.thickness(w.astype(">f8"), p.astype(np.float32), f.astype(">i4"))
    assert t.dtype == np.float64 and abs(t.mean() - 2.5) < 0.1


def test_scs_from_landmarks():
    A = G.scsFromLandmarks([0, 90, 0], [-70, 0, 0], [70, 0, 0])
    assert np.allclose(A @ [0, 90, 0, 1], [90, 0, 0, 1]) and np.allclose(A @ [-70, 0, 0, 1], [0, 70, 0, 1])


def test_homology_and_euler_on_arrays():
    v, f = sphere(10.0)
    h = G.homology(f, len(v))
    assert list(h["betti"]) == [1, 0, 1] and h["euler_characteristic"] == 2
    assert G.eulerCharacteristic(f, len(v)) == 2
    assert G.eulerCharacteristic(f, len(v) + 3) == 5            # three vertices in no face are three points
    assert list(G.homology(f, len(v) + 3)["betti"]) == [4, 0, 1]
    mask = np.ones((5, 5, 5), dtype=bool)
    mask[2, 2, 2] = False                                       # a cavity
    assert list(G.homologyOfMask(mask)["betti"]) == [1, 0, 1]


def test_surface_arrays_with_isolated_vertices():
    v, f = sphere(10.0)
    extra = np.vstack([v, [[0.0, 0.0, 0.0], [50.0, 0.0, 0.0]]])   # two vertices in no face, at the end
    try:
        G.surfaceArrays(extra, f)
    except Exception as error:
        assert "belong to no face" in str(error)
    else:
        raise AssertionError("isolated vertices are refused by default")
    s = G.surfaceArrays(extra, f, isolated_vertices="drop")
    assert list(s["isolatedVertices"]) == [len(v), len(v) + 1] and len(s["vertexMap"]) == len(v)
    assert G.eulerCharacteristic(s) == 4                        # a sphere and two points


def test_sample_millimetres_and_gradient():
    shape = (9, 10, 11)
    to_mm = np.array([[2.0, 0.3, 0.0, -10.0], [0.0, 1.5, 0.4, 5.0], [0.2, 0.0, 3.0, 7.0], [0.0, 0.0, 0.0, 1.0]])
    i, j, k = np.meshgrid(*[np.arange(n, dtype=float) for n in shape], indexing="ij")
    mm = np.stack([i, j, k], -1) @ to_mm[:3, :3].T + to_mm[:3, 3]
    values = 2 * mm[..., 0] - 3 * mm[..., 1] + 0.5 * mm[..., 2] + 1       # linear in millimetres
    voxel = np.random.default_rng(1).uniform([0, 0, 0], [8, 9, 10], size=(40, 3))
    points = voxel @ to_mm[:3, :3].T + to_mm[:3, 3]
    r = G.sampleWithGradient(values, to_mm, points, outside="fill", fill=-99.0)
    assert np.allclose(r["values"], 2 * points[:, 0] - 3 * points[:, 1] + 0.5 * points[:, 2] + 1, atol=1e-9)
    assert np.allclose(r["gradient"], [2.0, -3.0, 0.5], atol=1e-9)
    assert np.allclose(G.sampleMillimetres(values, to_mm, points), r["values"], atol=1e-12)


def test_signed_distance_grid_of_a_sphere():
    v, f = sphere(10.0)
    to_mm = np.diag([3.0, 3.0, 3.0, 1.0])
    to_mm[:3, 3] = -15.0
    grid = G.signedDistanceGrid(v, f, (11, 11, 11), to_mm)
    centre = grid[5, 5, 5]
    assert -10.1 < centre < -9.9 and grid[0, 0, 0] > 0
    assert np.array_equal(grid, G.signedDistanceGrid(v, f, (11, 11, 11), to_mm, batch=50))
