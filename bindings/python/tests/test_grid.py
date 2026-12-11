"""The grid of a manifold through the binding (session/include/nxr/grid/grid.h): `Manifold.grid()` on a synthetic dataset (a sphere, its channels, a
line, their products), the grid type, the degenerate cases. The numbers themselves are the C++ tests' (test_grid, test_session)."""

import numpy as np
import pytest

import nxr_neuro as nn


def icosphere(subdivisions=2):
    t = (1 + 5**0.5) / 2
    p = [[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]]
    p = [list(np.array(v) / np.linalg.norm(v)) for v in p]
    f = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6],
         [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]]
    for _ in range(subdivisions):
        mid, nf = {}, []

        def m(a, b):
            k = (min(a, b), max(a, b))
            if k not in mid:
                v = np.add(p[a], p[b])
                p.append(list(v / np.linalg.norm(v)))
                mid[k] = len(p) - 1
            return mid[k]

        for a, b, c in f:
            ab, bc, ca = m(a, b), m(b, c), m(c, a)
            nf += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
        f = nf
    return 0.1 * np.array(p), np.array(f, np.int32)


@pytest.fixture
def demo(tmp_path):
    ds = tmp_path / "demo"
    P, F = icosphere()
    nn.create.dataset(dataset=ds)
    nn.create.subject(dataset=ds, name="S1")
    nn.add.surface(dataset=ds, subject="S1", name="helmet", vertices=P, faces=F)
    nn.add.points(dataset=ds, subject="S1", name="channels", positions=P)
    nn.add.line(dataset=ds, subject="S1", name="clock", n=1000, spacing=0.001, unit="s")
    nn.add.product(dataset=ds, subject="S1", name="channels x clock", factors=["channels", "clock"])
    nn.add.product(dataset=ds, subject="S1", name="helmet x clock", factors=["helmet", "clock"])
    return ds, P, F


def test_manifold_grid(demo):
    ds, P, F = demo
    s = nn.open_dataset(ds).subject("S1")
    clock, helmet = s.manifold("clock"), s.manifold("helmet")
    line = clock.grid()
    assert isinstance(line, nn.LineGrid) and line.kind == "time" and line.levels == list(range(11)) and line.cells(3) == 125 and line.nyquist == pytest.approx(500)
    assert clock.grid() is line                                     # cached while the instance is held
    sphere = helmet.grid()
    assert isinstance(sphere, nn.SurfaceGrid) and sphere.count == len(P) and sphere.levels == list(range(sphere.depth + 1))
    direct = nn.SurfaceGrid(P, F)
    assert sphere.lambda_max == pytest.approx(direct.lambda_max) and np.array_equal(sphere.cell_of(2), direct.cell_of(2))
    lo, hi = sphere.band(2)
    assert 0 < lo < hi <= sphere.lambda_max and sphere.occupied(2) <= sphere.cells(2)
    assert sphere.centre(2, int(sphere.cell_of(2, 0))) in set(sphere.members(2, int(sphere.cell_of(2, 0))).tolist())
    joint = s.manifold("helmet x clock").grid()
    assert isinstance(joint, nn.ProductGrid) and joint.space.kind == "space" and joint.time.kind == "time"
    cell = nn.JointCell(2, int(sphere.cell_of(2, 0)), 3, 10)
    assert joint.code(cell) == cell.space_cell + joint.space.cells(2) * 10 and len(joint.neighbours(cell)) >= 3
    with pytest.raises(ValueError, match="through a surface"):
        s.manifold("channels").grid()
    channels = s.manifold("channels x clock").grid(through=(helmet, np.arange(len(P))))
    assert isinstance(channels.space, nn.ChannelGrid) and channels.space.channels == len(P)
    assert np.array_equal(channels.space.channels_of(2, cell.space_cell), sphere.members(2, cell.space_cell))
    coarse = clock.grid(grid_type=nn.GridType(time_ratio=4))
    assert coarse.levels == [0, 2, 4, 6, 8, 10]
    with pytest.raises(ValueError, match="power of two"):
        nn.GridType(space_ratio=3)
    no_time = nn.ProductGrid(sphere, nn.PointGrid("no time"))
    assert no_time.cells(4, 0) == sphere.cells(4)
