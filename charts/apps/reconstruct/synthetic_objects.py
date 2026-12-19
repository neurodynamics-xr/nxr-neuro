"""SYNTHETIC OBJECT FILES for the app's check: a folder of object files written with the Python face (`nxr_neuro.save_object`), and a second folder holding
one field whose manifold is neither embedded nor beside it. Everything is made through the session; nothing here computes a result.

    python synthetic_objects.py <a new folder>          # makes <folder>/objects and <folder>/orphans

objects/  sphere.manifold.zarr          a triangle surface (642 vertices)
          height.field.zarr             a scalar field on it (the height z), its manifold EMBEDDED in its file
          cap.selection.zarr            a selection (the vertices above a plane), its manifold only NAMED: found beside it, in sphere.manifold.zarr
          intensity.field.zarr          a scalar field on a lattice volume (16 cubed 4 mm voxels, a bright ball), the lattice embedded
          trace.field.zarr              a scalar field on a time line (a 10 Hz sine), the line embedded
          shift.operator.zarr           a dense operator on three points (a cyclic shift), its two ends embedded
orphans/  lone.field.zarr               a field on a second surface, saved without its manifold and without the manifold's file
"""
import sys
from pathlib import Path

import numpy as np
import nxr_neuro as nn

LABELS = {"dataset": "synthetic", "subject": "s1"}


def main(folder: str) -> None:
    root = Path(folder)
    objects, orphans = root / "objects", root / "orphans"
    objects.mkdir(parents=True)
    orphans.mkdir(parents=True)
    session = nn.Session()

    def sphere(name: str, radius: float):
        made = session.parametric({"icosahedral": {"subdivisions": 3}}, [f"{radius}*x", f"{radius}*y", f"{radius}*z"], None, name)
        return session.object(made["arguments"]["made"]["surface"])

    cortex = sphere("sphere", 50.0)
    positions = np.asarray(cortex.array("positions"), np.float64).reshape(-1, 3)
    height = nn.Field.made(cortex, positions[:, 2].astype(np.float32), "height", unit="mm")
    cap = nn.StoredSelection.cells(cortex, np.flatnonzero(positions[:, 2] > 25.0).astype(np.int32), 0, "cap")
    nn.save_object(cortex, str(objects / "sphere.manifold.zarr"), labels=LABELS)
    nn.save_object(height, str(objects / "height.field.zarr"), embed=True, labels=LABELS)
    nn.save_object(cap, str(objects / "cap.selection.zarr"), embed=False, labels=LABELS)

    n, step = 16, 4.0
    lattice = nn.Manifold.volume([n, n, n], voxel_to_mm=[step, 0, 0, 0, 0, step, 0, 0, 0, 0, step, 0, 0, 0, 0, 1], name="lattice")
    axis = step * np.arange(n) - step * (n - 1) / 2
    i, j, k = np.meshgrid(axis, axis, axis, indexing="ij")
    ball = np.exp(-(i ** 2 + j ** 2 + k ** 2) / 200.0).astype(np.float32)
    nn.save_object(nn.Field.made(lattice, ball.reshape(-1), "intensity"), str(objects / "intensity.field.zarr"), embed=True, labels=LABELS)

    time = nn.Manifold.line(200, 0.005, "s", 0.0, "time", "time")
    wave = np.sin(2 * np.pi * 10.0 * 0.005 * np.arange(200)).astype(np.float32)
    nn.save_object(nn.Field.made(time, wave, "trace", unit="a.u."), str(objects / "trace.field.zarr"), embed=True, labels=LABELS)

    points = nn.Manifold.points(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float64), "three points")
    shift = np.roll(np.eye(3), 1, axis=0)
    nn.save_object(nn.Operator.made(points, points, shift, "shift"), str(objects / "shift.operator.zarr"), embed=True, labels=LABELS)

    other = sphere("far sphere", 80.0)
    lone = nn.Field.made(other, np.asarray(other.array("positions"), np.float64).reshape(-1, 3)[:, 0].astype(np.float32), "lone")
    nn.save_object(lone, str(orphans / "lone.field.zarr"), embed=False, labels=LABELS)
    print(root)


if __name__ == "__main__":
    main(sys.argv[1])
