"""A SYNTHETIC SUBJECT for the app's check: a dataset with one subject holding a volume of 48 cubed 4 mm voxels with two bright shells (stand-ins for the two
hemispheres' cortex) and, for each hemisphere, a white and a pial start surface (spheres inside and outside its shell) stored under the names the app's
fit pipeline reads. Everything is made through the session; nothing here computes a result.

    python synthetic_subject.py <a new dataset folder>
"""
import sys
from pathlib import Path

import numpy as np
import nxr_neuro as nn

N, STEP, ORIGIN = 48, 4.0, -94.0
CENTRES = {"lh": (-30.0, 0.0, 0.0), "rh": (30.0, 0.0, 0.0)}
SHELL, WHITE, PIAL = 28.0, 24.0, 33.0   # mm: the shell's radius, the start surfaces' radii
NAMES = {("lh", "white"): "start_lh_white", ("lh", "pial"): "start_lh_pial", ("rh", "white"): "start_rh_white", ("rh", "pial"): "start_rh_pial"}


def main(folder: str) -> None:
    root = Path(folder)
    nn.create.dataset(dataset=str(root))
    nn.create.subject(dataset=str(root), name="S1")
    session = nn.Session()
    session.open_subject(dataset=str(root), subject="S1")

    axis = ORIGIN + STEP * np.arange(N)
    i, j, k = np.meshgrid(axis, axis, axis, indexing="ij")
    values = np.zeros((N, N, N), np.float32)
    for cx, cy, cz in CENTRES.values():
        r = np.sqrt((i - cx) ** 2 + (j - cy) ** 2 + (k - cz) ** 2)
        values += np.exp(-((r - SHELL) ** 2) / 20.0).astype(np.float32)
    affine = [STEP, 0, 0, ORIGIN, 0, STEP, 0, ORIGIN, 0, 0, STEP, ORIGIN, 0, 0, 0, 1]
    lattice = nn.Manifold.volume([N, N, N], voxel_to_mm=affine, name="lattice")
    field = session.put_made(nn.Field.made(lattice, values.reshape(-1), "intensity"))
    session.store(field.id, "intensity", "S1")

    for (hemisphere, layer), name in NAMES.items():
        cx, cy, cz = CENTRES[hemisphere]
        radius = WHITE if layer == "white" else PIAL
        made = session.parametric({"icosahedral": {"subdivisions": 4}}, [f"{cx}+{radius}*x", f"{cy}+{radius}*y", f"{cz}+{radius}*z"], None, name)
        session.store(made["arguments"]["made"]["surface"], name, "S1")
    print(root)


if __name__ == "__main__":
    main(sys.argv[1])
