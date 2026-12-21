"""A SYNTHETIC SUBJECT for the app's check: a dataset with one subject holding a volume of 48 cubed 4 mm voxels with two bright shells (stand-ins for the two
hemispheres' cortex) and, for each hemisphere, a white and a pial start surface (spheres inside and outside its shell) stored under the names the app's
fit pipeline reads; and a STORED COMPOSITION (`tiny composition`: a channel map of 3 to 64 channels with a bias, a rectifier whose floor a run gives, a channel
map of 64 to 2 channels, on 100 points) with the field a run gives it (`tiny image`) and the C++ engine's result for a floor of 0.5 (`tiny expected`), the reference
of the page engine's run. Everything is made through the session; the reference is the core's own engine.

    python synthetic_subject.py <a new dataset folder>
"""
import sys
from pathlib import Path

import numpy as np
import nxr_neuro as nn
from nxr_neuro import compositions, operations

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
    stored_composition(session)
    print(root)


def stored_composition(session) -> None:
    """the stored composition the page engine's check runs: described by the core, run by the TSL engine, against the C++ engine's result"""
    rng = np.random.default_rng(7)
    n, hidden = 100, 64
    points = nn.Manifold.points(rng.uniform(-50, 50, (n, 3)), "tiny points", coordinate_system={"name": "scs", "unit": "mm"})
    session.store(points, name="tiny points", subject="S1")
    where = session.subject("S1").manifold("tiny points")
    widen = nn.Operator.function("channel_map", where, where, {"relu": False}, {"weights": rng.standard_normal((hidden, 3)).astype(np.float32),
                                                                            "bias": rng.standard_normal(hidden).astype(np.float32)}, "tiny widen")
    narrow = nn.Operator.function("channel_map", where, where, {"relu": False}, {"weights": rng.standard_normal((2, hidden)).astype(np.float32)}, "tiny narrow")
    session.store(widen, name="tiny widen", subject="S1")
    session.store(narrow, name="tiny narrow", subject="S1")
    session.store(nn.Field.made(where, rng.standard_normal((n, 3)).astype(np.float32), "tiny image", "vector3", ""), name="tiny image", subject="S1")
    subject = session.subject("S1")
    image = subject.field("tiny image")
    composition = {"fields": [image],
                   "steps": [{"operator": subject.operator("tiny widen"), "inputs": {"x": image.id}, "output": "wide"},
                             {"operator": nn.Operator.function("maximum", where, where, {"c": 0.5}, {}, "rectifier"), "inputs": {"x": "wide"}, "output": "floored"},
                             {"operator": subject.operator("tiny narrow"), "inputs": {"x": "floored"}, "output": "total"}],
                   "held": ["total"]}
    expected = np.asarray(operations.execute(composition)["total"].array("values"), np.float32)
    definition = compositions.definition_of(composition, stored_fields={}, inputs={image.id: "image"}, input_manifolds={},
                                            binds={"rectifier": {"params": {"c": "floor"}}})
    compositions.store_definition(session, "S1", definition, "tiny composition")
    session.store(nn.Field.made(where, expected, "tiny expected", "vector2", ""), name="tiny expected", subject="S1")

if __name__ == "__main__":
    main(sys.argv[1])
