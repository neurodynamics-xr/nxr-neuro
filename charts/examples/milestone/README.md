# The charts on nxr-neuro's classes: three checks in one page

- **A. Objects made from attributes and formulas, with no file.** A sphere (the session's `parametric`: the icosahedral subdivision, subdivisions 4, positions `50*x`, `50*y`, `50*z`) and a volume
  (`Manifold.volume`), each with a field whose values are a formula in the manifold's own coordinates (an `expression` operator run by
  `operations.execute`).
- **B. Objects read from a dataset.** A subject's surface and volume, each with a field on it, opened from a folder through the core's browser face.
- **C. A dataset volume's three slices.** The volume's field `blob` as its slices across k, j and i at the centre of each axis (fifth panel): each is made by the session
  (`session.slice`: a restriction of the volume to the product of its two remaining lines, placed in millimetres by the volume's voxel-to-mm) and drawn by `axes.draw`
  as an image plane, one flat colour a voxel, the three crossing in one 3-D axes.

Every object is the core's own class from its WebAssembly face; `axes.draw` chooses each drawing from the object's attributes. The two formulas (A) and the
three slices (C) are run by the TSL engine (`src/engine/tsl/describedComposition.ts`) on the renderer the charts draw with, and drawn from the engine's held
buffers: nothing is read back to draw them, which the check asserts.

The page (choose a dataset folder with the button for B):

    NXR_NEURO_PACKAGE=<the built WebAssembly face, the folder holding web.mjs> npx vite examples/milestone

The check (headless Chrome with WebGPU; `NXR_DATASET` is a dataset with a subject `S1` holding a surface `sphere` with a field `pattern`, and a volume `lattice` with a field `blob`;
`NXR_SCREENSHOT` optional):

    NXR_NEURO_PACKAGE=... NXR_DATASET=... NXR_SCREENSHOT=figure.png npx vitest run -c examples/milestone/vitest.config.ts

A dataset for B, written by the Python face:

```python
import numpy as np, nxr_neuro as nn
nn.create.dataset(dataset="dataset"); nn.create.subject(dataset="dataset", name="S1")
session = nn.Session(); session.open_subject("dataset", "S1")
sphere = session.object(session.parametric({"icosahedral": {"subdivisions": 4}}, ["50*x", "50*y", "50*z"], name="sphere")["arguments"]["made"]["surface"])
p = np.asarray(sphere.array("positions"), dtype=np.float64)
session.store(nn.Field.made(sphere, ((p[:, 2] / 50) * np.cos(3 * np.arctan2(p[:, 1], p[:, 0]))).astype(np.float32), name="pattern"), name="pattern")
lattice = nn.Manifold.volume([24, 24, 24], voxel_to_mm=np.array([[4, 0, 0, -46], [0, 4, 0, -46], [0, 0, 4, -46], [0, 0, 0, 1]], float).ravel(), name="lattice")
x, y, z = (4 * a - 46 for a in np.meshgrid(*(np.arange(24),) * 3, indexing="ij"))
blob = np.exp(-((x - 10) ** 2 + y ** 2 + (z + 5) ** 2) / 450).astype(np.float32).ravel()
session.store(nn.Field.made(lattice, blob, name="blob"), name="blob")
```
