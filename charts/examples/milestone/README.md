# The charts on nxr-neuro's classes: two checks in one page

- **A. Objects made from attributes and formulas, with no file.** An analytic sphere (the session's `analytic_surface`) and a volume
  (`Manifold.volume`), each with a field whose values are a formula in the manifold's own coordinates (an `expression` operator run by
  `operations.execute`).
- **B. Objects read from a dataset.** A subject's surface and a field on it, opened from a folder through the core's browser face.

Every object is the core's own class from its WebAssembly face; `axes.draw` chooses each drawing from the object's attributes.

The page (choose a dataset folder with the button for B):

    NXR_NEURO_PACKAGE=<the built WebAssembly face, the folder holding web.mjs> npx vite examples/milestone

The check (headless Chrome with WebGPU; `NXR_DATASET` is a dataset with a subject `S1` holding a surface `sphere` and a field `pattern` on it;
`NXR_SCREENSHOT` optional):

    NXR_NEURO_PACKAGE=... NXR_DATASET=... NXR_SCREENSHOT=figure.png npx vitest run -c examples/milestone/vitest.config.ts

A dataset for B, written by the Python face:

```python
import numpy as np, nxr_neuro as nn
nn.create.dataset(dataset="dataset"); nn.create.subject(dataset="dataset", name="S1")
session = nn.Session(); session.open_subject("dataset", "S1")
sphere = session.object(session.analytic_surface("sphere", subdivisions=4, radius=50.0, name="sphere")["arguments"]["made"]["surface"])
p = np.asarray(sphere.array("positions"), dtype=np.float64)
session.store(nn.Field.made(sphere, ((p[:, 2] / 50) * np.cos(3 * np.arctan2(p[:, 1], p[:, 0]))).astype(np.float32), name="pattern"), name="pattern")
```
