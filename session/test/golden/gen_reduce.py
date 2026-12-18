"""Writes reduce_golden.txt: the reference of the description form `reduce` with the rules `minimum` and `maximum` (L-ME01: a field reduced over a manifold's cells,
a value a channel), torch's amin and amax over the cells, on SYNTHETIC random fields (a fixed seed). Run:
  <python with torch> session/test/golden/gen_reduce.py session/test/golden/reduce_golden.txt
Lines are `<case> <key> <numbers...>`; keys: shape (the lattice D H W, or the count of points as one number), channels, x (values [cells, channels], channels
fastest, rounded to float32), minimum, maximum (one value a channel). The values are offset and scaled so that neither extreme is at a fixed cell."""
import sys

import numpy as np
import torch


def row(name, key, values):
    return f"{name} {key} " + " ".join(repr(float(v)) for v in np.asarray(values).ravel())


def case(name, shape, channels, rng):
    cells = int(np.prod(shape))
    x = (rng.standard_normal((cells, channels)) * rng.uniform(0.5, 30, channels) + rng.uniform(-100, 100, channels)).astype(np.float32).astype(np.float64)
    t = torch.from_numpy(x)
    return [row(name, "shape", shape), row(name, "channels", [channels]), row(name, "x", x), row(name, "minimum", torch.amin(t, dim=0).numpy()),
            row(name, "maximum", torch.amax(t, dim=0).numpy())]


rng = np.random.default_rng(20261217)
lines = []
lines += case("points_three_channels", (50,), 3, rng)
lines += case("lattice_two_channels", (4, 3, 5), 2, rng)
lines += case("one_channel_one_cell", (1,), 1, rng)
lines += case("lattice_eight_channels", (6, 5, 4), 8, rng)
open(sys.argv[1], "w").write("\n".join(lines) + "\n")
