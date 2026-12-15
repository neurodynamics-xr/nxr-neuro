"""The gain library (`nxr/spectral/shapes.h`): every shape a filter or a filterbank member is made of, written once, by family (diffusion, propagators,
Green's functions, derivatives, windows, joint), each a function of one coordinate (omega or f in time; lambda or mu in space; both for a joint shape)
and named parameters. A filter is one shape (a one-member bank); a bank names its members' shapes. `gainShapes()` lists them with their formulas.
"""

from __future__ import annotations

import numpy as np

from ... import _core


def gain(name: str, x, y=None, **parameters) -> np.ndarray:
    """The gains of the shape `name` at the points `x` (and `y`, the frequency, for a joint shape), every parameter stated by name
    (`gain("heat", lam, t=0.1)`, `gain("meyer_band", f, lo=8, hi=12, half_width=1/3)`). Complex for the complex shapes, real otherwise."""
    shape = next((s for s in _core.spectral_gainShapes() if s["name"] == name), None)
    g = _core.spectral_gain(name, np.asarray(x, float).ravel(), {k: float(v) for k, v in parameters.items()},
                            None if y is None else np.asarray(y, float).ravel())
    return g if shape is not None and shape["complex"] else g.real


def gainShapes() -> list[dict]:
    """Every shape of the library: name, family, coordinate, parameters, formula, complex, joint."""
    return list(_core.spectral_gainShapes())
