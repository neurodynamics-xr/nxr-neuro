"""Writes convolution_golden.txt: the reference of the description form `convolution` (L-F02 on a lattice), torch's conv3d and conv_transpose3d, on SYNTHETIC
random volumes (a fixed seed). Run:
  <python with torch> session/test/golden/gen_convolution.py session/test/golden/convolution_golden.txt
Inputs and weights are rounded to float32 first (the arrays an engine is handed); the reference is computed in float64. Each case's lines are
  <case> <key> <numbers...>
with the keys: input_shape (D H W), channels (in out), kernel, stride, pad, transpose (0/1), relu (0/1), bias_given (0/1), add_given (0/1), x (values [D H W in],
channels fastest), weights (torch's layout: [out, in, k, k, k]; transposed [in, out, k, k, k]), bias, add (values [D' H' W' out]), output_shape (D' H' W'), y.
The epilogue is y = conv + bias + add, then max(y, 0) when relu."""
import sys

import numpy as np
import torch
import torch.nn.functional as F


def f32(a):
    return np.asarray(a, dtype=np.float32).astype(np.float64)


def case(name, shape, cin, cout, kernel, stride, pad, transpose, relu, bias_given, add_given, rng):
    x = f32(rng.standard_normal((*shape, cin)))
    wshape = (cin, cout, kernel, kernel, kernel) if transpose else (cout, cin, kernel, kernel, kernel)
    w = f32(rng.standard_normal(wshape))
    b = f32(rng.standard_normal(cout)) if bias_given else None
    xt = torch.from_numpy(x).permute(3, 0, 1, 2).unsqueeze(0)
    wt = torch.from_numpy(w)
    bt = torch.from_numpy(b) if bias_given else None
    y = (F.conv_transpose3d(xt, wt, bt, stride=stride, padding=pad) if transpose else F.conv3d(xt, wt, bt, stride=stride, padding=pad))[0].permute(1, 2, 3, 0).numpy()
    out_shape = y.shape[:3]
    a = f32(rng.standard_normal(y.shape)) if add_given else None
    if add_given:
        y = y + a
    if relu:
        y = np.maximum(y, 0.0)
    lines = [
        ("input_shape", shape), ("channels", (cin, cout)), ("kernel", (kernel,)), ("stride", (stride,)), ("pad", (pad,)), ("transpose", (int(transpose),)),
        ("relu", (int(relu),)), ("bias_given", (int(bias_given),)), ("add_given", (int(add_given),)), ("x", x.ravel()), ("weights", w.ravel()),
        ("bias", b if bias_given else []), ("add", a.ravel() if add_given else []), ("output_shape", out_shape), ("y", y.ravel()),
    ]
    return [f"{name} {key} " + " ".join(repr(float(v)) if isinstance(v, (float, np.floating)) else str(int(v)) for v in values) for key, values in lines]


rng = np.random.default_rng(20261217)
cases = [
    # name, shape, cin, cout, kernel, stride, pad, transpose, relu, bias, add
    ("same_3x3x3_residual", (6, 5, 4), 2, 3, 3, 1, 1, False, True, True, True),
    ("strided_down", (6, 5, 4), 2, 3, 3, 2, 1, False, False, True, False),
    ("pointwise", (6, 5, 4), 2, 3, 1, 1, 0, False, False, False, False),
    ("valid_even_kernel", (6, 5, 4), 2, 3, 2, 2, 0, False, True, True, False),
    ("up_transposed_k2", (3, 3, 2), 3, 2, 2, 2, 0, True, False, True, False),
    ("up_transposed_k3_padded", (3, 3, 2), 3, 2, 3, 2, 1, True, True, True, True),
]
lines = []
for c in cases:
    lines += case(*c, rng)
open(sys.argv[1], "w").write("\n".join(lines) + "\n")
