"""Writes channel_map_golden.txt: the reference of the description form `channel_map` (L-O02: a dense map on the channel factor, the identity on the cells),
torch's linear layer (and a 1 x 1 x 1 convolution), on SYNTHETIC random fields (a fixed seed). Run:
  <python with torch> session/test/golden/gen_channel_map.py session/test/golden/channel_map_golden.txt
Lines are `<case> <key> <numbers...>`; keys: cells, channels (in out), relu (0/1), bias_given (0/1), add_given (0/1), x (values [cells, in], channels fastest),
weights ([out, in]), bias, add ([cells, out]), y. Inputs are rounded to float32 first; the reference is float64. The epilogue is y = x W^T + bias + add, then
max(y, 0) when relu."""
import sys

import numpy as np
import torch
import torch.nn.functional as F


def f32(a):
    return np.asarray(a, dtype=np.float32).astype(np.float64)


def row(name, key, values):
    return f"{name} {key} " + " ".join(repr(float(v)) for v in np.asarray(values).ravel())


def case(name, cells, cin, cout, relu, bias_given, add_given, rng):
    x = f32(rng.standard_normal((cells, cin)))
    w = f32(rng.standard_normal((cout, cin)))
    b = f32(rng.standard_normal(cout)) if bias_given else None
    y = F.linear(torch.from_numpy(x), torch.from_numpy(w), torch.from_numpy(b) if bias_given else None).numpy()
    a = f32(rng.standard_normal((cells, cout))) if add_given else None
    if add_given:
        y = y + a
    if relu:
        y = np.maximum(y, 0.0)
    return [row(name, "cells", [cells]), row(name, "channels", [cin, cout]), row(name, "relu", [int(relu)]), row(name, "bias_given", [int(bias_given)]),
            row(name, "add_given", [int(add_given)]), row(name, "x", x), row(name, "weights", w), row(name, "bias", b if bias_given else []),
            row(name, "add", a if add_given else []), row(name, "y", y)]


rng = np.random.default_rng(20261217)
lines = []
lines += case("two_to_three_bias", 60, 2, 3, False, True, False, rng)
lines += case("three_to_five_residual_relu", 48, 3, 5, True, True, True, rng)
lines += case("four_to_one_no_bias", 30, 4, 1, False, False, False, rng)
lines += case("one_to_eight_relu", 20, 1, 8, True, True, False, rng)
open(sys.argv[1], "w").write("\n".join(lines) + "\n")
