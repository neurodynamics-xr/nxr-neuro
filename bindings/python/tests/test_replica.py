"""The replica protocol through the binding (session/include/nxr/session/replica.h): two copies kept identical over a transport made in Python (the
interface a notebook widget's channel implements: send(structured, buffers), receive, closed), a field's grid cells read through the sequencer. The
full scripted sequence is the C++ test's (test_replica); the WebAssembly copy's is bindings/wasm-io/test/replica.test.mjs."""

import json

import numpy as np

import nxr_neuro as nn
from test_grid import icosphere


def pair():
    """two Transports in Python whose messages wait in one queue until delivered (as a widget's comm delivers them later)"""
    queue = []
    ends = {}
    ends["a"] = nn.Transport(lambda s, b: queue.append(("b", json.dumps(s), [bytes(x) for x in b])))
    ends["b"] = nn.Transport(lambda s, b: queue.append(("a", json.dumps(s), [bytes(x) for x in b])))

    def pump():
        while queue:
            to, s, b = queue.pop(0)
            ends[to].receive(json.loads(s), b)
    return ends["a"], ends["b"], pump


def shared(s):
    state = s.state
    state.pop("origin")
    return state


def test_two_copies_over_a_python_transport(tmp_path):
    ds = tmp_path / "demo"
    P, F = icosphere()
    nn.create.dataset(dataset=ds)
    nn.create.subject(dataset=ds, name="S1")
    nn.add.surface(dataset=ds, subject="S1", name="helmet", vertices=P, faces=F)
    values = np.arange(2 * len(P), dtype=np.float64).reshape(-1, 2) * 0.5
    nn.add.field(dataset=ds, subject="S1", name="pair", manifold="helmet", values=values, value_type="vector2")
    helmet = nn.open_dataset(ds).subject("S1").manifold("helmet")
    field = nn.open_dataset(ds).subject("S1").field("pair")

    kernel, stage = nn.Session(), nn.Session()
    orders, follows = nn.Replica(kernel, "sequencer"), nn.Replica(stage, "follower")
    a, b, pump = pair()
    orders.connect(a)
    follows.connect(b)
    pump()
    kernel.open_subject(ds, "S1")
    pump()
    made = stage.make_selection(helmet, [4, 2, 2, 9], name="front")
    assert made["result"] == "proposed" and stage.state["selections"] == []
    pump()
    fid = made["arguments"]["id"]
    assert kernel.value(fid).tolist() == stage.value(fid).tolist() == [2, 4, 9]
    assert stage.select("not a selection")["result"] == "proposed"
    stage.store(fid)
    pump()
    assert stage.object(fid).stored and kernel.object(fid).stored
    assert shared(stage) == shared(kernel) and [o["result"] for o in stage.log] == [o["result"] for o in kernel.log]
    assert kernel.log[-2]["result"].startswith("refused:") and follows.diverged == ""

    # a field's values at the grid cells of a level: the bytes a direct read gathers in the grid's order
    g = kernel.grid(helmet).space
    level = g.levels[1]
    got = []
    follows.read_cells(field, level, 0, [(0, 0), (1, 0)], lambda s, buffers: got.append((s, buffers)))
    pump()
    s, buffers = got[0]
    assert s["kind"] == "array" and s["dtype"] == "float64"
    order = np.asarray(g.order.order)
    rows = np.concatenate([order[slice(*g.range(level, c))] for c in (0, 1)])
    assert np.frombuffer(buffers[0], np.float64).reshape(-1, 2).tolist() == values[rows].tolist()
