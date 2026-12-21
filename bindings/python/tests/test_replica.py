"""The replica protocol through the binding (session/include/nxr/session/replica.h): two copies kept identical over a transport made in Python (the
interface a notebook widget's channel implements: send(structured, buffers), receive, closed), a field's grid cells read through the sequencer. The
full scripted sequence is the C++ test's (test_replica); the WebAssembly copies' is bindings/wasm-io/test/replica.test.mjs. Across the two: this
native sequencer and a WebAssembly follower in Node over a pipe (bindings/wasm-io/test/bridge.mjs), when NXR_WASM_PACKAGE names the built package."""

import base64
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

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

    # the copy's made objects (its own surface, a layer's field on it) travel with the proposal that names them; the sequencer adopts them, then stores one
    surface = nn.Manifold.surface(2 * P, F, name="page surface", coordinate_system={"name": "scs", "unit": "m"})
    layer = nn.Field.made(surface, np.linspace(0, 1, len(P)).astype(np.float32), name="page layer")
    stage.put_made(surface)
    stage.put_made(layer)
    assert stage.add_display_layer("field", layer)["result"] == "proposed"
    pump()
    adopted = kernel.object(layer.id)
    assert adopted is not None and not adopted.stored and adopted.array("values").tolist() == layer.array("values").tolist()
    assert kernel.log[-1]["name"] == "add_display_layer" and kernel.log[-1]["result"] == "applied"
    assert kernel.store(surface.id)["result"] == "applied"
    pump()
    assert nn.open_dataset(ds).subject("S1").manifold(surface.id).n_vertices == len(P) and stage.object(surface.id).stored
    assert shared(stage) == shared(kernel) and follows.diverged == ""

    # the sequencer reads what the copy made and holds (a result computed there), under its id
    result =nn.Field.made(nn.Manifold.line(5, 1.0, name="result cells"), np.array([1.5, -2, 3, 0.25, 7], np.float32), name="a result")
    stage.put_made(result)
    got.clear()
    orders.read(result, "values", lambda s, buffers: got.append((s, buffers)))
    pump()
    s, buffers = got[0]
    assert s["kind"] == "array" and np.frombuffer(buffers[0], np.float32).tolist() == [1.5, -2, 3, 0.25, 7]



def test_a_copy_that_reads_no_dataset(tmp_path):
    """a follower with no dataset (a browser's copy): the rows of what comes into play reach it in the echo and the state; it stores made manifolds,
    fields and products as the kernel does (their properties and arrays once under their id), and reads a stored field's grid cells through the kernel"""
    ds = tmp_path / "demo"
    P, F = icosphere()
    nn.create.dataset(dataset=ds)
    nn.create.subject(dataset=ds, name="S1")
    nn.add.surface(dataset=ds, subject="S1", name="helmet", vertices=P, faces=F)
    values = np.arange(2 * len(P), dtype=np.float64).reshape(-1, 2) * 0.5
    nn.add.field(dataset=ds, subject="S1", name="pair", manifold="helmet", values=values, value_type="vector2")

    kernel, far = nn.Session(), nn.Session()
    orders, remote = nn.Replica(kernel, "sequencer"), nn.Replica(far, "follower", datasets=False)
    a, b, pump = pair()
    orders.connect(a)
    remote.connect(b)
    pump()
    kernel.open_subject(ds, "S1")
    pump()
    helmet = kernel.object(nn.open_dataset(ds).subject("S1").manifold("helmet").id)
    field = nn.open_dataset(ds).subject("S1").field("pair")
    kernel.set_address(helmet, vertex=3)                        # gridded on the far copy from the arrays it asks for
    made = far.make_selection(helmet.id, [4, 2, 9], name="front")
    pump()
    far.store(made["arguments"]["id"])
    line = nn.Manifold.line(8, 0.5, "s", name="made line")
    on_product = nn.Field.made(nn.product(helmet, line), np.arange(8 * len(P), dtype=np.float64), name="made on product")
    on_helmet = nn.Field.made(helmet, np.linspace(0, 1, len(P)).astype(np.float32), name="made on helmet")
    assert kernel.store(on_product)["result"] == "applied" and kernel.store(on_helmet)["result"] == "applied"
    kernel.add_display_layer("field", object=field.id)          # into play: its rows come
    pump()
    assert far.state["subjects"][0]["id"] == kernel.state["subjects"][0]["id"]
    assert shared(far) == shared(kernel) and remote.diverged == ""
    assert far.object(on_helmet.id).stored and far.object(made["arguments"]["id"]).stored

    got = []
    remote.read_cells(field.id, kernel.grid(helmet).space.levels[1], 0, [(0, 0)], lambda s, buffers: got.append(s))
    pump()
    assert got[0]["kind"] == "array" and got[0]["dtype"] == "float64"


BRIDGE = Path(__file__).resolve().parents[2] / "wasm-io" / "test" / "bridge.mjs"


@pytest.mark.skipif(not (os.environ.get("NXR_WASM_PACKAGE") and shutil.which("node")), reason="NXR_WASM_PACKAGE (the built WebAssembly package) and node")
def test_native_sequencer_and_webassembly_follower(tmp_path):
    ds = tmp_path / "demo"
    P, F = icosphere()
    nn.create.dataset(dataset=ds)
    nn.create.subject(dataset=ds, name="S1")
    nn.add.surface(dataset=ds, subject="S1", name="helmet", vertices=P, faces=F)
    values = np.arange(2 * len(P), dtype=np.float64).reshape(-1, 2) * 0.5
    nn.add.field(dataset=ds, subject="S1", name="pair", manifold="helmet", values=values, value_type="vector2")
    S1 = nn.open_dataset(ds).subject("S1")
    helmet, field = S1.manifold("helmet"), S1.field("pair")

    node = subprocess.Popen(["node", str(BRIDGE)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    sent = [0]
    controls = []

    def write(o):
        node.stdin.write(json.dumps(o) + "\n")
        node.stdin.flush()

    def send(structured, buffers):
        sent[0] += 1
        write({"structured": structured, "buffers": [base64.b64encode(bytes(b)).decode() for b in buffers]})

    def pump():
        """deliver both ways until neither side has anything left to say"""
        n = 0
        while True:
            n += 1
            before = sent[0]
            write({"control": "sync", "n": n})
            while True:
                line = node.stdout.readline()
                assert line, "the WebAssembly copy stopped"
                m = json.loads(line)
                if "structured" in m:
                    t.receive(m["structured"], [base64.b64decode(b) for b in m["buffers"]])
                elif m.get("control") == "synced" and m["n"] == n:
                    break
                else:
                    controls.append(m)
            if sent[0] == before:
                return

    def report():
        write({"control": "report"})
        pump()
        return controls.pop()

    def call(method, *args):
        write({"control": "call", "method": method, "args": list(args)})

    try:
        kernel = nn.Session()
        orders = nn.Replica(kernel, "sequencer")
        t = nn.Transport(send)
        orders.connect(t)
        pump()                                                   # hello, state
        kernel.open_subject(ds, "S1")
        call("make_selection", helmet.id, [4, 2, 2, 9], "front")
        pump()
        fid = kernel.state["selections"][0]
        b = kernel.make_selection(helmet, [1, 3], name="back")["arguments"]["id"]
        call("combine", "union", fid, b, None)
        call("select", "not a selection")
        call("store", fid, None, None)
        call("add_display_layer", "grid", {"manifold": helmet.id, "level": 1})
        pump()
        layer = kernel.state["display_layers"][-1]["id"]
        call("update_display_layer", layer, {"opacity": 0.8}, "drag-1")
        call("update_display_layer", layer, {"opacity": 0.4}, "drag-1")
        pump()
        kernel.undo()
        pump()
        theirs = report()
        ours = kernel.state
        ours.pop("origin")
        assert theirs["diverged"] == "" and theirs["state"] == ours
        assert theirs["log"] == [{k: o[k] for k in ("sequence", "name", "origin", "result")} for o in kernel.log]
        assert kernel.object(fid).stored and any(o["result"].startswith("refused:") for o in kernel.log)

        g = kernel.grid(helmet).space
        level = g.levels[1]
        write({"control": "cells", "field": field.id, "space_level": level, "time_level": 0, "cells": [[0, 0], [1, 0]]})
        pump()
        got = controls.pop()
        order = np.asarray(g.order.order)
        rows = np.concatenate([order[slice(*g.range(level, c))] for c in (0, 1)])
        assert np.frombuffer(base64.b64decode(got["bytes"]), np.float64).reshape(-1, 2).tolist() == values[rows].tolist()
    finally:
        write({"control": "exit"})
        node.wait(timeout=30)
