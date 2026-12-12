"""The session through the binding (session/include/nxr/session/session.h): a made selection keeps its id through `store` (the same object after), the
address and the clock, undo and redo, a refusal, the subscribers. The sequences themselves are the C++ test's (test_session)."""

import numpy as np

import nxr_neuro as nn
from test_grid import icosphere


def test_session_store_keeps_the_id(tmp_path):
    ds = tmp_path / "demo"
    P, F = icosphere()
    nn.create.dataset(dataset=ds)
    nn.create.subject(dataset=ds, name="S1")
    nn.add.surface(dataset=ds, subject="S1", name="helmet", vertices=P, faces=F)
    nn.add.line(dataset=ds, subject="S1", name="clock", n=1000, spacing=0.001, unit="s")
    nn.add.product(dataset=ds, subject="S1", name="helmet x clock", factors=["helmet", "clock"])

    s = nn.Session()
    seen = []
    stop = s.subscribe(lambda op: seen.append(op["name"]))
    assert s.open_subject(ds, "S1")["result"] == "applied"
    subject = s.state["subjects"][0]
    helmet = nn.open_dataset(ds).subject("S1").manifold("helmet")
    a = s.make_selection(helmet, np.flatnonzero(P[:, 2] > 0), name="upper")
    b = s.make_selection(helmet, [0, 1, 2], name="first three")
    made = a["arguments"]["id"]
    assert a["result"] == "applied" and len(made) == 36 and s.value(made).tolist() == np.flatnonzero(P[:, 2] > 0).tolist()
    u = s.combine("union", made, b["arguments"]["id"])
    assert u["result"] == "applied" and s.object(u["arguments"]["id"]).name == "upper ∪ first three"
    assert s.combine("union", made, "not-an-id")["result"].startswith("refused: both selections must be in play")

    obj = s.object(made)
    assert isinstance(obj, nn.Selection) and obj.stored is False
    assert s.store(made)["result"] == "applied"
    assert s.object(made) is obj and obj.stored is True and made not in s.state["made"]
    again = nn.open_dataset(ds).subject("S1").selection(made)               # a reader finds it under the made id
    assert again.id == made and again.name == "upper"

    product = nn.open_dataset(ds).subject("S1").manifold("helmet x clock")
    assert s.set_address(product, vertex=10, space_level=2, time_level=6)["result"] == "applied"
    assert s.coarser("space")["result"] == "applied" and s.state["address"]["space_level"] == 1
    assert s.move("time", s.state["address"]["time_cell"] + 5)["result"].startswith("refused:")
    s.seek(0.5)
    assert s.state["address"]["sample"] == 500 and s.state["clock"]["time"] == 0.5
    assert tuple(s.cell()) == (1, s.state["address"]["space_cell"], 6, 500 >> 6)
    assert s.extent() == (0.0, 1.0)                                          # the time lines in play: the address's
    s.seek(9.0)                                                              # absolute time, never clamped: outside the line, no time cell
    assert s.state["clock"]["time"] == 9.0 and s.state["address"]["time_cell"] is None and "outside the address's line" in s.log[-1]["note"]
    s.seek(0.5)
    assert s.undo()["result"] == "applied" and len(s.state["selections"]) == 2 and s.redo()["result"] == "applied"
    log = s.log
    assert [op["sequence"] for op in log] == list(range(1, len(log) + 1)) and seen == [op["name"] for op in log]
    stop()
    s.play()
    assert len(seen) == len(log) and subject["name"] == "S1"
