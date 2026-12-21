"""THE GPU SOURCE through the binding (nxr/io/classes/classes.h `device_source`): an array on a device (anything with `__dlpack_device__` not on the CPU:
a torch tensor on cuda or mps) made into a field stays there; `values_on` gives the same object back; a region read copies only that region; the
session's device memory plan counts it and refuses one over budget; a store copies it down once under the same id. A stand-in device array (no torch
needed): it says it is on mps and counts what crosses to RAM. Synthetic only."""

import numpy as np
import pytest

import nxr_neuro as nn


class OnDevice:
    """an array 'on mps' (kDLMetal = 8): its values held, every read to RAM (`cpu`) counted"""

    def __init__(self, values):
        self.held, self.reads = np.ascontiguousarray(values), []
        self.shape, self.dtype = self.held.shape, f"torch.{self.held.dtype}"

    def __dlpack_device__(self):
        return (8, 0)

    def __getitem__(self, index):
        return Part(self, self.held[index])


class Part:
    def __init__(self, whole, values):
        self.whole, self.values = whole, values

    def cpu(self):
        self.whole.reads.append(self.values.shape)
        return self.values


def test_a_field_on_a_device_stays_there_and_is_stored_once(tmp_path):
    ds = tmp_path / "demo"
    nn.create.dataset(dataset=ds)
    nn.create.subject(dataset=ds, name="S1")
    line = nn.Manifold.line(8, 0.5, "s", name="line")
    tensor = OnDevice(np.arange(24, dtype=np.float32).reshape(8, 3))
    field = nn.Field.made(line, tensor, name="on mps", value_type="vector3")
    where = field.array_source("values")
    assert where["device"] == "mps" and where["executor"] == "python" and not where["in_memory"] and tensor.reads == []
    assert field.values_on("mps") is tensor
    with pytest.raises(ValueError):
        field.values_on("cuda:0")                                   # nothing is moved here
    assert field.array("values", [2, 1], [4, 3]).tolist() == [[7, 8], [10, 11]] and tensor.reads == [(2, 2)]

    s = nn.Session()
    assert s.open_subject(ds, "S1")["result"] == "applied"
    s.set_device_budget("mps", 100)
    s.put_made(field)
    assert s.device_plan["mps"] == {"resident": 96, "budget": 100, "objects": {field.id: 96}}
    other = nn.Field.made(line, OnDevice(np.ones(8, np.float32)), name="second")
    with pytest.raises(ValueError, match="over budget"):
        s.put_made(other)
    assert s.store(field, name="device field")["result"] == "applied"
    assert tensor.reads == [(2, 2), (8, 3)]                         # one whole copy down
    assert s.device_plan["mps"]["resident"] == 0 and "device" not in field.array_source("values")
    again = nn.open_dataset(ds).subject("S1").field(field.id)
    assert np.array_equal(again.values, tensor.held)


def test_a_volume_field_on_a_device_is_released_through_the_session():
    """a made VOLUME (Manifold.volume) carries its lattice; a field of channels on its voxels, on a device, is RELEASED by the session: out of the plan,
    the tensor's last reference dropped, refused while a display layer draws it"""
    import gc
    import weakref

    vol = nn.Manifold.volume([4, 3, 2], np.diag([2.0, 2.0, 3.0, 1.0]), name="grid")
    assert vol.kind == "volume" and vol.shape == [4, 3, 2] and vol.axes == ["i", "j", "k"] and vol.voxel_to_mm[2][2] == 3.0
    assert nn.Manifold.line(4, 1.0, "s").shape is None
    tensor = OnDevice(np.zeros((24, 3), np.float32))
    gone = weakref.ref(tensor)
    field = nn.Field.made(vol, tensor, name="tissue")
    assert field.n_components == 3
    s = nn.Session()
    s.put_made(vol)
    s.put_made(field)
    assert s.device_plan["mps"]["resident"] == 24 * 3 * 4
    layer = s.do("add_display_layer", shows={"kind": "field", "object": field.id})
    assert s.release(field)["result"].startswith("refused") and "display layer" in s.release(field)["result"]
    assert s.do("remove_display_layer", id=layer["arguments"]["id"])["result"] == "applied"
    assert s.release(field)["result"] == "applied"
    del tensor, field
    gc.collect()
    assert gone() is None                                           # the session and the field hold the tensor no more
    assert s.release(vol)["result"] == "applied"
    points = nn.Manifold.points(np.zeros((4, 3), np.float32), name="four points", coordinate_system={"name": "scs", "unit": "m"})
    x = nn.Field.made(points, np.zeros(4, np.float32), name="x")
    relu = nn.Operator.function("maximum", points, points, {"c": 0.0})
    description, _ = nn.operations.describe({"fields": [x], "steps": [{"operator": relu, "inputs": {"x": x.id}, "output": "y"}], "held": ["y"]})
    assert description["bytes"]["peak"] == 32
    s.set_device_budget("mps", 16)
    with pytest.raises(ValueError, match="over budget"):
        s.admit_run("mps", description)
