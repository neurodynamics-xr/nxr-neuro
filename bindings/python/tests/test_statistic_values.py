"""What `add statistic` and `add line` store (synthetic data only): ONE value with no axis (read back as a scalar), COMPLEX values (complex64 / complex128 in, the
value type `complex` recorded, complex back), an axis along a stored PICK (`NAME:selection=PICK`; a set's members are a measurement, refused naming it), a PHASE
line (radians over one cycle, a cycle's topology) and a PARAMETER line (bins) in the `line` folder."""
import numpy as np
import nxr_neuro as nn
import pytest


@pytest.fixture()
def D(tmp_path):
    d = str(tmp_path / "ds")
    nn.create.dataset(dataset=d)
    nn.create.subject(dataset=d, name="@default_subject", kind="template")
    nn.create.subject(dataset=d, name="S1")
    nn.add.points(dataset=d, subject="S1", name="sites", positions=np.eye(3) * 0.1)
    return d


def test_one_value_with_no_axis(D):
    nn.add.statistic(dataset=D, subject="S1", name="threshold", measure="power", method="mean", values=np.array(2.5))
    back = nn.read.statistic(dataset=D, subject="S1", name="threshold")
    assert back.arrays["values"].shape == () and float(back.arrays["values"]) == 2.5 and back["axes"] == []
    with pytest.raises(Exception, match="ONE scalar value"):
        nn.add.statistic(dataset=D, subject="S1", name="two", measure="power", method="mean", values=np.array([1.0, 2.0]))


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_complex_values_are_stored_and_read_as_complex(D, dtype):
    values = (np.arange(6) + 1j * np.arange(6)[::-1]).reshape(3, 2).astype(dtype)
    name = f"cross {np.dtype(dtype).name}"
    nn.add.statistic(dataset=D, subject="S1", name=name, measure="power", method="mean", axes=["row:sites"], values=values[:, 0])
    back = nn.read.statistic(dataset=D, subject="S1", name=name)
    assert back["value_type"] == "complex"
    assert back.arrays["values"].dtype == dtype and np.array_equal(back.arrays["values"], values[:, 0])
    with pytest.raises(Exception, match="value type complex"):
        nn.add.statistic(dataset=D, subject="S1", name=name + " real", measure="power", method="mean", axes=["row:sites"], values=values[:, 0], value_type="scalar")


def test_an_axis_along_a_pick_and_a_sets_members_refused(D):
    nn.add.selection(dataset=D, subject="S1", name="two sites", type="indices", manifold="sites", indices=np.array([2, 0], np.int32))
    nn.add.statistic(dataset=D, subject="S1", name="at sites", measure="power", method="mean", axes=["site:selection=two sites"], values=np.array([1.0, 2.0]))
    back = nn.read.statistic(dataset=D, subject="S1", name="at sites")
    assert back["axes"][0]["size"] == 2 and back["axes"][0].get("selection_id")
    nn.add.selection(dataset=D, subject="S1", name="halves", type="set", manifold="sites", members=np.array([0, 1, 1], np.int32), entries=["a", "b"])
    with pytest.raises(Exception, match="add measurements --selection halves"):
        nn.add.statistic(dataset=D, subject="S1", name="by half", measure="power", method="mean", axes=["half:selection=halves"], values=np.array([1.0, 2.0]))


def test_a_phase_line_and_a_parameter_line(D):
    made = nn.add.line(dataset=D, subject="S1", name="phase", unit="rad", n=8, spacing=2 * np.pi / 8, dimension="phase")
    assert made["path"] == "line/phase"
    with pytest.raises(Exception, match="one cycle"):
        nn.add.line(dataset=D, subject="S1", name="half", unit="rad", n=8, spacing=np.pi / 8, dimension="phase")
    assert nn.add.line(dataset=D, subject="S1", name="deciles", unit="1", n=10, spacing=0.1, origin=0.05, dimension="decile")["path"] == "line/deciles"
    assert nn.add.line(dataset=D, subject="S1", name="planted", unit="m/s", coordinates=np.array([0.5, 1.0, 2.0, 4.0]), dimension="speed")["path"] == "line/planted"
    nn.add.statistic(dataset=D, subject="S1", name="by phase", measure="power", method="mean", axes=["phase:phase"], values=np.ones(8))
