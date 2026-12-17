"""THE COMPUTE GRAPH through the binding (nxr/session/describe.h): a composition of declared operations, linear or not, checked on attributes and described
as the document an engine runs. Synthetic: the two-level network of session/test/data, its inputs and nodes only."""
import json
from pathlib import Path

import pytest

from nxr_neuro import operations

FIXTURE = Path(__file__).resolve().parents[3] / "session" / "test" / "data" / "compute_graph_two_levels.json"


def _composition():
    written = json.loads(FIXTURE.read_text())
    outputs = {n["output"] for n in written["nodes"]}
    nodes = [{k: v for k, v in n.items() if k != "library"} for n in written["nodes"]]
    return written, {**written, "fields": [f for f in written["fields"] if f["id"] not in outputs], "nodes": nodes}


def test_the_composition_is_described_with_library_ids():
    written, composition = _composition()
    document = operations.describe(composition)
    assert document["kind"] == "compute_graph" and document["version"] == 0
    assert {n["id"]: n["library"] for n in document["nodes"]} == {
        n["id"]: {"neighbour_sum": "L-E12", "sample_at_points": "L-M25"}.get(n["form"], n["library"]) for n in written["nodes"]}
    assert {f["id"]: f for f in document["fields"]} == {f["id"]: f for f in written["fields"]}
    assert [f["id"] for f in operations.check_fits(composition)] == [f["id"] for f in document["fields"]]
    assert operations.get("L-E12")["forms"][0]["name"] == "neighbour_sum"


def test_a_wrong_shape_is_refused_naming_the_node():
    _, composition = _composition()
    for a in composition["arrays"]:
        if a["id"] == "w5":
            a["shape"] = [4, 3, 3, 3, 3]
    with pytest.raises(ValueError, match=r"node 'conv7' \(convolution, L-F02\)"):
        operations.check_fits(composition)
