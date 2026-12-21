"""A pipeline run by the session from Python, with the caller's STORE option: where each object goes (subject, session or run) is the caller's choice,
never the definition's; the ids are the same whatever the option."""

import pytest

import nxr_neuro as nn
from nxr_neuro import operations
from test_grid import icosphere


def test_run_pipeline_store_option(tmp_path):
    ds = tmp_path / "demo"
    P, F = icosphere()
    nn.create.dataset(dataset=ds)
    nn.create.subject(dataset=ds, name="S1")
    nn.add.surface(dataset=ds, subject="S1", name="sphere", vertices=P, faces=F)
    parameters = {"surface": "sphere", "modes": 6}

    def run(**options):
        return operations.run_pipeline(nn.open_dataset(ds).subject("S1"), "eigensolve", parameters, **options)

    # held for the run: computed, nothing written, so the next run computes again
    held, computed, found = run(store={"default": "run"})
    assert held and computed and not found
    # the default (the outputs to the subject): computed again, under the same ids, and written
    written, computed, found = run()
    assert computed and {k: v.id for k, v in written.items()} == {k: v.id for k, v in held.items()}
    # written: a later run finds every step that makes what it gives back and computes nothing
    again, computed, found = run()
    assert not computed and found and {k: v.id for k, v in again.items()} == {k: v.id for k, v in written.items()}
    # a name the definition does not make is refused, naming the names it makes
    with pytest.raises(Exception, match="does not make"):
        run(store={"no_such_object": "run"})
    # `missing` takes recompute or refuse only
    with pytest.raises(Exception):
        run(missing="sometimes")


def test_session_read_of_a_recipe_follows_missing(tmp_path):
    """an input held for the run of a written object is kept as a RECIPE (rows and derivation, no array); the session's read of it follows `missing`:
    refused naming its recipe, or made again under the same id"""
    import numpy as np

    ds = tmp_path / "demo"
    P, F = icosphere()
    n = len(P)
    nn.create.dataset(dataset=ds)
    nn.create.subject(dataset=ds, name="S1")
    nn.add.surface(dataset=ds, subject="S1", name="sphere", vertices=P, faces=F)
    draws = np.stack([1.5 * np.cos(P[:, 0]), 1.5 * np.sin(P[:, 0])], axis=1)   # one complex draw a vertex: two trailing float64 components
    nn.add.field(dataset=ds, subject="S1", name="draws", manifold="sphere", values=draws, value_type="complex", unit="a.u.")
    nn.add.field(dataset=ds, subject="S1", name="gain", manifold="sphere", values=np.full(n, 2.0), unit="a.u.")
    definition = tmp_path / "recipe_gain.yaml"
    definition.write_text(
        "pipeline: recipe_gain\nversion: 1\ndescription: a gain of a cross-spectrum\nscope: subject\ninputs:\n"
        "  draws: {field: any, where: {name: draws}}\n  gain: {field: any, where: {name: gain}}\n"
        "steps:\n  before:\n    - {node: geometry.product_cross_spectrum, in: {draws: draws}, out: [spectrum]}\n"
        "    - {node: geometry.product_gain, in: {spectrum: spectrum, left_gain: gain, right_gain: gain}, out: [gained]}\n"
        "outputs:\n  spectrum: {kind: field, name: recipe spectrum}\n  gained: {kind: field, name: recipe gained}\n")
    outputs, computed, found = operations.run_pipeline(nn.open_dataset(ds).subject("S1"), str(definition), {}, store={"spectrum": "run"})
    spectrum = outputs["spectrum"].id

    s = nn.Session()
    assert s.open_subject(ds, "S1")["result"] == "applied"
    assert s.missing == "recompute"
    s.missing = "refuse"
    with pytest.raises(Exception, match="was not written"):
        s.object(spectrum)
    s.missing = "recompute"
    remade = s.object(spectrum)
    assert remade is not None and remade.id == spectrum and s.object(spectrum) is remade
    with pytest.raises(Exception):
        s.missing = "sometimes"
