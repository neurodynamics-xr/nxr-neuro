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
