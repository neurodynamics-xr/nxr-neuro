"""A STORED VOLUME STAYS A LATTICE once a field was made on it (#436). Making a field on a stored manifold copies the manifold's rows into the process's memory
store, which is read before the package's store; the manifold's placement (the torsor field of its voxel-to-mm transform) must come with them, or the volume
read again after its objects were released is a tetrahedral mesh, and a formula on its coordinates asks for a positions array it does not have.
The package is written by another process, so that this one holds none of its rows until it reads them (as a server reading a released package)."""
import gc
import subprocess
import sys
import textwrap

import numpy as np
import nxr_neuro as nn
from nxr_neuro import operations

WRITE = textwrap.dedent("""
    import sys
    import numpy as np
    import nxr_neuro as nn
    work = sys.argv[1]
    nn.create.dataset(dataset=work)
    nn.create.subject(dataset=work, name="tiny")
    session = nn.Session()
    assert session.open_subject(work, "tiny")["result"] == "applied"
    volume = nn.Manifold.volume([4, 3, 2], np.array([[2, 0, 0, -10], [0, 3, 0, -20], [0, 0, 4, 5], [0, 0, 0, 1.0]]).ravel(), name="grid")
    assert session.store(volume, name="grid", subject="tiny")["result"] == "applied"
    session.close_subject("tiny")
""")


def _described_twice(subject):
    """a formula on the volume's coordinates (its x, from the voxel-to-mm transform), checked and described; then its objects released"""
    volume = subject.manifold("grid")
    start = nn.Field.made(volume, np.zeros(24, np.float32), "start", "scalar", "")   # a field on the stored volume: its rows go to the memory store
    formula = nn.Operator.function("expression", volume, volume, {"expression": "x + a"}, {}, "x plus a")
    composition = {"fields": [start], "steps": [{"operator": formula, "inputs": {"a": start.id}, "output": "y"}], "held": ["y"]}
    operations.check_fits(composition)
    document, _ = operations.describe(composition)
    kind = volume.properties()["topology_kind"]
    del volume, start, formula, composition
    gc.collect()
    return kind, document


def test_a_stored_volume_read_again_after_a_field_was_made_on_it_is_still_a_lattice(tmp_path):
    work = tmp_path / "work"
    subprocess.run([sys.executable, "-c", WRITE, str(work)], check=True)
    session = nn.Session()
    assert session.open_subject(str(work), "tiny")["result"] == "applied"
    subject = session.subject("tiny")
    first_kind, first = _described_twice(subject)
    again = subject.manifold("grid")
    assert first_kind == "lattice" and again.kind == "volume" and again.properties()["topology_kind"] == "lattice"
    del again
    gc.collect()
    second_kind, second = _described_twice(subject)   # before the fix: "'grid placement' has no array `values`"
    assert second_kind == "lattice" and len(second["operators"]) == len(first["operators"]) == 1
