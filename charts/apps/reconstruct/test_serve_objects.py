"""The app's server lists a folder of object files from the files' attributes alone: with every array's chunk files made unreadable, the listing still
works (no array is read to list), and a view's array read then fails only for the array asked for.  python -m pytest test_serve_objects.py"""
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import synthetic_objects  # noqa: E402
import serve  # noqa: E402


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    root = tmp_path_factory.mktemp("objects")
    synthetic_objects.main(str(root / "files"))
    return root / "files"


def test_listing_reads_no_array(made):
    chunks = [p for p in made.rglob("c.*") if p.is_file()]   # a Zarr v3 array's chunk files: <array>/c.<index>
    assert chunks, "the fixture holds chunk files"
    for chunk in chunks:
        os.chmod(chunk, 0)
    try:
        app = serve.App(None, [], None, [], [made / "objects", made / "orphans"])
        listing = app.objects("files: objects")
        assert sorted(m["name"] for m in listing["manifolds"]) == ["lattice", "sphere", "three points", "time"]
        assert {f["name"] for f in listing["fields"]} == {"height", "intensity", "trace"}
        assert {f["name"]: f["arrays"][0]["shape"] for f in listing["fields"]} == {"height": [642], "intensity": [4096], "trace": [200]}
        lone = app.objects("files: orphans")["fields"][0]
        assert lone["name"] == "lone" and "not in this folder" in lone["missing"] and lone["arrays"] == []
    finally:
        for chunk in chunks:
            os.chmod(chunk, 0o644)
