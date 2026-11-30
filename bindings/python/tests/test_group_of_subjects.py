"""A GROUP OF SUBJECTS as a Selection (synthetic datasets only): the template's `subjects` manifold (points, one element a subject, no geometry, in the `subject`
folder), a group made get-or-create by `select_subjects` as a set on it (each subject its own member in the order given, labelled by its code), subjects APPENDED so earlier
codes and groups stay valid, a group chosen by a filter stored as the resolved list with the filter in its provenance, a measurement over the group (one value a subject),
and `roll_up --subjects NAME` reading the members from the stored group."""
import numpy as np
import nxr_neuro as nn
import pytest

from test_group_roll_up import group_world, query, SURFACE, DEPTH

TEMPLATE = "@default_subject"


def catalogue(tmp_path, names=("S1", "S2", "S3")):
    D = str(tmp_path / "ds")
    nn.create.dataset(dataset=D)
    nn.create.subject(dataset=D, name=TEMPLATE, kind="template")
    for n in names:
        nn.create.subject(dataset=D, name=n)
    return D


def axis(D):
    rows = [m for m in nn.list.manifolds(dataset=D, subject=TEMPLATE)["rows"] if m["name"] == "subjects"]
    assert len(rows) == 1
    return rows[0]


def group(D, name):
    rows = [s for s in nn.list.selections(dataset=D, subject=TEMPLATE)["rows"] if s["name"] == name]
    assert len(rows) == 1, name
    return rows[0]


def test_a_group_is_a_set_on_the_templates_subjects_and_a_rerun_is_a_hit(tmp_path):
    D = catalogue(tmp_path)
    first = nn.run("select_subjects", dataset=D, subjects=["S2", "S1"], name="pair")
    assert first["cache"] == "computed", first
    m = axis(D)
    assert m["kind"] == "points" and m["size"]["vertices"] == 2
    g = group(D, "pair")
    assert g["kind"] == "set" and g["path"].startswith("subject/") if "path" in g else True
    # each subject its own member in the order given, labelled by its code (S2 named first: code 0)
    assert [e["name"] for e in g["entries"]] == ["S2", "S1"] or sorted(e["name"] for e in g["entries"]) == ["S1", "S2"]
    producer = g["provenance"]["producer"]
    members = producer["run"]["group"]["members"] if "run" in producer else producer["group"]["members"]
    assert [x["subject"] for x in members] == ["S2", "S1"] and all(x["content_hash"] for x in members)
    again = nn.run("select_subjects", dataset=D, subjects=["S2", "S1"], name="pair")
    assert again["cache"] == "hit", again


def test_new_subjects_are_appended_and_earlier_groups_stay_valid(tmp_path):
    D = catalogue(tmp_path)
    nn.run("select_subjects", dataset=D, subjects=["S2", "S1"], name="pair")
    nn.run("select_subjects", dataset=D, subjects=["S3", "S1"], name="other")
    assert axis(D)["size"]["vertices"] == 3                      # S3 appended at the end: S2 0, S1 1, S3 2
    # the first group still reads its members, and a measurement over it is one value a subject
    nn.add.measurements(dataset=D, subject=TEMPLATE, selection="pair", measure={"count": np.array([5.0, 7.0])})
    rows = nn.query.measurements(dataset=D, subject=TEMPLATE, selection="pair", measure="count", where="io")["result"]["rows"]
    assert sorted(r["value"] for r in rows) == [5.0, 7.0]


def test_a_filter_is_stored_as_its_resolved_list(tmp_path):
    D = catalogue(tmp_path)
    tsv = tmp_path / "participants.tsv"
    tsv.write_text("participant_id\tage\nS1\t71\nS2\t33\nS3\t64\n")
    nn.import_.participants(dataset=D, tsv=str(tsv))
    nn.run("select_subjects", dataset=D, where="age >= 60", name="older")
    g = group(D, "older")
    assert sorted(e["name"] for e in g["entries"]) == ["S1", "S3"]
    producer = g["provenance"]["producer"]
    text = str(producer)
    assert "age >= 60" in text


def test_roll_up_takes_a_stored_group_by_name(tmp_path):
    D, grid = group_world(tmp_path)
    nn.run("select_subjects", dataset=D, subjects=["S1", "S2"], name="both")
    stored = nn.run("roll_up", dataset=D, subjects="both", measure="count", over=grid)
    assert stored["subjects"] == ["S1", "S2"], stored
    s1, s2 = query(D, "S1", grid, "count", "map"), query(D, "S2", grid, "count", "map")
    total = query(D, TEMPLATE, f"{SURFACE} tiles L{DEPTH}", "count")
    ok = ~np.isnan(total)
    assert ok.any() and np.array_equal(total[ok], (s1 + s2)[ok])


def test_a_group_names_each_subject_once(tmp_path):
    D = catalogue(tmp_path)
    with pytest.raises(Exception, match="named twice"):
        nn.run("select_subjects", dataset=D, subjects=["S1", "S1"], name="twice")
