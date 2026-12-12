"""The selection class through the Python face (compute/include/nxr/selection, select/independence.h): makers and readers, round trips from a maker to its resolved
form, product codes, the combinations, the independence of an atom, and the bridge to the store, all on synthetic selections and a fake `read.selection` result."""

import numpy as np
import pytest

from nxr_neuro import _commands
from nxr_neuro.compute import selection as sel

TIME = sel.Line("s", 1000, 0.0, 0.01)          # 1000 points, 100 Hz, 10 s


def spans_of(s):
    return [(m.extents[0][1], m.extents[0][2]) for m in s.members]


def test_makers_and_fields():
    p = sel.point(7, code=3)
    assert (p.type, p.center, p.code) == ("point", 7, 3)
    d = sel.distance(5, 2.5, "mm")
    assert (d.type, d.center, d.radius, d.unit) == ("distance", 5, 2.5, "mm")
    s = sel.span([(0, 1.0, 2.0)], unit="s")
    assert s.type == "span" and s.extents == [(0, 1.0, 2.0)] and s.unit == "s"
    a = sel.spanAbout([(0, 5.0, 2.0)], unit="s")
    assert a.extents == [(0, 4.0, 6.0)] and sel.aboutOf(a) == [(0, 5.0, 2.0)]
    i = sel.indices([5, 1, 3, 3])
    assert i.type == "indices" and i.indices.tolist() == [1, 3, 5] and i.indices.dtype == np.int32
    with pytest.raises(ValueError, match="stop"):
        sel.span([(0, 2.0, 1.0)])


def test_set_of_members_round_trip_to_elements_and_member_of():
    atlas = sel.fromLabels([1035, 1035, 2035, -1, 2035, 3000], lookup=[{"code": 1035, "name": "a", "color": None}, {"code": 2035, "name": "b", "color": (1, 2, 3)}, {"code": 3000, "name": "c", "color": None}])
    assert atlas.type == "set" and atlas.family == "irregular" and sel.count(atlas) == 3
    assert atlas.member_of.tolist() == [0, 0, 1, -1, 1, 2] and atlas.member_codes.tolist() == [1035, 2035, 3000]
    assert atlas.lookup[1] == {"code": 2035, "name": "b", "color": (1, 2, 3)}
    assert sel.memberAt(atlas, 4) == 1 and sel.labelAt(atlas, 4) == 2035 and sel.labelAt(atlas, 3) is None
    assert sel.membersWithLabel(atlas, 3000) == [2] and sel.memberLabel(atlas, 1) == 2035
    assert sel.disjoint(atlas)
    form = sel.resolveElements(atlas, 6)
    assert isinstance(form, sel.Elements) and form.offsets.tolist() == [0, 2, 4, 5] and form.elements.tolist() == [0, 1, 2, 4, 5]
    back = sel.resolveMemberOf(atlas, 6)
    assert back.member_of.tolist() == atlas.member_of.tolist() and back.members == 3
    assert sel.memberIndices(atlas, 1).indices.tolist() == [2, 4]


def test_tiling_to_rule_and_intervals():
    t = sel.tiled(0.0, 1.0, 1.0, 5, "s")
    assert t.family == "grid" and t.tiling == {"origin": 0.0, "width": 1.0, "hop": 1.0, "count": 5}
    rule = sel.resolveRule(t, TIME)
    assert rule == sel.Rule(0, 100, 100, 5, 1000)
    iv = sel.resolveIntervals(t, TIME)
    assert iv.start.tolist() == [0, 100, 200, 300, 400] and iv.stop.tolist() == [100, 200, 300, 400, 500]
    assert sel.membersAt(t, 2.5) == [2]
    assert sel.member(t, 3).extents == [(0, 3.0, 4.0)]


def test_events_to_intervals_and_member_of():
    ev = sel.setOfSpans([1.0, 4.0], [2.0, 5.5], unit="s", codes=[7, -1], lookup=[{"code": 7, "name": "burst", "color": None}])
    assert ev.family == "irregular" and [m.code for m in ev.members] == [7, None]
    iv = sel.resolveIntervals(ev, TIME)
    assert iv.offsets.tolist() == [0, 1, 2] and iv.start.tolist() == [100, 400] and iv.stop.tolist() == [200, 550]
    mo = sel.resolveMemberOf(ev, TIME)
    assert mo.members == 2 and mo.member_of[150] == 0 and mo.member_of[450] == 1 and mo.member_of[300] == -1


def test_box_and_product_forms():
    box = sel.span([(0, 1.0, 2.0), (1, 2.0, 4.0)])
    form = sel.resolveBox(box, [TIME, sel.Line("index", 10, 0.0, 1.0)])
    assert form.counts == [1, 1] and form.factors[0].start.tolist() == [100] and form.factors[1].start.tolist() == [2] and form.factors[1].stop.tolist() == [4]
    prod = sel.product([sel.tiled(0.0, 1.0, 1.0, 4, "s"), sel.elementsGrid(3)])
    assert prod.family == "grid" and prod.radices == [4, 3] and sel.count(prod) == 12
    pf = sel.resolveProduct(prod, [sel.Space("intervals", TIME), sel.Space("elements", None, 3)])
    assert pf.radices == [4, 3] and pf.counts == [4, 3]
    with pytest.raises(ValueError):
        sel.resolveIntervals(prod, TIME)


def test_product_codes_and_roll_up():
    assert sel.productCode([4, 3], [2, 1]) == 2 + 4 * 1
    assert sel.productCodes([4, 3], 6) == [2, 1]
    assert sel.productCode([4, 3], [2, -1]) == -1
    for code in range(12):
        assert sel.productCode([4, 3], sel.productCodes([4, 3], code)) == code
    with pytest.raises(ValueError):
        sel.productCodes([4, 3], 12)
    prod = sel.product([sel.tiled(0.0, 1.0, 1.0, 4, "s"), sel.elementsGrid(3)])
    assert sel.rolledRadices(prod, 0, 1) == [2, 3]
    assert sel.coarserCode(prod, 2 + 4 * 1, 0, 1) == 1 + 2 * 1
    assert sel.rollupRefusal(prod, 1) is not None            # an elements grid does not roll up by shifts
    irregular = sel.setOfMembers([0, 1, 1])
    assert sel.rollupRefusal(irregular) is not None and not sel.isGrid(irregular)
    joint = sel.joint([sel.tiled(0.0, 1.0, 1.0, 5, "s"), sel.elementsGrid(2)])
    assert joint.radices == [8, 2]


def test_dyadic_grid_levels():
    codes = np.array([0, 1, 2, 3, 3, 0], dtype=np.int32)         # depth 2, one slot: tiles 0..3
    g = sel.dyadicGrid(codes, 2, 1, levels=[sel.setOf([]) for _ in range(3)])      # levels 0, 1, 2, coarsest first
    assert sel.hasLevels(g) and sel.levelOrdinal(g, 1) == 1
    assert g.grid["kind"] == "dyadic" and sel.count(g) == 4 and sel.isGrid(g)
    assert sel.memberAt(g, 3) == 3 and sel.memberAt(g, 3, 1) == 1       # level ordinal 1: code >> 1


def test_combine_indices_and_the_complement():
    a, b = sel.indices([1, 2, 3, 4, 5]), sel.indices([4, 5, 6])
    assert sel.unionOf(a, b).indices.tolist() == [1, 2, 3, 4, 5, 6]
    assert sel.intersectionOf(a, b).indices.tolist() == [4, 5]
    assert sel.differenceOf(a, b).indices.tolist() == [1, 2, 3]
    whole = sel.indices(np.arange(8))
    assert sel.differenceOf(whole, a).indices.tolist() == [0, 6, 7]
    assert sel.unionOf(sel.point(0), a).indices.tolist() == [0, 1, 2, 3, 4, 5]


def test_combine_spans():
    x = sel.setOfSpans([0, 20, 40], [10, 30, 50], "s")
    y = sel.setOfSpans([5, 45], [25, 60], "s")
    assert spans_of(sel.unionOf(x, y)) == [(0, 30), (40, 60)]
    assert spans_of(sel.intersectionOf(x, y)) == [(5, 10), (20, 25), (45, 50)]
    assert spans_of(sel.differenceOf(x, y)) == [(0, 5), (25, 30), (40, 45)]
    whole = sel.span([(0, 0.0, 100.0)], unit="s")
    assert spans_of(sel.differenceOf(whole, x)) == [(10, 20), (30, 40), (50, 100)]
    with pytest.raises(ValueError, match="cannot be combined"):
        sel.unionOf(sel.indices([1]), x)
    with pytest.raises(ValueError, match="two units"):
        sel.unionOf(x, sel.setOfSpans([0], [1], "Hz"))


def test_independence_of_an_atom():
    assert sel.independentCount(np.ones(40)) == pytest.approx(40)
    assert sel.independentCount(np.full(7, 3.0)) == pytest.approx(7)
    assert sel.independentCount([0, 0.5, 1, 0.5, 0]) == pytest.approx(1.5)
    assert sel.independentLevel(np.ones(64), 10) == 6
    assert sel.independentLevel(np.ones(4096), 9) == 9
    joint = np.outer(np.ones(8), np.ones(16))
    assert sel.independentCount(joint) == pytest.approx(128) and sel.independentLevel(joint, 20) == 7
    with pytest.raises(ValueError):
        sel.independentCount(np.zeros(3))


def test_resolve_distances_on_a_sheet():
    n = 6
    xs, ys = np.meshgrid(np.arange(n, dtype=float), np.arange(n, dtype=float))
    verts = np.c_[xs.ravel(), ys.ravel(), np.zeros(n * n)]
    faces = []
    for r in range(n - 1):
        for c in range(n - 1):
            v = r * n + c
            faces += [[v, v + 1, v + n], [v + 1, v + n + 1, v + n]]
    held = sel.resolveDistances([sel.distance(14, 1.2, "mm"), sel.distance(14, 0.0, "mm")], verts, np.array(faces))
    assert held[1].indices.tolist() == [14]
    assert 14 in held[0].indices.tolist() and 1 < len(held[0].indices) < n * n


# ── the bridge to the store ──
def result(meta, **arrays):
    r = _commands.Result(meta, arrays)
    return r


def test_from_stored_set_per_element():
    r = result({"class": "selection", "type": "set", "name": "atlas", "dictionary": [{"code": 0, "name": "unassigned"}, {"code": 5, "name": "motor"}]},
               values=np.array([0, 1, -1, 1], dtype=np.int32), labels=np.array([0, 5], dtype=np.int64), codes=np.array([0, 5, -1, 5], dtype=np.int64))
    s = sel.Selection.from_stored(r)
    assert s.member_of.tolist() == [0, 1, -1, 1] and s.member_codes.tolist() == [0, 5] and [e["name"] for e in s.lookup] == ["unassigned", "motor"]


def test_from_stored_spans_and_picks_and_refusals():
    r = result({"class": "selection", "type": "spans", "unit": "s", "dictionary": []}, start=np.array([1.0, 3.0]), stop=np.array([2.0, 4.0]), code=np.array([-1, -1], dtype=np.int64))
    s = sel.Selection.from_stored(r)
    assert spans_of(s) == [(1.0, 2.0), (3.0, 4.0)] and s.unit == "s"
    picks = result({"class": "selection", "type": "indices"}, values=np.array([2, 4, 9], dtype=np.int64))
    assert sel.fromStored(picks).indices.tolist() == [2, 4, 9]
    with pytest.raises(ValueError, match="sorted"):
        sel.fromStored(result({"type": "indices"}, values=np.array([4, 2], dtype=np.int64)))
    with pytest.raises(ValueError, match="no stored array"):
        sel.fromStored(result({"type": "set", "name": "grid"}))
    weighted = result({"type": "spans", "unit": "s"}, start=np.array([1.0]), stop=np.array([2.0]), code=np.array([-1]), weights=np.array([0.5]))
    with pytest.raises(ValueError, match="weights"):
        sel.fromStored(weighted)
    assert sel.fromStored(weighted, ignore_weights=True).type == "set"


def test_to_add_arguments_round_trips():
    atlas = sel.fromLabels([0, 1, 1, -1, 2], lookup=[{"code": 0, "name": "a", "color": None}, {"code": 1, "name": "b", "color": None}, {"code": 2, "name": "c", "color": None}])
    args = sel.selection_to_add_arguments(atlas)
    assert args["type"] == "set" and args["members"].tolist() == [0, 1, 1, -1, 2] and args["entries"] == "a,b,c"
    ev = sel.setOfSpans([1.0, 4.0], [2.0, 5.0], "s", codes=[0, -1])
    args = sel.selection_to_add_arguments(ev)
    assert args["type"] == "spans" and args["spans"].tolist() == [[1.0, 2.0, 0.0], [4.0, 5.0, -1.0]]
    assert sel.selection_to_add_arguments(sel.span([(0, 1.0, 2.0)], unit="s"))["spans"].tolist() == [[1.0, 2.0, -1.0]]
    assert sel.selection_to_add_arguments(sel.indices([3, 1]))["indices"].tolist() == [1, 3]
    back = sel.fromStored(result({"type": "spans", "unit": "s"}, start=args["spans"][:, 0], stop=args["spans"][:, 1], code=args["spans"][:, 2].astype(np.int64)))
    assert spans_of(back) == spans_of(ev)


@pytest.mark.parametrize("make, reason", [
    (lambda: sel.point(1), "point"),
    (lambda: sel.distance(1, 1.0, "mm"), "distance"),
    (lambda: sel.span([(0, 0.0, 1.0), (1, 0.0, 1.0)]), "box"),
    (lambda: sel.tiled(0.0, 1.0, 1.0, 3, "s"), "grid"),
    (lambda: sel.elementsGrid(4), "grid"),
    (lambda: sel.product([sel.tiled(0.0, 1.0, 1.0, 3, "s"), sel.elementsGrid(2)]), "product"),
    (lambda: sel.indices([1], code=2), "label"),
    (lambda: sel.setOfMembers([0, 1, 1], [5, 3]), "order"),
    (lambda: sel.setOfMembers([0, 0, 0], [4, 5]), "no element"),
    (lambda: sel.fromLabels([1, 2], lookup=[{"code": 1, "name": "x", "color": None}, {"code": 2, "name": "y", "color": None}]), "0, 1, 2"),
    (lambda: sel.fromLabels([0, 1], lookup=[{"code": 0, "name": "x", "color": (1, 2, 3)}, {"code": 1, "name": "y", "color": None}]), "colours"),
])
def test_to_add_arguments_refuses_what_the_store_cannot_hold(make, reason):
    with pytest.raises(ValueError, match=reason):
        sel.selection_to_add_arguments(make())
