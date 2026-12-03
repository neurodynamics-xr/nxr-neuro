"""The selection class of nxr-neuro, from Python (`nxr/selection/selection.h`, `resolved.h`, `combine.h`; `nxr/select/independence.h`).

A `Selection` is a set of cells of one manifold: picking only (`docs/vocabulary.md`). Its five types are `point`, `span`, `distance`, `indices` and `set`; a set is a
grid (a partition of the manifold made before any data) or irregular (made by detection). The functions below make selections, read them, resolve them to the
array forms a compute loops over, and combine them; every rule is the library's, nothing is computed here.

    makers      point, span, spanAbout, distance, indices, setOf, setOfSpans, tiled, elementsGrid, setOfMembers, fromLabels, dyadicGrid, product, joint, level
    readers     count, isGrid, rollupRefusal, factorRefusal, coarserCode, rolledRadices, hasLevels, levelOrdinal, productCode, productCodes, member, membersAt,
                memberAt, labelAt, memberLabel, membersWithLabel, memberIndices, disjoint
    resolvers   resolveRule, resolveIntervals, resolveElements, resolveMemberOf, resolveProduct, resolveBox, resolveDistances  (forms as named tuples of arrays)
    combining   unionOf, intersectionOf, differenceOf   (the complement is differenceOf the whole manifold and the selection)
    atoms       independentCount, independentLevel   (how many independent values an atom's gains give, and the finest level they fill)

A lookup (what a set's labels mean) is a list of `{"code": int, "name": str, "color": (r, g, b) or None}`.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from ... import _core

Selection = _core.Selection


# ── the forms ────────────────────────────────────────────────────────────────────────────
class Line(NamedTuple):
    """A line of `count` points `spacing` apart from `origin`, in `unit` (a time line: spacing = 1 / sampling rate, unit "s")."""

    unit: str
    count: int
    origin: float
    spacing: float


class Rule(NamedTuple):
    """Closed form on a line of `size` points: member k is [origin + k hop, origin + k hop + width) clipped to the line."""

    origin: int
    width: int
    hop: int
    count: int
    size: int


class Intervals(NamedTuple):
    """Per member, sorted disjoint [start, stop) index intervals on a line of `size` points; member m's are `offsets[m]` .. `offsets[m + 1]`."""

    size: int
    offsets: np.ndarray
    start: np.ndarray
    stop: np.ndarray


class Elements(NamedTuple):
    """Per member, its sorted elements on a manifold of `size` elements; member m's are `elements[offsets[m]:offsets[m + 1]]`."""

    size: int
    offsets: np.ndarray
    elements: np.ndarray


class MemberOfElement(NamedTuple):
    """The member number of each element (-1: in none) and the member count; disjoint members only."""

    member_of: np.ndarray
    members: int


class ProductForm(NamedTuple):
    """A product (or a box) resolved: each factor's form, each factor's member count, and the radices of the mixed-radix code (first factor fastest)."""

    factors: list
    counts: list
    radices: list


class Space(NamedTuple):
    """Where a factor lies and the form wanted: `form` one of "rule", "intervals", "elements", "member_of"; on a `line`, or (`line` None) on `size` elements."""

    form: str = "intervals"
    line: Line | None = None
    size: int = 0


def _form(raw):
    kind = raw[0]
    if kind == "rule":
        return Rule(*raw[1:])
    if kind == "intervals":
        return Intervals(*raw[1:])
    if kind == "elements":
        return Elements(*raw[1:])
    return MemberOfElement(*raw[1:])


def _product_form(raw) -> ProductForm:
    return ProductForm([_form(f) for f in raw[0]], list(raw[1]), list(raw[2]))


def _line(line):
    return (str(line[0]), int(line[1]), float(line[2]), float(line[3]))


def _ints32(a):
    return np.ascontiguousarray(a, dtype=np.int32).ravel()


def _ints64(a):
    return np.ascontiguousarray(a, dtype=np.int64).ravel()


def _doubles(a):
    return np.ascontiguousarray(a, dtype=np.float64).ravel()


# ── making ───────────────────────────────────────────────────────────────────────────────
def point(center: int, code: int | None = None) -> Selection:
    """One element."""
    return _core.selection_point(int(center), code)


def span(extents, unit: str = "", code: int | None = None) -> Selection:
    """Bounds [start, stop) per axis: `extents` is a list of (axis, start, stop); on a product manifold one extent per factor is a box. An instant is start == stop."""
    return _core.selection_span([(int(a), float(b), float(c)) for a, b, c in extents], code, unit)


def spanAbout(about, unit: str = "", code: int | None = None) -> Selection:
    """An irregular member by centre and extent on each axis: `about` is a list of (axis, centre, extent); the span is [centre - extent / 2, centre + extent / 2)."""
    return _core.selection_span_about([(int(a), float(b), float(c)) for a, b, c in about], code, unit)


def aboutOf(span_selection: Selection) -> list:
    """A span's description by centre and extent, one (axis, centre, extent) per axis (the inverse of `spanAbout`)."""
    return _core.selection_about(span_selection)


def distance(center: int, radius: float, unit: str, code: int | None = None) -> Selection:
    """A centre element and a radius >= 0 under the manifold's metric (resolve it with `resolveDistances`)."""
    return _core.selection_distance(int(center), float(radius), unit, code)


def indices(elements, code: int | None = None) -> Selection:
    """An explicit list of elements (sorted, each once)."""
    return _core.selection_indices(_ints32(elements), code)


def setOf(members, lookup: list | None = None) -> Selection:
    """A set whose members are the given selections, labelled through `lookup`."""
    return _core.selection_set(list(members), lookup)


def setOfSpans(start, stop, unit: str, codes=None, lookup: list | None = None) -> Selection:
    """A set of spans on a line (events, bursts, bad segments), in time order, irregular; `codes` are the members' labels (a negative code: none)."""
    return _core.selection_set_of_spans(_doubles(start), _doubles(stop), None if codes is None else _ints64(codes), unit, lookup)


def tiled(origin: float, width: float, hop: float, count: int, unit: str) -> Selection:
    """A set of `count` spans of `width` on a line, a new one every `hop` from `origin`: a grid when hop >= width."""
    return _core.selection_tiled(float(origin), float(width), float(hop), int(count), unit)


def elementsGrid(size: int) -> Selection:
    """The grid of a manifold of `size` elements: every element its own member."""
    return _core.selection_elements_grid(int(size))


def setOfMembers(member_of, member_codes=None, lookup: list | None = None) -> Selection:
    """An irregular set per element by member number (-1: none), each member's label in `member_codes` (empty: member i is labelled i)."""
    return _core.selection_set_of_members(_ints32(member_of), None if member_codes is None else _ints64(member_codes), lookup)


def fromLabels(element_labels, lookup: list | None = None) -> Selection:
    """An irregular set per element from a label per element (-1: none): one member for each distinct label, numbered in ascending label order."""
    return _core.selection_from_labels(_ints32(element_labels), lookup)


def dyadicGrid(codes, depth: int, slots: int, levels=()) -> Selection:
    """A dyadic grid from the tile code of every element at level `depth` (h 2^depth + t; -1: none) and its levels' descriptions."""
    return _core.selection_dyadic_grid(_ints32(codes), int(depth), int(slots), list(levels))


def product(factors) -> Selection:
    """The product of two or more sets, each on its own manifold, coded mixed radix with the first factor fastest."""
    return _core.selection_product(list(factors))


def joint(factors) -> Selection:
    """The joint partition: a product whose first factor's radix is the next power of two, so a code is (rest << bits) | frame."""
    return _core.selection_joint(list(factors))


def level(grid: Selection, k: int) -> Selection:
    """A grid with levels: the level labelled `k` as a grid of its own."""
    return _core.selection_level(grid, int(k))


# ── reading ──────────────────────────────────────────────────────────────────────────────
def count(selection: Selection) -> int:
    """How many members a set has (empty ones included); 1 for a selection that is not a set."""
    return _core.selection_count(selection)


def isGrid(selection: Selection) -> bool:
    return _core.selection_is_grid(selection)


def factorRefusal(selection: Selection) -> str | None:
    """Why `selection` cannot be a factor of a product, or None."""
    return _core.selection_factor_refusal(selection)


def rollupRefusal(selection: Selection, factor: int = -1) -> str | None:
    """Why a level roll-up of `selection` is refused (only a grid rolls up), or None; for a product `factor` names the factor rolled (-1: the whole product)."""
    return _core.selection_rollup_refusal(selection, int(factor))


def coarserCode(product_selection: Selection, code: int, factor: int, shift: int) -> int:
    """The code of the member that holds product member `code` once factor `factor` is rolled up by `shift`."""
    return _core.selection_coarser_code(product_selection, int(code), int(factor), int(shift))


def rolledRadices(product_selection: Selection, factor: int, shift: int) -> list:
    """The product's radices with factor `factor` rolled up by `shift`."""
    return _core.selection_rolled_radices(product_selection, int(factor), int(shift))


def hasLevels(selection: Selection) -> bool:
    return _core.selection_has_levels(selection)


def levelOrdinal(grid: Selection, k: int) -> int:
    """The ordinal (identity) of the level labelled `k` of a grid with levels."""
    return _core.selection_level_ordinal(grid, int(k))


def productCode(radices, codes) -> int:
    """The code of one member per factor, first factor fastest: c0 + n0 (c1 + n1 (..)); -1 when any factor's member is -1."""
    return _core.selection_product_code([int(r) for r in radices], [int(c) for c in codes])


def productCodes(radices, code: int) -> list:
    """The member of each factor that a product code names (first factor fastest)."""
    return _core.selection_product_codes([int(r) for r in radices], int(code))


def factorLabels(product_selection: Selection, k: int) -> list:
    """A product's member k: the factors' labels (None for a grid's member)."""
    return _core.selection_factor_labels(product_selection, int(k))


def member(selection: Selection, k: int) -> Selection:
    """Member k of a set given by members or a rule."""
    return _core.selection_member(selection, int(k))


def membersAt(selection: Selection, value: float) -> list:
    """A set of spans on a line: the members holding `value`."""
    return _core.selection_members_at(selection, float(value))


def memberAt(selection: Selection, element: int, level: int = -1) -> int:
    """A set per element: the member number of `element` (-1: none); a dyadic grid at level ordinal `level` (-1: its own depth)."""
    return _core.selection_member_at(selection, int(element), int(level))


def labelAt(selection: Selection, element: int) -> int | None:
    """An irregular set per element: the label of the member holding `element`, or None."""
    return _core.selection_label_at(selection, int(element))


def memberLabel(selection: Selection, member_number: int) -> int | None:
    return _core.selection_member_label(selection, int(member_number))


def membersWithLabel(selection: Selection, label: int) -> list:
    return _core.selection_members_with_label(selection, int(label))


def memberIndices(selection: Selection, member_number: int) -> Selection:
    """One member of a set per element as an `indices` selection carrying its label."""
    return _core.selection_member_indices(selection, int(member_number))


def disjoint(selection: Selection) -> bool:
    """Are the members of a set disjoint (no element in two)?"""
    return _core.selection_disjoint(selection)


# ── resolving ────────────────────────────────────────────────────────────────────────────
def resolveRule(selection: Selection, line: Line) -> Rule:
    """The closed form of a tiling whose origin, width and hop are whole points of `line`."""
    return _form(_core.selection_resolve_rule(selection, _line(line)))


def resolveIntervals(selection: Selection, line: Line) -> Intervals:
    """Per member, its [start, stop) point intervals on `line`."""
    return _form(_core.selection_resolve_intervals(selection, _line(line)))


def resolveElements(selection: Selection, size: int) -> Elements:
    """Per member, its sorted elements on a manifold of `size` elements."""
    return _form(_core.selection_resolve_elements(selection, int(size)))


def resolveMemberOf(selection: Selection, on) -> MemberOfElement:
    """The member number of each element (-1: none); `on` is a `Line` (points of a line) or an int (elements of a manifold). Members that share an element are refused."""
    if isinstance(on, (int, np.integer)):
        return _form(_core.selection_resolve_member_of_elements(selection, int(on)))
    return _form(_core.selection_resolve_member_of_line(selection, _line(on)))


def resolveProduct(product_selection: Selection, spaces) -> ProductForm:
    """A product of grids resolved, each factor in its `Space`'s form."""
    return _product_form(_core.selection_resolve_product(product_selection, [(s.form, None if s.line is None else _line(s.line), int(s.size)) for s in spaces]))


def resolveBox(span_selection: Selection, axes) -> ProductForm:
    """A box (a span with one extent per axis) on the lines of a product manifold: one interval per axis."""
    return _product_form(_core.selection_resolve_box(span_selection, [_line(a) for a in axes]))


def resolveDistances(distances, vertices, faces) -> list:
    """Distance selections resolved to the vertices they hold (geodesic distance by the heat method) on the surface (`vertices` [n x 3], `faces` [m x 3]), one solver for all."""
    return _core.selection_resolve_distances(list(distances), np.ascontiguousarray(vertices, dtype=np.float64), np.ascontiguousarray(faces, dtype=np.int32))


# ── combining ────────────────────────────────────────────────────────────────────────────
def unionOf(a: Selection, b: Selection) -> Selection:
    """The elements (indices, point) or line intervals (spans) in either selection."""
    return _core.selection_union_of(a, b)


def intersectionOf(a: Selection, b: Selection) -> Selection:
    """The elements or line intervals in both selections."""
    return _core.selection_intersection_of(a, b)


def differenceOf(a: Selection, b: Selection) -> Selection:
    """The elements or line intervals in `a` and not in `b`; the complement of `b` is the difference of the whole manifold and `b`."""
    return _core.selection_difference_of(a, b)


# ── the independence of an atom ──────────────────────────────────────────────────────────
def independentCount(gains) -> float:
    """How many independent values an atom's gains give: the sum of (g / max |g|)^2 over every entry (frequency bins, modes, or a (mode, bin) table jointly)."""
    return _core.select_independent_count(_doubles(gains))


def independentLevel(gains, depth: int) -> int:
    """The finest level of a grid of `depth` levels whose cells are still independent: round(log2 of the independent count), clipped to [0, depth]."""
    return _core.select_independent_level(_doubles(gains), int(depth))
