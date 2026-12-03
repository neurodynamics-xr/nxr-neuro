// nxr::selection (compute) — COMBINING TWO SELECTIONS: union, intersection and difference (the spec docs/specs/2026-11-17-selection-module.md names them as the
// combinators `union`, `intersect`, `subtract`). Semantics are those of masks combined over the same manifold: an element is in the union when it is in either
// selection, in the intersection when it is in both, in the difference when it is in the first and not in the second. The COMPLEMENT of a selection is the
// difference of the whole manifold and that selection (the whole manifold is `indices` of every element, or one `span` over the whole line): there is no
// separate function for it.
//
// Two kinds of selection can be combined; both operands must be of the same kind, and any other pair is refused with the reason (std::invalid_argument):
//   elements   `indices` or `point` (one element) on one manifold: the result is `indices` (sorted, each once).
//   line       one `span` on axis 0, a listed set of such spans (events, bursts, bad segments) or a tiling, all in the same unit: INTERVAL ALGEBRA on the
//              line over [start, stop); the result is a set of spans, one member per maximal interval, in order, with no label (touching intervals join).
//              An instant (start == stop) has no length and is refused (a `point` or `indices` selects an instant); a span on several axes (a box), a
//              set per element, a grid with levels and a product are refused (resolve them to one kind first: `resolve_intervals`, `resolve_elements`).
// A distance is refused (`resolve_distance` first: it needs the metric). Pure functions of their arguments.
#pragma once
#include "nxr/selection/selection.h"

namespace nxr::selection {

/** the elements or line intervals in `a` or in `b` */
Selection union_of(const Selection& a, const Selection& b);
/** the elements or line intervals in both `a` and `b` */
Selection intersection_of(const Selection& a, const Selection& b);
/** the elements or line intervals in `a` and not in `b` (the complement of `b` is difference_of(whole manifold, b)) */
Selection difference_of(const Selection& a, const Selection& b);

}  // namespace nxr::selection
