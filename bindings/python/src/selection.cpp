// nxr::selection for Python (compute/include/nxr/selection/{selection,resolved,combine}.h; select/independence.h): the Selection class as a read-only value, its makers and
// readers, the resolvers and their array forms, the combinations (union, intersection, difference) and the independence level of an atom. A face: arguments and results
// converted, the library called, no maths and no rule of its own (nxr_neuro/compute/selection/selection.py names and wraps these).
#include <nanobind/eigen/dense.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <array>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "arrays.h"
#include "nxr/geometry/charts.h"
#include "nxr/grid/addresses.h"
#include "nxr/grid/independence.h"
#include "nxr/selection/combine.h"
#include "nxr/selection/resolved.h"
#include "nxr/selection/selection.h"

namespace nxrpy {

namespace sl = nxr::selection;

namespace {

using Int32s = Array1<std::int32_t>;
using Int64s = Array1<std::int64_t>;
using Doubles = Array1<double>;

/** a std::vector as a NumPy array it owns (no copy) */
template <class T>
nb::object np_out(std::vector<T> values) {
  auto* owned = new std::vector<T>(std::move(values));
  nb::capsule owner(owned, [](void* p) noexcept { delete static_cast<std::vector<T>*>(p); });
  static T empty_placeholder;                                        // an empty vector has no data pointer
  const std::size_t shape[1] = {owned->size()};
  return nb::cast(nb::ndarray<nb::numpy, T, nb::ndim<1>>(owned->empty() ? &empty_placeholder : owned->data(), 1, shape, owner));
}
template <class T>
std::vector<T> vec_in(const Array1<T>& a) { return std::vector<T>(a.data(), a.data() + a.shape(0)); }

nb::dict lookup_entry_out(const sl::Entry& e) {
  nb::dict d;
  d["code"] = e.code;
  d["name"] = e.name;
  if (e.color) d["color"] = nb::make_tuple((*e.color)[0], (*e.color)[1], (*e.color)[2]);
  else d["color"] = nb::none();
  return d;
}
nb::list lookup_out(const sl::Lookup& lookup) {
  nb::list out;
  for (const sl::Entry& e : lookup) out.append(lookup_entry_out(e));
  return out;
}
sl::Lookup lookup_in(const std::optional<nb::list>& entries) {
  sl::Lookup out;
  if (!entries) return out;
  for (nb::handle h : *entries) {
    nb::dict d = nb::cast<nb::dict>(h);
    sl::Entry e;
    e.code = nb::cast<std::int64_t>(d["code"]);
    e.name = nb::cast<std::string>(d["name"]);
    if (d.contains("color") && !d["color"].is_none()) {
      const auto c = nb::cast<std::tuple<int, int, int>>(d["color"]);
      e.color = std::array<int, 3>{std::get<0>(c), std::get<1>(c), std::get<2>(c)};
    }
    out.push_back(std::move(e));
  }
  return out;
}

nb::object extents_out(const std::vector<sl::Extent>& extents) {
  nb::list out;
  for (const sl::Extent& e : extents) out.append(nb::make_tuple(e.axis, e.start, e.stop));
  return std::move(out);
}
std::vector<sl::Extent> extents_in(const std::vector<std::tuple<int, double, double>>& v) {
  std::vector<sl::Extent> out;
  for (const auto& e : v) out.push_back({std::get<0>(e), std::get<1>(e), std::get<2>(e)});
  return out;
}

nb::object grid_out(const std::optional<sl::Grid>& g) {
  if (!g) return nb::none();
  nb::dict d;
  d["kind"] = g->kind == sl::Grid::Kind::elements ? "elements" : g->kind == sl::Grid::Kind::dyadic ? "dyadic" : "time";
  d["size"] = g->size; d["depth"] = g->depth; d["slots"] = g->slots; d["finest"] = g->finest;
  d["match_median"] = g->match_median ? nb::object(nb::cast(*g->match_median)) : nb::object(nb::none());
  d["match_max"] = g->match_max ? nb::object(nb::cast(*g->match_max)) : nb::object(nb::none());
  d["origin"] = g->origin; d["rate"] = g->rate;
  return std::move(d);
}
nb::object tiling_out(const std::optional<sl::Tiling>& t) {
  if (!t) return nb::none();
  nb::dict d;
  d["origin"] = t->origin; d["width"] = t->width; d["hop"] = t->hop; d["count"] = t->count;
  return std::move(d);
}
nb::object profile_out(const std::optional<sl::Profile>& p) {
  if (!p) return nb::none();
  nb::dict d;
  d["family"] = p->family; d["params"] = nb::cast(p->params); d["chart"] = p->chart; d["gain"] = p->gain;
  return std::move(d);
}

sl::Line line_in(const std::tuple<std::string, std::int64_t, double, double>& t) {
  sl::Line line;
  line.unit = std::get<0>(t); line.count = std::get<1>(t); line.origin = std::get<2>(t); line.spacing = std::get<3>(t);
  return line;
}
using LineTuple = std::tuple<std::string, std::int64_t, double, double>;

// a resolved form as ("rule" | "intervals" | "elements" | "member_of", fields...): nxr_neuro.compute.selection.selection turns it into its named tuple
nb::object form_out(const sl::Form& form) {
  if (const auto* r = std::get_if<sl::Rule>(&form)) return nb::make_tuple("rule", r->origin, r->width, r->hop, r->count, r->size);
  if (const auto* i = std::get_if<sl::Intervals>(&form)) return nb::make_tuple("intervals", i->size, np_out(i->offsets), np_out(i->start), np_out(i->stop));
  if (const auto* e = std::get_if<sl::Elements>(&form)) return nb::make_tuple("elements", e->size, np_out(e->offsets), np_out(e->elements));
  const auto& m = std::get<sl::MemberOfElement>(form);
  return nb::make_tuple("member_of", np_out(m.member_of), m.members);
}
nb::object product_form_out(const sl::ProductForm& p) {
  nb::list factors;
  for (const sl::Form& f : p.factors) factors.append(form_out(f));
  return nb::make_tuple(std::move(factors), p.counts, p.radices);
}
sl::FormKind kind_in(const std::string& name) {
  if (name == "rule") return sl::FormKind::rule;
  if (name == "intervals") return sl::FormKind::intervals;
  if (name == "elements") return sl::FormKind::elements;
  if (name == "member_of") return sl::FormKind::member_of;
  throw std::invalid_argument("form '" + name + "' is not one of rule, intervals, elements, member_of");
}
sl::Space space_in(const std::tuple<std::string, std::optional<LineTuple>, std::int64_t>& t) {
  sl::Space s;
  s.form = kind_in(std::get<0>(t));
  if (std::get<1>(t)) s.line = line_in(*std::get<1>(t));
  s.size = std::get<2>(t);
  return s;
}

}  // namespace

void bind_selection(nb::module_& m) {
  using nb::arg;
  nb::class_<sl::Selection>(m, "Selection")
      .def_prop_ro("type", [](const sl::Selection& s) { return std::string(sl::type_name(s.type)); })
      .def_prop_ro("family", [](const sl::Selection& s) { return std::string(sl::family_name(s.family)); })
      .def_prop_ro("code", [](const sl::Selection& s) { return s.code; })
      .def_prop_ro("unit", [](const sl::Selection& s) { return s.unit; })
      .def_prop_ro("center", [](const sl::Selection& s) { return s.center; })
      .def_prop_ro("radius", [](const sl::Selection& s) { return s.radius; })
      .def_prop_ro("extents", [](const sl::Selection& s) { return extents_out(s.extents); })
      .def_prop_ro("profile", [](const sl::Selection& s) { return profile_out(s.profile); })
      .def_prop_ro("indices", [](const sl::Selection& s) { return np_out(s.indices); })
      .def_prop_ro("members", [](const sl::Selection& s) { return s.members; })
      .def_prop_ro("member_of", [](const sl::Selection& s) { return np_out(s.member_of); })
      .def_prop_ro("member_codes", [](const sl::Selection& s) { return np_out(s.member_codes); })
      .def_prop_ro("tiling", [](const sl::Selection& s) { return tiling_out(s.tiling); })
      .def_prop_ro("factors", [](const sl::Selection& s) { return s.factors; })
      .def_prop_ro("radices", [](const sl::Selection& s) { return s.radices; })
      .def_prop_ro("grid", [](const sl::Selection& s) { return grid_out(s.grid); })
      .def_prop_ro("level", [](const sl::Selection& s) { return s.level; })
      .def_prop_ro("diameter", [](const sl::Selection& s) { return s.diameter; })
      .def_prop_ro("tile_area", [](const sl::Selection& s) { return s.tile_area; })
      .def_prop_ro("band", [](const sl::Selection& s) { return s.band; })
      .def_prop_ro("band_unit", [](const sl::Selection& s) { return s.band_unit; })
      .def_prop_ro("lookup", [](const sl::Selection& s) { return lookup_out(s.lookup); })
      // the bridge to the store is in the package (nxr_neuro/compute/selection/stored.py): the class only names it
      .def_static("from_stored", [](nb::object result, bool ignore_weights) { return nb::module_::import_("nxr_neuro.compute.selection.stored").attr("fromStored")(result, nb::arg("ignore_weights") = ignore_weights); },
                  arg("result"), arg("ignore_weights") = false);

  // ── making ──
  m.def("selection_point", [](std::int64_t center, std::optional<std::int64_t> code) { return sl::point(center, code); }, arg("center"), arg("code").none());
  m.def("selection_span", [](const std::vector<std::tuple<int, double, double>>& extents, std::optional<std::int64_t> code, const std::string& unit) { return sl::span(extents_in(extents), code, unit); },
        arg("extents"), arg("code").none(), arg("unit"));
  m.def("selection_span_about", [](const std::vector<std::tuple<int, double, double>>& about, std::optional<std::int64_t> code, const std::string& unit) {
          std::vector<sl::About> a;
          for (const auto& x : about) a.push_back({std::get<0>(x), std::get<1>(x), std::get<2>(x)});
          return sl::span_about(std::move(a), code, unit);
        }, arg("about"), arg("code").none(), arg("unit"));
  m.def("selection_about", [](const sl::Selection& s) {
          std::vector<std::tuple<int, double, double>> out;
          for (const sl::About& a : sl::about(s)) out.emplace_back(a.axis, a.center, a.extent);
          return out;
        }, arg("span"));
  m.def("selection_distance", [](std::int64_t center, double radius, const std::string& unit, std::optional<std::int64_t> code) { return sl::distance(center, radius, unit, code); },
        arg("center"), arg("radius"), arg("unit"), arg("code").none());
  m.def("selection_indices", [](const Int32s& elements, std::optional<std::int64_t> code) { return sl::indices(vec_in(elements), code); }, arg("elements"), arg("code").none());
  m.def("selection_set", [](std::vector<sl::Selection> members, const std::optional<nb::list>& lookup) { return sl::set(std::move(members), lookup_in(lookup)); }, arg("members"), arg("lookup").none());
  m.def("selection_set_of_spans", [](const Doubles& start, const Doubles& stop, const std::optional<Int64s>& codes, const std::string& unit, const std::optional<nb::list>& lookup) {
          if (start.shape(0) != stop.shape(0) || (codes && codes->shape(0) != start.shape(0))) throw std::invalid_argument("set_of_spans: start, stop and codes have one entry a span");
          std::vector<sl::SpanRow> rows;
          for (std::size_t i = 0; i < start.shape(0); ++i) rows.push_back({start(i), stop(i), (codes && (*codes)(i) >= 0) ? std::optional<std::int64_t>((*codes)(i)) : std::nullopt});
          return sl::set_of_spans(std::move(rows), unit, lookup_in(lookup));
        }, arg("start"), arg("stop"), arg("codes").none(), arg("unit"), arg("lookup").none());
  m.def("selection_tiled", [](double origin, double width, double hop, std::int64_t count, const std::string& unit) { return sl::tiled(sl::Tiling{origin, width, hop, count}, unit); },
        arg("origin"), arg("width"), arg("hop"), arg("count"), arg("unit"));
  m.def("selection_elements_grid", &sl::elements_grid, arg("size"));
  m.def("selection_set_of_members", [](const Int32s& member_of, const std::optional<Int64s>& member_codes, const std::optional<nb::list>& lookup) {
          return sl::set_of_members(vec_in(member_of), member_codes ? vec_in(*member_codes) : std::vector<std::int64_t>{}, lookup_in(lookup));
        }, arg("member_of"), arg("member_codes").none(), arg("lookup").none());
  m.def("selection_from_labels", [](const Int32s& labels, const std::optional<nb::list>& lookup) { return sl::from_labels(vec_in(labels), lookup_in(lookup)); }, arg("labels"), arg("lookup").none());
  m.def("selection_dyadic_grid", [](const Int32s& codes, int depth, std::int64_t slots, std::vector<sl::Selection> levels) { return sl::dyadic_grid(vec_in(codes), depth, slots, std::move(levels)); },
        arg("codes"), arg("depth"), arg("slots"), arg("levels"));
  m.def("selection_product", [](std::vector<sl::Selection> factors) { return sl::product(std::move(factors)); }, arg("factors"));
  m.def("selection_joint", [](std::vector<sl::Selection> factors) { return sl::joint(std::move(factors)); }, arg("factors"));
  m.def("selection_level", &sl::level, arg("set"), arg("k"));

  // ── reading ──
  m.def("selection_count", &sl::count, arg("set"));
  m.def("selection_is_grid", &sl::is_grid, arg("selection"));
  m.def("selection_factor_refusal", &sl::factor_refusal, arg("selection"));
  m.def("selection_rollup_refusal", &sl::rollup_refusal, arg("selection"), arg("factor"));
  m.def("selection_coarser_code", &sl::coarser_code, arg("product"), arg("code"), arg("factor"), arg("shift"));
  m.def("selection_rolled_radices", &sl::rolled_radices, arg("product"), arg("factor"), arg("shift"));
  m.def("selection_has_levels", &sl::has_levels, arg("selection"));
  m.def("selection_level_ordinal", &sl::level_ordinal, arg("set"), arg("k"));
  m.def("selection_product_code", &sl::product_code, arg("radices"), arg("codes"));
  m.def("selection_product_codes", &sl::product_codes, arg("radices"), arg("code"));
  m.def("selection_factor_labels", &sl::factor_labels, arg("product"), arg("k"));
  m.def("selection_member", &sl::member, arg("set"), arg("k"));
  m.def("selection_members_at", &sl::members_at, arg("set"), arg("value"));
  m.def("selection_member_at", &sl::member_at, arg("set"), arg("element"), arg("level"));
  m.def("selection_label_at", &sl::label_at, arg("set"), arg("element"));
  m.def("selection_member_label", &sl::member_label, arg("set"), arg("member"));
  m.def("selection_members_with_label", &sl::members_with_label, arg("set"), arg("label"));
  m.def("selection_member_indices", &sl::member_indices, arg("set"), arg("member"));
  m.def("selection_disjoint", &sl::disjoint, arg("set"));

  // ── resolving: each form as a tagged tuple of arrays ──
  m.def("selection_resolve_rule", [](const sl::Selection& s, const LineTuple& line) { return form_out(sl::resolve_rule(s, line_in(line))); }, arg("selection"), arg("line"));
  m.def("selection_resolve_intervals", [](const sl::Selection& s, const LineTuple& line) { return form_out(sl::resolve_intervals(s, line_in(line))); }, arg("selection"), arg("line"));
  m.def("selection_resolve_elements", [](const sl::Selection& s, std::int64_t size) { return form_out(sl::resolve_elements(s, size)); }, arg("selection"), arg("size"));
  m.def("selection_resolve_member_of_elements", [](const sl::Selection& s, std::int64_t size) { return form_out(sl::resolve_member_of(s, size)); }, arg("selection"), arg("size"));
  m.def("selection_resolve_member_of_line", [](const sl::Selection& s, const LineTuple& line) { return form_out(sl::resolve_member_of(s, line_in(line))); }, arg("selection"), arg("line"));
  m.def("selection_resolve_product", [](const sl::Selection& s, const std::vector<std::tuple<std::string, std::optional<LineTuple>, std::int64_t>>& spaces) {
          std::vector<sl::Space> sp;
          for (const auto& t : spaces) sp.push_back(space_in(t));
          return product_form_out(sl::resolve_product(s, sp));
        }, arg("product"), arg("spaces"));
  m.def("selection_resolve_box", [](const sl::Selection& s, const std::vector<LineTuple>& axes) {
          std::vector<sl::Line> lines;
          for (const auto& a : axes) lines.push_back(line_in(a));
          return product_form_out(sl::resolve_box(s, lines));
        }, arg("span"), arg("axes"));
  m.def("selection_resolve_distances", [](const std::vector<sl::Selection>& distances, const RowMajor& vertices, const Array2<std::int32_t>& faces) {
          if (vertices.cols() != 3 || faces.shape(1) != 3) throw std::invalid_argument("resolve_distance: vertices [n x 3] and faces [m x 3]");
          nxr::geometry::ChartKit kit(vertices.data(), static_cast<int>(vertices.rows()), faces.data(), static_cast<int>(faces.shape(0)));
          nb::gil_scoped_release release;
          return sl::resolve_distances(distances, kit);
        }, arg("distances"), arg("vertices"), arg("faces"));

  // ── combining ──
  m.def("selection_union_of", &sl::union_of, arg("a"), arg("b"));
  m.def("selection_intersection_of", &sl::intersection_of, arg("a"), arg("b"));
  m.def("selection_difference_of", &sl::difference_of, arg("a"), arg("b"));

  // ── the independence of an atom ──
  m.def("grid_independent_count", [](const Doubles& gains) { return nxr::grid::independent_count(to_vector(gains)); }, arg("gains"));
  m.def("grid_independent_level", [](const Doubles& gains, int depth) { return nxr::grid::independent_level(to_vector(gains), depth); }, arg("gains"), arg("depth"));
}

}  // namespace nxrpy
