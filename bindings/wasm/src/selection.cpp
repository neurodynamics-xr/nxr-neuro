// nxr::selection for WebAssembly (compute/include/nxr/selection/{selection,resolved,combine}.h; select/independence.h): the same functions, names and refusals as the Python
// module (bindings/python/src/selection.cpp), under the toolbox name `select.<function>`. The functions take arrays and return arrays; nothing is kept between calls.
//
// A SELECTION IS DATA, as the surface is: a plain object with every field of the library's Selection (read it, pass it on, do not edit it: the makers are the library's and
// make the rules' checks; a hand-built object skips them). Its arrays are typed arrays (whole numbers wider than 32 bits as Float64Array, exact to 2^53); nested selections
// (members, factors) are objects of the same form.
//
//   { type: 'point' | 'span' | 'distance' | 'indices' | 'set', family: 'irregular' | 'grid', code: number | null, unit, center: number | null, radius,
//     extents: [{ axis, start, stop }], profile: { family, params, chart, gain } | null, indices: Int32Array, members: Selection[], memberOf: Int32Array,
//     memberCodes: Float64Array, tiling: { origin, width, hop, count } | null, factors: Selection[], radices: number[],
//     grid: { kind: 'elements' | 'dyadic' | 'time', size, depth, slots, finest, matchMedian, matchMax, origin, rate } | null,
//     level, diameter, tileArea, band: [low, high] | null, bandUnit, lookup: [{ code, name, color: [r, g, b] | null }] }
//
// A resolved form is an object tagged by `kind`: 'rule' { origin, width, hop, count, size }, 'intervals' { size, offsets, start, stop }, 'elements' { size, offsets, elements },
// 'memberOf' { memberOf, members }; a product or a box is { factors: form[], counts, radices }. A line is { unit, count, origin, spacing }; a space is { form, line?, size? }.
#include <emscripten/bind.h>
#include <emscripten/val.h>

#include <Eigen/Dense>
#include <array>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "nxr/geometry/charts.h"
#include "nxr/select/grid.h"
#include "nxr/select/independence.h"
#include "nxr/selection/combine.h"
#include "nxr/selection/resolved.h"
#include "nxr/selection/selection.h"
#include "values.h"

namespace {

namespace sl = nxr::selection;
using emscripten::val;
using nxrwasm::doublesIn;
using nxrwasm::idsIn;
using nxrwasm::idsOut;
using nxrwasm::int32sIn;
using nxrwasm::int32sOut;
using nxrwasm::invalidInput;
using nxrwasm::isMissing;
using nxrwasm::numbersOut;

// ── reading a value ──
bool has(const val& o, const char* name) { return o.hasOwnProperty(name) && !isMissing(o[name]); }
double number(const val& o, const char* name, double fallback = 0) { return has(o, name) ? o[name].as<double>() : fallback; }
std::int64_t whole(const val& o, const char* name, std::int64_t fallback = 0) { return static_cast<std::int64_t>(number(o, name, static_cast<double>(fallback))); }
std::string text(const val& o, const char* name) { return has(o, name) ? o[name].as<std::string>() : std::string(); }
std::optional<std::int64_t> code_in(const val& v) {
  if (isMissing(v)) return std::nullopt;
  return static_cast<std::int64_t>(v.as<double>());
}
std::size_t length_of(const val& a) { return a.isUndefined() || a.isNull() ? 0 : a["length"].as<std::size_t>(); }
val code_out(const std::optional<std::int64_t>& c) { return c ? val(static_cast<double>(*c)) : val::null(); }
val optional_out(const std::optional<double>& d) { return d ? val(*d) : val::null(); }
val labels_out(const std::vector<std::optional<std::int64_t>>& labels) {
  val out = val::array();
  for (std::size_t i = 0; i < labels.size(); ++i) out.set(static_cast<unsigned>(i), code_out(labels[i]));
  return out;
}

// ── a lookup ──
val lookup_out(const sl::Lookup& lookup) {
  val out = val::array();
  unsigned i = 0;
  for (const sl::Entry& e : lookup) {
    val d = val::object();
    d.set("code", static_cast<double>(e.code));
    d.set("name", e.name);
    if (e.color) {
      val c = val::array();
      for (unsigned k = 0; k < 3; ++k) c.set(k, (*e.color)[k]);
      d.set("color", c);
    } else {
      d.set("color", val::null());
    }
    out.set(i++, d);
  }
  return out;
}
sl::Lookup lookup_in(const val& entries) {
  sl::Lookup out;
  for (std::size_t i = 0; i < length_of(entries); ++i) {
    const val d = entries[i];
    sl::Entry e;
    e.code = whole(d, "code");
    e.name = text(d, "name");
    if (has(d, "color")) e.color = std::array<int, 3>{d["color"][0].as<int>(), d["color"][1].as<int>(), d["color"][2].as<int>()};
    out.push_back(std::move(e));
  }
  return out;
}

// ── extents and about: [axis, start, stop] or { axis, start, stop } ──
struct Triple { int axis; double a, b; };
std::vector<Triple> triples_in(const val& list, const char* second, const char* third) {
  std::vector<Triple> out;
  for (std::size_t i = 0; i < length_of(list); ++i) {
    const val e = list[i];
    if (e.isArray()) out.push_back({e[0].as<int>(), e[1].as<double>(), e[2].as<double>()});
    else out.push_back({static_cast<int>(number(e, "axis")), number(e, second), number(e, third)});
  }
  return out;
}
std::vector<sl::Extent> extents_in(const val& list) {
  std::vector<sl::Extent> out;
  for (const Triple& t : triples_in(list, "start", "stop")) out.push_back({t.axis, t.a, t.b});
  return out;
}
val extents_out(const std::vector<sl::Extent>& extents) {
  val out = val::array();
  unsigned i = 0;
  for (const sl::Extent& e : extents) {
    val d = val::object();
    d.set("axis", e.axis); d.set("start", e.start); d.set("stop", e.stop);
    out.set(i++, d);
  }
  return out;
}

// ── the pieces of a selection ──
val grid_out(const std::optional<sl::Grid>& g) {
  if (!g) return val::null();
  val d = val::object();
  d.set("kind", std::string(g->kind == sl::Grid::Kind::elements ? "elements" : g->kind == sl::Grid::Kind::dyadic ? "dyadic" : "time"));
  d.set("size", static_cast<double>(g->size)); d.set("depth", g->depth); d.set("slots", static_cast<double>(g->slots)); d.set("finest", g->finest);
  d.set("matchMedian", optional_out(g->match_median)); d.set("matchMax", optional_out(g->match_max));
  d.set("origin", g->origin); d.set("rate", g->rate);
  return d;
}
std::optional<sl::Grid> grid_in(const val& d) {
  if (isMissing(d)) return std::nullopt;
  sl::Grid g;
  const std::string kind = text(d, "kind");
  if (kind == "elements") g.kind = sl::Grid::Kind::elements;
  else if (kind == "dyadic") g.kind = sl::Grid::Kind::dyadic;
  else if (kind == "time") g.kind = sl::Grid::Kind::time;
  else invalidInput("a grid's kind is '" + kind + "': elements, dyadic or time");
  g.size = whole(d, "size"); g.depth = static_cast<int>(number(d, "depth")); g.slots = whole(d, "slots"); g.finest = static_cast<int>(number(d, "finest", -1));
  if (has(d, "matchMedian")) g.match_median = number(d, "matchMedian");
  if (has(d, "matchMax")) g.match_max = number(d, "matchMax");
  g.origin = number(d, "origin"); g.rate = number(d, "rate");
  return g;
}
val tiling_out(const std::optional<sl::Tiling>& t) {
  if (!t) return val::null();
  val d = val::object();
  d.set("origin", t->origin); d.set("width", t->width); d.set("hop", t->hop); d.set("count", static_cast<double>(t->count));
  return d;
}
std::optional<sl::Tiling> tiling_in(const val& d) {
  if (isMissing(d)) return std::nullopt;
  return sl::Tiling{number(d, "origin"), number(d, "width"), number(d, "hop"), whole(d, "count")};
}
val profile_out(const std::optional<sl::Profile>& p) {
  if (!p) return val::null();
  val params = val::object();
  for (const auto& kv : p->params) params.set(kv.first, kv.second);
  val d = val::object();
  d.set("family", p->family); d.set("params", params); d.set("chart", p->chart); d.set("gain", p->gain);
  return d;
}
std::optional<sl::Profile> profile_in(const val& d) {
  if (isMissing(d)) return std::nullopt;
  sl::Profile p;
  p.family = text(d, "family"); p.chart = text(d, "chart"); p.gain = number(d, "gain", 1);
  if (has(d, "params")) {
    const val keys = val::global("Object").call<val>("keys", d["params"]);
    for (std::size_t i = 0; i < length_of(keys); ++i) {
      const std::string key = keys[i].as<std::string>();
      p.params[key] = d["params"][key].as<double>();
    }
  }
  return p;
}

sl::Type type_in(const std::string& name) {
  for (sl::Type t : {sl::Type::point, sl::Type::span, sl::Type::distance, sl::Type::indices, sl::Type::set})
    if (name == sl::type_name(t)) return t;
  invalidInput("a selection's type is '" + name + "': point, span, distance, indices or set");
}
sl::Family family_in(const std::string& name) {
  if (name == "grid") return sl::Family::grid;
  if (name == "irregular" || name.empty()) return sl::Family::irregular;
  invalidInput("a selection's family is '" + name + "': irregular or grid");
}

// ── a selection, both ways ──
val selection_out(const sl::Selection& s);
val selections_out(const std::vector<sl::Selection>& list) {
  val out = val::array();
  for (std::size_t i = 0; i < list.size(); ++i) out.set(static_cast<unsigned>(i), selection_out(list[i]));
  return out;
}
val selection_out(const sl::Selection& s) {
  val o = val::object();
  o.set("type", std::string(sl::type_name(s.type)));
  o.set("family", std::string(sl::family_name(s.family)));
  o.set("code", code_out(s.code));
  o.set("unit", s.unit);
  o.set("center", code_out(s.center));
  o.set("radius", s.radius);
  o.set("extents", extents_out(s.extents));
  o.set("profile", profile_out(s.profile));
  o.set("indices", int32sOut(s.indices));
  o.set("members", selections_out(s.members));
  o.set("memberOf", int32sOut(s.member_of));
  o.set("memberCodes", idsOut(s.member_codes));
  o.set("tiling", tiling_out(s.tiling));
  o.set("factors", selections_out(s.factors));
  o.set("radices", numbersOut(s.radices));
  o.set("grid", grid_out(s.grid));
  o.set("level", s.level);
  o.set("diameter", optional_out(s.diameter));
  o.set("tileArea", optional_out(s.tile_area));
  if (s.band) {
    val b = val::array();
    b.set(0u, s.band->first); b.set(1u, s.band->second);
    o.set("band", b);
  } else {
    o.set("band", val::null());
  }
  o.set("bandUnit", s.band_unit);
  o.set("lookup", lookup_out(s.lookup));
  return o;
}
sl::Selection selection_in(const val& o) {
  if (isMissing(o) || o.typeOf().as<std::string>() != "object" || !o.hasOwnProperty("type"))
    invalidInput("expected a selection: the object a maker of select.* returns");
  sl::Selection s;
  s.type = type_in(text(o, "type"));
  s.family = family_in(text(o, "family"));
  if (has(o, "code")) s.code = whole(o, "code");
  s.unit = text(o, "unit");
  if (has(o, "center")) s.center = whole(o, "center");
  s.radius = number(o, "radius");
  s.extents = extents_in(o["extents"]);
  s.profile = profile_in(o["profile"]);
  if (has(o, "indices")) s.indices = int32sIn(o["indices"]);
  for (std::size_t i = 0; i < length_of(o["members"]); ++i) s.members.push_back(selection_in(o["members"][i]));
  if (has(o, "memberOf")) s.member_of = int32sIn(o["memberOf"]);
  if (has(o, "memberCodes")) s.member_codes = idsIn(o["memberCodes"]);
  s.tiling = tiling_in(o["tiling"]);
  for (std::size_t i = 0; i < length_of(o["factors"]); ++i) s.factors.push_back(selection_in(o["factors"][i]));
  if (has(o, "radices")) s.radices = idsIn(o["radices"]);
  s.grid = grid_in(o["grid"]);
  s.level = static_cast<int>(number(o, "level", -1));
  if (has(o, "diameter")) s.diameter = number(o, "diameter");
  if (has(o, "tileArea")) s.tile_area = number(o, "tileArea");
  if (has(o, "band")) s.band = std::make_pair(o["band"][0].as<double>(), o["band"][1].as<double>());
  s.band_unit = text(o, "bandUnit");
  s.lookup = lookup_in(o["lookup"]);
  return s;
}
std::vector<sl::Selection> selections_in(const val& list) {
  std::vector<sl::Selection> out;
  for (std::size_t i = 0; i < length_of(list); ++i) out.push_back(selection_in(list[i]));
  return out;
}

// ── a line, a space, a resolved form ──
sl::Line line_in(const val& d) {
  sl::Line line;
  line.unit = text(d, "unit"); line.count = whole(d, "count"); line.origin = number(d, "origin"); line.spacing = number(d, "spacing");
  return line;
}
sl::FormKind kind_in(const std::string& name) {
  if (name == "rule") return sl::FormKind::rule;
  if (name == "intervals") return sl::FormKind::intervals;
  if (name == "elements") return sl::FormKind::elements;
  if (name == "memberOf") return sl::FormKind::member_of;
  invalidInput("form '" + name + "' is not one of rule, intervals, elements, memberOf");
}
sl::Space space_in(const val& d) {
  sl::Space s;
  s.form = kind_in(has(d, "form") ? text(d, "form") : std::string("intervals"));
  if (has(d, "line")) s.line = line_in(d["line"]);
  s.size = whole(d, "size");
  return s;
}
val form_out(const sl::Form& form) {
  val o = val::object();
  if (const auto* r = std::get_if<sl::Rule>(&form)) {
    o.set("kind", std::string("rule"));
    o.set("origin", static_cast<double>(r->origin)); o.set("width", static_cast<double>(r->width)); o.set("hop", static_cast<double>(r->hop));
    o.set("count", static_cast<double>(r->count)); o.set("size", static_cast<double>(r->size));
  } else if (const auto* i = std::get_if<sl::Intervals>(&form)) {
    o.set("kind", std::string("intervals"));
    o.set("size", static_cast<double>(i->size)); o.set("offsets", idsOut(i->offsets)); o.set("start", idsOut(i->start)); o.set("stop", idsOut(i->stop));
  } else if (const auto* e = std::get_if<sl::Elements>(&form)) {
    o.set("kind", std::string("elements"));
    o.set("size", static_cast<double>(e->size)); o.set("offsets", idsOut(e->offsets)); o.set("elements", idsOut(e->elements));
  } else {
    const auto& m = std::get<sl::MemberOfElement>(form);
    o.set("kind", std::string("memberOf"));
    o.set("memberOf", int32sOut(m.member_of)); o.set("members", static_cast<double>(m.members));
  }
  return o;
}
val product_form_out(const sl::ProductForm& p) {
  val factors = val::array();
  for (std::size_t i = 0; i < p.factors.size(); ++i) factors.set(static_cast<unsigned>(i), form_out(p.factors[i]));
  val o = val::object();
  o.set("factors", factors); o.set("counts", numbersOut(p.counts)); o.set("radices", numbersOut(p.radices));
  return o;
}

val about_out(const std::vector<sl::About>& about) {
  val out = val::array();
  unsigned i = 0;
  for (const sl::About& a : about) {
    val d = val::object();
    d.set("axis", a.axis); d.set("center", a.center); d.set("extent", a.extent);
    out.set(i++, d);
  }
  return out;
}

}  // namespace

EMSCRIPTEN_BINDINGS(nxr_compute_wasm_selection) {
  using emscripten::function;

  // ── making ──
  function("select.point", +[](double center, val code) { return selection_out(sl::point(static_cast<std::int64_t>(center), code_in(code))); });
  function("select.span", +[](val extents, std::string unit, val code) { return selection_out(sl::span(extents_in(extents), code_in(code), std::move(unit))); });
  function("select.spanAbout", +[](val about, std::string unit, val code) {
    std::vector<sl::About> a;
    for (const Triple& t : triples_in(about, "center", "extent")) a.push_back({t.axis, t.a, t.b});
    return selection_out(sl::span_about(std::move(a), code_in(code), std::move(unit)));
  });
  function("select.aboutOf", +[](val span) { return about_out(sl::about(selection_in(span))); });
  function("select.distance", +[](double center, double radius, std::string unit, val code) {
    return selection_out(sl::distance(static_cast<std::int64_t>(center), radius, std::move(unit), code_in(code)));
  });
  function("select.indices", +[](val elements, val code) { return selection_out(sl::indices(int32sIn(elements), code_in(code))); });
  function("select.setOf", +[](val members, val lookup) { return selection_out(sl::set(selections_in(members), lookup_in(lookup))); });
  function("select.setOfSpans", +[](val start, val stop, std::string unit, val codes, val lookup) {
    const std::vector<double> begin = doublesIn(start), end = doublesIn(stop);
    const std::vector<std::int64_t> labels = isMissing(codes) ? std::vector<std::int64_t>{} : idsIn(codes);
    if (begin.size() != end.size() || (!isMissing(codes) && labels.size() != begin.size())) invalidInput("set_of_spans: start, stop and codes have one entry a span");
    std::vector<sl::SpanRow> rows;
    for (std::size_t i = 0; i < begin.size(); ++i) rows.push_back({begin[i], end[i], (!labels.empty() && labels[i] >= 0) ? std::optional<std::int64_t>(labels[i]) : std::nullopt});
    return selection_out(sl::set_of_spans(std::move(rows), std::move(unit), lookup_in(lookup)));
  });
  function("select.tiled", +[](double origin, double width, double hop, double count, std::string unit) {
    return selection_out(sl::tiled(sl::Tiling{origin, width, hop, static_cast<std::int64_t>(count)}, std::move(unit)));
  });
  function("select.elementsGrid", +[](double size) { return selection_out(sl::elements_grid(static_cast<std::int64_t>(size))); });
  function("select.setOfMembers", +[](val memberOf, val memberCodes, val lookup) {
    return selection_out(sl::set_of_members(int32sIn(memberOf), isMissing(memberCodes) ? std::vector<std::int64_t>{} : idsIn(memberCodes), lookup_in(lookup)));
  });
  function("select.fromLabels", +[](val labels, val lookup) { return selection_out(sl::from_labels(int32sIn(labels), lookup_in(lookup))); });
  function("select.dyadicGrid", +[](val codes, int depth, double slots, val levels) {
    return selection_out(sl::dyadic_grid(int32sIn(codes), depth, static_cast<std::int64_t>(slots), selections_in(levels)));
  });
  function("select.product", +[](val factors) { return selection_out(sl::product(selections_in(factors))); });
  function("select.joint", +[](val factors) { return selection_out(sl::joint(selections_in(factors))); });
  function("select.level", +[](val grid, int k) { return selection_out(sl::level(selection_in(grid), k)); });

  // ── reading ──
  function("select.count", +[](val set) { return static_cast<double>(sl::count(selection_in(set))); });
  function("select.isGrid", +[](val selection) { return sl::is_grid(selection_in(selection)); });
  function("select.factorRefusal", +[](val selection) { const auto why = sl::factor_refusal(selection_in(selection)); return why ? val(*why) : val::null(); });
  function("select.rollupRefusal", +[](val selection, int factor) { const auto why = sl::rollup_refusal(selection_in(selection), factor); return why ? val(*why) : val::null(); });
  function("select.coarserCode", +[](val product, double code, int factor, int shift) {
    return static_cast<double>(sl::coarser_code(selection_in(product), static_cast<std::int64_t>(code), factor, shift));
  });
  function("select.rolledRadices", +[](val product, int factor, int shift) { return numbersOut(sl::rolled_radices(selection_in(product), factor, shift)); });
  function("select.hasLevels", +[](val selection) { return sl::has_levels(selection_in(selection)); });
  function("select.levelOrdinal", +[](val grid, int k) { return sl::level_ordinal(selection_in(grid), k); });
  function("select.productCode", +[](val radices, val codes) { return static_cast<double>(sl::product_code(idsIn(radices), idsIn(codes))); });
  function("select.productCodes", +[](val radices, double code) { return numbersOut(sl::product_codes(idsIn(radices), static_cast<std::int64_t>(code))); });
  function("select.factorLabels", +[](val product, double k) { return labels_out(sl::factor_labels(selection_in(product), static_cast<std::int64_t>(k))); });
  function("select.member", +[](val set, double k) { return selection_out(sl::member(selection_in(set), static_cast<std::int64_t>(k))); });
  function("select.membersAt", +[](val set, double value) { return numbersOut(sl::members_at(selection_in(set), value)); });
  function("select.memberAt", +[](val set, double element, int level) { return static_cast<double>(sl::member_at(selection_in(set), static_cast<std::int64_t>(element), level)); });
  function("select.labelAt", +[](val set, double element) { return code_out(sl::label_at(selection_in(set), static_cast<std::int64_t>(element))); });
  function("select.memberLabel", +[](val set, double member) { return code_out(sl::member_label(selection_in(set), static_cast<std::int64_t>(member))); });
  function("select.membersWithLabel", +[](val set, double label) { return numbersOut(sl::members_with_label(selection_in(set), static_cast<std::int64_t>(label))); });
  function("select.memberIndices", +[](val set, double member) { return selection_out(sl::member_indices(selection_in(set), static_cast<std::int64_t>(member))); });
  function("select.disjoint", +[](val set) { return sl::disjoint(selection_in(set)); });

  // ── resolving: each form as a tagged object of arrays ──
  function("select.resolveRule", +[](val selection, val line) { return form_out(sl::resolve_rule(selection_in(selection), line_in(line))); });
  function("select.resolveIntervals", +[](val selection, val line) { return form_out(sl::resolve_intervals(selection_in(selection), line_in(line))); });
  function("select.resolveElements", +[](val selection, double size) { return form_out(sl::resolve_elements(selection_in(selection), static_cast<std::int64_t>(size))); });
  function("select.resolveMemberOfElements", +[](val selection, double size) { return form_out(sl::resolve_member_of(selection_in(selection), static_cast<std::int64_t>(size))); });
  function("select.resolveMemberOfLine", +[](val selection, val line) { return form_out(sl::resolve_member_of(selection_in(selection), line_in(line))); });
  function("select.resolveProduct", +[](val product, val spaces) {
    std::vector<sl::Space> sp;
    for (std::size_t i = 0; i < length_of(spaces); ++i) sp.push_back(space_in(spaces[i]));
    return product_form_out(sl::resolve_product(selection_in(product), sp));
  });
  function("select.resolveBox", +[](val span, val axes) {
    std::vector<sl::Line> lines;
    for (std::size_t i = 0; i < length_of(axes); ++i) lines.push_back(line_in(axes[i]));
    return product_form_out(sl::resolve_box(selection_in(span), lines));
  });
  function("select.resolveDistances", +[](val distances, val vertices, val faces) {
    const std::vector<double> xyz = doublesIn(vertices);
    const std::vector<std::int32_t> triangles = int32sIn(faces);
    if (xyz.size() % 3 != 0 || triangles.size() % 3 != 0) invalidInput("resolve_distance: vertices [n x 3] and faces [m x 3]");
    nxr::geometry::ChartKit kit(xyz.data(), static_cast<int>(xyz.size() / 3), triangles.data(), static_cast<int>(triangles.size() / 3));
    return selections_out(sl::resolve_distances(selections_in(distances), kit));
  });

  // ── combining ──
  function("select.unionOf", +[](val a, val b) { return selection_out(sl::union_of(selection_in(a), selection_in(b))); });
  function("select.intersectionOf", +[](val a, val b) { return selection_out(sl::intersection_of(selection_in(a), selection_in(b))); });
  function("select.differenceOf", +[](val a, val b) { return selection_out(sl::difference_of(selection_in(a), selection_in(b))); });

  // ── the independence of an atom ──
  function("select.independentCount", +[](val gains) {
    const std::vector<double> g = doublesIn(gains);
    return nxr::select::independent_count(Eigen::Map<const Eigen::VectorXd>(g.data(), static_cast<Eigen::Index>(g.size())));
  });
  function("select.independentLevel", +[](val gains, int depth) {
    const std::vector<double> g = doublesIn(gains);
    return nxr::select::independent_level(Eigen::Map<const Eigen::VectorXd>(g.data(), static_cast<Eigen::Index>(g.size())), depth);
  });
}
