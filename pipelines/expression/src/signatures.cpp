// nxr-expression — the SIGNATURES of the registered nodes the shipped definitions use (signature.h; spec docs/specs/2026-11-17-type-system.md, sections 4, 5 and 11).
// Each node is one move and its ports' patterns; `refine` states what the patterns cannot (a parameter that picks a band, a level, a form; what a quantity fits).
// The type checks that were in a node's `plan` (which stays for now) are here once; parameter and array-shape checks stay in the nodes.
// A port's name and order are the node's own (pipelines/src/*.cpp); a test (test_definitions_typed) compares them with the registered nodes.
#include <algorithm>
#include <array>
#include <cstdio>
#include <set>

#include "nxr/expression/signature.h"

namespace nxr::expression {

namespace {

using VT = ValueType;

const ManifoldRef M = var("M"), A = var("A"), B = var("B"), R = var_rest("R"), T = time_var("T"), TF = frames_var("T");

std::optional<std::array<double, 2>> band_of(const Json& j) {
  if (j.is_array() && j.size() == 2 && j[0].is_number() && j[1].is_number()) return std::array<double, 2>{j[0].get<double>(), j[1].get<double>()};
  return std::nullopt;
}

std::string id_of(const Unified& u, const std::string& port) {
  const PortType& t = u.in.at(port);
  if (t.sel && !t.sel->identity.empty()) return t.sel->identity;
  const auto nm = u.in_names.find(port);
  return nm == u.in_names.end() ? port : nm->second;
}

ManifoldRef with_of(const ManifoldRef& m, const ManifoldRef& of) { Manifold x = *m; x.of = of; return std::make_shared<const Manifold>(std::move(x)); }
ManifoldRef strip_glued(const ManifoldRef& m) { return m && m->form == Manifold::Form::derived && m->key == "glued" ? m->of : m; }
bool is_members(const ManifoldRef& m) { return m && m->form == Manifold::Form::members; }
// a member set of a partition (a measurement's factor), or the time tiles a node made of one: what a time event is found on
bool member_like(const ManifoldRef& m) { return m && (m->form == Manifold::Form::members || is_tiled(*m)); }
// a member set of a time partition (tile levels, frame tilings, events found on a line), or a frame line: what a reduction over time takes away. The tile pyramid is the selection system's
// (members of its partitions); the type only says that the partition is of a line in seconds.
bool time_partition(const Manifold& m) { return is_tiled(m) || (m.form == Manifold::Form::members && m.of && (in_seconds(*m.of) || time_partition(*m.of))); }
std::string partition_id(const ManifoldRef& m) { return m->form == Manifold::Form::members ? m->by : m->key; }
bool is_joint_members(const ManifoldRef& m) { return is_members(m) && m->label == "joint"; }
bool is_surface(const ManifoldRef& m) { return m && m->kind == ManifoldKind::surface; }
bool over_members(const PortType& t, const std::string& id) { return t.domain.factors.size() == 1 && is_members(t.domain.factors[0]) && t.domain.factors[0]->by == id; }
bool is_complex(const PortType& t) { return t.value == VT::complex || t.complex_parts; }
Domain dom_of(std::vector<ManifoldRef> f) { Domain d; d.factors = std::move(f); return d; }
Domain without_last(const Domain& d) { Domain x = d; if (!x.factors.empty()) x.factors.pop_back(); return x; }
std::string level_text(const Resolution& r) {
  std::string s = "level ";
  for (std::size_t i = 0; i < r.levels.size(); ++i) s += (i ? "," : "") + std::to_string(r.levels[i]);
  return s + " of `" + r.ladder + "`";
}

// ── events: a selection and the measurements over its members (an event table)
void events_out(Unified& u, const PortType& x, const std::string& sel_port, const std::vector<std::string>& measures, const ManifoldRef& line) {
  PortType& e = u.out.at(sel_port);
  e.domain = x.domain;
  e.quantity = "spans";
  e.sel = SelectionShape{"spans", false, u.out_names.at(sel_port), ""};
  for (const auto& m : measures) {
    PortType& o = u.out.at(m);
    o.domain = dom_of({members(e.sel->identity, line)});
    o.quantity = m;
  }
}
void need_over(Unified& u, const std::string& port, const std::string& id, const std::string& what) {
  if (!u.has(port)) return;
  const PortType& t = u.in.at(port);
  if (t.cls != PortClass::measurement || !over_members(t, id))
    u.fail(port, "must be " + what + " of the events `" + id + "` (a measurement over their members)");
}

Signature s_analytic() {
  return sig(Move::pointwise)
      .in("x", field({M, T}).streamed().value(VT::real).because("The analytic signal is taken of a real field."))
      .in("bands", any_port().optional().because("The temporal band set (a spans selection) when several bands are made in one pass."))
      .in("channels_of", any_port().optional().because("The channels of a stored statistic or operator the recording is picked to."))
      .out("y", like("x").with_value(VT::complex))
      .refine([](Unified& u, const Json& p) { if (auto b = band_of(p.value("band", Json()))) u.out.at("y").res.band = b; });
}

Signature s_envelope() {
  return sig(Move::pointwise)
      .in("x", field({M, T}).streamed().value(VT::real).because("The envelope is taken of the real field."))
      .out("y", like("x").with_quantity("envelope").non_linear())
      .refine([](Unified& u, const Json& p) { if (auto b = band_of(p.value("band", Json()))) u.out.at("y").res.band = b; });
}

Signature s_analytic_frames() {
  return sig(Move::apply)
      .in("x", field({M, T}).streamed().linear().value(VT::real).because("The band's analytic signal is read at the frames of a real field; after a non-linear node its band limit is gone."))
      .in("tiling", selection({T}).because("The frame tiling is made for x's time line."))
      .in("within", selection({T}).optional())
      .out("y", like("x").on({M, members_of_port("tiling")}).with_value(VT::complex))
      .refine([](Unified& u, const Json&) {
        const PortType& t = u.type("tiling");
        if (!t.sel || t.sel->type != "tiling") u.fail("tiling", "is a " + (t.sel ? t.sel->type : std::string("?")) + " selection, not a frame tiling (a closed-form tiling of the time line)");
        PortType& y = u.out.at("y");
        y.domain.factors.back() = frame_members(id_of(u, "tiling"), u.type("x").domain.factors.back());
        y.axis = Axis::frames;
      });
}

// a level as a signature reads it: the explicit index chart ("index:5", diagnostics and tests) is its number; a quantity ("20 mm", "8-12 Hz") is resolved at the run, not by the type rule (-1)
int level_number(const Json& v) {
  if (v.is_number()) return v.get<int>();
  if (v.is_string()) { const std::string t = v.get<std::string>(); if (t.rfind("index:", 0) == 0) return std::stoi(t.substr(6)); }
  return -1;
}
bool has_level(const Json& v) { return v.is_number() || (v.is_string() && !v.get<std::string>().empty()); }

Signature s_apply_kernel() {
  return sig(Move::apply)
      .in("x", field({A, R, TF}).streamed().linear())
      .in("kernel", operator_(from_or_restriction_of(A), B).because("The kernel reads the channels of x; make the cross-spectrum or the recording with `--channels-of <kernel>`."))
      .in("tiles", selection({B}).optional().because("The tile ladder must be the ladder of the kernel's target surface."))
      .in("pre_operator", any_port().optional().because("A linear operator on x's rows made by an earlier node (a surrogate's zero-lag mixing), composed into the kernel's operator."))
      .in("glued", any_port().optional().because("The glued surface (made by `glue`) the field is made on and restored from."))
      .out("y", like("x").on({B, R, TF}))
      .out("operator", make_of(PortClass::operator_).on({A}).onto({B}))   // the fused operator, made once by the preparation: from x's first factor to the kernel's target
      .refine([](Unified& u, const Json& p) {
        const PortType& x = u.type("x");
        const PortType& k = u.type("kernel");
        PortType& y = u.out.at("y");
        const std::string form = p.value("form", std::string("none"));
        if (u.has("glued") || form != "none") {                         // the glued surface is an input; a form is taken on it
          y.domain.factors[0] = derived("glued", y.domain.factors[0]);
          if (u.out.count("operator") && !u.out.at("operator").target.factors.empty()) u.out.at("operator").target.factors[0] = y.domain.factors[0];
        }
        y.res.ladder.clear(); y.res.levels.clear(); y.res.spatial_shape.clear();
        if (u.has("tiles")) {
          const PortType& t = u.in.at("tiles");
          if (!t.sel || t.sel->type != "ladder") u.fail("tiles", "is a " + (t.sel ? t.sel->type : std::string("?")) + " selection, not a tile ladder");
          std::vector<int> lv;
          if (p.contains("spatial_scales") && p["spatial_scales"].is_array()) for (const auto& l : p["spatial_scales"]) lv.push_back(level_number(l));
          else if (p.contains("spatial_scale") && has_level(p["spatial_scale"])) lv.push_back(level_number(p["spatial_scale"]));
          if (lv.empty()) u.fail("tiles", "`tiles` comes with `spatial_scale` or `spatial_scales`");
          y.res.ladder = id_of(u, "tiles");
          y.res.levels = lv;
          y.res.spatial_shape = p.value("spatial_shape", std::string("mexhat"));
        }
        VT vt = k.value;
        if (form != "none") vt = VT::real;
        if (p.value("envelope", std::string("temporal")) == "spatiotemporal") vt = VT::monogenic;
        if (is_complex(x) && vt == VT::vector3) { y.value = VT::vector3; y.complex_parts = true; }
        else if (is_complex(x) && vt == VT::real) { y.value = VT::complex; y.complex_parts = false; }
        else { y.value = vt; y.complex_parts = false; }
        y.quantity = form == "none" ? "current" : form;
      });
}

Signature s_collect() {
  // the samples of the run kept in order: a streamed field, or a streamed measurement (`tile_max`'s trace), becomes an array: a field on the same domain
  return sig(Move::pointwise).accumulating()
      .in("x", any_port())
      .out("y", like("x").as(PortClass::field).non_linear())
      .refine([](Unified& u, const Json&) {
        const PortType& x = u.type("x");
        if (!(x.cls == PortClass::field || x.cls == PortClass::measurement) || !x.domain.streamed()) u.fail("x", "must be a series on a time line (a field or a measurement of the samples)");
        if (x.value != VT::real || x.complex_parts) u.fail("x", "is not real; collect a real series");
        PortType& y = u.out.at("y");
        y.axis = Axis::none;
        y.sfreq.reset();
      });
}

// A LEVEL ROLL-UP (a node whose signature says `rolling_up`: its move carries values up a grid's closed-form hierarchy) reads a GRID's members. The members of an irregular selection (events,
// scouts, an atlas) have no levels: the checker refuses it from the selection's family mark and the node's move (checker.cpp), and a statistic across them is a `summary`, which `summarize` makes.


Signature s_detect_spans();
Signature s_fit_gate();
Signature s_burst_stages();
void statistic_of_stream(Unified& u, const std::string& port, const std::string& statistic_quantity, const ManifoldRef& axis_override);

// ── the consolidated measurement nodes (spec 2026-11-17-consolidation.md, section 2) ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
// `reduce`: a field over the members of any selection (the only move that removes a factor); its two outputs, the measures' values and the ingredients they are read from, are the same measurement.
// x is a series on a time or frame line, OR a static map on a manifold (a stored per-vertex map, read whole as the loop's one block): its domain is any product, and the partition is over the
// factors it covers (measure_rule). Bad segments (`exclude`) are spans of x's time line, so a static map takes none.
Signature s_reduce() {
  return sig(Move::measure).accumulating()
      .in("x", field({R}).streamed().value_in({VT::real, VT::vector3, VT::complex}).because("Reduce a real quantity of it (give it a form first: field.form magnitude | power | phase_current), or a complex field by sum or mean."))
      .in("over", selection_any().optional().over())
      .in("exclude", selection_any().optional())
      .in("weights", any_port().optional())
      .out("values", make_of(PortClass::measurement))
      .out("ingredients", make_of(PortClass::measurement))
      .refine([](Unified& u, const Json& p) {
        const PortType& x = u.type("x");
        if (!p.contains("measures") || !p["measures"].is_array() || p["measures"].empty()) u.fail("x", "`measures` names what is measured (no default): the caller's, or the preset's");
        if (u.has("exclude")) {                                     // the samples excluded are spans of x's own time (or frame) line
          const PortType& ex = u.type("exclude");
          if (!x.domain.streamed()) u.fail("exclude", "excludes spans of a time line; x lies on " + print(x.domain) + ", which has none (a static map has no bad segments)");
          if (ex.domain.factors.size() != 1 || !same(ex.domain.factors[0], x.domain.factors.back()))
            u.fail("exclude", "lies on " + print(ex.domain) + "; x's time line is " + print(x.domain.factors.back()));
        }
        const std::string m = p["measures"][0].get<std::string>();
        // a COMPLEX field is reduced as it is only by the measures linear in its value; the others need a real quantity (an order, a magnitude)
        if (x.value == VT::complex)
          for (const auto& mj : p["measures"]) {
            const std::string mm = mj.is_string() ? mj.get<std::string>() : std::string();
            if (mm != "sum" && mm != "mean") u.fail("x", "is complex and the measure " + mm + " needs a real quantity (an order or a magnitude); a complex field is reduced by sum or mean, or give it a form first (field.form magnitude | power | phase_current)");
          }
        static const std::map<std::string, std::vector<std::string>> fits = {{"amplitude", {"amplitude", "envelope"}}, {"envelope_max", {"amplitude", "envelope"}},
                                                                             {"median", {"envelope"}}, {"power", {"power"}}, {"phase_current", {"phase_current"}}};
        const auto f = fits.find(m);
        if (f != fits.end() && std::find(f->second.begin(), f->second.end(), x.quantity) == f->second.end()) {
          std::string want;
          for (const auto& q : f->second) want += (want.empty() ? "" : " or ") + q;
          u.fail("x", "is " + x.quantity + "; the measure " + m + " is a measure of " + want);
        }
        for (const char* port : {"values", "ingredients"}) {
          PortType& y = u.out.at(port);
          if (is_quantity(m)) y.quantity = m;
          y.value = m == "phase_current" ? VT::vector3 : x.value == VT::complex ? VT::complex : VT::real;
        }
      });
}

// `reduce.statistic`: a stored statistic over the members of a selection of its first axis (a PSD over a channel set); the measurement is OF the statistic
Signature s_reduce_statistic() {
  return sig(Move::measure)
      .in("x", statistic_any().because("`measure` of a stored statistic reduces its first axis (the channels of a PSD) over a selection's members."))
      .in("over", selection_any().over())
      .out("values", make_of(PortClass::measurement))
      .refine([](Unified& u, const Json& p) {
        if (!p.contains("measures") || !p["measures"].is_array() || p["measures"].empty()) u.fail("x", "`measures` names what is measured (no default): the caller's, or the preset's");
        const std::string m = p["measures"][0].get<std::string>();
        PortType& y = u.out.at("values");
        if (is_quantity(m)) y.quantity = m;
        y.value = VT::real;
      });
}

// `reduce.members`: a measurement over a grid's members, over the members of an irregular selection given on them (events over a grid); the events keep their own members (no level, no roll-up)
Signature s_reduce_members() {
  return sig(Move::measure)
      .in("x", measurement_any().because("Each event is measured from a measurement over a grid's members, event by event."))
      .in("over", selection_any())
      .out("values", make_of(PortClass::measurement))
      .out("ingredients", make_of(PortClass::measurement))
      .refine([](Unified& u, const Json& p) {
        const PortType& x = u.type("x");
        const PortType& ev = u.type("over");
        if (x.domain.factors.empty() || !member_like(x.domain.factors.back())) u.fail("x", "must be a measurement over a grid's members (a tile level)");
        if (!ev.sel || (ev.sel->type != "spans" && ev.sel->type != "set")) u.fail("over", "must be a spans selection, or the set of events `selection.events.regions` found on the cells");
        const std::string over = partition_id(x.domain.factors.back());
        if (!ev.sel->detected_over.empty() && ev.sel->detected_over != over)
          u.fail("over", "were detected on the members of `" + ev.sel->detected_over + "`; x is measured over `" + over + "`. Reduce a measurement over the grid the events were found on (or detect them on x's).");
        if (!p.contains("measures") || !p["measures"].is_array() || p["measures"].empty()) u.fail("x", "`measures` names what is measured (no default)");
        for (const char* port : {"values", "ingredients"}) {
          PortType& y = u.out.at(port);
          y.domain = x.domain;
          y.domain.factors.back() = members(id_of(u, "over"), ev.domain.factors.empty() ? ManifoldRef() : ev.domain.factors.back(), "", true);
          y.quantity = x.quantity;
          y.value = x.value;
          y.complex_parts = x.complex_parts;
          y.res = x.res;
        }
      });
}

// `roll_up`: through a GRID's closed-form hierarchy; refused over an irregular selection's members (checker.cpp: the family mark and the move)
Signature s_roll_up() {
  return sig(Move::summarize).rolling_up()
      .in("x", measurement_any().because("Ingredients are rolled up a grid's hierarchy: reduce a field over the grid's members first."))
      .in("grid", selection_any().optional())
      .out("values", make_of(PortClass::measurement))
      .out("ingredients", make_of(PortClass::measurement))
      .refine([](Unified& u, const Json&) {
        const PortType& x = u.type("x");
        for (const char* port : {"values", "ingredients"}) {
          PortType& y = u.out.at(port);
          y.domain = x.domain;
          y.quantity = x.quantity;
          y.value = x.value;
          y.res = x.res;
        }
      });
}

// `estimate`: a statistic from the stream (a histogram's counts, a mean); never of a selection's members
Signature s_estimate() {
  return sig(Move::summarize).accumulating().reduces_over("the good samples")
      .in("x", field({R, TF}).streamed())
      .in("exclude", selection_any().optional())
      .in("outside", selection_any().optional().because("Samples outside these spans only (the estimate of what is not in an event)."))
      .out("y", make_of(PortClass::statistic))
      .refine([](Unified& u, const Json& p) {
        const std::string method = p.value("method", std::string("sample"));
        statistic_of_stream(u, "y", method == "histogram" ? "histogram" : "mean", nullptr);   // `sample` is the mean over the good samples
      });
}

// `field.form`: the pointwise form of a field (magnitude, power, phase_current, outer)
Signature s_field_form() {
  return sig(Move::pointwise)
      .in("x", field({M, TF}).streamed())
      .out("y", like("x"))
      .refine([](Unified& u, const Json& p) {
        const PortType& x = u.type("x");
        const std::string form = p.value("form", std::string());
        const std::string disc = p.value("discretisation", std::string("vertex_gradient"));
        if (disc != "vertex_gradient" && (form != "phase_current" || disc != "intrinsic_edges"))
          u.fail("x", "discretisation is vertex_gradient (the reference) or intrinsic_edges, and only the phase current has one (form " + form + ", discretisation " + disc + ")");
        PortType& y = u.out.at("y");
        y.nonlinear = true;
        if (form == "magnitude") { y.value = VT::real; y.complex_parts = false; y.quantity = "amplitude"; }
        else if (form == "power") {
          if (!is_complex(x)) u.fail("x", "is real; the band power |z|^2 is taken of the analytic signal's map: band-limit it with `analytic` first");
          y.value = VT::real; y.complex_parts = false; y.quantity = "power";
        } else if (form == "phase_current") {
          if (!is_complex(x)) u.fail("x", "must be complex (a phase is kept)");
          if (!is_surface(x.domain.factors.front())) u.fail("x", "its first factor " + print(x.domain.factors.front()) + " is not a surface; the phase current is a tangent vector of a surface");
          y.value = VT::vector3; y.complex_parts = false; y.quantity = "phase_current";
        } else if (form == "outer") {
          if (!is_complex(x)) u.fail("x", "must be complex (the analytic signal): z z^H of a real field is its square");
        } else u.fail("x", "form is magnitude, power, phase_current or outer (no default)");
      });
}

// `spectral.phase_split`: the phase of a complex scalar field on a surface split by a Hodge-Dirac package's modes, per sample; every output a real vertex field on x's domain
// (the propagation a tangent vector3); the edges of the package's complex stay inside the node (docs/specs/2026-11-19-intrinsic-form-nodes.md)
Signature s_phase_split() {
  return sig(Move::pointwise)
      .in("x", field({M, TF}).streamed())
      .in("package", any_port().because("The Hodge-Dirac package (its eigenvectors operator) of the surface x lies on."))
      .out("potential", like("x")).out("stream", like("x")).out("propagation", like("x"))
      .out("one_form_energy", like("x")).out("exact_energy", like("x")).out("coexact_energy", like("x")).out("exact_misfit_energy", like("x"))
      .refine([](Unified& u, const Json& p) {
        const PortType& x = u.type("x");
        if (!p.contains("one_form") || !p["one_form"].is_string())
          u.fail("x", "one_form is not given: the definition states the 1-form that is split (phase_gradient or phase_current; no default)");
        const std::string one_form = p["one_form"].get<std::string>();
        if (one_form != "phase_gradient" && one_form != "phase_current") u.fail("x", "one_form is phase_gradient or phase_current, not '" + one_form + "'");
        if (x.value != VT::complex) u.fail("x", "must be a complex scalar field (the analytic signal at the vertices): its phase is split");
        if (!is_surface(x.domain.factors.front())) u.fail("x", "its first factor " + print(x.domain.factors.front()) + " is not a surface; the phase is split on a surface's intrinsic complex");
        for (auto& [name, y] : u.out) {
          y.nonlinear = true; y.complex_parts = false; y.quantity.clear();
          y.value = name == "propagation" ? VT::vector3 : VT::real;
        }
      });
}

// ── the makers (spec section 1): each a `make` node reading no field; the grid's identity is the value's name ─────────────────────────────────────────────────────────────────────────────────────
Signature s_select_time_grid() {
  return sig(Move::make)
      .in("line", any_port().because("The time line (or a field on it) the grid is made on."))
      .in("event", selection_any().optional())
      .out("grid", make_of(PortClass::selection))
      .refine([](Unified& u, const Json& p) {
        PortType& g = u.out.at("grid");
        if (g.domain.factors.empty() && u.has("line") && !u.in.at("line").domain.factors.empty()) g.domain = u.in.at("line").domain;   // a grid lies on the line it is made on
        g.quantity = "spans";
        g.sel = SelectionShape{p.value("rule", std::string()) == "segments" ? "spans" : "tiling", p.value("rule", std::string()) != "segments", u.out_names.at("grid"), ""};   // a grid is a closed-form partition; segments overlap (a family)
      });
}
Signature s_select_dyadic_surface() {
  return sig(Move::make)
      .in("surface", any_port().because("The surface the grid is made on."))
      .out("tiles", make_of(PortClass::selection))
      .refine([](Unified& u, const Json&) { u.out.at("tiles").sel = SelectionShape{"ladder", true, u.out_names.at("tiles"), ""}; });
}
Signature s_select_bands() {
  return sig(Move::make)
      .in("line", any_port().optional()).in("grid", any_port().optional())
      .out("bands", make_of(PortClass::selection))
      .refine([](Unified& u, const Json& p) { u.out.at("bands").sel = SelectionShape{"spans", p.value("rule", std::string()) == "levels", u.out_names.at("bands"), ""}; });
}
Signature s_select_product() {
  return sig(Move::make)
      .in("first", any_port()).in("second", any_port()).in("third", any_port().optional()).in("fourth", any_port().optional()).in("bands", any_port().optional())
      .out("product", make_of(PortClass::constant)).out("cells", make_of(PortClass::selection))
      .refine([](Unified& u, const Json&) {
        PortType& c = u.out.at("cells");
        c.sel = SelectionShape{"set", true, u.out_names.at("cells"), ""};
        c.domain.factors.clear();                                          // the product lies on its factors' manifolds, in the order of the factors
        for (const char* k : {"first", "second", "third", "fourth"})
          if (u.has(k)) for (const ManifoldRef& f : u.in.at(k).domain.factors) c.domain.factors.push_back(f);
        if (c.domain.cells.empty()) c.domain.cells = "0";
      });
}
// selection.events.spans: the five rules (detect, keep_where, stages, edges, union) of one node; each rule's own signature is applied to its own ports
Signature s_select_events_spans() {
  Signature s = sig(Move::detect);
  s.in("x", measurement_any().optional().because("Events are detected on a measurement over a time partition's members: reduce the field over the constant-Q level first (reduce with `over`).")).in("baseline", statistic_any().optional()).in("events", selection_any().optional()).in("fit_r2", measurement_any().optional())
   .in("t_on", measurement_any().optional()).in("t_off", measurement_any().optional()).in("tau_rise", measurement_any().optional()).in("tau_fall", measurement_any().optional()).in("kept", selection_any().optional())
   .in("series", any_port().optional());
  s.out("spans", make_of(PortClass::selection)).out("onset", make_of(PortClass::selection)).out("within", make_of(PortClass::selection)).out("offset", make_of(PortClass::selection))
   .out("values", make_of(PortClass::measurement));
  // the events a rule keeps or re-edges: a spans selection like `events`, of its own identity
  auto events_like = [](Unified& u) {
    PortType kept = u.in.at("events");
    kept.facts = Json::object();
    kept.typed = true;
    u.out["spans"] = kept;
    if (u.out.at("spans").sel) u.out.at("spans").sel->identity = u.out_names.at("spans");
  };
  return s.refine([events_like](Unified& u, const Json& p) {
    const std::string rule = p.value("rule", std::string());
    if (rule == "detect") s_detect_spans().refine_fn(u, p);
    else if (rule == "keep_where") {
      if (!u.has("events") || (!u.has("fit_r2") && !u.has("x"))) u.fail("events", "rule keep_where reads `events` and either `fit_r2` (risefall's fit) or `x` (a measurement over the events, with `where`)");
      if (u.has("fit_r2")) {
        PortType kept = u.in.at("events");
        kept.facts = Json::object();
        kept.typed = true;
        u.out["spans"] = kept;
        s_fit_gate().refine_fn(u, p);
      } else {
        if (u.type("x").cls != PortClass::measurement) u.fail("x", "must be a measurement over the events");
        events_like(u);
      }
    } else if (rule == "stages") {
      for (const char* k : {"events", "t_on", "t_off", "tau_rise", "tau_fall"}) if (!u.has(k)) u.fail("events", std::string("rule stages reads `events` and risefall's t_on, t_off, tau_rise and tau_fall: ") + k + " is not wired");
      s_burst_stages().refine_fn(u, p);
    } else if (rule == "edges" || rule == "union") {
      if (!u.has("events")) u.fail("events", "rule " + rule + " reads `events`");
      if (u.has("x") && u.type("x").cls != PortClass::measurement) u.fail("x", "must be a measurement over the events");
      events_like(u);
      if (rule == "edges") {
        const PortType& ev = u.in.at("events");
        u.out.at("values").domain = dom_of({members(u.out_names.at("spans"), ev.domain.factors.empty() ? ManifoldRef() : ev.domain.factors.back(), "", true)});
      }
    } else u.fail("x", "rule is detect, keep_where, stages, edges or union (no default)");
  });
}

Signature s_summarize() {
  return sig(Move::summarize)
      .in("x", measurement_any().value(VT::real).because("A reduction is a measurement over a partition: measure the field over a partition first, then summarize its members."))
      .out("y", make_of(PortClass::statistic).with_quantity("summaries"))
      .refine([](Unified& u, const Json& p) {
        const PortType& x = u.type("x");
        PortType& y = u.out.at("y");
        y.domain = dom_of({});
        for (std::size_t i = 0; i < x.domain.factors.size(); ++i) {
          const ManifoldRef& f = x.domain.factors[i];
          const bool timelike = time_partition(*f);
          const bool last_members = is_members(f) && i + 1 == x.domain.factors.size();
          if (!timelike && !last_members) y.domain.factors.push_back(f);
        }
        if (p.contains("summaries")) y.facts["summaries"] = p["summaries"];
      });
}

Signature s_detect_spans() {
  return sig(Move::detect)
      .in("x", measurement_any().value(VT::real).because("Events are detected on a measurement over a time partition's members: measure it over the constant-Q level first (measure with `over`)."))
      .in("baseline", statistic_any().optional())
      .out("spans", make_of(PortClass::selection))
      .refine([](Unified& u, const Json&) {
        const PortType& x = u.type("x");
        if (x.domain.factors.empty()) u.fail("x", "has no factor");
        const ManifoldRef& last = x.domain.factors.back();
        if (!time_partition(*last) || !last->of)
          u.fail("x", "its last factor " + print(last) + " is not the member set of a time partition; events are found on a time line. Measure x over a time partition first.");
        if (u.has("baseline")) {
          const PortType& b = u.in.at("baseline");
          if (!b.of || b.of->quantity != x.quantity || !same(b.of->on, x.domain)) u.fail("baseline", "is not a statistic of x (a baseline is summarized from the same measurement)");
        }
        PortType& s = u.out.at("spans");
        s.domain = dom_of({last->of});
        s.quantity = "spans";
        s.sel = SelectionShape{"spans", false, u.out_names.at("spans"), partition_id(last)};   // detected events are irregular: sparse, may overlap, no levels; the grid is provenance only
        s.res.band = x.res.band;
      });
}

Signature s_risefall() {
  Signature s = sig(Move::measure).in("x", any_port()).in("events", selection_any());
  const std::vector<std::string> outs = {"t_on", "t_off", "tau_rise", "tau_fall", "fit_baseline", "fit_height", "fit_r2", "plateau_duration"};
  for (const auto& o : outs) s.out(o, make_of(PortClass::measurement).with_quantity(o));
  return s.refine([outs](Unified& u, const Json&) {
    const PortType& x = u.type("x");
    const PortType& ev = u.type("events");
    if (!(x.cls == PortClass::measurement || (x.cls == PortClass::field && !x.streamed()))) u.fail("x", "must be the sample series of the run (`collect`)");
    if (!ev.sel || ev.sel->type != "spans" || ev.sel->detected_over.empty()) u.fail("events", "must be the spans `detect_spans` made");
    for (const auto& o : outs) u.out.at(o).domain = dom_of({members(id_of(u, "events"), ev.domain.factors.empty() ? ManifoldRef() : ev.domain.factors.back(), "", true)});
  });
}

Signature s_fit_gate() {
  return sig(Move::detect)
      .in("events", selection_any())
      .in("fit_r2", measurement_any())
      .out("spans", like("events"))
      .refine([](Unified& u, const Json&) {
        const PortType& ev = u.type("events");
        const PortType& r2 = u.type("fit_r2");
        if (r2.quantity != "fit_r2" || !over_members(r2, id_of(u, "events"))) u.fail("fit_r2", "must be `risefall`'s fit_r2 of these events");
        u.out.at("spans").sel->identity = u.out_names.at("spans");
        (void)ev;
      });
}

Signature s_burst_stages() {
  return sig(Move::detect)
      .in("events", selection_any())
      .in("t_on", measurement_any()).in("t_off", measurement_any()).in("tau_rise", measurement_any()).in("tau_fall", measurement_any())
      .in("kept", selection_any().optional())
      .out("onset", make_of(PortClass::selection)).out("within", make_of(PortClass::selection)).out("offset", make_of(PortClass::selection))
      .refine([](Unified& u, const Json&) {
        const PortType& ev = u.type("events");
        for (const char* m : {"t_on", "t_off", "tau_rise", "tau_fall"}) need_over(u, m, id_of(u, "events"), std::string("`risefall`'s ") + m);
        for (const char* o : {"onset", "within", "offset"}) {
          PortType& s = u.out.at(o);
          s.domain = ev.domain;
          s.quantity = "spans";
          s.sel = SelectionShape{"spans", false, u.out_names.at(o), ""};
        }
      });
}

Signature s_cell_extent() {
  return sig(Move::detect)
      .in("x", measurement_any().because("The extent is found on a measurement over a product of a surface grid and a time grid (the cells)."))
      .in("baseline", statistic_any())
      .in("events", selection_any())
      .out("labels", make_of(PortClass::selection))
      .refine([](Unified& u, const Json&) {
        const PortType& x = u.type("x");
        const PortType& b = u.type("baseline");
        const PortType& ev = u.type("events");
        if (x.domain.factors.empty() || !is_members(x.domain.factors[0])) u.fail("x", "must be a measurement over a product of a surface grid and a time grid (the cells)");
        if (!b.of || !same(b.of->on, x.domain)) u.fail("baseline", "is not a statistic of x");
        if (!ev.sel || ev.sel->type != "spans") u.fail("events", "must be spans");
        PortType& l = u.out.at("labels");
        l.domain = x.domain;
        l.quantity = "set";
        l.sel = SelectionShape{"set", false, u.out_names.at("labels"), x.domain.factors[0]->by};
      });
}

Signature s_extent_measure() {
  return sig(Move::measure)
      .in("labels", selection_any())
      .in("x", measurement_any().optional())
      .out("y", make_of(PortClass::measurement))
      .refine([](Unified& u, const Json& p) {
        const PortType& l = u.type("labels");
        if (!l.sel || l.sel->type != "set" || l.domain.factors.empty() || !is_joint_members(l.domain.factors[0])) u.fail("labels", "must be the labelling `cell_extent` made");
        if (u.has("x") && !same(u.in.at("x").domain, l.domain)) u.fail("x", "its cells are not the labelling's");
        PortType& y = u.out.at("y");
        y.domain = dom_of({members(id_of(u, "labels"), l.domain.factors[0]->of, "", true)});
        y.quantity = p.value("measure", std::string());
      });
}

Signature s_relative() {
  return sig(Move::pointwise)
      .in("x", field({M, TF}).streamed().quantity({"power"}).because("A band's power is divided by its baseline."))
      .in("baseline", statistic_any())
      .out("y", like("x").with_quantity("relative power"))
      .refine([](Unified& u, const Json&) {
        if (u.type("baseline").quantity != "mean") u.fail("baseline", "must be the spatial baseline (a statistic: the mean)");
      });
}

Signature s_at_level() {
  return sig(Move::restrict)
      .in("x", field({M, TF}).streamed())
      .out("y", like("x"))
      .refine([](Unified& u, const Json& p) {
        const PortType& x = u.type("x");
        if (x.res.levels.size() < 2) u.fail("x", "is not a multi-level field (`apply_kernel` with `spatial_scales`); its spatial band is " + level_text(x.res));
        u.out.at("y").res.levels = {p.contains("scale") && has_level(p["scale"]) ? level_number(p["scale"]) : 0};
      });
}

Signature s_scale() {
  return sig(Move::pointwise)
      .in("x", field({M, TF}).streamed())
      .out("y", like("x").with_quantity("characteristic level"))
      .refine([](Unified& u, const Json&) {
        const PortType& x = u.type("x");
        if (x.res.levels.size() < 2) u.fail("x", "carries no stack of spatial levels");
        const ManifoldRef& f = x.domain.factors.front();
        if (!(f->form == Manifold::Form::derived && f->key == "glued")) u.fail("x", "must be on the glued surface (`apply_kernel` with `glued`)");
        PortType& y = u.out.at("y");
        y.res.ladder.clear();
        y.res.levels.clear();
      });
}

// a fused statistic estimation: a measure over a declared partition of the stream, then summarize (spec section 5)
void statistic_of_stream(Unified& u, const std::string& port, const std::string& statistic_quantity, const ManifoldRef& axis_override = nullptr) {
  const PortType& x = u.type("x");
  PortType& y = u.out.at(port);
  y.quantity = statistic_quantity;
  y.domain = axis_override ? dom_of({axis_override}) : without_last(x.domain);
  y.of = OfType{x.quantity, x.res, without_last(x.domain)};
}

Signature s_baseline() {
  return sig(Move::summarize).accumulating().reduces_over("the good frames")
      .in("x", field({R, TF}).streamed().quantity({"power"}).because("The baseline is of a band's power."))
      .in("exclude", selection_any().optional()).in("outside", selection_any().optional())
      .out("y", make_of(PortClass::statistic))
      .refine([](Unified& u, const Json&) { statistic_of_stream(u, "y", "mean"); });
}

Signature s_relative_histogram() {
  return sig(Move::summarize).reduces_over("the good frames outside the bursts")
      .in("x", field({R, TF}).streamed().quantity({"relative power"}))
      .in("exclude", selection_any().optional()).in("outside", selection_any())
      .out("y", make_of(PortClass::statistic))
      .refine([](Unified& u, const Json&) { statistic_of_stream(u, "y", "histogram", made("bins", u.out_names.at("y") + ".bins", ManifoldKind::points)); });
}

Signature s_core_histogram() {
  return sig(Move::summarize).accumulating().reduces_over("the good frames")
      .in("x", field({R, TF}).streamed())
      .in("exclude", selection_any().optional())
      .out("y", make_of(PortClass::statistic))
      .refine([](Unified& u, const Json&) { statistic_of_stream(u, "y", "histogram", made("bins", u.out_names.at("y") + ".bins", ManifoldKind::points)); });
}

Signature s_cores() {
  const std::vector<std::string> ms = {"frame", "sense", "centre_vertex", "centre", "area", "peak"};
  Signature s = sig(Move::detect).accumulating()
      .in("x", field({R, TF}).streamed().quantity({"curl_tan"}).because("The cores are found on the tangential curl (`apply_kernel` with form curl_tan)."))
      .in("threshold", statistic_any()).in("exclude", selection_any().optional())
      .out("spans", make_of(PortClass::selection));
  for (const auto& m : ms) s.out(m, make_of(PortClass::measurement));
  return s.refine([ms](Unified& u, const Json&) { const PortType& x = u.type("x"); events_out(u, x, "spans", ms, x.domain.factors.back()); });
}

Signature s_patches() {
  const std::vector<std::string> ms = {"frame", "burst", "centre_vertex", "centre", "area", "diameter_cm", "characteristic_level", "size_cm", "relative_peak"};
  Signature s = sig(Move::detect).accumulating()
      .in("x", field({R, TF}).streamed().quantity({"relative power"}).because("Patches are found on a relative power map."))
      .in("scale", field({var_rest("R2"), TF}).because("The scale is on x's frames."))
      .in("bursts", selection_any().optional()).in("outside", selection_any().optional()).in("exclude", selection_any().optional()).in("threshold", statistic_any().optional())
      .out("spans", make_of(PortClass::selection));
  for (const auto& m : ms) s.out(m, make_of(PortClass::measurement));
  s.out("home", make_of(PortClass::statistic)).out("summary", make_of(PortClass::statistic));
  return s.refine([ms](Unified& u, const Json&) {
    const PortType& x = u.type("x");
    events_out(u, x, "spans", ms, x.domain.factors.back());
    PortType& h = u.out.at("home");
    h.quantity = "home";
    h.domain = without_last(x.domain);
    h.of = OfType{x.quantity, x.res, without_last(x.domain)};
    PortType& sm = u.out.at("summary");
    sm.quantity = "summary";
    sm.domain = dom_of({});
  });
}

Signature s_tracks() {
  const std::vector<std::string> ms = {"first_frame", "last_frame", "n_frames", "path_length", "displacement", "sense", "track"};
  Signature s = sig(Move::detect)
      .in("events", selection_any())
      .in("frame", measurement_any()).in("sense", measurement_any()).in("centre", measurement_any())
      .out("spans", make_of(PortClass::selection));
  for (const auto& m : ms) s.out(m, make_of(PortClass::measurement).with_quantity(m));
  return s.refine([ms](Unified& u, const Json&) {
    const PortType& ev = u.type("events");
    const std::string eid = id_of(u, "events");
    for (const char* m : {"frame", "sense", "centre"}) need_over(u, m, eid, std::string("a measurement"));
    const ManifoldRef line = ev.domain.factors.empty() ? ManifoldRef() : ev.domain.factors.back();
    PortType& tr = u.out.at("spans");
    tr.domain = dom_of({members(eid, line)});
    tr.quantity = "set";
    tr.sel = SelectionShape{"set", false, u.out_names.at("spans"), ""};
    for (const auto& m : ms) u.out.at(m).domain = dom_of({m == "track" ? members(eid, line) : members(tr.sel->identity, line)});
  });
}

Signature s_tile_crossings() {
  return sig(Move::measure)
      .in("events", selection_any())
      .in("frame", measurement_any()).in("sense", measurement_any()).in("centre", measurement_any()).in("track", measurement_any())
      .in("tiles", selection_any())
      .in("onset", selection_any().optional()).in("within", selection_any().optional()).in("offset", selection_any().optional())
      .out("crossings", make_of(PortClass::measurement).with_quantity("crossings"))
      .refine([](Unified& u, const Json& p) {
        const PortType& ev = u.type("events");
        const PortType& t = u.type("tiles");
        if (!t.sel || t.sel->type != "ladder") u.fail("tiles", "must be a tile ladder");
        if (ev.domain.factors.empty() || t.domain.factors.empty() || !same(strip_glued(ev.domain.factors[0]), t.domain.factors[0]))
          u.fail("tiles", "the ladder is on " + print(t.domain) + "; the events lie on " + print(ev.domain) + ": the tile ladder of the events' surface is wanted");
        if (!p.contains("spatial_scale") || !has_level(p["spatial_scale"])) u.fail("tiles", "`spatial_scale` names the tile level");
        const std::string lvl = id_of(u, "tiles") + "@" + (level_number(p["spatial_scale"]) >= 0 ? std::to_string(level_number(p["spatial_scale"])) : p["spatial_scale"].get<std::string>());
        PortType& y = u.out.at("crossings");
        y.domain = dom_of({members(lvl, t.domain.factors[0])});
        if (p.value("as", std::string("measurement")) == "statistic") y.cls = PortClass::statistic;   // a null draw's crossings: a statistic of its own, never the data's rows
      });
}

Signature s_power_series() {
  return sig(Move::summarize).accumulating().reduces_over("the dyadic time tiles")
      .in("x", field({R, T}).streamed().value(VT::complex).because("The band power is taken of the analytic signal."))
      .in("cross_spectrum", statistic_any()).in("exclude", selection_any().optional())
      .out("series", make_of(PortClass::statistic))
      .refine([](Unified& u, const Json&) {
        const PortType& x = u.type("x");
        PortType& y = u.out.at("series");
        y.quantity = "power_tiles";
        y.domain = dom_of({made("tiles", u.out_names.at("series") + ".tiles", ManifoldKind::members)});
        y.of = OfType{"power", Resolution{x.res.band, x.res.band_shape, "", {}, ""}, without_last(x.domain)};
      });
}

Signature s_surrogate_lagfree() {
  // a surrogate's unmixed draw on the cross-spectrum's channels (spec docs/specs/2026-11-17-surrogates.md): the first factor is replaced by theirs (one factor changes, the others are carried); it
  // awaits the zero-lag mixing, composed into the first linear map (apply_kernel's `pre_operator`)
  return sig(Move::apply)
      .in("x", field({A, R, T}).streamed())
      .in("psd", statistic_any()).in("cross_spectrum", statistic_any()).in("power_series", statistic_any()).in("psd_channel_mean", statistic_any())
      .out("y", like("x").with_quantity("surrogate"))
      .refine([](Unified& u, const Json&) {
        const PortType& x = u.type("x");
        const PortType& cs = u.type("cross_spectrum");
        if (cs.domain.factors.empty()) u.fail("cross_spectrum", "has no channels axis");
        const ManifoldRef& ch = cs.domain.factors[0];
        const ManifoldRef base = ch->form == Manifold::Form::restricted ? ch->of : ch;
        if (!same(base, x.domain.factors[0]))
          u.fail("cross_spectrum", "its channels " + print(ch) + " are not channels of " + print(x.domain.factors[0]) + ": the surrogate is drawn on the cross-spectrum's channels, of x's sensors");
        PortType& y = u.out.at("y");
        y.domain.factors[0] = ch;
      });
}

// positions.transition: a manifold's positions brought into another coordinate system of the same space by an operator of kind transition. The one apply whose result is a manifold:
// the same manifold term with another coordinate system. It is the node the checker names when two manifolds' systems differ; it is never inserted for the caller.
Signature s_positions_transition() {
  return sig(Move::apply)
      .in("positions", manifold_port(M))
      .in("transition", transition_port().quantity({"transition"}).because("A transition operator of one space is needed (a device-to-head transform imported with the recording)."))
      .out("moved", like("positions"))
      .refine([](Unified& u, const Json&) {
        const PortType& x = u.type("positions");
        const PortType& t = u.type("transition");
        if (!t.transition) u.fail("transition", "is an operator of kind transition without its two coordinate systems");
        if (x.domain.factors.empty() || !x.domain.factors[0]->cs) u.fail("positions", "has no recorded coordinate system to change");
        const ManifoldRef& m = x.domain.factors[0];
        if (m->cs->space != t.transition->first.space)
          u.fail("transition", "is a transition of the space " + t.transition->first.space + "; the positions are of " + m->cs->space);
        if (!same_cs(m->cs, t.transition->first))
          u.fail("transition", "starts in " + print_cs(t.transition->first) + "; the positions are in " + print_cs(m->cs) + ". Apply the transition that starts where the positions are.");
        Manifold moved = *m;
        moved.cs = t.transition->second;
        u.out.at("moved").domain.factors = {std::make_shared<const Manifold>(std::move(moved))};
        u.out.at("moved").quantity = x.quantity;
      });
}
// ── the gauge (G5): pointwise conversions between a gauge, a frame and the embedded form (spec docs/specs/2026-11-17-geometry-central-switch.md, section 5.3)
// frame.rotate(x, to): a tangent value of spin k in gauge g, rotated by e^(-i k to) where `to` is the angle of the target reference in g (e.g. north's gauge angle).
// Its output is in a FRAME, not in a gauge: its gauge id is "frame(<id of to>)@<g>", which no operator built in g accepts (insert nothing: recompute in g).
Signature s_frame_rotate() {
  return sig(Move::pointwise)
      .in("x", field({M, T}).streamed().value(VT::complex).because("A tangent value is rotated in its complex form."))
      .in("to", field({M}).value(VT::real).because("`to` is the angle (radians) of the target reference measured in the gauge of x, one per element (e.g. <surface>_canonical_gauge_angle)."))
      .out("y", like("x"))
      .refine([](Unified& u, const Json& p) {
        const PortType& x = u.type("x");
        const PortType& to = u.type("to");
        if (to.spin != 0) u.fail("to", "is a tangent value (spin " + std::to_string(to.spin) + "); an angle is a scalar (spin 0).");
        const int want = p.contains("spin") && p["spin"].is_number_integer() ? p["spin"].get<int>() : 0;
        if (x.spin == 0 && want == 0) u.fail("x", "has no spin: it is a plain complex scalar, which a change of frame leaves as it is. Name its spin (a tangent vector 1, a line field 2) as the parameter `spin` only when it is one.");
        if (x.spin != 0 && want != 0 && want != x.spin) u.fail("x", "is spin " + std::to_string(x.spin) + " and the parameter spin is " + std::to_string(want) + ": the input's own spin is the rotation's.");
        PortType& y = u.out.at("y");
        y.spin = x.spin != 0 ? x.spin : want;
        y.gauge = "frame(" + id_of(u, "to") + ")@" + (x.gauge.empty() ? std::string("(none)") : x.gauge);
      });
}
// frame.embed(x, grid): z = a + ib at a vertex becomes a e1 + b e2, the embedded 3-vector: gauge-free (spin 0, no gauge). `grid` is the surface's vertexGrid (e1 + i e2), in x's gauge.
Signature s_frame_embed() {
  return sig(Move::pointwise)
      .in("x", field({M, T}).streamed().value(VT::complex).because("A tangent vector in its complex form."))
      .in("grid", field({M}).value(VT::complex).because("`grid` is the surface's vertexGrid (e1 + i e2 per vertex) in the gauge of x."))
      .out("y", like("x").with_value(VT::vector3))
      .refine([](Unified& u, const Json&) {
        const PortType& x = u.type("x");
        const PortType& g = u.type("grid");
        if (x.spin != 1) u.fail("x", "is spin " + std::to_string(x.spin) + "; only a tangent vector (spin 1) is embedded as a 3-vector.");
        if (g.spin != 1) u.fail("grid", "must be the gauge's grid (spin 1), it is spin " + std::to_string(g.spin) + ".");
        PortType& y = u.out.at("y");
        y.spin = 0; y.gauge.clear(); y.components = 3; y.complex_parts = false; y.rows = x.rows * 3;
      });
}
// frame.project(x, grid): the inverse on the tangent plane: z = (v . e1) + i (v . e2), a spin-1 value in the grid's gauge.
Signature s_frame_project() {
  return sig(Move::pointwise)
      .in("x", field({M, T}).streamed().value(VT::vector3).because("An embedded 3-vector, one per vertex."))
      .in("grid", field({M}).value(VT::complex).because("`grid` is the surface's vertexGrid (e1 + i e2 per vertex); the result is in its gauge."))
      .out("y", like("x").with_value(VT::complex))
      .refine([](Unified& u, const Json&) {
        const PortType& x = u.type("x");
        const PortType& g = u.type("grid");
        if (g.spin != 1) u.fail("grid", "must be the gauge's grid (spin 1), it is spin " + std::to_string(g.spin) + ".");
        PortType& y = u.out.at("y");
        y.spin = 1; y.gauge = g.gauge; y.components = 1; y.complex_parts = false; y.rows = x.rows / 3;
      });
}

// ── the structural connectome's nodes (spec docs/specs/2026-11-16-structural-connectome.md, section 4): arrays in, arrays out, run once before any loop. They take no field and
// make no field, so each is a `make` node over `constant` values (the arrays a definition's setup section passes between them); the node's own `plan` and `run` check shapes
// and precision. That a partition's counts are a MEASUREMENT over the region pairs is the definition's declaration (outputs: kind measurement), not a node's port type.
Signature s_array_node(const std::vector<std::string>& ins, const std::vector<std::string>& optional, const std::vector<std::string>& outs) {
  Signature s = sig(Move::make);
  for (const auto& i : ins) s.in(i, std::find(optional.begin(), optional.end(), i) != optional.end() ? any_port().optional() : any_port());
  for (const auto& o : outs) s.out(o, make_of(PortClass::constant));
  return s;
}

const std::map<std::string, Signature>& table() {
  static const std::map<std::string, Signature> t = [] {
    std::map<std::string, Signature> m;
    m["geometry.positions_transition"] = s_positions_transition();
    m["spectral.analytic"] = s_analytic();
    m["spectral.envelope"] = s_envelope();
    m["spectral.analytic_frames"] = s_analytic_frames();
    m["operators.apply_kernel"] = s_apply_kernel();
    m["selection.reduce"] = s_reduce();
    m["selection.reduce_members"] = s_reduce_members();
    m["statistics.reduce_statistic"] = s_reduce_statistic();
    m["selection.roll_up"] = s_roll_up();
    m["statistics.estimate"] = s_estimate();
    m["spectral.field_form"] = s_field_form();
    m["spectral.phase_split"] = s_phase_split();
    m["grid.time_grid"] = s_select_time_grid();
    m["grid.dyadic_surface"] = s_select_dyadic_surface();
    m["grid.bands"] = s_select_bands();
    m["grid.product"] = s_select_product();
    m["selection.events.spans"] = s_select_events_spans();
    m["selection.collect"] = s_collect();
    m["statistics.summarize"] = s_summarize();
    m["selection.risefall"] = s_risefall();
    m["selection.events.regions"] = s_cell_extent();
    m["extent_measure"] = s_extent_measure();
    m["selection.relative"] = s_relative();
    m["grid.at_level"] = s_at_level();
    m["grid.scale"] = s_scale();
    m["baseline"] = s_baseline();
    m["relative_histogram"] = s_relative_histogram();
    m["core_histogram"] = s_core_histogram();
    m["selection.events.cores"] = s_cores();
    m["selection.events.patches"] = s_patches();
    m["selection.events.tracks"] = s_tracks();
    m["selection.tile_crossings"] = s_tile_crossings();
    m["power_series"] = s_power_series();
    m["statistics.lagfree"] = s_surrogate_lagfree();
    m["geometry.frame_rotate"] = s_frame_rotate();
    m["geometry.frame_embed"] = s_frame_embed();
    m["geometry.frame_project"] = s_frame_project();
    m["geometry.fiber_ends"] = s_array_node({"fibers"}, {}, {"end_points"});
    m["geometry.nearest_vertex"] = s_array_node({"points", "positions"}, {}, {"vertex", "distance"});
    m["geometry.end_gate"] = s_array_node({"end_distance"}, {}, {"keep"});
    m["geometry.registration_match"] = s_array_node({"template_sphere", "template_pieces", "subject_sphere", "subject_pieces"}, {}, {"match"});
    m["geometry.carry_ends"] = s_array_node({"end_vertex", "match"}, {}, {"end_vertex"});
    m["geometry.smooth_memberships"] = s_array_node({"label", "faces"}, {}, {"memberships"});
    m["geometry.partition_counts"] = s_array_node({"end_vertex", "keep", "memberships"}, {"keep"}, {"counts"});
    m["geometry.end_connectome"] = s_array_node({"end_vertex", "keep"}, {"keep"}, {"fiber_counts"});
    m["geometry.connection_weights"] = s_array_node({"fiber_counts", "faces"}, {}, {"connection_weights"});
    m["geometry.prune_below"] = s_array_node({"connection_weights"}, {}, {"connection_weights"});
    m["geometry.largest_component"] = s_array_node({"connection_weights"}, {}, {"vertices", "label"});
    for (const auto& [name, s] : m) s.validate(name);
    return m;
  }();
  return t;
}

}  // namespace

const Signature* builtin_signature(const std::string& node) {
  const auto& t = table();
  const auto it = t.find(node);
  return it == t.end() ? nullptr : &it->second;
}
std::vector<std::string> builtin_signature_names() {
  std::vector<std::string> v;
  for (const auto& [n, _] : table()) v.push_back(n);
  return v;
}

}  // namespace nxr::expression
