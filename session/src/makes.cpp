// nxr::session — the session's operations that make operators (makes.h).
#include "makes.h"
#include "nxr/core/kunneth.h"
#include "makes_lattice.h"
#include "makes_views.h"
#include "makes_product.h"
#include "makes_runtime.h"
#include "makes_volume.h"
#include "makes_surface_fit.h"

#include <set>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <cstring>
#include <stdexcept>
#include <tuple>

#include "nxr/exterior_calculus/dec.h"
#include "nxr/geometry/cell_domains.h"
#include "nxr/geometry/homology.h"
#include "nxr/geometry/lattice.h"
#include "nxr/io/classes/made_objects.h"
#include "nxr/linear_algebra/expression.h"
#include "nxr/io/identity.h"
#include "nxr/geometry/nested_shells.h"
#include "nxr/geometry/surface_arrays.h"
#include "nxr/geometry/surface_measures.h"
#include "nxr/meeg/sensors/spherical_spline.h"
#include "nxr/optimisation/sphere_fit.h"
#include "nxr/geometry/surface_repair.h"
#include "nxr/geometry/volume_registration.h"
#include "nxr/io/identity.h"
#include "nxr/pipelines/eigen.h"
#include "nxr/session/grid_of.h"

namespace nxr::session::makes {

namespace cl = io::classes;

// an array source's values widened to double / narrowed to int32 (a mesh's positions and faces; both read whole, once)
std::vector<double> doubles_of(const cl::ArraySource& src) {
  const auto bytes = src.read();
  std::vector<double> out(static_cast<std::size_t>(src.size()));
  const std::string dt = src.dtype();
  for (std::size_t k = 0; k < out.size(); ++k) {
    if (dt == "float64") std::memcpy(&out[k], bytes.data() + 8 * k, 8);
    else if (dt == "float32") { float f; std::memcpy(&f, bytes.data() + 4 * k, 4); out[k] = f; }
    else if (dt == "int32") { std::int32_t v; std::memcpy(&v, bytes.data() + 4 * k, 4); out[k] = v; }
    else if (dt == "int64") { std::int64_t v; std::memcpy(&v, bytes.data() + 8 * k, 8); out[k] = static_cast<double>(v); }
    else if (dt == "uint8") out[k] = bytes[k];
    else throw std::invalid_argument("values of dtype " + dt + " where float32, float64, int32, int64 or uint8 are read");
  }
  return out;
}
std::vector<std::int32_t> ints_of(const cl::ArraySource& src) {
  const auto bytes = src.read();
  std::vector<std::int32_t> out(static_cast<std::size_t>(src.size()));
  const std::string dt = src.dtype();
  for (std::size_t k = 0; k < out.size(); ++k) {
    if (dt == "int32") std::memcpy(&out[k], bytes.data() + 4 * k, 4);
    else if (dt == "int64") { std::int64_t v; std::memcpy(&v, bytes.data() + 8 * k, 8); out[k] = static_cast<std::int32_t>(v); }
    else throw std::invalid_argument("indices of dtype " + dt + " where int32 or int64 are read");
  }
  return out;
}

namespace {

std::string id_of(const Json& arguments, const std::string& role) {
  const Json made = arguments.value("made", Json::object());
  if (!made.contains(role) || !made[role].is_string()) throw std::invalid_argument("the made object '" + role + "' has no id (propose the operation first)");
  return made[role].get<std::string>();
}
Json parsed(const Json& j) { return j.is_string() ? Json::parse(j.get<std::string>(), nullptr, false) : j; }

// THE SOLVE'S OPTIONS, named as eigensolve.yaml states them, with its defaults
pipelines::SolveMethod method_of(const Json& a) {
  pipelines::SolveMethod sm;
  const std::string shift = a.value("shift", std::string("absolute"));
  if (shift != "absolute" && shift != "relative") throw std::invalid_argument("eigensolve: shift is absolute or relative, not " + shift);
  sm.solve.shift = shift == "absolute" ? geometry::HodgeShift::Absolute : geometry::HodgeShift::RelativeLadder;
  if (a.contains("sigma") && a["sigma"].is_number()) sm.solve.sigma = a["sigma"].get<double>();
  if (a.contains("slice") && !a["slice"].is_null()) sm.solve.slice = a["slice"].get<int>();
  sm.solve.normalize = a.value("normalize", false);
  if (a.contains("star1_floor") && a["star1_floor"].is_number() && a["star1_floor"].get<double>() > 0) sm.star1_floor = a["star1_floor"].get<double>();
  const Json dense = a.value("dense_limit", Json(3000));
  if (!dense.is_number_integer() || dense.get<int>() < 0) throw std::invalid_argument("eigensolve: dense_limit is a whole number of vertices and faces (0: never the dense solve)");
  sm.solve.denseLimit = dense.get<int>();
  sm.mollify = a.value("mollify", 1e-6);
  sm.flip_eps = a.value("flip_eps", 1e-6);
  if (sm.mollify < 0 || sm.flip_eps < 0) throw std::invalid_argument("eigensolve: mollify and flip_eps are >= 0");
  return sm;
}

// the Meyer half-width (octaves) the caller states; absent (or null): none, and the bank refuses (no default)
std::optional<double> half_width_of(const Json& a) {
  if (!a.contains("half_width") || a["half_width"].is_null()) return std::nullopt;
  if (!a["half_width"].is_number()) throw std::invalid_argument("filterbank_design: half_width is a number of octaves");
  return a["half_width"].get<double>();
}
grid::GridMode mode_of(const Json& a) {
  grid::GridMode m;
  m.kind = a.value("mode", std::string("dyadic"));
  m.ratio = a.value("ratio", 2);
  m.grid_cell_vertices = a.value("grid_cell_vertices", std::int64_t{0});
  m.grid_cell_samples = a.value("grid_cell_samples", std::int64_t{0});
  grid::check(m);
  return m;
}
std::vector<std::int64_t> members_of(const Json& a, std::int64_t size) {
  std::vector<std::int64_t> m;
  if (a.contains("members") && a["members"].is_array()) for (const auto& x : a["members"]) m.push_back(x.get<std::int64_t>());
  else for (std::int64_t k = 0; k < size; ++k) m.push_back(k);
  for (const auto k : m) if (k < 0 || k >= size) throw std::invalid_argument("filterbank_design: no filter " + std::to_string(k) + " (" + std::to_string(size) + " filters)");
  return m;
}

}  // namespace

std::vector<std::string> make_names() {
  std::vector<std::string> names{"eigensolve", "filterbank_design", "exterior_calculus", "parametric", "slice", "register_affine", "carry_by_transition", "repair_white_pial", "repair_shells",
                                 "check_shells", "thickness", "interpolate_sensors", "fit_sphere", "homology", "run_stored_composition"};
  for (auto* part : {&lattice_make_names, &views_make_names, &product_make_names, &runtime_make_names, &volume_make_names, &surface_fit_make_names}) {
    const auto more = (*part)();
    names.insert(names.end(), more.begin(), more.end());
  }
  return names;
}

std::vector<std::string> roles(const std::string& operation, const Json& arguments, const Find& find) {
  if (is_lattice_make(operation)) return lattice_roles(operation, arguments);
  if (is_view_make(operation)) return view_roles(operation, arguments);
  if (is_product_make(operation)) return product_roles(operation, arguments);
  if (is_runtime_make(operation)) return runtime_roles(operation, arguments);
  if (is_volume_make(operation)) return volume_roles(operation, arguments);
  if (is_surface_fit_make(operation)) return surface_fit_roles(operation, arguments);
  if (operation == "filterbank_design") {
    std::vector<std::int64_t> members;
    if (arguments.contains("members") && arguments["members"].is_array()) members = members_of(arguments, std::numeric_limits<std::int64_t>::max());
    else if (find && arguments.contains("manifold") && arguments["manifold"].is_string()) {   // every member: the bank's size, from the manifold's attributes
      try {
        const auto m = std::dynamic_pointer_cast<cl::Manifold>(find(arguments["manifold"].get<std::string>()));
        if (m) members = members_of(arguments, filterbank_of(m, mode_of(arguments), half_width_of(arguments)).size());
      } catch (const std::exception&) {}   // refused when applied, with the reason
    }
    std::vector<std::string> r;
    if (arguments.value("lines", Json::array()).size() > 1) r.push_back("on");   // a product's spectral points: the product of the lines
    for (const auto k : members) r.push_back("filter_" + std::to_string(k));
    return r;
  }
  if (operation == "parametric") return {"surface"};
  if (operation == "slice") return {"first_line", "second_line", "manifold", "operator"};
  if (operation == "repair_white_pial") return {"white", "pial", "record", "white_crossing_before", "pial_crossing_before", "white_outside_before", "pial_inside_before",
                                                "white_crossing_after", "pial_crossing_after", "white_outside_after", "pial_inside_after",
                                                "white_pial_crossing_before", "white_pial_crossing_after", "untangle_rounds", "smoothing_time", "smoothed_vertices", "fold_time", "fold_vertices",
                                                "offset", "steps", "held", "reached", "mean_moved", "largest_moved"};
  if (operation == "repair_shells" || operation == "check_shells") {   // one a shell (the shells' count from the argument), then the record and its fields
    const std::size_t n = arguments.contains("shells") && arguments["shells"].is_array() ? arguments["shells"].size() : 0;
    if (n < 2) return {};   // refused when applied, with the reason
    std::vector<std::string> r;
    if (operation == "repair_shells") {
      for (std::size_t i = 0; i < n; ++i) r.push_back("shell_" + std::to_string(i));
      for (const char* f : {"record", "passes", "settled"}) r.push_back(f);
      for (const char* when : {"before", "after"})
        for (const char* f : {"self_crossing", "crossing", "nesting_violations", "within_gap", "least_gap"}) r.push_back(std::string(f) + "_" + when);
      return r;
    }
    r.push_back("record");
    for (std::size_t i = 0; i < n; ++i)
      for (const char* f : {"closed", "b0", "b1", "b2", "self_crossing", "boundary_edges", "nonmanifold_edges"}) r.push_back("shell_" + std::to_string(i) + "_" + f);
    for (std::size_t k = 0; k + 1 < n; ++k)
      for (const char* f : {"crossing", "inner_not_inside", "outer_not_outside", "within_gap", "vertex_gap", "least_gap"}) r.push_back("pair_" + std::to_string(k) + "_" + f);
    return r;
  }
  if (operation == "thickness") return {"thickness"};
  if (operation == "interpolate_sensors") return {"interpolation"};
  if (operation == "fit_sphere") return {};   // the sphere is the answer (the note): nothing is made
  if (operation == "homology") return arguments.contains("field") ? std::vector<std::string>{"record", "b0", "b1", "b2"} : std::vector<std::string>{};   // a manifold's numbers are its rows: nothing is made
  if (operation == "run_stored_composition") {   // one role a held output of the definition, named by `outputs` (default held_0, held_1: as many as `count`)
    std::vector<std::string> r;
    if (arguments.contains("outputs") && arguments["outputs"].is_array()) for (const auto& o : arguments["outputs"]) r.push_back(o.get<std::string>());
    else for (int k = 0; k < arguments.value("count", 0); ++k) r.push_back("held_" + std::to_string(k));
    return r;
  }
  if (operation == "register_affine") return {"transition", "record", "loss", "start_pitch", "start_rise", "cut_fraction"};
  if (operation == "carry_by_transition") return carry_by_transition_roles(arguments);
  if (operation == "exterior_calculus") return {"triangulation", "d0", "d1", "hodge0", "hodge1", "hodge2", "hodge1Inverse", "laplacian", "bending"};
  if (operation == "eigensolve") {
    std::vector<std::string> r{"line", "eigenvalues", "kinds"};
    if (!arguments.contains("intrinsic") || arguments["intrinsic"].is_null()) r.push_back("triangulation");
    r.push_back("eigenvectors");
    return r;
  }
  return {};
}

Made eigensolve(const std::shared_ptr<cl::Manifold>& surface, const std::shared_ptr<cl::Manifold>& intrinsic, const Json& a) {
  if (!surface || surface->kind() != std::optional<std::string>("surface")) throw std::invalid_argument("eigensolve: `surface` is a surface manifold");
  const int modes = a.value("modes", 3000);
  if (modes < 2) throw std::invalid_argument("eigensolve: modes must be at least 2");
  const std::string precision = a.value("precision", std::string("float32"));
  if (precision != "float32" && precision != "float64") throw std::invalid_argument("eigensolve: precision is float32 or float64, not " + precision);
  pipelines::SolveMethod method = method_of(a);
  const Json made_as = intrinsic ? intrinsic->derivation() : Json();
  if (intrinsic && made_as.is_object() && made_as.value("operation", std::string()) == "L-M05") {
    // the triangulation's own construction options, as its store says it was made (the intrinsic Delaunay triangulation, L-M05, of this surface)
    const Json of = made_as["inputs"].value("surface", Json::array());
    if (!of.is_array() || std::find(of.begin(), of.end(), Json(surface->id())) == of.end())
      throw std::invalid_argument("eigensolve: " + intrinsic->name() + " is not the intrinsic triangulation of " + surface->name());
    const Json& p = made_as["parameters"];
    if (!p.contains("mollify") || !p.contains("flip_eps")) throw std::invalid_argument("eigensolve: " + intrinsic->name() + " was made with no stated mollify and flip_eps");
    method.mollify = p["mollify"].get<double>();
    method.flip_eps = p["flip_eps"].get<double>();
  } else if (intrinsic) {   // made by the runner: its construction options in its record
    const Json pj = parsed(intrinsic->row().value("producer_json", Json()));
    if (!pj.is_object() || !pj.contains("delaunay") || !pj["delaunay"].contains("mollify") || !pj["delaunay"].contains("flip_eps"))
      throw std::invalid_argument("eigensolve: " + intrinsic->name() + " records no construction options (made by `run intrinsic`)");
    if (pj.value("intrinsic_of", std::string()) != surface->name())
      throw std::invalid_argument("eigensolve: " + intrinsic->name() + " is not the intrinsic triangulation of " + surface->name());
    method.mollify = pj["delaunay"]["mollify"].get<double>();
    method.flip_eps = pj["delaunay"]["flip_eps"].get<double>();
  }
  const auto positions = surface->array("positions");
  const std::vector<double> P = doubles_of(*positions);
  const std::vector<std::int32_t> F = ints_of(*surface->array("faces"));
  const std::int64_t V = static_cast<std::int64_t>(P.size() / 3);
  const int pieces = pipelines::connected_pieces(F, V);
  if (pieces != 1)
    throw std::invalid_argument("eigensolve: " + surface->name() + " is " + std::to_string(pieces) + " pieces: the Hodge-Dirac eigensolve takes a surface of one closed piece (glue a cortex's two hemispheres first)");

  pipelines::HodgeDirac h = pipelines::solve_hodge_dirac(P, F, modes, method);

  const std::int64_t K = h.n_modes(), nE = static_cast<std::int64_t>(h.lengths.size()), nF = static_cast<std::int64_t>(h.faces.size() / 3), N = V + nE + nF;
  if (intrinsic && (ints_of(*intrinsic->array("faces")) != h.faces || intrinsic->cells(1).value_or(nE) != nE))
    throw std::invalid_argument("eigensolve: " + intrinsic->name() + " is not the intrinsic triangulation the construction makes from " + surface->name() + " with its recorded options");
  const bool primary = surface->row().value("is_primary", Json(0)) == Json(1);
  const std::string stem = primary ? "hodgeDirac" : "hodgeDirac__" + surface->name();
  const Json cs = surface->property("coordinate_system");
  const std::string unit = cs.is_object() && cs.contains("unit") && cs["unit"].is_string() ? cs["unit"].get<std::string>() : std::string();

  Made made;
  // the eigenvalue line states its own coordinate system (the pipeline's: `eigenvalue:<stem>`), mu = sqrt(lambda), no length unit: a made line that states none is refused when stored (#400)
  auto line = cl::Manifold::points(cl::memory_source(h.mu, {K}), stem, Json{{"name", "eigenvalue:" + stem}}, id_of(a, "line"));
  made.push_back(line);
  std::vector<double> lambda(h.mu.size());
  for (std::size_t i = 0; i < lambda.size(); ++i) lambda[i] = h.mu[i] * h.mu[i];
  made.push_back(cl::Field::made(line, cl::memory_source(std::move(lambda), {K}), stem + "_eigenvalues", "scalar", unit.empty() ? std::string() : "1/" + unit + "^2",
                                 id_of(a, "eigenvalues")));
  std::vector<std::int32_t> kinds(h.kind.begin(), h.kind.end());
  made.push_back(cl::Field::labelling(line, cl::memory_source(std::move(kinds), {K}), {"exact", "harmonic", "coexact"}, 0, stem + "_kinds", id_of(a, "kinds")));
  std::shared_ptr<cl::Manifold> to = intrinsic;
  if (!to) {   // the triangulation: the surface's positions (the same array), the solve's own faces
    to = cl::Manifold::surface(positions, cl::memory_source(h.faces, {nF, 3}), surface->name() + "_intrinsic", nullptr, Json(),
                               cs.is_object() && cs.contains("name") ? cs : Json(), id_of(a, "triangulation"), cl::memory_source(h.edges, {nE, 2}), Json(), true);
    made.push_back(to);
  }
  // each mode's mixed form, rows 0-forms [0, V) · 1-forms [V, V+E) · 2-forms [V+E, N), one column a mode (row-major [N x K], as the solve gives each part)
  std::shared_ptr<const cl::ArraySource> values;
  if (precision == "float64") {
    std::vector<double> stacked;
    stacked.reserve(static_cast<std::size_t>(N * K));
    for (std::vector<double>* part : {&h.eigenvectors, &h.forms1, &h.forms2}) { stacked.insert(stacked.end(), part->begin(), part->end()); std::vector<double>().swap(*part); }
    values = cl::memory_source(std::move(stacked), {N, K});
  } else {
    std::vector<float> stacked;
    stacked.reserve(static_cast<std::size_t>(N * K));
    for (std::vector<double>* part : {&h.eigenvectors, &h.forms1, &h.forms2}) { for (const double x : *part) stacked.push_back(static_cast<float>(x)); std::vector<double>().swap(*part); }
    values = cl::memory_source(std::move(stacked), {N, K});
  }
  // the solved spectrum's ends (lambda = mu^2, as the pipeline's eigensolve records them): the made modes' basis and gain coverage read the largest from here (#402)
  const auto ends = std::minmax_element(h.mu.begin(), h.mu.end(), [](double x, double y) { return std::abs(x) < std::abs(y); });
  const Json producer = h.mu.empty() ? Json() : Json{{"eigenvalue_range", Json{{"smallest", *ends.first * *ends.first}, {"largest", *ends.second * *ends.second}}}};
  made.push_back(cl::Operator::made(line, to, std::move(values), stem + "_eigenvectors", "0", "0+1+2", "scalar", id_of(a, "eigenvectors"), producer));
  return made;
}

Made filterbank_design(const std::shared_ptr<cl::Manifold>& manifold, const std::vector<std::shared_ptr<cl::Instance>>& lines, const Json& a) {
  if (!manifold) throw std::invalid_argument("filterbank_design: `manifold` is a manifold");
  const Filterbank bank = filterbank_of(manifold, mode_of(a), half_width_of(a));
  if (lines.size() != bank.domains.size())
    throw std::invalid_argument("filterbank_design: `lines` names one spectral line a factor of the bank (" + std::to_string(bank.domains.size()) + "), not " + std::to_string(lines.size()));
  // each factor's spectral points: an eigenvalue factor's eigenvalues (lambda, a field on its line), a frequency factor's line (closed form)
  std::vector<Eigen::VectorXd> coordinates;
  std::vector<std::shared_ptr<cl::Manifold>> on;
  for (std::size_t i = 0; i < lines.size(); ++i) {
    const FilterDomain& d = bank.domains[i];
    if (d.coordinate == "eigenvalue") {
      const auto f = std::dynamic_pointer_cast<cl::Field>(lines[i]);
      if (!f) throw std::invalid_argument("filterbank_design: factor " + std::to_string(i) + " is an eigenvalue domain: name its eigenvalues field (lambda on its eigenvalue line)");
      const auto v = doubles_of(*f->array("values"));
      coordinates.push_back(Eigen::Map<const Eigen::VectorXd>(v.data(), static_cast<Eigen::Index>(v.size())));
      on.push_back(std::get<std::shared_ptr<cl::Manifold>>(f->relation("manifold")));
    } else {
      const auto l = std::dynamic_pointer_cast<cl::Manifold>(lines[i]);
      if (!l || l->kind() != std::optional<std::string>("line"))
        throw std::invalid_argument("filterbank_design: factor " + std::to_string(i) + " is a frequency domain: name its frequency line (a line manifold, its points in Hz)");
      const std::int64_t n = l->property("n_vertices").get<std::int64_t>();
      const double origin = l->property("origin").is_number() ? l->property("origin").get<double>() : 0, spacing = l->property("spacing").get<double>();
      coordinates.push_back(Eigen::VectorXd::LinSpaced(static_cast<Eigen::Index>(n), origin, origin + spacing * static_cast<double>(n - 1)));
      on.push_back(l);
    }
  }
  const std::vector<std::int64_t> members = members_of(a, bank.size());
  const Eigen::MatrixXd G = filterbank_gains(bank, coordinates, members);   // [points x members], the first factor fastest
  Made made;
  std::shared_ptr<cl::Manifold> points = on.front();
  if (on.size() > 1) {   // the product of the spectral lines: a stored one when it is stored, else made under the operation's id
    points = cl::product(on);
    if (!points->stored()) {   // a runtime product: the same object under the id the proposal gave it (its description, made again)
      Json d = cl::Subject::describe(*points);
      d["id"] = d["row"]["id"] = id_of(a, "on");
      points = std::dynamic_pointer_cast<cl::Manifold>(cl::Subject::made_from(d, {}, [&](const std::string& id) -> std::shared_ptr<cl::Instance> {
        for (const auto& f : on) if (f->id() == id) return f;
        return nullptr;
      }));
      made.push_back(points);
    }
  }
  const auto n = G.rows();
  std::vector<std::int64_t> diagonal(static_cast<std::size_t>(n)), pointer(static_cast<std::size_t>(n + 1));
  for (Eigen::Index k = 0; k < n; ++k) { diagonal[static_cast<std::size_t>(k)] = k; pointer[static_cast<std::size_t>(k)] = k; }
  pointer.back() = n;
  for (std::size_t j = 0; j < members.size(); ++j) {
    std::vector<double> gains(G.col(static_cast<Eigen::Index>(j)).data(), G.col(static_cast<Eigen::Index>(j)).data() + n);
    made.push_back(cl::Operator::csr(points, points, cl::memory_source(std::move(gains), {n}), cl::memory_source(diagonal, {n}), cl::memory_source(pointer, {n + 1}),
                                     manifold->name() + " filter " + std::to_string(members[j]), "0", "0", "scalar", id_of(a, "filter_" + std::to_string(members[j]))));
  }
  return made;
}

Made exterior_calculus(const std::shared_ptr<cl::Manifold>& surface, const Json& a) {
  if (!surface || surface->kind() != std::optional<std::string>("surface")) throw std::invalid_argument("exterior_calculus: `surface` is a surface manifold");
  const std::string mesh = a.value("mesh", std::string("intrinsic"));
  if (mesh != "intrinsic" && mesh != "embedded") throw std::invalid_argument("exterior_calculus: mesh is intrinsic or embedded, not " + mesh);
  geometry::IntrinsicOptions options;
  options.intrinsic = mesh == "intrinsic";
  options.mollify = a.value("mollify", 1e-6);
  options.flipEps = a.value("flip_eps", 1e-6);
  const auto positions = surface->array("positions");
  const std::vector<double> P = doubles_of(*positions);
  const std::vector<std::int32_t> F = ints_of(*surface->array("faces"));
  const int V = static_cast<int>(P.size() / 3), nF = static_cast<int>(F.size() / 3);
  const geometry::SurfaceArrays arrays = geometry::surfaceArrays(P.data(), V, F.data(), nF, options);
  const geometry::DECOperators dec = geometry::assembleDECOperators(arrays);

  // the operator mesh as the DEC numbers it: edge e is halfedge 2e (tail -> tip, d0's orientation); face f's corners from its first halfedge
  const auto nE = static_cast<std::int64_t>(dec.d0.rows());
  std::vector<std::int32_t> edges(static_cast<std::size_t>(2 * nE)), faces(static_cast<std::size_t>(3 * nF));
  if (options.intrinsic) {
    const auto& t = arrays.triangulation;
    for (std::int64_t e = 0; e < nE; ++e) {
      edges[static_cast<std::size_t>(2 * e)] = static_cast<std::int32_t>(t.halfedgeVertex[static_cast<std::size_t>(2 * e)]);
      edges[static_cast<std::size_t>(2 * e + 1)] = static_cast<std::int32_t>(t.halfedgeVertex[static_cast<std::size_t>(2 * e + 1)]);
    }
    for (int f = 0; f < nF; ++f) {
      auto h = t.faceHalfedge[static_cast<std::size_t>(f)];
      for (int k = 0; k < 3; ++k, h = t.halfedgeNext[static_cast<std::size_t>(h)]) faces[static_cast<std::size_t>(3 * f + k)] = static_cast<std::int32_t>(t.halfedgeVertex[static_cast<std::size_t>(h)]);
    }
  } else {   // the input itself: d0's rows give each edge's ends (-1 at the tail, +1 at the tip)
    faces = F;
    const Eigen::SparseMatrix<double, Eigen::RowMajor> d0 = dec.d0;
    for (std::int64_t e = 0; e < nE; ++e)
      for (Eigen::SparseMatrix<double, Eigen::RowMajor>::InnerIterator it(d0, static_cast<Eigen::Index>(e)); it; ++it)
        edges[static_cast<std::size_t>(2 * e + (it.value() > 0 ? 1 : 0))] = static_cast<std::int32_t>(it.col());
  }
  const Json cs = surface->property("coordinate_system");
  Made made;
  auto triangulation = cl::Manifold::surface(positions, cl::memory_source(std::move(faces), {nF, 3}), surface->name() + (options.intrinsic ? "_intrinsic" : "_mesh"), nullptr,
                                             Json(), cs.is_object() && cs.contains("name") ? cs : Json(), id_of(a, "triangulation"),
                                             cl::memory_source(std::move(edges), {nE, 2}), Json(), options.intrinsic);
  made.push_back(triangulation);
  auto sparse = [&](const Eigen::SparseMatrix<double>& m, const std::string& role, const char* from_cell, const char* to_cell) {
    Eigen::SparseMatrix<double, Eigen::RowMajor> r = m;   // [to cells x from cells], CSR
    r.makeCompressed();
    const auto nnz = static_cast<std::int64_t>(r.nonZeros());
    std::vector<double> data(r.valuePtr(), r.valuePtr() + nnz);
    std::vector<std::int64_t> indices(r.innerIndexPtr(), r.innerIndexPtr() + nnz), pointer(r.outerIndexPtr(), r.outerIndexPtr() + r.rows() + 1);
    made.push_back(cl::Operator::csr(triangulation, triangulation, cl::memory_source(std::move(data), {nnz}), cl::memory_source(std::move(indices), {nnz}),
                                     cl::memory_source(std::move(pointer), {static_cast<std::int64_t>(r.rows()) + 1}), surface->name() + "_" + role, from_cell, to_cell,
                                     "scalar", id_of(a, role)));
  };
  sparse(dec.d0, "d0", "0", "1");
  sparse(dec.d1, "d1", "1", "2");
  sparse(dec.hodge0, "hodge0", "0", "0");
  sparse(dec.hodge1, "hodge1", "1", "1");
  sparse(dec.hodge2, "hodge2", "2", "2");
  sparse(dec.hodge1Inverse, "hodge1Inverse", "1", "1");
  // the cotangent Laplacian (the stiffness L = d0^T hodge1 d0, positive semidefinite) and the bending operator B = L hodge0^-1 L (the thin-plate / biharmonic form: x^T B x is
  // the squared norm of the mass-normalised Laplacian of x), both of vertices to vertices, composed from the operators above (the same operator mesh, the same options)
  const Eigen::SparseMatrix<double> stiffness = dec.d0.transpose() * dec.hodge1 * dec.d0;
  Eigen::VectorXd mass_inverse(dec.hodge0.rows());
  for (Eigen::Index v = 0; v < dec.hodge0.rows(); ++v) {
    const double m = dec.hodge0.coeff(v, v);
    if (!(m > 0)) throw std::invalid_argument("exterior_calculus: the bending operator needs every vertex's dual area above 0; vertex " + std::to_string(v) + " has " + std::to_string(m));
    mass_inverse[v] = 1.0 / m;
  }
  const Eigen::SparseMatrix<double> bending = stiffness * mass_inverse.asDiagonal() * stiffness;
  sparse(stiffness, "laplacian", "0", "0");
  sparse(bending, "bending", "0", "0");
  return made;
}

namespace {
const char* kParametric = "parametric: ";

// a number of a domain's parameters, a whole number or a finite number, by name in an object
double number_in(const Json& j, const std::string& what) {
  if (!j.is_number()) throw std::invalid_argument(kParametric + what + " is a number, not " + j.dump());
  const double x = j.get<double>();
  if (!std::isfinite(x)) throw std::invalid_argument(kParametric + what + " is a finite number");
  return x;
}
std::int64_t whole_in(const Json& j, const std::string& what) {
  const double x = number_in(j, what);
  if (x != std::floor(x) || std::abs(x) > 1e9) throw std::invalid_argument(kParametric + what + " is a whole number, not " + j.dump());
  return static_cast<std::int64_t>(x);
}
// a pair [a, b] of numbers, or the default
std::array<double, 2> pair_in(const Json& domain, const char* key, std::array<double, 2> fallback) {
  if (!domain.contains(key)) return fallback;
  const Json& j = domain[key];
  if (!j.is_array() || j.size() != 2) throw std::invalid_argument(std::string(kParametric) + "the lattice's `" + key + "` is two numbers [u, v], not " + j.dump());
  return {number_in(j[0], std::string("the lattice's ") + key), number_in(j[1], std::string("the lattice's ") + key)};
}

struct Domain {
  std::string kind;          // "lattice" | "icosahedral"
  std::string row;           // the operations library's row of its cells
  Json stated;               // its parameters with their defaults stated
};

Domain domain_of(const Json& a) {
  if (!a.contains("domain") || !a["domain"].is_object() || a["domain"].size() != 1)
    throw std::invalid_argument(std::string(kParametric) + "`domain` is {\"lattice\": {...}} or {\"icosahedral\": {...}}: the cells the positions are given to");
  const std::string kind = a["domain"].begin().key();
  const Json& d = a["domain"].begin().value();
  if (!d.is_object()) throw std::invalid_argument(std::string(kParametric) + "the domain '" + kind + "' takes its parameters as an object");
  if (kind == "lattice") {
    if (!d.contains("vertices") || !d["vertices"].is_array() || d["vertices"].size() != 2)
      throw std::invalid_argument(std::string(kParametric) + "the lattice's `vertices` is [vertices along u, vertices along v]");
    const std::int64_t nu = whole_in(d["vertices"][0], "the lattice's vertices along u"), nv = whole_in(d["vertices"][1], "the lattice's vertices along v");
    const auto origin = pair_in(d, "origin", {0.0, 0.0}), spacing = pair_in(d, "spacing", {1.0, 1.0});
    Json stated{{"vertices", Json::array({nu, nv})}, {"origin", Json::array({origin[0], origin[1]})}, {"spacing", Json::array({spacing[0], spacing[1]})}};
    if (d.contains("periodic")) {   // stated only when asked, so a lattice made without it keeps its id: [u, v] true glues that axis's last row to its first (the axis keeps `vertices` distinct vertices; the period is vertices * spacing)
      const Json& p = d["periodic"];
      if (!p.is_array() || p.size() != 2 || !p[0].is_boolean() || !p[1].is_boolean())
        throw std::invalid_argument(std::string(kParametric) + "the lattice's `periodic` is two booleans [along u, along v], not " + p.dump());
      if (p[0].get<bool>() || p[1].get<bool>()) stated["periodic"] = p;
    }
    return {kind, "L-M26", stated};
  }
  if (kind == "icosahedral") {
    if (!d.contains("subdivisions")) throw std::invalid_argument(std::string(kParametric) + "the icosahedral domain's `subdivisions` is required");
    return {kind, "L-M27", Json{{"subdivisions", whole_in(d["subdivisions"], "the icosahedral domain's subdivisions")}}};
  }
  throw std::invalid_argument(std::string(kParametric) + "`domain` is lattice or icosahedral, not '" + kind + "'");
}

std::vector<std::string> formulas_of(const Json& a) {
  if (!a.contains("positions") || !a["positions"].is_array() || a["positions"].size() != 3)
    throw std::invalid_argument(std::string(kParametric) + "`positions` is three formulas, one each of x, y and z of the coordinate system" +
                                (a.contains("positions") && a["positions"].is_array() ? " (" + std::to_string(a["positions"].size()) + " given)" : std::string()));
  std::vector<std::string> out;
  for (const auto& f : a["positions"]) {
    if (!f.is_string()) throw std::invalid_argument(std::string(kParametric) + "a position formula is text, not " + f.dump());
    out.push_back(f.get<std::string>());
  }
  return out;
}

Json coordinate_system_of(const Json& a) {
  if (!a.contains("coordinate_system") || a["coordinate_system"].is_null()) return Json();
  if (a["coordinate_system"].is_string()) return Json{{"name", a["coordinate_system"]}};
  return a["coordinate_system"];
}
}  // namespace

namespace {
// THE ROUND SPHERE the positions lie on, {radius, centre}, or null: every vertex at one distance from their mean (within 1e-9 of it) and every face wound
// outward from it (no fold). Read once, here, from the positions the make has just computed.
Json round_sphere(const std::vector<double>& positions, const std::vector<std::int32_t>& faces) {
  const std::size_t n = positions.size() / 3;
  if (n < 4) return Json();
  std::array<double, 3> centre{0, 0, 0};
  for (std::size_t v = 0; v < n; ++v)
    for (int c = 0; c < 3; ++c) centre[c] += positions[3 * v + c] / static_cast<double>(n);
  const auto distance = [&](std::size_t v) {
    double s = 0;
    for (int c = 0; c < 3; ++c) s += (positions[3 * v + c] - centre[c]) * (positions[3 * v + c] - centre[c]);
    return std::sqrt(s);
  };
  const double radius = distance(0);
  if (!(radius > 0)) return Json();
  for (std::size_t v = 1; v < n; ++v)
    if (std::abs(distance(v) - radius) > 1e-9 * radius) return Json();
  for (std::size_t f = 0; f + 2 < faces.size(); f += 3) {
    const double* a = &positions[3 * static_cast<std::size_t>(faces[f])];
    const double* b = &positions[3 * static_cast<std::size_t>(faces[f + 1])];
    const double* c = &positions[3 * static_cast<std::size_t>(faces[f + 2])];
    const double u[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, w[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
    const double normal[3] = {u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]};
    double outward = 0;
    for (int k = 0; k < 3; ++k) outward += normal[k] * ((a[k] + b[k] + c[k]) / 3.0 - centre[k]);
    if (!(outward > 0)) return Json();
  }
  return Json{{"radius", radius}, {"centre", Json::array({centre[0], centre[1], centre[2]})}};
}
}  // namespace

Json parametric_parameters(const Json& a) {
  const Domain d = domain_of(a);
  Json formulas = Json::array();
  for (const auto& text : formulas_of(a)) {
    try {
      formulas.push_back(nxr::operators::Expression::parse(text).canonical());   // equal formulas written differently (spaces) make the same manifold
    } catch (const std::invalid_argument& e) {
      throw std::invalid_argument(std::string(kParametric) + "the formula '" + text + "': " + e.what());
    }
  }
  return Json{{"domain", Json{{d.kind, d.stated}}}, {"positions", formulas}, {"coordinate_system", coordinate_system_of(a)}};
}

std::string parametric_id(const Json& a) {
  const Domain d = domain_of(a);
  return io::made_id(io::derivation_id(d.row, {}, parametric_parameters(a), "parametric 1"), "surface");
}

Made parametric(const Json& a) {
  const Domain d = domain_of(a);
  const Json parameters = parametric_parameters(a);
  geometry::domain::TriangulatedDomain cells;
  if (d.kind == "lattice") {
    const Json& s = d.stated;
    cells = geometry::domain::triangulated_lattice(s["vertices"][0].get<std::int64_t>(), s["vertices"][1].get<std::int64_t>(), s["origin"][0].get<double>(), s["origin"][1].get<double>(),
                                                   s["spacing"][0].get<double>(), s["spacing"][1].get<double>(),
                                                   s.contains("periodic") && s["periodic"][0].get<bool>(), s.contains("periodic") && s["periodic"][1].get<bool>());
  } else {
    const auto k = d.stated["subdivisions"].get<std::int64_t>();
    if (k < 0 || k > geometry::domain::kMaxIcosahedralSubdivisions)
      throw std::invalid_argument(std::string(kParametric) + "the icosahedral domain's subdivisions is a whole number from 0 to " + std::to_string(geometry::domain::kMaxIcosahedralSubdivisions));
    cells = geometry::domain::icosahedral_subdivision(static_cast<int>(k));
  }
  // the positions: each formula over the domain's coordinates, evaluated once, here, over every vertex (columns of the domain's points)
  const std::size_t n = static_cast<std::size_t>(cells.n_points()), dims = cells.coordinates.size();
  std::vector<std::vector<double>> columns(dims, std::vector<double>(n));
  for (std::size_t v = 0; v < n; ++v)
    for (std::size_t c = 0; c < dims; ++c) columns[c][v] = cells.points[v * dims + c];
  Json offered = Json::array();
  for (const auto& name : cells.coordinates) offered.push_back(name);
  std::vector<double> positions(3 * n);
  std::vector<double> values(n);
  const auto texts = formulas_of(a);
  for (std::size_t axis = 0; axis < 3; ++axis) {
    const auto e = nxr::operators::Expression::parse(texts[axis]);
    std::vector<const double*> read;
    for (const auto& variable : e.variables()) {
      const auto at = std::find(cells.coordinates.begin(), cells.coordinates.end(), variable);
      if (at == cells.coordinates.end())
        throw std::invalid_argument(std::string(kParametric) + "the formula '" + texts[axis] + "' reads '" + variable + "', which the " + d.kind + " domain does not offer (it offers " + offered.dump() + ")");
      read.push_back(columns[static_cast<std::size_t>(at - cells.coordinates.begin())].data());
    }
    e.evaluate(read, n, values.data());
    for (std::size_t v = 0; v < n; ++v) {
      if (!std::isfinite(values[v]))
        throw std::invalid_argument(std::string(kParametric) + "the formula '" + texts[axis] + "' is not finite at vertex " + std::to_string(v) + " (" + std::to_string(values[v]) + ")");
      positions[3 * v + axis] = values[v];
    }
  }
  const std::string name = a.contains("name") && a["name"].is_string() && !a["name"].get<std::string>().empty() ? a["name"].get<std::string>() : d.kind;
  const std::int64_t V = cells.n_points(), F = cells.n_faces();
  const Json sphere = d.kind == "icosahedral" ? round_sphere(positions, cells.faces) : Json();   // what makes its basis spherical harmonics
  Made made;
  made.push_back(cl::Manifold::surface(cl::memory_source(std::move(positions), {V, 3}), cl::memory_source(std::move(cells.faces), {F, 3}), name, nullptr, Json(), parameters["coordinate_system"],
                                       id_of(a, "surface"), nullptr, sphere));
  keep_homology(std::static_pointer_cast<cl::Manifold>(made.back()));
  return made;
}

namespace {
const char* kSlice = "slice: ";

// the axis and the voxel of a slice's arguments, checked in text only (the volume refuses an axis it lacks and an index outside it)
std::pair<std::string, std::int64_t> slice_of_arguments(const Json& a) {
  if (!a.contains("axis") || !a["axis"].is_string()) throw std::invalid_argument(std::string(kSlice) + "`axis` is the name of one of the volume's axes");
  if (!a.contains("index") || !a["index"].is_number_integer()) throw std::invalid_argument(std::string(kSlice) + "`index` is a whole number of voxels along the axis");
  return {a["axis"].get<std::string>(), a["index"].get<std::int64_t>()};
}
// the parameters that make the operator: the volume, the axis and the index (the operator's id is the derivation's, made_id(derivation_id(L-M14, ...)))
Json slice_parameters(const std::shared_ptr<cl::Manifold>& volume, const std::string& axis, std::int64_t index) {
  return Json{{"volume", volume->id()}, {"axis", axis}, {"index", index}};
}
std::string slice_operator_id(const std::shared_ptr<cl::Manifold>& volume, const std::string& axis, std::int64_t index) {
  return io::made_id(io::derivation_id("L-M14", {}, slice_parameters(volume, axis, index), "slice 1"), "operator");
}
std::shared_ptr<cl::Manifold> volume_of(const std::shared_ptr<cl::Manifold>& volume) {
  if (!volume || !cl::is_lattice_volume(*volume)) throw std::invalid_argument(std::string(kSlice) + "`volume` is a volume manifold");
  return volume;
}
}  // namespace

Json slice_ids(const std::shared_ptr<cl::Manifold>& volume, const Json& a) {
  volume_of(volume);
  const auto [axis, index] = slice_of_arguments(a);
  std::shared_ptr<cl::Manifold> plane;
  try {
    plane = cl::Manifold::slice(volume, axis, index);
  } catch (const io::Error& e) {
    throw std::invalid_argument(std::string(kSlice) + e.what());
  }
  const auto lines = plane->made_by()->of;
  return Json{{"first_line", lines[0]->id()}, {"second_line", lines[1]->id()}, {"manifold", plane->id()}, {"operator", slice_operator_id(volume, axis, index)}};
}

Made slice(const std::shared_ptr<cl::Manifold>& volume, const Json& a) {
  volume_of(volume);
  const auto [axis, index] = slice_of_arguments(a);
  std::shared_ptr<cl::Manifold> plane;
  try {
    plane = cl::Manifold::slice(volume, axis, index);
  } catch (const io::Error& e) {
    throw std::invalid_argument(std::string(kSlice) + e.what());
  }
  const Json of = plane->property("slice_of");
  const auto lines = plane->made_by()->of;
  auto restriction = cl::Operator::function("restriction", volume, plane, Json{{"axis", axis}, {"axis_position", of["axis_position"]}, {"index", index}}, {},
                                            plane->name() + " restriction", "0", "0", slice_operator_id(volume, axis, index));
  Made made;
  made.push_back(lines[0]);
  made.push_back(lines[1]);
  made.push_back(plane);
  made.push_back(restriction);
  return made;
}

// ── the makes of the cortical surface reconstruction's general operations: registration (L-M28), repair (L-M29) and thickness (L-ME18) ──
namespace {
std::string text_argument(const Json& a, const char* key, const std::string& operation) {
  if (!a.contains(key) || !a[key].is_string()) throw std::invalid_argument(operation + ": `" + key + "` is the id of an object");
  return a[key].get<std::string>();
}
double number_argument(const Json& a, const char* key, const std::string& operation, const std::optional<double>& fallback) {
  if (!a.contains(key) || a[key].is_null()) {
    if (!fallback) throw std::invalid_argument(operation + ": `" + key + "` is a number to state (it has no default)");
    return *fallback;
  }
  if (!a[key].is_number() || !std::isfinite(a[key].get<double>())) throw std::invalid_argument(operation + ": `" + key + "` is a finite number, not " + a[key].dump());
  return a[key].get<double>();
}
std::int64_t whole_argument(const Json& a, const char* key, const std::string& operation, std::int64_t fallback) {
  if (!a.contains(key) || a[key].is_null()) return fallback;
  if (!a[key].is_number_integer() || a[key].get<std::int64_t>() < 1) throw std::invalid_argument(operation + ": `" + key + "` is a whole number of at least 1, not " + a[key].dump());
  return a[key].get<std::int64_t>();
}
std::vector<double> numbers_argument(const Json& a, const char* key, const std::string& operation, const std::vector<double>& fallback) {
  if (!a.contains(key) || a[key].is_null()) return fallback;
  if (!a[key].is_array() || a[key].empty()) throw std::invalid_argument(operation + ": `" + key + "` is a list of numbers, not " + a[key].dump());
  std::vector<double> out;
  for (const auto& v : a[key]) {
    if (!v.is_number() || !std::isfinite(v.get<double>())) throw std::invalid_argument(operation + ": `" + key + "` holds only finite numbers, not " + v.dump());
    out.push_back(v.get<double>());
  }
  return out;
}
// the ids a derivation gives its roles: made_id(derivation_id(the library row, the inputs, the parameters, the version), role)
Json derived_ids(const std::string& library, const io::Inputs& inputs, const Json& parameters, const std::string& version, const std::string& operation,
                 const Json& arguments = Json::object()) {
  const std::string derivation = io::derivation_id(library, inputs, parameters, version);
  Json made = Json::object();
  for (const auto& role : roles(operation, arguments)) made[role] = io::made_id(derivation, role);
  return made;
}

}  // namespace

// ONE RECORD: a manifold of one point holds the numbers a make reports, each a scalar field named by what it is (the four classes, no array of its own kind)
void put_record(Made& made, const Json& ids, const std::string& title, const std::vector<std::tuple<std::string, double, std::string>>& numbers) {
  auto record = cl::Manifold::points(cl::memory_source(std::vector<double>{0, 0, 0}, {1, 3}), title, Json(), ids.at("record").get<std::string>());
  made.push_back(record);
  for (const auto& [role, value, unit] : numbers)
    made.push_back(cl::Field::made(record, cl::memory_source(std::vector<double>{value}, {1}), title + " " + role, "scalar", unit, ids.at(role).get<std::string>()));
}

VolumeField volume_of_field(const std::shared_ptr<cl::Field>& field, const std::string& operation, const char* role) {
  if (!field) throw std::invalid_argument(operation + ": `" + role + "` is a field on a volume");
  const auto on = std::get<std::shared_ptr<cl::Manifold>>(field->relation("manifold"));
  if (!on || !cl::is_lattice_volume(*on)) throw std::invalid_argument(operation + ": `" + role + "` (" + field->name() + ") lies on " + (on ? "'" + on->name() + "', which is no volume" : std::string("no volume")));
  const Json shape = on->property("shape");
  if (!shape.is_array() || shape.size() != 3) throw std::invalid_argument(operation + ": the volume '" + on->name() + "' states no shape");
  VolumeField out;
  out.lattice = on;
  for (std::size_t a = 0; a < 3; ++a) out.volume.counts[a] = shape[a].get<std::int64_t>();
  const Json transform = on->property("voxel_to_mm");
  if (transform.is_array() && transform.size() == 4) {
    for (std::size_t r = 0; r < 4; ++r)
      for (std::size_t c = 0; c < 4; ++c) out.volume.voxel_to_mm[4 * r + c] = transform[r][c].get<double>();
  } else {   // a volume that states no transform: its axes' spacing and origin
    const Json dims = on->property("dimensions");
    out.volume.voxel_to_mm = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    for (std::size_t a = 0; a < 3 && dims.is_array() && dims.size() == 3; ++a) {
      out.volume.voxel_to_mm[5 * a] = dims[a].value("spacing", 1.0);
      out.volume.voxel_to_mm[4 * a + 3] = dims[a].value("origin", 0.0);
    }
  }
  const auto values = field->array("values");
  const std::int64_t cells = out.volume.counts[0] * out.volume.counts[1] * out.volume.counts[2];
  if (!values || values->size() != cells) throw std::invalid_argument(operation + ": `" + role + "` (" + field->name() + ") has " + std::to_string(values ? values->size() : 0) + " values, one channel on the " + std::to_string(cells) + " voxels is read");
  out.volume.values = doubles_of(*values);
  return out;
}

SurfacePair surface_pair(const std::shared_ptr<cl::Manifold>& white, const std::shared_ptr<cl::Manifold>& pial, const std::string& operation) {
  for (const auto& [m, role] : {std::pair{white, "white"}, std::pair{pial, "pial"}})
    if (!m || m->kind() != std::optional<std::string>("surface")) throw std::invalid_argument(operation + ": `" + role + "` is a surface manifold");
  SurfacePair out;
  out.white = doubles_of(*white->array("positions"));
  out.pial = doubles_of(*pial->array("positions"));
  out.faces = ints_of(*white->array("faces"));
  if (out.white.size() != out.pial.size() || ints_of(*pial->array("faces")) != out.faces)
    throw std::invalid_argument(operation + ": '" + white->name() + "' and '" + pial->name() + "' are not of one topology (they share their faces and their count of vertices)");
  return out;
}
std::string unit_of(const std::shared_ptr<cl::Manifold>& surface) {
  const Json cs = surface->property("coordinate_system");
  return cs.is_object() && cs.contains("unit") && cs["unit"].is_string() ? cs["unit"].get<std::string>() : std::string();
}
Json frame_of(const std::shared_ptr<cl::Manifold>& surface) {
  const Json cs = surface->property("coordinate_system");
  return cs.is_object() && cs.contains("name") ? cs : Json();
}

// REGISTER_AFFINE (L-M28): every option of AffineOptions, stated back in the parameters with the function's value when not given
Json register_affine_parameters(const Json& a) {
  const std::string op = "register_affine: ";
  const geometry::AffineOptions defaults;
  std::vector<double> levels = numbers_argument(a, "levels", op, std::vector<double>(defaults.levels.begin(), defaults.levels.end()));
  std::vector<double> iterations = numbers_argument(a, "iterations", op, std::vector<double>(defaults.iterations.begin(), defaults.iterations.end()));
  for (const auto& list : {&levels, &iterations})
    for (const double v : *list)
      if (v < 1 || v != std::floor(v)) throw std::invalid_argument(op + "`levels` and `iterations` are whole numbers of at least 1, not " + Json(v).dump());
  if (levels.size() != iterations.size()) throw std::invalid_argument(op + "`levels` and `iterations` have one entry for each level (" + std::to_string(levels.size()) + " levels, " + std::to_string(iterations.size()) + " counts of steps)");
  const double rate = number_argument(a, "learning_rate", op, defaults.learning_rate), foreground = number_argument(a, "foreground", op, defaults.foreground),
               head = number_argument(a, "head_level", op, defaults.head_level), cut = number_argument(a, "max_cut", op, defaults.max_cut);
  if (rate <= 0) throw std::invalid_argument(op + "`learning_rate` is above 0");
  if (foreground < 0 || foreground >= 1) throw std::invalid_argument(op + "`foreground` is a share of the template's maximum, from 0 up to 1");
  if (head < 0 || head >= 1) throw std::invalid_argument(op + "`head_level` is a share of the volume's 99.9th percentile, from 0 up to 1");
  if (cut < 0 || cut > 1) throw std::invalid_argument(op + "`max_cut` is a share of the template's brain, from 0 to 1");
  return Json{{"levels", levels}, {"iterations", iterations}, {"learning_rate", rate}, {"foreground", foreground},
              {"start_pitches", numbers_argument(a, "start_pitches", op, defaults.start_pitches)}, {"start_rises", numbers_argument(a, "start_rises", op, defaults.start_rises)},
              {"head_level", head}, {"max_cut", cut}};
}

Json register_affine_ids(const Json& a) {
  const std::string op = "register_affine";
  const io::Inputs inputs{{"moving", {text_argument(a, "moving", op)}}, {"template", {text_argument(a, "template", op)}}, {"brain", {text_argument(a, "brain", op)}}};
  const Json derived = derived_ids("L-M28", inputs, register_affine_parameters(a), "register_affine 1", op);
  if (a.contains("made") && a["made"].is_object()) {   // a pipeline names the ids itself (the ids its step's derivation gives), as the lattice and product makes do
    bool every = true;
    for (const auto& [role, id] : derived.items()) every = every && a["made"].contains(role) && a["made"][role].is_string();
    if (every) return a["made"];
  }
  return derived;
}

Json run_stored_composition_ids(const Json& a) {
  const std::string op = "run_stored_composition";
  io::Inputs inputs{{"transition", {text_argument(a, "transition", op)}}};
  if (!a.contains("inputs") || !a["inputs"].is_object()) throw std::invalid_argument(op + ": `inputs` names the fields a run gives (name: field id)");
  for (const auto& [name, id] : a["inputs"].items()) inputs["input " + name] = {id.get<std::string>()};
  const Json parameters{{"subject", text_argument(a, "subject", op)}, {"composition", a.value("composition", std::string("composition"))}, {"moving", text_argument(a, "moving", op)}};
  return derived_ids("run_stored_composition", inputs, parameters, "run_stored_composition 1", op, a);
}

Made register_affine(const std::shared_ptr<cl::Field>& moving, const std::shared_ptr<cl::Field>& templ, const std::shared_ptr<cl::Field>& brain, const Json& a) {
  const std::string op = "register_affine: ";
  const Json parameters = register_affine_parameters(a);
  geometry::AffineOptions options;
  options.levels.clear();
  options.iterations.clear();
  for (const auto& v : parameters["levels"]) options.levels.push_back(v.get<int>());
  for (const auto& v : parameters["iterations"]) options.iterations.push_back(v.get<int>());
  options.learning_rate = parameters["learning_rate"].get<double>();
  options.foreground = parameters["foreground"].get<double>();
  options.start_pitches = parameters["start_pitches"].get<std::vector<double>>();
  options.start_rises = parameters["start_rises"].get<std::vector<double>>();
  options.head_level = parameters["head_level"].get<double>();
  options.max_cut = parameters["max_cut"].get<double>();
  const VolumeField moved = volume_of_field(moving, "register_affine", "moving"), fixed = volume_of_field(templ, "register_affine", "template");
  if (!brain) throw std::invalid_argument(op + "`brain` is a field on the template's lattice");
  if (std::get<std::shared_ptr<cl::Manifold>>(brain->relation("manifold"))->id() != fixed.lattice->id())
    throw std::invalid_argument(op + "`brain` (" + brain->name() + ") lies on another lattice than the template's (" + fixed.lattice->name() + ")");
  const auto mask = doubles_of(*brain->array("values"));
  if (mask.size() != fixed.volume.values.size()) throw std::invalid_argument(op + "`brain` has " + std::to_string(mask.size()) + " values, one on each of the template's " + std::to_string(fixed.volume.values.size()) + " voxels");
  std::vector<bool> inside(mask.size());
  for (std::size_t k = 0; k < mask.size(); ++k) inside[k] = mask[k] != 0;
  geometry::AffineResult result;
  try {
    result = geometry::registerAffine(moved.volume, fixed.volume, inside, options);
  } catch (const std::invalid_argument& e) {
    throw std::invalid_argument(op + e.what());   // a refusal (the cut share above `max_cut`) names its reason
  }
  const Json ids = register_affine_ids(a);
  std::vector<double> affine(12);
  for (std::size_t k = 0; k < 12; ++k) affine[k] = result.template_to_moving[k];   // the first three rows of the [4 x 4]
  Made made;
  made.push_back(cl::Operator::transition(
      fixed.lattice, moved.lattice, cl::memory_source(std::move(affine), {3, 4}), parameters,
      Json{{"library", "L-M28"}, {"convention", "moving_mm = values @ [x y z 1], with [x y z] in the template volume's millimetres: the template's point p is the moving volume's point A p"},
           {"from_unit", "mm"}, {"output_unit", "mm"}, {"method", "registerAffine"}},
      moving->name() + " from " + templ->name() + " registered", ids["transition"].get<std::string>()));
  put_record(made, ids, "registration", {{"loss", result.loss, "1"}, {"start_pitch", result.start_pitch, "deg"}, {"start_rise", result.start_rise, "mm"}, {"cut_fraction", result.cut_fraction, "1"}});
  return made;
}

// CARRY_BY_TRANSITION (L-M23 for positions, L-M25 for a field on a lattice): what lies in a transition's FROM volume (its millimetres: surfaces, a field on
// its lattice) carried into its TO volume. register_affine's transition maps the template's millimetres to the moving volume's, so a template's surfaces and
// its brain mask are carried onto a subject's volume by it.
namespace {
std::vector<std::string> carried_surfaces(const Json& a, const std::string& op) {
  std::vector<std::string> out;
  if (!a.contains("surfaces") || a["surfaces"].is_null()) return out;
  if (!a["surfaces"].is_array()) throw std::invalid_argument(op + ": `surfaces` is a list of surface manifolds' ids, not " + a["surfaces"].dump());
  for (const auto& id : a["surfaces"]) {
    if (!id.is_string()) throw std::invalid_argument(op + ": `surfaces` is a list of surface manifolds' ids, not " + a["surfaces"].dump());
    out.push_back(id.get<std::string>());
  }
  return out;
}
bool carries_field(const Json& a) { return a.contains("field") && !a["field"].is_null(); }
}  // namespace

std::vector<std::string> carry_by_transition_roles(const Json& a) {
  std::vector<std::string> r;
  try {
    const std::size_t k = carried_surfaces(a, "carry_by_transition").size();
    for (std::size_t i = 0; i < k; ++i) r.push_back("surface_" + std::to_string(i));
  } catch (const std::invalid_argument&) {}   // refused when applied, with the reason
  if (carries_field(a)) r.push_back("field");
  return r;
}

Json carry_by_transition_parameters(const Json& a) {
  const std::string op = "carry_by_transition: ";
  Json p = Json::object();
  if (!carries_field(a)) {
    for (const char* key : {"interpolation", "level", "fill"})
      if (a.contains(key) && !a[key].is_null()) throw std::invalid_argument(op + "`" + key + "` reads a field: give `field`, or leave `" + key + "` out");
    return p;
  }
  const std::string interpolation = a.contains("interpolation") && a["interpolation"].is_string() ? a["interpolation"].get<std::string>() : std::string();
  if (interpolation != "nearest" && interpolation != "trilinear")
    throw std::invalid_argument(op + "`interpolation` is \"nearest\" or \"trilinear\" (it has no default), not " + (a.contains("interpolation") ? a["interpolation"].dump() : std::string("missing")));
  p["interpolation"] = interpolation;
  p["fill"] = number_argument(a, "fill", op, 0.0);
  if (!std::isfinite(p["fill"].get<double>())) throw std::invalid_argument(op + "`fill` is a finite value");
  if (a.contains("level") && !a["level"].is_null()) {
    const double level = number_argument(a, "level", op, std::nullopt);
    if (!std::isfinite(level)) throw std::invalid_argument(op + "`level` is a finite value");
    p["level"] = level;
  }
  return p;
}

Json carry_by_transition_ids(const Json& a) {
  const std::string op = "carry_by_transition";
  io::Inputs inputs{{"transition", {text_argument(a, "transition", op)}}};
  const auto surfaces = carried_surfaces(a, op);
  if (!surfaces.empty()) inputs["surfaces"] = surfaces;
  if (carries_field(a)) inputs["field"] = {text_argument(a, "field", op)};
  if (surfaces.empty() && !carries_field(a)) throw std::invalid_argument(op + ": nothing to carry: give `surfaces`, `field` or both");
  const Json parameters = carry_by_transition_parameters(a);
  const std::string derivation = io::derivation_id("L-M23", inputs, parameters, "carry_by_transition 1");
  Json made = Json::object();
  for (const auto& role : carry_by_transition_roles(a)) made[role] = io::made_id(derivation, role);
  return made;
}

Made carry_by_transition(const std::shared_ptr<cl::Operator>& transition, const std::vector<std::shared_ptr<cl::Manifold>>& surfaces, const std::shared_ptr<cl::Field>& field,
                         const Json& a) {
  const std::string op = "carry_by_transition: ";
  if (!transition || transition->row().value("layout", std::string()) != "transition")
    throw std::invalid_argument(op + "`transition` is an operator of layout transition (register_affine's: the template's millimetres to the moving volume's)");
  const Json parameters = carry_by_transition_parameters(a);
  const Json ids = carry_by_transition_ids(a);
  const auto from = std::get<std::shared_ptr<cl::Manifold>>(transition->relation("from_manifold")), to = std::get<std::shared_ptr<cl::Manifold>>(transition->relation("to_manifold"));
  const std::vector<double> m = doubles_of(*transition->array("values"));   // [3 x 4] row-major: to_mm = M from_mm + b
  if (m.size() != 12) throw std::invalid_argument(op + "`transition` holds " + std::to_string(m.size()) + " values, not one affine [3 x 4]");
  const Json fromFrame = frame_of(from), toFrame = frame_of(to);
  Made made;
  for (std::size_t s = 0; s < surfaces.size(); ++s) {   // L-M23: each vertex through the affine, the faces kept
    const auto& surface = surfaces[s];
    if (!surface || surface->kind() != std::optional<std::string>("surface")) throw std::invalid_argument(op + "`surfaces` are surface manifolds");
    const Json own = frame_of(surface);
    if (own.is_object() && fromFrame.is_object() && own.value("name", std::string()) != fromFrame.value("name", std::string()))
      throw std::invalid_argument(op + "'" + surface->name() + "' lies in " + own.value("name", std::string()) + ", not in the transition's from system " + fromFrame.value("name", std::string()));
    std::vector<double> positions = doubles_of(*surface->array("positions"));
    for (std::size_t v = 0; v < positions.size() / 3; ++v) {
      const double p[3] = {positions[3 * v], positions[3 * v + 1], positions[3 * v + 2]};
      for (std::size_t r = 0; r < 3; ++r) positions[3 * v + r] = m[4 * r] * p[0] + m[4 * r + 1] * p[1] + m[4 * r + 2] * p[2] + m[4 * r + 3];
    }
    std::vector<std::int32_t> faces = ints_of(*surface->array("faces"));
    const auto V = static_cast<std::int64_t>(positions.size() / 3), F = static_cast<std::int64_t>(faces.size() / 3);
    made.push_back(cl::Manifold::surface(cl::memory_source(std::move(positions), {V, 3}), cl::memory_source(std::move(faces), {F, 3}), surface->name() + " carried", nullptr,
                                         Json(), toFrame, ids["surface_" + std::to_string(s)].get<std::string>()));
  }
  if (field) {   // L-M25: the TO lattice's voxels read in the FROM lattice through one composed affine: to voxel -> to mm -> from mm (the inverse) -> from voxel
    const VolumeField source = volume_of_field(field, "carry_by_transition", "field");
    if (source.lattice->id() != from->id())
      throw std::invalid_argument(op + "`field` (" + field->name() + ") lies on '" + source.lattice->name() + "', not on the transition's from volume '" + from->name() + "'");
    VolumeField target;   // the TO lattice's counts and voxel-to-mm (its values are not read)
    {
      const Json shape = to->property("shape");
      if (!shape.is_array() || shape.size() != 3) throw std::invalid_argument(op + "the volume '" + to->name() + "' states no shape");
      for (std::size_t k = 0; k < 3; ++k) target.volume.counts[k] = shape[k].get<std::int64_t>();
      const Json transform = to->property("voxel_to_mm");
      if (!transform.is_array() || transform.size() != 4) throw std::invalid_argument(op + "the volume '" + to->name() + "' states no voxel_to_mm");
      for (std::size_t r = 0; r < 4; ++r)
        for (std::size_t c = 0; c < 4; ++c) target.volume.voxel_to_mm[4 * r + c] = transform[r][c].get<double>();
    }
    Eigen::Matrix4d A = Eigen::Matrix4d::Identity(), toVoxel, fromVoxel;
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < 4; ++c) A(r, c) = m[static_cast<std::size_t>(4 * r + c)];
    for (int r = 0; r < 4; ++r)
      for (int c = 0; c < 4; ++c) {
        toVoxel(r, c) = target.volume.voxel_to_mm[static_cast<std::size_t>(4 * r + c)];
        fromVoxel(r, c) = source.volume.voxel_to_mm[static_cast<std::size_t>(4 * r + c)];
      }
    const Eigen::Matrix4d composed = fromVoxel.inverse() * A.inverse() * toVoxel;
    std::array<double, 16> targetToSource{};
    for (int r = 0; r < 4; ++r)
      for (int c = 0; c < 4; ++c) targetToSource[static_cast<std::size_t>(4 * r + c)] = composed(r, c);
    const bool nearest = parameters["interpolation"].get<std::string>() == "nearest";
    std::vector<double> values = geometry::lattice::resample(source.volume.values, source.volume.counts, target.volume.counts, targetToSource,
                                                             nearest ? geometry::lattice::Interpolation::nearest : geometry::lattice::Interpolation::trilinear,
                                                             geometry::lattice::Outside::fill, parameters["fill"].get<double>());
    std::string unit = field->property("unit").is_string() ? field->property("unit").get<std::string>() : std::string();
    if (parameters.contains("level")) {   // at or above the level: 1, else 0 (a mask)
      const double level = parameters["level"].get<double>();
      for (double& x : values) x = x >= level ? 1.0 : 0.0;
      unit = "1";
    }
    const auto cells = static_cast<std::int64_t>(values.size());
    made.push_back(cl::Field::made(to, cl::memory_source(std::move(values), {cells}), field->name() + " carried", "scalar", unit, ids["field"].get<std::string>()));
  }
  return made;
}

// REPAIR_WHITE_PIAL (L-M29)
Json repair_white_pial_parameters(const Json& a) {
  const std::string op = "repair_white_pial: ";
  const double gap = number_argument(a, "gap", op, std::nullopt);
  if (gap <= 0) throw std::invalid_argument(op + "`gap` is above 0, in the positions' unit");
  // the smoothing fallback's times (above 0, increasing; the empty list: no fallback) and rings (0 or more), stated with the function's values when not given
  const geometry::surface_repair::Smoothing defaults;
  std::vector<double> times = defaults.times;
  if (a.contains("smoothing_times") && !a["smoothing_times"].is_null()) {
    if (!a["smoothing_times"].is_array()) throw std::invalid_argument(op + "`smoothing_times` is a list of times (above 0, increasing; the empty list: no fallback), not " + a["smoothing_times"].dump());
    times.clear();
    for (const auto& v : a["smoothing_times"]) {
      if (!v.is_number() || !std::isfinite(v.get<double>()) || v.get<double>() <= 0 || (!times.empty() && v.get<double>() <= times.back()))
        throw std::invalid_argument(op + "`smoothing_times` are finite numbers above 0 and increasing, not " + a["smoothing_times"].dump());
      times.push_back(v.get<double>());
    }
  }
  std::int64_t rings = defaults.rings;
  if (a.contains("smoothing_rings") && !a["smoothing_rings"].is_null()) {
    if (!a["smoothing_rings"].is_number_integer() || a["smoothing_rings"].get<std::int64_t>() < 0) throw std::invalid_argument(op + "`smoothing_rings` is a whole number of 0 or more, not " + a["smoothing_rings"].dump());
    rings = a["smoothing_rings"].get<std::int64_t>();
  }
  // the flow back toward the input under the non-crossing barrier
  const geometry::surface_repair::RepairFlow flow;
  const double share = number_argument(a, "share", op, flow.share), step_share = number_argument(a, "step_share", op, flow.stepShare),
               tolerance = number_argument(a, "tolerance", op, flow.tolerance), move_tolerance = number_argument(a, "move_tolerance", op, flow.moveTolerance), least = number_argument(a, "least", op, flow.least);
  if (!(share > 0 && share < 1)) throw std::invalid_argument(op + "`share` is between 0 and 1");
  if (!(step_share > 0)) throw std::invalid_argument(op + "`step_share` is above 0");
  if (!(tolerance > 0)) throw std::invalid_argument(op + "`tolerance` is above 0");
  if (!(move_tolerance > 0)) throw std::invalid_argument(op + "`move_tolerance` is above 0");
  if (!(least >= 0) || !std::isfinite(least)) throw std::invalid_argument(op + "`least` is a distance of 0 or more (0: a thousandth of the mean edge)");
  const double band = number_argument(a, "band", op, flow.band), resolution = number_argument(a, "resolution", op, flow.resolution);
  if (!(band >= 0 && band < 1)) throw std::invalid_argument(op + "`band` is a share of the gap, 0 or more and below 1 (a pair started within it of the gap counts as at the gap)");
  if (!(resolution >= 0) || !std::isfinite(resolution)) throw std::invalid_argument(op + "`resolution` is a distance of 0 or more (a pair closer than it is not brought closer)");
  std::int64_t stall_steps = flow.stallSteps;
  if (a.contains("stall_steps") && !a["stall_steps"].is_null()) {
    if (!a["stall_steps"].is_number_integer() || a["stall_steps"].get<std::int64_t>() < 0)
      throw std::invalid_argument(op + "`stall_steps` is a whole number of 0 or more (0: off), not " + a["stall_steps"].dump());
    stall_steps = a["stall_steps"].get<std::int64_t>();
  }
  // max_steps 0: the flow is not run here, the repair's START is made (the white untangled, the pial regrown), for an engine that runs the flow elsewhere (the form barrier_flow)
  std::int64_t max_steps = flow.maxSteps;
  if (a.contains("max_steps") && !a["max_steps"].is_null()) {
    if (!a["max_steps"].is_number_integer() || a["max_steps"].get<std::int64_t>() < 0)
      throw std::invalid_argument(op + "`max_steps` is a whole number of 0 or more (0: the start only, the flow not run), not " + a["max_steps"].dump());
    max_steps = a["max_steps"].get<std::int64_t>();
  }
  bool gap_within_surface = flow.gapWithinSurface;
  if (a.contains("gap_within_surface") && !a["gap_within_surface"].is_null()) {
    if (!a["gap_within_surface"].is_boolean())
      throw std::invalid_argument(op + "`gap_within_surface` is true (the gap kept within each surface too) or false (between the white and the pial only), not " + a["gap_within_surface"].dump());
    gap_within_surface = a["gap_within_surface"].get<bool>();
  }
  return Json{{"gap", gap}, {"gap_within_surface", gap_within_surface}, {"max_rounds", whole_argument(a, "max_rounds", op, 100)}, {"smoothing_times", times}, {"smoothing_rings", rings},
              {"share", share}, {"least", least}, {"band", band}, {"resolution", resolution}, {"step_share", step_share}, {"tolerance", tolerance}, {"move_tolerance", move_tolerance}, {"max_steps", max_steps}, {"stall_steps", stall_steps}};
}

Json repair_white_pial_ids(const Json& a) {
  const std::string op = "repair_white_pial";
  const io::Inputs inputs{{"white", {text_argument(a, "white", op)}}, {"pial", {text_argument(a, "pial", op)}}};
  return derived_ids("L-M29", inputs, repair_white_pial_parameters(a), "repair_white_pial 6", op);
}

Made repair_white_pial(const std::shared_ptr<cl::Manifold>& white, const std::shared_ptr<cl::Manifold>& pial, const Json& a) {
  const std::string op = "repair_white_pial: ";
  const Json parameters = repair_white_pial_parameters(a);
  const SurfacePair pair = surface_pair(white, pial, "repair_white_pial");
  geometry::surface_repair::RepairedPair repaired;
  try {
    geometry::surface_repair::Smoothing smoothing;
    smoothing.times = parameters["smoothing_times"].get<std::vector<double>>();
    smoothing.rings = parameters["smoothing_rings"].get<std::int64_t>();
    geometry::surface_repair::RepairFlow flow;
    flow.share = parameters["share"].get<double>();
    flow.least = parameters["least"].get<double>();
    flow.band = parameters["band"].get<double>();
    flow.resolution = parameters["resolution"].get<double>();
    flow.stepShare = parameters["step_share"].get<double>();
    flow.tolerance = parameters["tolerance"].get<double>();
    flow.moveTolerance = parameters["move_tolerance"].get<double>();
    flow.maxSteps = parameters["max_steps"].get<std::int64_t>();
    flow.stallSteps = parameters["stall_steps"].get<std::int64_t>();
    flow.gapWithinSurface = parameters["gap_within_surface"].get<bool>();
    repaired = geometry::surface_repair::repairWhitePial(pair.white, pair.pial, pair.faces, parameters["gap"].get<double>(), parameters["max_rounds"].get<std::int64_t>(),
                                                         smoothing, flow);
  } catch (const std::invalid_argument& e) {
    throw std::invalid_argument(op + e.what());
  }
  const Json ids = repair_white_pial_ids(a);
  const std::int64_t V = static_cast<std::int64_t>(pair.white.size() / 3), F = static_cast<std::int64_t>(pair.faces.size() / 3);
  Made made;
  made.push_back(cl::Manifold::surface(cl::memory_source(std::move(repaired.white), {V, 3}), cl::memory_source(std::vector<std::int32_t>(pair.faces), {F, 3}), white->name() + " repaired", nullptr,
                                       Json(), frame_of(white), ids["white"].get<std::string>()));
  made.push_back(cl::Manifold::surface(cl::memory_source(std::move(repaired.pial), {V, 3}), cl::memory_source(std::vector<std::int32_t>(pair.faces), {F, 3}), pial->name() + " repaired", nullptr,
                                       Json(), frame_of(pial), ids["pial"].get<std::string>()));
  if (const auto betti = betti_of(std::static_pointer_cast<cl::Manifold>(made.front())))   // the two surfaces share their faces: one set of numbers, kept for both
    for (const auto& surface : made) std::static_pointer_cast<cl::Manifold>(surface)->keep_homology(*betti);
  const auto count = [](std::int64_t n) { return static_cast<double>(n); };
  const std::string unit = unit_of(white);
  put_record(made, ids, "repair",
             {{"white_crossing_before", count(repaired.whiteCrossingBefore), "1"}, {"pial_crossing_before", count(repaired.pialCrossingBefore), "1"},
              {"white_outside_before", count(repaired.whiteOutsideBefore), "1"}, {"pial_inside_before", count(repaired.pialInsideBefore), "1"},
              {"white_crossing_after", count(repaired.whiteCrossingAfter), "1"}, {"pial_crossing_after", count(repaired.pialCrossingAfter), "1"},
              {"white_outside_after", count(repaired.whiteOutsideAfter), "1"}, {"pial_inside_after", count(repaired.pialInsideAfter), "1"},
              {"white_pial_crossing_before", count(repaired.betweenCrossingBefore), "1"}, {"white_pial_crossing_after", count(repaired.betweenCrossingAfter), "1"},
              {"untangle_rounds", count(repaired.untangleRounds), "1"}, {"smoothing_time", repaired.smoothingTime, "1"}, {"smoothed_vertices", count(repaired.smoothedVertices), "1"},
              {"fold_time", repaired.foldTime, "1"}, {"fold_vertices", count(repaired.foldVertices), "1"},
              {"offset", repaired.offset, unit}, {"steps", count(repaired.steps), "1"}, {"held", count(repaired.held), "1"}, {"reached", count(repaired.reached), "1"},
              {"mean_moved", repaired.meanMoved, unit}, {"largest_moved", repaired.largestMoved, unit}});
  return made;
}

// NESTED SHELLS (L-M29): an ordered list of closed surfaces, inner to outer, each with its own faces
namespace {
struct Shells {
  std::vector<geometry::nested_shells::Shell> shells;
  std::vector<std::shared_ptr<cl::Manifold>> manifolds;
};
Shells shells_of(const std::vector<std::shared_ptr<cl::Manifold>>& manifolds, const std::string& operation) {
  if (manifolds.size() < 2) throw std::invalid_argument(operation + ": `shells` lists at least two surface manifolds, innermost first");
  Shells out;
  for (std::size_t i = 0; i < manifolds.size(); ++i) {
    const auto& m = manifolds[i];
    if (!m || m->kind() != std::optional<std::string>("surface")) throw std::invalid_argument(operation + ": shell " + std::to_string(i) + " is not a surface manifold");
    out.shells.push_back({doubles_of(*m->array("positions")), ints_of(*m->array("faces"))});
    out.manifolds.push_back(m);
  }
  return out;
}
std::vector<std::string> shell_ids_of(const Json& a, const std::string& operation) {
  if (!a.contains("shells") || !a["shells"].is_array() || a["shells"].size() < 2) throw std::invalid_argument(operation + ": `shells` lists at least two surface manifolds' ids, innermost first");
  std::vector<std::string> ids;
  for (const auto& v : a["shells"]) {
    if (!v.is_string()) throw std::invalid_argument(operation + ": `shells` lists the ids of surface manifolds, not " + v.dump());
    ids.push_back(v.get<std::string>());
  }
  return ids;
}
// the gap of each neighbouring pair: one number for every pair, or a list with one for each (no default: not stated is refused)
std::vector<double> gaps_argument(const Json& a, std::size_t shells, const std::string& op) {
  if (!a.contains("gap") || a["gap"].is_null()) throw std::invalid_argument(op + "`gap` is a number, or a list with one for each neighbouring pair, to state (it has no default)");
  std::vector<double> gaps;
  if (a["gap"].is_array()) {
    for (const auto& v : a["gap"]) {
      if (!v.is_number() || !std::isfinite(v.get<double>())) throw std::invalid_argument(op + "`gap` holds finite numbers, not " + v.dump());
      gaps.push_back(v.get<double>());
    }
    if (gaps.size() != shells - 1) throw std::invalid_argument(op + "`gap` lists one gap for each neighbouring pair (" + std::to_string(shells - 1) + " for " + std::to_string(shells) + " shells), not " + std::to_string(gaps.size()));
  } else {
    gaps.assign(shells - 1, number_argument(a, "gap", op, std::nullopt));
  }
  for (const double g : gaps)
    if (g <= 0) throw std::invalid_argument(op + "`gap` is above 0, in the positions' unit");
  return gaps;
}
}  // namespace

Json repair_shells_parameters(const Json& a) {
  const std::string op = "repair_shells: ";
  const std::size_t n = shell_ids_of(a, "repair_shells").size();
  return Json{{"gaps", gaps_argument(a, n, op)}, {"max_rounds", whole_argument(a, "max_rounds", op, 100)}, {"max_passes", whole_argument(a, "max_passes", op, 8)}};
}

Json repair_shells_ids(const Json& a) {
  const std::string op = "repair_shells";
  const io::Inputs inputs{{"shells", shell_ids_of(a, op)}};
  return derived_ids("L-M29", inputs, repair_shells_parameters(a), "repair_shells 1", op, a);
}

Made repair_shells(const std::vector<std::shared_ptr<cl::Manifold>>& manifolds, const Json& a) {
  const std::string op = "repair_shells: ";
  const Json parameters = repair_shells_parameters(a);
  const Shells in = shells_of(manifolds, "repair_shells");
  geometry::nested_shells::Repaired repaired;
  try {
    repaired = geometry::nested_shells::repairShells(in.shells, parameters["gaps"].get<std::vector<double>>(), parameters["max_rounds"].get<std::int64_t>(),
                                                     parameters["max_passes"].get<std::int64_t>());
  } catch (const std::invalid_argument& e) {
    throw std::invalid_argument(op + e.what());
  }
  const Json ids = repair_shells_ids(a);
  Made made;
  for (std::size_t i = 0; i < in.manifolds.size(); ++i) {
    const std::int64_t V = static_cast<std::int64_t>(repaired.shells[i].positions.size() / 3), F = static_cast<std::int64_t>(repaired.shells[i].faces.size() / 3);
    auto surface = cl::Manifold::surface(cl::memory_source(std::move(repaired.shells[i].positions), {V, 3}), cl::memory_source(std::vector<std::int32_t>(in.shells[i].faces), {F, 3}),
                                         in.manifolds[i]->name() + " repaired", nullptr, Json(), frame_of(in.manifolds[i]), ids["shell_" + std::to_string(i)].get<std::string>());
    if (const auto betti = betti_of(surface)) surface->keep_homology(*betti);
    made.push_back(surface);
  }
  const auto count = [](std::int64_t n) { return static_cast<double>(n); };
  const std::string unit = unit_of(in.manifolds.front());
  const auto totals = [&](const geometry::nested_shells::Check& c) {
    std::int64_t self = 0, cross = 0, nesting = 0, within = 0;
    double least = std::numeric_limits<double>::infinity();
    for (const auto& s : c.shells) self += s.selfCrossing;
    for (const auto& p : c.pairs) { cross += p.crossing; nesting += p.innerNotInside + p.outerNotOutside; within += p.withinGap; least = std::min(least, p.leastGap); }
    return std::array<double, 5>{count(self), count(cross), count(nesting), count(within), least};
  };
  std::vector<std::tuple<std::string, double, std::string>> numbers{{"passes", count(static_cast<std::int64_t>(repaired.passes.size())), "1"}, {"settled", repaired.settled ? 1.0 : 0.0, "1"}};
  const std::array<const char*, 5> names{"self_crossing", "crossing", "nesting_violations", "within_gap", "least_gap"};
  for (const auto& [when, check] : {std::pair{"before", &repaired.before}, std::pair{"after", &repaired.after}}) {
    const auto t = totals(*check);
    for (std::size_t k = 0; k < t.size(); ++k) numbers.emplace_back(std::string(names[k]) + "_" + when, t[k], k == 4 ? unit : "1");
  }
  put_record(made, ids, "shell repair", numbers);
  return made;
}

// CHECK_SHELLS (L-M29): the same shells measured, nothing moved
Json check_shells_parameters(const Json& a) {
  const std::string op = "check_shells: ";
  return Json{{"gaps", gaps_argument(a, shell_ids_of(a, "check_shells").size(), op)}};
}

Json check_shells_ids(const Json& a) {
  const std::string op = "check_shells";
  const io::Inputs inputs{{"shells", shell_ids_of(a, op)}};
  return derived_ids("L-M29", inputs, check_shells_parameters(a), "check_shells 1", op, a);
}

Made check_shells(const std::vector<std::shared_ptr<cl::Manifold>>& manifolds, const Json& a) {
  const std::string op = "check_shells: ";
  const Json parameters = check_shells_parameters(a);
  const Shells in = shells_of(manifolds, "check_shells");
  geometry::nested_shells::Check check;
  try {
    check = geometry::nested_shells::checkShells(in.shells, parameters["gaps"].get<std::vector<double>>());
  } catch (const std::invalid_argument& e) {
    throw std::invalid_argument(op + e.what());
  }
  const Json ids = check_shells_ids(a);
  const auto count = [](std::int64_t n) { return static_cast<double>(n); };
  const std::string unit = unit_of(in.manifolds.front());
  std::vector<std::tuple<std::string, double, std::string>> numbers;
  for (std::size_t i = 0; i < check.shells.size(); ++i) {
    const auto& s = check.shells[i];
    const std::string at = "shell_" + std::to_string(i) + "_";
    const auto betti = [&](std::size_t rank) { return rank < s.betti.size() ? count(s.betti[rank]) : 0.0; };
    numbers.emplace_back(at + "closed", s.closed ? 1.0 : 0.0, "1");
    numbers.emplace_back(at + "b0", betti(0), "1");
    numbers.emplace_back(at + "b1", betti(1), "1");
    numbers.emplace_back(at + "b2", betti(2), "1");
    numbers.emplace_back(at + "self_crossing", count(s.selfCrossing), "1");
    numbers.emplace_back(at + "boundary_edges", count(s.boundaryEdges), "1");
    numbers.emplace_back(at + "nonmanifold_edges", count(s.nonManifoldEdges), "1");
  }
  for (std::size_t k = 0; k < check.pairs.size(); ++k) {
    const auto& p = check.pairs[k];
    const std::string at = "pair_" + std::to_string(k) + "_";
    numbers.emplace_back(at + "crossing", count(p.crossing), "1");
    numbers.emplace_back(at + "inner_not_inside", count(p.innerNotInside), "1");
    numbers.emplace_back(at + "outer_not_outside", count(p.outerNotOutside), "1");
    numbers.emplace_back(at + "within_gap", count(p.withinGap), "1");
    numbers.emplace_back(at + "vertex_gap", p.vertexGap, unit);
    numbers.emplace_back(at + "least_gap", p.leastGap, unit);
  }
  Made made;
  put_record(made, ids, "shell check", numbers);
  return made;
}

// THICKNESS (L-ME18)
Json thickness_parameters(const Json& a) {
  const std::string op = "thickness: ";
  const double cap = number_argument(a, "cap", op, std::nullopt);
  if (cap <= 0) throw std::invalid_argument(op + "`cap` is above 0, in the positions' unit");
  return Json{{"cap", cap}};
}

Json thickness_ids(const Json& a) {
  const std::string op = "thickness";
  const io::Inputs inputs{{"white", {text_argument(a, "white", op)}}, {"pial", {text_argument(a, "pial", op)}}};
  return derived_ids("L-ME18", inputs, thickness_parameters(a), "thickness 1", op);
}

Made thickness(const std::shared_ptr<cl::Manifold>& white, const std::shared_ptr<cl::Manifold>& pial, const Json& a) {
  const Json parameters = thickness_parameters(a);
  const SurfacePair pair = surface_pair(white, pial, "thickness");
  std::vector<double> values = geometry::surface_measures::thickness(pair.white, pair.pial, pair.faces, parameters["cap"].get<double>());
  const std::int64_t V = static_cast<std::int64_t>(values.size());
  Made made;
  made.push_back(cl::Field::made(pial, cl::memory_source(std::move(values), {V}), pial->name() + " thickness", "scalar", unit_of(pial), thickness_ids(a)["thickness"].get<std::string>()));
  return made;
}

// INTERPOLATE_SENSORS (L-M23, topography interpolation): the spherical spline of the sensors' points onto another manifold's points
Json interpolate_sensors_parameters(const Json& a) {
  const std::string op = "interpolate_sensors: ";
  const meeg::SphericalSplineOptions defaults;
  Json p;
  p["method"] = "spherical_spline";
  p["stiffness"] = number_argument(a, "stiffness", op, defaults.stiffness);
  p["legendre_terms"] = whole_argument(a, "legendre_terms", op, defaults.legendreTerms);
  p["regularization"] = number_argument(a, "regularization", op, defaults.regularization);
  if (!(p["stiffness"].get<double>() > 0)) throw std::invalid_argument(op + "`stiffness` is above 0");
  if (!(p["regularization"].get<double>() >= 0)) throw std::invalid_argument(op + "`regularization` is not below 0");
  if (a.contains("centre") && !a["centre"].is_null()) {
    const Json& c = a["centre"];
    if (!c.is_array() || c.size() != 3 || !std::all_of(c.begin(), c.end(), [](const Json& x) { return x.is_number() && std::isfinite(x.get<double>()); }))
      throw std::invalid_argument(op + "`centre` is three finite numbers (the sphere's centre in the points' frame), or absent: the sphere fitted to the sensors");
    p["centre"] = c;
  } else {
    p["centre"] = "fitted";
  }
  return p;
}

Json interpolate_sensors_ids(const Json& a) {
  const std::string op = "interpolate_sensors";
  const io::Inputs inputs{{"from", {text_argument(a, "from", op)}}, {"to", {text_argument(a, "to", op)}}};
  return derived_ids("L-M23", inputs, interpolate_sensors_parameters(a), "interpolate_sensors 1", op);
}

Made interpolate_sensors(const std::shared_ptr<cl::Manifold>& from, const std::shared_ptr<cl::Manifold>& to, const Json& a) {
  const std::string op = "interpolate_sensors: ";
  const Json parameters = interpolate_sensors_parameters(a);
  if (!from || from->kind() != std::optional<std::string>("points")) throw std::invalid_argument(op + "`from` is a points manifold (the sensors)");
  if (!to || (to->kind() != std::optional<std::string>("surface") && to->kind() != std::optional<std::string>("points")))
    throw std::invalid_argument(op + "`to` is a surface or points manifold (where the values are read)");
  const Json from_frame = from->property("coordinate_system"), to_frame = to->property("coordinate_system");
  if (from_frame.is_object() && to_frame.is_object() && (from_frame.value("name", Json()) != to_frame.value("name", Json()) || from_frame.value("unit", Json()) != to_frame.value("unit", Json())))
    throw std::invalid_argument(op + "'" + from->name() + "' and '" + to->name() + "' are in different coordinate systems (" + from_frame.dump() + ", " + to_frame.dump() + ")");
  const std::vector<double> sensors = doubles_of(*from->array("positions")), targets = doubles_of(*to->array("positions"));
  if (sensors.size() % 3 != 0 || targets.size() % 3 != 0) throw std::invalid_argument(op + "positions are [n x 3]");
  meeg::SphericalSplineOptions options;
  options.stiffness = parameters["stiffness"].get<double>();
  options.legendreTerms = static_cast<int>(parameters["legendre_terms"].get<std::int64_t>());
  options.regularization = parameters["regularization"].get<double>();
  if (parameters["centre"].is_array()) options.centre = std::array<double, 3>{parameters["centre"][0].get<double>(), parameters["centre"][1].get<double>(), parameters["centre"][2].get<double>()};
  std::vector<double> matrix = meeg::sphericalSplineMatrix(sensors, targets, options);   // [targets x sensors]
  const std::int64_t S = static_cast<std::int64_t>(sensors.size() / 3), T = static_cast<std::int64_t>(targets.size() / 3);
  Json producer{{"method", "spherical_spline"}, {"reference", "Perrin, Pernier, Bertrand and Echallier 1989"}, {"parameters", parameters}};
  Made made;
  made.push_back(cl::Operator::made(from, to, cl::memory_source(std::move(matrix), {T, S}), from->name() + " to " + to->name() + " spherical spline", "0", "0", "scalar",
                                    interpolate_sensors_ids(a)["interpolation"].get<std::string>(), producer));
  return made;
}

// FIT_SPHERE (L-M23): the sphere the points lie on, the answer of the make (nothing is made)
Json fit_sphere(const std::shared_ptr<cl::Manifold>& points, const Json& a) {
  const std::string op = "fit_sphere: ";
  if (!points) throw std::invalid_argument(op + "`points` is a manifold with positions");
  const std::string cost = a.value("cost", std::string("geometric"));
  if (cost != "geometric" && cost != "algebraic") throw std::invalid_argument(op + "`cost` is \"geometric\" (the distances to the sphere) or \"algebraic\" (closed form), not \"" + cost + "\"");
  const auto source = points->array("positions");
  if (!source) throw std::invalid_argument(op + "'" + points->name() + "' has no positions");
  const std::vector<double> p = doubles_of(*source);
  if (p.size() % 3 != 0) throw std::invalid_argument(op + "positions are [n x 3]");
  const Eigen::Index n = static_cast<Eigen::Index>(p.size() / 3);
  if (n < 4) throw std::invalid_argument(op + "'" + points->name() + "' has " + std::to_string(n) + " points: a sphere is fitted to at least 4");
  Eigen::MatrixXd x(n, 3);
  for (Eigen::Index i = 0; i < n; ++i) for (int d = 0; d < 3; ++d) x(i, d) = p[static_cast<std::size_t>(3 * i + d)];
  optimisation::SphereFitOptions options;
  options.cost = cost == "algebraic" ? optimisation::SphereCost::Algebraic : optimisation::SphereCost::Geometric;
  const optimisation::Sphere sphere = optimisation::fitSphere(x, Eigen::VectorXd(), options);
  double sum = 0;
  for (Eigen::Index i = 0; i < n; ++i) sum += std::pow((x.row(i).transpose() - sphere.centre).norm() - sphere.radius, 2);
  const Json frame = points->property("coordinate_system");
  return Json{{"centre", {sphere.centre[0], sphere.centre[1], sphere.centre[2]}}, {"radius", sphere.radius}, {"cost", cost}, {"rms_distance", std::sqrt(sum / static_cast<double>(n))},
              {"unit", frame.is_object() ? frame.value("unit", Json()) : Json()}, {"coordinate_system", frame}, {"points", points->id()}};
}

namespace {

using Betti = geometry::homology::Betti;

// the 64-bit values of an array source (a CSR pointer): int32 or int64 read whole
std::vector<std::int64_t> int64s_of(const cl::ArraySource& src) {
  const auto bytes = src.read();
  std::vector<std::int64_t> out(static_cast<std::size_t>(src.size()));
  const std::string dt = src.dtype();
  for (std::size_t k = 0; k < out.size(); ++k) {
    if (dt == "int64") std::memcpy(&out[k], bytes.data() + 8 * k, 8);
    else if (dt == "int32") { std::int32_t v; std::memcpy(&v, bytes.data() + 4 * k, 4); out[k] = v; }
    else throw std::invalid_argument("indices of dtype " + dt + " where int32 or int64 are read");
  }
  return out;
}

std::shared_ptr<const cl::ArraySource> array_if(const std::shared_ptr<cl::Manifold>& manifold, const char* name) {
  try {
    return manifold->array(name);
  } catch (const io::Error&) {
    return nullptr;   // no such array
  }
}

// THE BETTI NUMBERS of a manifold, or std::invalid_argument saying why not: its kept rows when it has them (no array is read), else found from the arrays its kind
// needs, each read whole once (a surface's faces [F x 3], a tetrahedral mesh's volumes, a graph's edges, a named-edge surface's edges and its operator's pointer and
// indices; positions are never read); a product from its factors' (their rows, else found the same way)
Betti homology_of(const std::shared_ptr<cl::Manifold>& manifold, const std::shared_ptr<cl::Operator>& boundary) {
  const std::string who = "homology: '" + manifold->name() + "'";
  if (const Json rows = manifold->property("betti"); rows.is_array()) return rows.get<Betti>();
  if (const auto by = manifold->made_by()) {
    if (boundary) throw std::invalid_argument(who + " is a product: its factors' numbers are multiplied, no boundary operator is read");
    std::vector<Betti> factors;
    for (const auto& f : by->of) factors.push_back(homology_of(f, nullptr));
    return nxr::core::kunneth(factors);
  }
  const auto kind = manifold->kind();
  if (!kind) throw std::invalid_argument(who + " states no kind");
  const auto n_vertices = manifold->property("n_vertices");
  if (!n_vertices.is_number_integer()) throw std::invalid_argument(who + " does not record its count of vertices");
  const std::int64_t n = n_vertices.get<std::int64_t>();
  try {
    if (*kind == "points") return geometry::homology::bettiOfPoints(n);
    if (*kind == "line") return n >= 1 ? geometry::homology::bettiOfPath() : Betti{0, 0};
    if (*kind == "volume" && cl::is_lattice_volume(*manifold)) {
      const Json shape = manifold->property("shape");
      if (!shape.is_array() || shape.size() != 3) throw std::invalid_argument(who + " (a volume) states no shape");
      return {n > 0 ? 1 : 0, 0, 0, 0};   // a lattice of paths: one piece, no cycle, no cavity
    }
    if (*kind == "surface") {
      // the surface says what it is: `intrinsic` (its edges are named, two may join one pair of vertices, so the faces cannot say them) or not (its edges, when stored, are its faces' own)
      const bool intrinsic = manifold->property("intrinsic") == Json(true);
      auto edges = array_if(manifold, "edges");
      if (edges && !boundary && !intrinsic) {   // an ordinary triangulation: its stored edges must be exactly the distinct vertex pairs of the faces, in lexicographic order; a surface whose edges are not is
        const auto faces_of = array_if(manifold, "faces");   // refused, never guessed to be intrinsic (state `intrinsic` where it is)
        if (faces_of && edges->shape().size() == 2 && edges->shape()[1] == 2) {
          const std::vector<std::int32_t> f = ints_of(*faces_of), e = ints_of(*edges);
          std::set<std::pair<std::int32_t, std::int32_t>> pairs;
          for (std::size_t t = 0; t + 2 < f.size(); t += 3)
            for (int k = 0; k < 3; ++k) { const auto a = f[t + k], b = f[t + (k + 1) % 3]; pairs.insert({std::min(a, b), std::max(a, b)}); }
          bool same = pairs.size() * 2 == e.size();
          std::size_t at = 0;
          for (auto it = pairs.begin(); same && it != pairs.end(); ++it, at += 2) same = e[at] == it->first && e[at + 1] == it->second;
          if (!same) throw std::invalid_argument(who + " names edges that are not its faces' own and is not stated intrinsic (its attribute `intrinsic` is false): state it an intrinsic triangulation, or drop its edges");
          edges = nullptr;
        }
      }
      if (!intrinsic && edges) edges = nullptr;   // not intrinsic: its faces name its edges (a boundary given is then refused below)
      if (boundary && !edges) throw std::invalid_argument(who + " has no named edges: its edges are those of its faces, so no boundary operator is given");
      if (edges && !boundary)
        throw std::invalid_argument(who + " names its edges (an intrinsic triangulation: two may join one pair of vertices, so its faces cannot say which): give `boundary`, its operator of cells 1 to 2");
      if (edges) {
        const cl::Related from_related = boundary->relation("from_manifold"), to_related = boundary->relation("to_manifold");
        const auto from = std::get_if<std::shared_ptr<cl::Manifold>>(&from_related);
        const auto to = std::get_if<std::shared_ptr<cl::Manifold>>(&to_related);
        if (!from || !to || !*from || !*to || (*from)->id() != manifold->id() || (*to)->id() != manifold->id())
          throw std::invalid_argument(who + ": `boundary` (" + boundary->name() + ") is not an operator on it");
        const auto indptr = boundary->array("indptr"), indices = boundary->array("indices");
        const std::int64_t nE = edges->shape().front(), nF = manifold->cells(2).value_or(-1);
        if (!indptr || !indices || boundary->property("n_cols") != nE || boundary->property("n_rows") != nF || indptr->size() != nF + 1)
          throw std::invalid_argument(who + ": `boundary` (" + boundary->name() + ") is not a sparse operator of cells 1 (" + std::to_string(nE) + ") to cells 2 (" + std::to_string(nF) + ")");
        return geometry::homology::bettiOfNamedEdgeSurface(n, ints_of(*edges), int64s_of(*indptr), ints_of(*indices));
      }
      const auto faces = array_if(manifold, "faces");
      if (!faces) throw std::invalid_argument(who + " (a surface) has no faces");
      return geometry::homology::bettiOfTriangleMesh(ints_of(*faces), n).betti;
    }
    if (boundary) throw std::invalid_argument(who + " (" + *kind + ") takes no boundary operator");
    if (*kind == "volume") {   // a volume cell complex of tetrahedra (topology simplicial; the lattice is above)
      const auto volumes = array_if(manifold, "volumes");
      if (!volumes) throw std::invalid_argument(who + " (a tetrahedral mesh) has no volumes");
      std::vector<std::int64_t> counts;
      const auto boundaries = geometry::homology::simplicialBoundaries(ints_of(*volumes), 3, n, counts);
      return geometry::homology::bettiFromBoundaries(counts, boundaries);
    }
    if (*kind == "graph") {
      const auto edges = array_if(manifold, "edges");
      if (!edges) throw std::invalid_argument(who + " (a graph) has no edges");
      return geometry::homology::bettiOfGraph(n, ints_of(*edges));
    }
  } catch (const std::invalid_argument& e) {
    const std::string why = e.what();
    throw std::invalid_argument(why.rfind("homology:", 0) == 0 && why.find(who) == std::string::npos ? who + ": " + why.substr(10) : why);   // arrays that are no simplicial complex
  }
  throw std::invalid_argument(who + " is of kind " + *kind + ", whose homology is not found here (surfaces, tetrahedral meshes, graphs, points, lines, volumes and their products are)");
}

}  // namespace

std::optional<std::vector<std::int64_t>> betti_of(const std::shared_ptr<cl::Manifold>& manifold) {
  try {
    return homology_of(manifold, nullptr);
  } catch (const std::invalid_argument&) {
    return std::nullopt;   // no homology claimed: a surface whose edges are named by an operator, faces that repeat a vertex, a kind not covered
  }
}

std::vector<std::int64_t> betti_of(const std::shared_ptr<cl::Manifold>& manifold, const std::shared_ptr<cl::Operator>& boundary) { return homology_of(manifold, boundary); }

void keep_homology(const std::shared_ptr<cl::Manifold>& manifold) {
  if (!manifold->property("betti").is_null()) return;
  if (const auto betti = betti_of(manifold)) manifold->keep_homology(*betti);
}

// THE HOMOLOGY OF A MASK (L-ME19): a one-channel field on a volume, the voxels above `threshold` taken as the closed cubes of a set of the lattice
Json homology_parameters(const Json& a) {
  const std::string op = "homology: ";
  if (!a.contains("threshold")) throw std::invalid_argument(op + "`threshold` is a number: a voxel is in the mask when its value is above it (it has no default)");
  return Json{{"threshold", number_argument(a, "threshold", op, std::nullopt)}, {"in_mask", "value above threshold"}};
}

Json homology_ids(const Json& a) {
  const std::string op = "homology";
  const io::Inputs inputs{{"field", {text_argument(a, "field", op)}}};
  return derived_ids("L-ME19", inputs, homology_parameters(a), "homology 1", op, a);
}

Made homology_mask(const std::shared_ptr<cl::Field>& field, const Json& a) {
  const std::string op = "homology: ";
  const Json parameters = homology_parameters(a);
  const double threshold = parameters["threshold"].get<double>();
  if (!field) throw std::invalid_argument(op + "`field` is a field on a volume");
  const cl::Related related = field->relation("manifold");
  const auto on = std::get_if<std::shared_ptr<cl::Manifold>>(&related);
  if (!on || !*on || !cl::is_lattice_volume(**on))
    throw std::invalid_argument(op + "`field` (" + field->name() + ") lies on " + (on && *on ? "'" + (*on)->name() + "', which is no volume" : std::string("no volume")));
  const Json shape = (*on)->property("shape");
  if (!shape.is_array() || shape.size() != 3) throw std::invalid_argument(op + "the volume '" + (*on)->name() + "' states no shape");
  const std::array<std::int64_t, 3> counts{shape[0].get<std::int64_t>(), shape[1].get<std::int64_t>(), shape[2].get<std::int64_t>()};
  const std::int64_t cells = counts[0] * counts[1] * counts[2];
  const auto values = field->array("values");
  if (!values || values->size() != cells)
    throw std::invalid_argument(op + "`field` (" + field->name() + ") has " + std::to_string(values ? values->size() : 0) + " values, one channel on the " + std::to_string(cells) + " voxels is read");
  const auto extent = values->shape();
  // the values are read in slabs of the first axis (about four million values at a time) and kept as one byte a voxel: the mask is the only array held
  std::vector<std::uint8_t> mask(static_cast<std::size_t>(cells));
  const std::int64_t per_row = extent.empty() ? 1 : std::max<std::int64_t>(1, cells / std::max<std::int64_t>(1, extent.front()));
  const std::int64_t rows_per_slab = std::max<std::int64_t>(1, (std::int64_t{1} << 22) / per_row);
  const std::string dtype = values->dtype();
  std::int64_t at = 0;
  for (std::int64_t row = 0; row < extent.front(); row += rows_per_slab) {
    std::vector<std::int64_t> start(extent.size(), 0), stop = extent;
    start[0] = row;
    stop[0] = std::min(extent.front(), row + rows_per_slab);
    const auto bytes = values->read(start, stop);
    const std::int64_t n = (stop[0] - start[0]) * per_row;
    for (std::int64_t k = 0; k < n; ++k, ++at) {
      double v;
      if (dtype == "float64") std::memcpy(&v, bytes.data() + 8 * k, 8);
      else if (dtype == "float32") { float f; std::memcpy(&f, bytes.data() + 4 * k, 4); v = f; }
      else if (dtype == "int32") { std::int32_t i; std::memcpy(&i, bytes.data() + 4 * k, 4); v = i; }
      else if (dtype == "int64") { std::int64_t i; std::memcpy(&i, bytes.data() + 8 * k, 8); v = static_cast<double>(i); }
      else if (dtype == "uint8") v = bytes[static_cast<std::size_t>(k)];
      else throw std::invalid_argument(op + "values of dtype " + dtype + " where float32, float64, int32, int64 or uint8 are read");
      mask[static_cast<std::size_t>(at)] = v > threshold;   // a value that is not a number is never above it
    }
  }
  const Betti betti = geometry::homology::bettiOfVoxelMask(mask, counts);
  const Json ids = homology_ids(a);
  Made made;
  const auto count = [](std::int64_t n) { return static_cast<double>(n); };
  put_record(made, ids, "homology", {{"b0", count(betti[0]), "1"}, {"b1", count(betti[1]), "1"}, {"b2", count(betti[2]), "1"}});
  return made;
}

}  // namespace nxr::session::makes
