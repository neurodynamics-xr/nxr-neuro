// nxr::session — the session's operations that make operators (makes.h).
#include "makes.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <cstring>
#include <stdexcept>

#include "nxr/exterior_calculus/dec.h"
#include "nxr/geometry/analytic_surfaces.h"
#include "nxr/io/identity.h"
#include "nxr/geometry/surface_arrays.h"
#include "nxr/pipelines/eigen.h"
#include "nxr/session/grid_of.h"

namespace nxr::session::makes {

namespace cl = io::classes;

namespace {

// an array source's values widened to double / narrowed to int32 (a mesh's positions and faces; both read whole, once)
std::vector<double> doubles_of(const cl::ArraySource& src) {
  const auto bytes = src.read();
  std::vector<double> out(static_cast<std::size_t>(src.size()));
  const std::string dt = src.dtype();
  for (std::size_t k = 0; k < out.size(); ++k) {
    if (dt == "float64") std::memcpy(&out[k], bytes.data() + 8 * k, 8);
    else if (dt == "float32") { float f; std::memcpy(&f, bytes.data() + 4 * k, 4); out[k] = f; }
    else throw std::invalid_argument("values of dtype " + dt + " where float32 or float64 are read");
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

std::vector<std::string> roles(const std::string& operation, const Json& arguments, const Find& find) {
  if (operation == "filterbank_design") {
    std::vector<std::int64_t> members;
    if (arguments.contains("members") && arguments["members"].is_array()) members = members_of(arguments, std::numeric_limits<std::int64_t>::max());
    else if (find && arguments.contains("manifold") && arguments["manifold"].is_string()) {   // every member: the bank's size, from the manifold's attributes
      try {
        const auto m = std::dynamic_pointer_cast<cl::Manifold>(find(arguments["manifold"].get<std::string>()));
        if (m) members = members_of(arguments, filterbank_of(m, mode_of(arguments), arguments.value("half_width", 1.0 / 3.0)).size());
      } catch (const std::exception&) {}   // refused when applied, with the reason
    }
    std::vector<std::string> r;
    if (arguments.value("lines", Json::array()).size() > 1) r.push_back("on");   // a product's spectral points: the product of the lines
    for (const auto k : members) r.push_back("filter_" + std::to_string(k));
    return r;
  }
  if (operation == "analytic_surface") return {"surface"};
  if (operation == "exterior_calculus") return {"triangulation", "d0", "d1", "hodge0", "hodge1", "hodge2", "hodge1Inverse"};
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
  auto line = cl::Manifold::points(cl::memory_source(h.mu, {K}), stem, Json(), id_of(a, "line"));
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
                               cs.is_object() && cs.contains("name") ? cs : Json(), id_of(a, "triangulation"), cl::memory_source(h.edges, {nE, 2}));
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
  made.push_back(cl::Operator::made(line, to, std::move(values), stem + "_eigenvectors", "0", "0+1+2", "scalar", id_of(a, "eigenvectors")));
  return made;
}

Made filterbank_design(const std::shared_ptr<cl::Manifold>& manifold, const std::vector<std::shared_ptr<cl::Instance>>& lines, const Json& a) {
  if (!manifold) throw std::invalid_argument("filterbank_design: `manifold` is a manifold");
  const Filterbank bank = filterbank_of(manifold, mode_of(a), a.value("half_width", 1.0 / 3.0));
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
                                             cl::memory_source(std::move(edges), {nE, 2}));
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
  return made;
}

namespace {
double number_named(const Json& a, const char* key, std::optional<double> fallback) {
  if (!a.contains(key) || a[key].is_null()) {
    if (fallback) return *fallback;
    throw std::invalid_argument(std::string("analytic_surface: `") + key + "` is required");
  }
  if (!a[key].is_number()) throw std::invalid_argument(std::string("analytic_surface: `") + key + "` is a number");
  return a[key].get<double>();
}
std::int64_t whole_named(const Json& a, const char* key) {
  const double x = number_named(a, key, std::nullopt);
  if (!std::isfinite(x) || x != std::floor(x) || std::abs(x) > 1e9) throw std::invalid_argument(std::string("analytic_surface: `") + key + "` is a whole number");
  return static_cast<std::int64_t>(x);
}
}  // namespace

Json analytic_surface_parameters(const Json& a) {
  const std::string shape = a.contains("shape") && a["shape"].is_string() ? a["shape"].get<std::string>() : std::string();
  if (shape == "sphere") return Json{{"shape", "sphere"}, {"subdivisions", whole_named(a, "subdivisions")}, {"radius", number_named(a, "radius", 1.0)}};
  if (shape == "plane")
    return Json{{"shape", "plane"}, {"vertices_x", whole_named(a, "vertices_x")}, {"vertices_y", whole_named(a, "vertices_y")},
                {"width_x", number_named(a, "width_x", std::nullopt)}, {"width_y", number_named(a, "width_y", std::nullopt)}};
  throw std::invalid_argument("analytic_surface: `shape` is sphere or plane, not '" + shape + "'");
}

std::string analytic_surface_id(const Json& a) {
  const Json parameters = analytic_surface_parameters(a);
  return io::made_id(io::derivation_id("L-M26", {}, parameters, "analytic_surface 1"), "surface");
}

Made analytic_surface(const Json& a) {
  const Json p = analytic_surface_parameters(a);
  const std::string shape = p["shape"].get<std::string>();
  geometry::analytic::AnalyticSurface mesh;
  if (shape == "sphere") {
    const auto k = p["subdivisions"].get<std::int64_t>();
    if (k < 0 || k > geometry::analytic::kMaxSphereSubdivisions) throw std::invalid_argument("sphere: subdivisions is a whole number from 0 to " + std::to_string(geometry::analytic::kMaxSphereSubdivisions));
    mesh = geometry::analytic::sphere(static_cast<int>(k), p["radius"].get<double>());
  } else {
    const auto nx = p["vertices_x"].get<std::int64_t>(), ny = p["vertices_y"].get<std::int64_t>();
    if (nx < 2 || ny < 2 || nx > 1000000 || ny > 1000000) throw std::invalid_argument("plane: at least two vertices along x and along y, at most 1,000,000");
    mesh = geometry::analytic::plane(static_cast<int>(nx), static_cast<int>(ny), p["width_x"].get<double>(), p["width_y"].get<double>());
  }
  const std::string name = a.contains("name") && a["name"].is_string() && !a["name"].get<std::string>().empty() ? a["name"].get<std::string>() : shape;
  const std::int64_t V = mesh.n_vertices(), F = mesh.n_faces();
  Made made;
  made.push_back(cl::Manifold::surface(cl::memory_source(std::move(mesh.positions), {V, 3}), cl::memory_source(std::move(mesh.faces), {F, 3}), name, nullptr, Json(), Json(),
                                       id_of(a, "surface")));
  return made;
}

}  // namespace nxr::session::makes
