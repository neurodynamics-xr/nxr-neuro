// A distance selection resolved on any manifold (distance_selection.h).
#include "distance_selection.h"

#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>

#include "nxr/exterior_calculus/volume_complex.h"
#include "nxr/exterior_calculus/volume_heat_distance.h"
#include "nxr/geometry/heat_distance.h"
#include "nxr/geometry/surface_arrays.h"
#include "nxr/grids/product_distance.h"

namespace nxr::session {

namespace cl = io::classes;
namespace hd = geometry::heat_distance;
using Json = io::Json;

namespace {

[[noreturn]] void refuse(const std::string& why) { throw std::invalid_argument("a distance selection: " + why); }

std::vector<double> doubles(const cl::ArraySource& src) {
  const auto bytes = src.read();
  std::vector<double> out(static_cast<std::size_t>(src.size()));
  const std::string dt = src.dtype();
  for (std::size_t k = 0; k < out.size(); ++k) {
    if (dt == "float64") std::memcpy(&out[k], bytes.data() + 8 * k, 8);
    else if (dt == "float32") { float f; std::memcpy(&f, bytes.data() + 4 * k, 4); out[k] = f; }
    else if (dt == "int32") { std::int32_t v; std::memcpy(&v, bytes.data() + 4 * k, 4); out[k] = v; }
    else if (dt == "int64") { std::int64_t v; std::memcpy(&v, bytes.data() + 8 * k, 8); out[k] = static_cast<double>(v); }
    else refuse("values of dtype " + dt + " where float32, float64, int32 or int64 are read");
  }
  return out;
}

// a length unit's metres (nothing for a unit that is no length)
std::optional<double> metres_of(const std::string& unit) {
  static const std::map<std::string, double> lengths{{"m", 1.0}, {"cm", 1e-2}, {"mm", 1e-3}, {"um", 1e-6}, {"\xc2\xb5m", 1e-6}, {"km", 1e3}};
  const auto it = lengths.find(unit);
  return it == lengths.end() ? std::nullopt : std::optional<double>(it->second);
}

std::int64_t elements_of(const cl::Manifold& m) {
  const Json n = m.property("n_vertices");
  if (!n.is_number_integer()) refuse("'" + m.name() + "' records no count of elements");
  return n.get<std::int64_t>();
}

// the heat method's options, each stated in the distance (none defaulted); `solve` (factor, the default, or iterative) chooses how its systems are solved, and
// the iterative solve states its `tolerance` (the relative residual) and `max_iterations`
hd::SolveOptions solve_options(const Json& distance) {
  hd::SolveOptions o;
  if (!distance.contains("solve")) {
    if (distance.contains("tolerance") || distance.contains("max_iterations")) refuse("`tolerance` and `max_iterations` belong to `solve` = iterative");
    return o;
  }
  if (!distance["solve"].is_string()) refuse("the heat method's `solve` is factor or iterative");
  o.method = hd::solveMethodOf(distance["solve"].get<std::string>());
  if (o.method == hd::SolveOptions::Method::iterative) {
    if (!distance.contains("tolerance") || !distance["tolerance"].is_number()) refuse("the iterative solve's `tolerance` (the relative residual) is stated");
    if (!distance.contains("max_iterations") || !distance["max_iterations"].is_number_integer()) refuse("the iterative solve's `max_iterations` is stated");
    o.tolerance = distance["tolerance"].get<double>();
    o.maxIterations = distance["max_iterations"].get<int>();
  } else if (distance.contains("tolerance") || distance.contains("max_iterations")) refuse("`tolerance` and `max_iterations` belong to `solve` = iterative");
  return o;
}

// the distance of one source from a solver; an iterative solve that misses its tolerance is a refusal
Eigen::VectorXd one_source(const hd::Solver& solver, std::int64_t centre) {
  try { return solver.distances({{static_cast<std::int32_t>(centre)}}).col(0); }
  catch (const std::runtime_error& e) { refuse(e.what()); }
}

hd::Solver heat_solver(hd::HeatComplex complex, const Json& distance) {
  if (!distance.contains("time_coefficient") || !distance["time_coefficient"].is_number())
    refuse("the heat method's `time_coefficient` (t = c h^2, h the mean edge length) is stated");
  if (!distance.contains("boundary") || !distance["boundary"].is_string()) refuse("the heat method's `boundary` (neumann, dirichlet or average) is stated");
  if (!distance.contains("mass") || !distance["mass"].is_string()) refuse("the heat method's `mass` (lumped or consistent) is stated");
  return hd::Solver(std::move(complex), distance["time_coefficient"].get<double>(), hd::boundaryOf(distance["boundary"].get<std::string>()),
                    hd::massOf(distance["mass"].get<std::string>()), solve_options(distance));
}

// one manifold's (not a product's) distance from its element `centre`, in its own coordinates' unit
Eigen::VectorXd own_distance(const cl::Manifold& m, std::int64_t centre, const Json& distance) {
  const std::int64_t n = elements_of(m);
  if (centre < 0 || centre >= n) refuse("the centre " + std::to_string(centre) + " is not one of the " + std::to_string(n) + " elements of '" + m.name() + "'");
  const std::string kind = m.kind().value_or(""), topology = m.property("topology_kind").is_string() ? m.property("topology_kind").get<std::string>() : "";
  if (const Json dims = m.property("dimensions"); dims.is_array() && !dims.empty() && (kind == "line" || topology == "lattice" || kind == "volume") && topology != "simplicial") {
    // a regular lattice (a line, a volume): the Euclidean distance between its points, the first axis fastest
    Eigen::VectorXd d = Eigen::VectorXd::Zero(n);
    std::vector<std::int64_t> count, stride;
    std::vector<double> spacing;
    std::int64_t s = 1;
    for (const auto& a : dims) { count.push_back(a.value("n", std::int64_t(1))); spacing.push_back(a.value("spacing", 1.0)); stride.push_back(s); s *= count.back(); }
    if (s != n) refuse("'" + m.name() + "''s axes count " + std::to_string(s) + " points, not its " + std::to_string(n));
    for (std::int64_t e = 0; e < n; ++e) {
      double q = 0;
      for (std::size_t a = 0; a < count.size(); ++a) {
        const double step = static_cast<double>((e / stride[a]) % count[a] - (centre / stride[a]) % count[a]) * spacing[a];
        q += step * step;
      }
      d[e] = std::sqrt(q);
    }
    return d;
  }
  if (kind == "points" || topology == "none") {   // no metric: the centre alone
    Eigen::VectorXd d = Eigen::VectorXd::Constant(n, std::numeric_limits<double>::infinity());
    d[centre] = 0;
    return d;
  }
  if (kind == "surface") {   // the heat method on the operator mesh (the intrinsic Delaunay triangulation)
    const auto positions = m.array("positions"), faces = m.array("faces");
    if (!positions || !faces) refuse("'" + m.name() + "' holds no positions or faces");
    const std::vector<double> P = doubles(*positions), F = doubles(*faces);
    std::vector<std::int32_t> triangles(F.begin(), F.end());
    const auto arrays = geometry::surfaceArrays(P.data(), static_cast<int>(P.size() / 3), triangles.data(), static_cast<int>(triangles.size() / 3));
    return one_source(heat_solver(hd::fromSurface(arrays, false), distance), centre);
  }
  if (kind == "volume" && topology == "simplicial") {   // a tetrahedral mesh: the heat method on its volume complex, with the metric named
    if (!distance.contains("metric") || !distance["metric"].is_string()) refuse("on a tetrahedral mesh the heat method's `metric` (circumcentric or whitney) is stated");
    const auto positions = m.array("positions"), tetrahedra = m.array("volumes");
    if (!positions || !tetrahedra) refuse("'" + m.name() + "' holds no positions or tetrahedra");
    const std::vector<double> P = doubles(*positions), T = doubles(*tetrahedra);
    geometry::volume::Positions placed(static_cast<Eigen::Index>(P.size() / 3), 3);
    for (std::size_t k = 0; k < P.size(); ++k) placed(static_cast<Eigen::Index>(k / 3), static_cast<Eigen::Index>(k % 3)) = P[k];
    const std::vector<std::int32_t> cells(T.begin(), T.end());
    const auto complex = geometry::volume::tetrahedralComplex(placed, cells);
    return one_source(heat_solver(hd::fromVolume(complex, hd::metricOf(distance["metric"].get<std::string>())), distance), centre);
  }
  refuse("no distance on '" + m.name() + "' (kind " + (kind.empty() ? "unknown" : kind) + ", topology " + (topology.empty() ? "unknown" : topology) + ")");
}

}  // namespace

std::vector<std::int64_t> distance_elements(const cl::Manifold& manifold, const Json& distance,
                                            const std::function<std::shared_ptr<cl::Instance>(const std::string& id)>& object) {
  if (!distance.is_object()) refuse("{centre, radius, unit, ...}, not " + distance.dump());
  if (!distance.contains("centre") || !distance["centre"].is_number_integer()) refuse("`centre` is an element of the manifold");
  if (!distance.contains("radius") || !distance["radius"].is_number()) refuse("`radius` is a number");
  const std::int64_t centre = distance["centre"].get<std::int64_t>();
  const double radius = distance["radius"].get<double>();
  const std::string unit = distance.value("unit", std::string());
  const auto by = manifold.made_by();
  std::vector<std::shared_ptr<cl::Manifold>> factors;
  if (by) factors = by->of;
  // each factor's scale into metres: its own length unit, else a placement of it; the radius in metres
  const Json units = manifold.property("factor_units");
  std::map<std::string, std::shared_ptr<cl::Operator>> placed;
  for (const auto& p : distance.value("placements", Json::array())) {
    auto op = p.is_string() ? std::dynamic_pointer_cast<cl::Operator>(object(p.get<std::string>())) : nullptr;
    if (!op || op->row().value("kind", std::string()) != "placement") refuse("`placements` names placements (Operator::placement), not " + p.dump());
    placed[op->row().value("from_manifold_id", std::string())] = op;
  }
  if (!by) {   // one manifold: the radius in its coordinates' unit (or another length)
    const std::string own = units.is_array() && !units.empty() && units[0].is_string() ? units[0].get<std::string>() : std::string();
    double r = radius;
    if (!unit.empty() && unit != own) {
      const auto a = metres_of(unit), b = metres_of(own);
      if (!a || !b) refuse("the radius's unit '" + unit + "' is not the unit of '" + manifold.name() + "''s coordinates (" + (own.empty() ? "none recorded" : own) + ")");
      r = radius * *a / *b;
    }
    const Eigen::VectorXd d = own_distance(manifold, centre, distance);
    return selection::within_product_distance({d}, {1.0}, r);
  }
  const auto radius_metres = metres_of(unit);
  if (!radius_metres) refuse("on a product the radius is a length: `unit` m, cm, mm or um, not '" + unit + "'");
  std::vector<Eigen::VectorXd> distances;
  std::vector<double> scales;
  std::int64_t rest = centre, total = 1;
  for (const auto& f : factors) total *= elements_of(*f);
  if (centre < 0 || centre >= total) refuse("the centre " + std::to_string(centre) + " is not one of the " + std::to_string(total) + " elements of '" + manifold.name() + "'");
  for (std::size_t i = 0; i < factors.size(); ++i) {
    const auto& f = factors[i];
    const std::int64_t n = elements_of(*f);
    const std::int64_t own_centre = rest % n;   // the first factor fastest
    rest /= n;
    const std::string own = units.is_array() && i < units.size() && units[i].is_string() ? units[i].get<std::string>() : std::string();
    double scale = 0;
    if (const auto it = placed.find(f->id()); it != placed.end()) {
      const Json axes = it->second->property("placement")["axes"];
      if (!axes.is_array() || axes.size() != 1) refuse("the placement of '" + f->name() + "' has one axis for its distance (a line's)");
      const std::string u = axes[0]["unit"].get<std::string>();
      const auto target = metres_of(u.substr(0, u.find('/')));
      if (!target) refuse("the placement of '" + f->name() + "' is not into a length");
      scale = axes[0]["scale"].get<double>() * *target;
    } else if (const auto m = metres_of(own)) {
      scale = *m;
    } else if (f->kind() == std::optional<std::string>("points") || f->property("topology_kind") == Json("none")) {
      scale = 1;   // points: the centre's point alone
    } else {
      refuse("the factor '" + f->name() + "' is in " + (own.empty() ? "no recorded unit" : "'" + own + "'") +
             ", no length, and no placement names it: place it, or make the box (a selection a factor)");
    }
    distances.push_back(own_distance(*f, own_centre, distance));
    scales.push_back(scale);
  }
  return selection::within_product_distance(distances, scales, radius * *radius_metres);
}

}  // namespace nxr::session
