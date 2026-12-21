// A stored manifold's distance selection resolved (nxr/io/selection_distance.h).
#include "nxr/io/selection_distance.h"

#include <cstring>
#include <map>
#include <optional>
#include <stdexcept>

#include "nxr/core/quantity.h"
#include "nxr/grids/distance_ball.h"

namespace nxr::io::selection {

namespace cl = classes;
namespace sl = nxr::selection;

namespace {

[[noreturn]] void refuse(const std::string& why) { throw std::invalid_argument("a distance selection: " + why); }

// an array's values, read whole, widened to double (float32, float64, int32, int64)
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
  try { return core::unit_factor(unit, "m"); } catch (const std::invalid_argument&) { return std::nullopt; }
}

std::int64_t elements_of(const cl::Manifold& m) {
  const Json n = m.property("n_vertices");
  if (!n.is_number_integer()) refuse("'" + m.name() + "' records no count of elements");
  return n.get<std::int64_t>();
}

// one manifold (not a product) as compute's space, from its attributes and arrays
sl::DistanceSpace space_of(const cl::Manifold& m) {
  sl::DistanceSpace space;
  space.count = elements_of(m);
  const std::string kind = m.kind().value_or(""), topology = m.property("topology_kind").is_string() ? m.property("topology_kind").get<std::string>() : "";
  if (const Json dims = m.property("dimensions"); dims.is_array() && !dims.empty() && (kind == "line" || topology == "lattice" || kind == "volume") && topology != "simplicial") {
    space.kind = sl::DistanceSpace::Kind::lattice;
    for (const auto& a : dims) { space.axis_counts.push_back(a.value("n", std::int64_t(1))); space.axis_spacing.push_back(a.value("spacing", 1.0)); }
  } else if (kind == "points" || topology == "none") {
    space.kind = sl::DistanceSpace::Kind::points;
  } else if (kind == "surface") {
    const auto positions = m.array("positions"), faces = m.array("faces");
    if (!positions || !faces) refuse("'" + m.name() + "' holds no positions or faces");
    space.kind = sl::DistanceSpace::Kind::surface;
    space.positions = doubles(*positions);
    const std::vector<double> f = doubles(*faces);
    space.cells.assign(f.begin(), f.end());
  } else if (kind == "volume" && topology == "simplicial") {
    const auto positions = m.array("positions"), tetrahedra = m.array("volumes");
    if (!positions || !tetrahedra) refuse("'" + m.name() + "' holds no positions or tetrahedra");
    space.kind = sl::DistanceSpace::Kind::tetrahedra;
    space.positions = doubles(*positions);
    const std::vector<double> t = doubles(*tetrahedra);
    space.cells.assign(t.begin(), t.end());
  } else {
    refuse("no distance on '" + m.name() + "' (kind " + (kind.empty() ? "unknown" : kind) + ", topology " + (topology.empty() ? "unknown" : topology) + ")");
  }
  return space;
}

sl::HeatDistanceOptions options_of(const Json& distance) {
  sl::HeatDistanceOptions o;
  const auto number = [&](const char* key, const char* what) -> std::optional<double> {
    if (!distance.contains(key)) return std::nullopt;
    if (!distance[key].is_number()) refuse(std::string("`") + key + "` is a number (" + what + ")");
    return distance[key].get<double>();
  };
  const auto text = [&](const char* key, const char* what) -> std::optional<std::string> {
    if (!distance.contains(key)) return std::nullopt;
    if (!distance[key].is_string()) refuse(std::string("`") + key + "` is " + what);
    return distance[key].get<std::string>();
  };
  o.time_coefficient = number("time_coefficient", "t = c h^2");
  o.boundary = text("boundary", "neumann, dirichlet or average");
  o.mass = text("mass", "lumped or consistent");
  o.metric = text("metric", "circumcentric or whitney");
  o.solve = text("solve", "factor or iterative");
  o.tolerance = number("tolerance", "the relative residual");
  if (distance.contains("max_iterations")) {
    if (!distance["max_iterations"].is_number_integer()) refuse("`max_iterations` is a whole number");
    o.max_iterations = distance["max_iterations"].get<std::int64_t>();
  }
  return o;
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
  const sl::HeatDistanceOptions options = options_of(distance);
  const Json units = manifold.property("factor_units");
  const auto by = manifold.made_by();
  if (!by) {   // one manifold: the radius in its coordinates' unit (or another length)
    const std::string own = units.is_array() && !units.empty() && units[0].is_string() ? units[0].get<std::string>() : std::string();
    double r = radius;
    if (!unit.empty() && unit != own) {
      const auto a = metres_of(unit), b = metres_of(own);
      if (!a || !b) refuse("the radius's unit '" + unit + "' is not the unit of '" + manifold.name() + "''s coordinates (" + (own.empty() ? "none recorded" : own) + ")");
      r = radius * *a / *b;
    }
    return sl::resolve_distance({space_of(manifold)}, centre, r, options);
  }
  // a product: each factor's scale into the radius's unit (metres): its own length unit, else a placement of it
  std::map<std::string, std::shared_ptr<cl::Operator>> placed;
  for (const auto& p : distance.value("placements", Json::array())) {
    auto op = p.is_string() ? std::dynamic_pointer_cast<cl::Operator>(object(p.get<std::string>())) : nullptr;
    if (!op || op->row().value("kind", std::string()) != "placement") refuse("`placements` names placements (Operator::placement), not " + p.dump());
    placed[op->row().value("from_manifold_id", std::string())] = op;
  }
  const auto radius_metres = metres_of(unit);
  if (!radius_metres) refuse("on a product the radius is a length: `unit` m, cm, mm or um, not '" + unit + "'");
  std::vector<sl::DistanceSpace> spaces;
  for (std::size_t i = 0; i < by->of.size(); ++i) {
    const auto& f = by->of[i];
    const std::string own = units.is_array() && i < units.size() && units[i].is_string() ? units[i].get<std::string>() : std::string();
    sl::DistanceSpace space = space_of(*f);
    if (const auto it = placed.find(f->id()); it != placed.end()) {
      const Json axes = it->second->property("placement")["axes"];
      if (!axes.is_array() || axes.size() != 1) refuse("the placement of '" + f->name() + "' has one axis for its distance (a line's)");
      const std::string u = axes[0]["unit"].get<std::string>();
      const auto target = metres_of(u.substr(0, u.find('/')));
      if (!target) refuse("the placement of '" + f->name() + "' is not into a length");
      space.scale = axes[0]["scale"].get<double>() * *target;
    } else if (const auto m = metres_of(own)) {
      space.scale = *m;
    } else if (f->kind() == std::optional<std::string>("points") || f->property("topology_kind") == Json("none")) {
      space.scale = 1;   // points: the centre's point alone
    } else {
      refuse("the factor '" + f->name() + "' is in " + (own.empty() ? "no recorded unit" : "'" + own + "'") +
             ", no length, and no placement names it: place it, or make the box (a selection a factor)");
    }
    spaces.push_back(std::move(space));
  }
  return sl::resolve_distance(spaces, centre, radius * *radius_metres, options);
}

}  // namespace nxr::io::selection
