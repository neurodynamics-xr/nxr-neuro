// nxr::session — the operations on a volume cell complex (volume_operations.h).
#include "volume_operations.h"
#include "operation_callables.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>

#include "nxr/exterior_calculus/lattice_conduction.h"
#include "nxr/exterior_calculus/volume_complex.h"
#include "nxr/exterior_calculus/volume_conduction.h"
#include "nxr/exterior_calculus/volume_field_lines.h"
#include "nxr/io/classes/made_objects.h"
#include "nxr/io/identity.h"

namespace nxr::session::volume_operations {

using Made = Objects;

namespace cl = io::classes;
namespace vc = geometry::volume;
using Object = ObjectFinder;

namespace {

const char* kCalculus = "volume_calculus";

[[noreturn]] void refuse(const std::string& operation, const std::string& why) { throw std::invalid_argument(operation + ": " + why); }

std::string text_of(const Json& a, const char* key, const std::string& operation) {
  if (!a.contains(key) || !a[key].is_string()) refuse(operation, std::string("`") + key + "` is the id of an object");
  return a[key].get<std::string>();
}
bool has(const Json& a, const char* key) { return a.contains(key) && a[key].is_string(); }

std::string metric_of(const Json& a) {
  if (!a.contains("metric") || !a["metric"].is_string()) refuse(kCalculus, "`metric` is circumcentric, barycentric or whitney (no default)");
  const std::string m = a["metric"].get<std::string>();
  if (m != "circumcentric" && m != "barycentric" && m != "whitney") refuse(kCalculus, "`metric` is circumcentric, barycentric or whitney, not " + m);
  return m;
}

// an array's values as doubles (float32, float64, int32, int64)
std::vector<double> doubles(const cl::ArraySource& a) {
  const auto bytes = a.read();
  const std::string dt = a.dtype();
  const auto n = static_cast<std::size_t>(a.size());
  std::vector<double> out(n);
  auto from = [&](auto zero) {
    using S = decltype(zero);
    for (std::size_t k = 0; k < n; ++k) { S v; std::memcpy(&v, bytes.data() + k * sizeof(S), sizeof(S)); out[k] = static_cast<double>(v); }
  };
  if (dt == "float64") from(double{});
  else if (dt == "float32") from(float{});
  else if (dt == "int32") from(std::int32_t{});
  else if (dt == "int64") from(std::int64_t{});
  else throw std::invalid_argument("an array of " + dt + " where numbers are read");
  return out;
}

// ── the volume conductor on a tetrahedral mesh (compute's nxr/exterior_calculus/volume_conduction.h)
const char* kExpand = "expand_labelling";
const char* kConduction = "volume_conduction";
const char* kReadPoints = "volume_read_points";
const char* kBiotSavart = "volume_biot_savart";
namespace vcd = geometry::volume_conduction;
namespace vfl = geometry::volume_field_lines;
const char* kStreamlines = "volume_streamlines";
// the magnetic lines' lattice (volume_streamlines field grid): its spacing and padding, mm, by default (see the operation's test for the accuracy at each spacing)
constexpr double kGridSpacing = 3, kGridPadding = 20;
// the direct sum takes a tetrahedron in closed form when its centroid is within this many of its longest edges of the point (its point element beyond)
constexpr double kExactWithin = 5;
constexpr double kGridExactWithin = 0;   // lattice spacings: the grid's near-field correction (#464) off by default; its cost and accuracy a radius in test_volume_lines_operations
const char* kSeeds = "volume_seeds";

std::vector<double> numbers_of(const Json& a, const char* key, const std::string& operation, std::size_t count, const char* meaning) {
  if (!a.contains(key) || !a[key].is_array() || a[key].empty() || (count > 0 && a[key].size() != count)) refuse(operation, std::string("`") + key + "` is a list of numbers (no default): " + meaning);
  std::vector<double> out;
  for (const auto& x : a[key]) {
    if (!x.is_number()) refuse(operation, std::string("`") + key + "` holds numbers: " + meaning);
    out.push_back(x.get<double>());
  }
  return out;
}
double number_of(const Json& a, const char* key, const std::string& operation, const char* meaning) {
  if (!a.contains(key) || !a[key].is_number()) refuse(operation, std::string("`") + key + "` is a number (no default): " + meaning);
  return a[key].get<double>();
}
std::shared_ptr<cl::Field> field_of(const Object& object, const Json& a, const char* key, const std::string& operation) {
  const auto f = std::dynamic_pointer_cast<cl::Field>(object(text_of(a, key, operation)));
  if (!f || !f->array("values")) refuse(operation, std::string("`") + key + "` is a field with values");
  return f;
}
std::shared_ptr<cl::Manifold> manifold_under(const std::shared_ptr<cl::Field>& field) {
  const cl::Related related = field->relation("manifold");
  const auto on = std::get_if<std::shared_ptr<cl::Manifold>>(&related);
  return on ? *on : nullptr;
}
int rank_of(const std::shared_ptr<cl::Field>& field) {
  const Json cells = field->property("cells");
  if (cells.is_object() && cells.contains("parts") && cells["parts"].is_array() && !cells["parts"].empty()) return cells["parts"][0].value("rank", 0);
  return 0;
}
// a tetrahedral mesh: its positions [n x 3] and tetrahedra [m x 4]
struct Tetrahedra {
  std::shared_ptr<cl::Manifold> manifold;
  std::vector<double> positions;
  std::vector<std::int32_t> tetrahedra;
};
Tetrahedra tetrahedra_of(const std::shared_ptr<cl::Instance>& object, const std::string& operation, const char* role) {
  Tetrahedra t;
  t.manifold = std::dynamic_pointer_cast<cl::Manifold>(object);
  if (!t.manifold || t.manifold->kind() != std::optional<std::string>("volume") || t.manifold->property("topology_kind") != Json("simplicial"))
    refuse(operation, std::string("`") + role + "` is a tetrahedral mesh (a volume of topology simplicial)");
  const auto positions = t.manifold->array("positions"), tetrahedra = t.manifold->array("volumes");
  if (!positions || !tetrahedra) refuse(operation, "`" + std::string(role) + "` (" + t.manifold->name() + ") holds no positions or tetrahedra");
  t.positions = doubles(*positions);
  const std::vector<double> T = doubles(*tetrahedra);
  t.tetrahedra.assign(T.begin(), T.end());
  return t;
}
Json expand_parameters(const Json& a) {
  Json p{{"values", numbers_of(a, "values", kExpand, 0, "one value a code of the labelling, code 0 first")}};
  if (!a.contains("unit") || !a["unit"].is_string()) refuse(kExpand, "`unit` is the values' unit (a text; no default)");
  p["unit"] = a["unit"];
  return p;
}
// an optional number or flag with its default, stated back in the derivation
double number_or(const Json& a, const char* key, double fallback, const char* meaning) {
  if (!a.contains(key)) return fallback;
  if (!a[key].is_number()) refuse(kConduction, std::string("`") + key + "` is a number: " + meaning);
  return a[key].get<double>();
}
bool flag_or(const Json& a, const char* key, bool fallback, const char* meaning) {
  if (!a.contains(key)) return fallback;
  if (!a[key].is_boolean()) refuse(kConduction, std::string("`") + key + "` is true or false: " + meaning);
  return a[key].get<bool>();
}
Json conduction_parameters(const Json& a) {
  Json p{{"dipole_position", numbers_of(a, "dipole_position", kConduction, 3, "the dipole's position, mm")},
         {"dipole_moment", numbers_of(a, "dipole_moment", kConduction, 3, "the dipole's moment, A.m")},
         {"tolerance", number_of(a, "tolerance", kConduction, "the relative residual the conjugate gradients stop at")},
         {"max_iterations", number_of(a, "max_iterations", kConduction, "the most conjugate-gradient iterations")}};
  std::string source = "saint_venant";   // the default: the most accurate of the four over the nested-sphere comparison (volume_conduction.h)
  if (a.contains("source")) {
    if (!a["source"].is_string()) refuse(kConduction, "`source` is the source model: saint_venant (default), partial_integration, multipolar_venant or subtraction");
    source = a["source"].get<std::string>();
  }
  try {
    vcd::sourceOf(source);
  } catch (const std::invalid_argument& e) {
    refuse(kConduction, e.what());
  }
  p["source"] = source;
  const vcd::VenantOptions venant;
  if (source == "saint_venant" || source == "multipolar_venant") {
    p["reference_length"] = number_or(a, "reference_length", venant.referenceLength, "the Venant moments' length scale, mm (default 20)");
    p["weighting_exponent"] = number_or(a, "weighting_exponent", venant.weightingExponent, "the exponent of the monopoles' distance weights (default 1)");
    p["relaxation"] = number_or(a, "relaxation", venant.relaxation, "the weight of the monopoles' size against the moments' misfit (default 1e-6)");
    p["restrict"] = flag_or(a, "restrict", venant.restrict, "monopoles only on the tetrahedra of the dipole's conductivity (default true)");
    if (source == "saint_venant") {
      p["moments"] = number_or(a, "moments", venant.moments, "each axis's exponent below it (default 3: orders 0, 1 and 2)");
      p["mixed_moments"] = flag_or(a, "mixed_moments", venant.mixedMoments, "moments of exponents on several axes at once (default true)");
    }
  } else if (source == "subtraction") {
    p["boundary_quadrature"] = number_or(a, "boundary_quadrature", 4, "the Gauss points an axis on each boundary face (default 4)");
  }
  return p;
}
// volume_read_points' option: how far outside the mesh a point is still read (at the nearest point of the nearest tetrahedron), mm; 0 (the default): NaN outside
double outside_distance_of(const Json& a) {
  if (!a.contains("outside_distance")) return 0;
  if (!a["outside_distance"].is_number() || a["outside_distance"].get<double>() < 0) refuse(kReadPoints, "`outside_distance` is a distance in mm, 0 or more (default 0: NaN outside the mesh)");
  return a["outside_distance"].get<double>();
}
Json read_points_parameters(const Json& a) { return Json{{"outside_distance", outside_distance_of(a)}}; }
Json biot_savart_parameters(const Json& a) {
  Json p{{"permeability", number_of(a, "permeability", kBiotSavart, "mu_0, T.m/A")}};
  if (a.contains("dipole_position") || a.contains("dipole_moment") || a.contains("conductivity")) {   // the primary current's own element, added
    p["dipole_position"] = numbers_of(a, "dipole_position", kBiotSavart, 3, "the primary dipole's position, mm (with dipole_moment)");
    p["dipole_moment"] = numbers_of(a, "dipole_moment", kBiotSavart, 3, "the primary dipole's moment, A.m (with dipole_position)");
  }
  if (a.contains("conductivity")) {   // the current is a subtraction's correction current: the unbounded dipole's currents added through the interfaces
    if (a.contains("boundary_quadrature") && !a["boundary_quadrature"].is_number()) refuse(kBiotSavart, "`boundary_quadrature` is a number (default 4)");
    p["boundary_quadrature"] = a.value("boundary_quadrature", 4.0);
  }
  return p;
}

Made expand_run(const Object& object, const Json& a, const Json& ids) {
  const Json p = expand_parameters(a);
  const auto labelling = field_of(object, a, "labelling", kExpand);
  const auto on = manifold_under(labelling);
  if (!on) refuse(kExpand, "`labelling` lies on no manifold");
  const std::vector<double> codes = doubles(*labelling->array("values"));
  const auto values = p["values"].get<std::vector<double>>();
  std::vector<double> out(codes.size());
  for (std::size_t k = 0; k < codes.size(); ++k) {
    const auto c = static_cast<std::int64_t>(codes[k]);
    if (c >= static_cast<std::int64_t>(values.size())) refuse(kExpand, "`values` has " + std::to_string(values.size()) + " values; the labelling has the code " + std::to_string(c));
    out[k] = c < 0 ? std::numeric_limits<double>::quiet_NaN() : values[static_cast<std::size_t>(c)];
  }
  const auto n = static_cast<std::int64_t>(out.size());
  return {cl::Field::made(on, cl::memory_source(std::move(out), {n}), labelling->name() + " expanded", "scalar", p["unit"].get<std::string>(), ids["values"].get<std::string>(),
                          rank_of(labelling))};
}

// the conductivity on the mesh's tetrahedra (a field of one value a tetrahedron)
std::vector<double> conductivity_of(const Object& object, const Json& a, const std::string& operation, const Tetrahedra& mesh) {
  const auto field = field_of(object, a, "conductivity", operation);
  const auto on = manifold_under(field);
  if (!on || on->id() != mesh.manifold->id()) refuse(operation, "`conductivity` (" + field->name() + ") lies on another manifold than the mesh");
  std::vector<double> sigma = doubles(*field->array("values"));
  if (sigma.size() != mesh.tetrahedra.size() / 4) refuse(operation, "`conductivity` has one value a tetrahedron (" + std::to_string(mesh.tetrahedra.size() / 4) + ")");
  for (auto& x : sigma) if (std::isnan(x)) x = 0;
  return sigma;
}

Made conduction_run(const Object& object, const Json& a, const Json& ids) {
  const Json p = conduction_parameters(a);
  const Tetrahedra mesh = tetrahedra_of(object(text_of(a, "manifold", kConduction)), kConduction, "manifold");
  const std::vector<double> sigma = conductivity_of(object, a, kConduction, mesh);
  const auto n0 = static_cast<std::int64_t>(mesh.positions.size() / 3), n3 = static_cast<std::int64_t>(mesh.tetrahedra.size() / 4);
  const auto position = p["dipole_position"].get<std::vector<double>>(), moment = p["dipole_moment"].get<std::vector<double>>();
  const vcd::Source source = vcd::sourceOf(p["source"].get<std::string>());
  const vcd::Triple r0{position[0], position[1], position[2]}, Q{moment[0], moment[1], moment[2]};
  std::vector<double> rhs, current, gradient_integrals;
  vcd::ConductionSolution solved;
  double unbounded_conductivity = 0;
  try {
    const Eigen::SparseMatrix<double> K = vcd::stiffness(mesh.positions, mesh.tetrahedra, sigma);
    const vcd::Locator locator(mesh.positions, mesh.tetrahedra);
    if (source == vcd::Source::partial_integration) {
      rhs = vcd::dipoleSource(locator, mesh.tetrahedra, n0, r0, Q);
    } else if (source == vcd::Source::subtraction) {
      const vcd::VertexStar star = vcd::vertexStar(mesh.tetrahedra, n0);
      vcd::SubtractionSource made = vcd::subtractionSource(locator, mesh.positions, mesh.tetrahedra, sigma, star, r0, Q, p["boundary_quadrature"].get<int>());
      rhs = std::move(made.rhs);
      gradient_integrals = std::move(made.gradientIntegrals);
      unbounded_conductivity = made.conductivity;
    } else {
      vcd::VenantOptions o;
      o.referenceLength = p["reference_length"].get<double>();
      o.weightingExponent = p["weighting_exponent"].get<int>();
      o.relaxation = p["relaxation"].get<double>();
      o.restrict = p["restrict"].get<bool>();
      if (p.contains("moments")) { o.moments = p["moments"].get<int>(); o.mixedMoments = p["mixed_moments"].get<bool>(); }
      const vcd::VertexStar star = vcd::vertexStar(mesh.tetrahedra, n0);
      rhs = vcd::venantSource(locator, mesh.positions, mesh.tetrahedra, sigma, star, r0, Q, source == vcd::Source::multipolar_venant, o);
    }
    solved = vcd::solveStiffness(K, rhs, p["tolerance"].get<double>(), p["max_iterations"].get<int>());
  } catch (const std::invalid_argument& e) {
    refuse(kConduction, e.what());
  }
  current = vcd::cellCurrents(mesh.positions, mesh.tetrahedra, sigma, solved.potential, gradient_integrals);
  std::vector<double> correction;   // the subtraction's correction current -sigma grad w, before u_inf is added
  if (source == vcd::Source::subtraction) correction = vcd::cellCurrents(mesh.positions, mesh.tetrahedra, sigma, solved.potential);
  if (source == vcd::Source::subtraction) {   // phi = u_inf + w on the conductor's vertices
    const std::vector<double> unbounded = vcd::unboundedPotential(mesh.positions, r0, Q, unbounded_conductivity);
    for (std::size_t v = 0; v < unbounded.size(); ++v)
      if (!std::isnan(solved.potential[v])) solved.potential[v] += unbounded[v];
  }
  char solve[240];
  std::snprintf(solve, sizeof solve, "potential (source %s; conjugate gradients: %d iterations, relative residual %.2e, %lld conductor vertices)", vcd::sourceName(source),
                solved.iterations, solved.relativeResidual, static_cast<long long>(solved.conductorVertices));
  const auto& on = mesh.manifold;
  Made made;
  made.push_back(cl::Field::made(on, cl::memory_source(std::move(rhs), {n0}), "source density", "scalar", "A", ids["source_density"].get<std::string>(), 0));
  made.push_back(cl::Field::made(on, cl::memory_source(std::move(solved.potential), {n0}), solve, "scalar", "V", ids["potential"].get<std::string>(), 0));
  made.push_back(cl::Field::made(on, cl::memory_source(std::move(current), {n3, 3}), "volume current", "vector3", "A/m^2", ids["volume_current"].get<std::string>(), 3));
  if (source == vcd::Source::subtraction)
    made.push_back(cl::Field::made(on, cl::memory_source(std::move(correction), {n3, 3}), "correction current (subtraction: -sigma grad w)", "vector3", "A/m^2",
                                   ids["correction_current"].get<std::string>(), 3));
  return made;
}

std::vector<double> positions_of(const std::shared_ptr<cl::Instance>& object, const std::string& operation, const char* role) {
  const auto m = std::dynamic_pointer_cast<cl::Manifold>(object);
  if (!m || !m->array("positions")) refuse(operation, std::string("`") + role + "` is a manifold with positions");
  return doubles(*m->array("positions"));
}

Made read_points_run(const Object& object, const Json& a, const Json& ids) {
  const auto field = field_of(object, a, "field", kReadPoints);
  const Tetrahedra mesh = tetrahedra_of(manifold_under(field), kReadPoints, "field's manifold");
  if (rank_of(field) != 0) refuse(kReadPoints, "`field` lies on the mesh's vertices (a 0-form)");
  const std::vector<double> values = doubles(*field->array("values"));
  if (values.size() != mesh.positions.size() / 3) refuse(kReadPoints, "`field` has one value a vertex of the mesh");
  const auto target = std::dynamic_pointer_cast<cl::Manifold>(object(text_of(a, "points", kReadPoints)));
  const std::vector<double> at = positions_of(target, kReadPoints, "points");
  const vcd::Locator locator(mesh.positions, mesh.tetrahedra);
  std::vector<std::uint8_t> held;
  std::vector<double> read = vcd::readAtPoints(locator, mesh.tetrahedra, values, at, outside_distance_of(a), &held);
  const std::string unit = field->property("unit").is_string() ? field->property("unit").get<std::string>() : std::string();
  const auto n = static_cast<std::int64_t>(at.size() / 3);
  std::vector<double> mask(held.begin(), held.end());
  Made made;
  made.push_back(cl::Field::made(target, cl::memory_source(std::move(read), {n}), field->name() + " at points", "scalar", unit, ids["values"].get<std::string>()));
  made.push_back(cl::Field::made(target, cl::memory_source(std::move(mask), {n}), "inside the mesh", "scalar", "", ids["inside"].get<std::string>()));
  return made;
}

// the magnetic field of a current on the mesh, read at any points: the tetrahedra's current elements (made once), the primary dipole's own element when it is given,
// and for the subtraction (a `conductivity` is given) the unbounded dipole's currents through the interfaces, as elements too (made once). Two ways to sum the
// elements (L-M33): DIRECT, the Biot-Savart sum over every element at every point (O(E) a point); GRID, the elements deposited once on a lattice of `spacing`
// mm round them and the points (lattice_conduction::depositElements: O(E)), A = mu_0 G * J by the FFT on twice the lattice, B = dA on its faces (O(N log N) for N lattice
// cells), then a trilinear read a point (O(1)). The lattice is built once a call and covers the elements, the dipole and the points given to `use_grid`, with `padding` mm more;
// a point beyond it (less than one cell in from its border) has NO value: it is reported undefined, never summed directly (the sum is O(E) a point: 2 ms a point on a
// head of 10^6 tetrahedra). The primary dipole's field is exact either way.
namespace lcd = geometry::lattice_conduction;
struct Magnetic {
  vcd::CurrentElements elements;
  double permeability = 0;
  double exact_within = 0;   // the direct sum: tetrahedra within this many of their longest edges of a point in closed form (vcd::fieldOfElements)
  bool dipole = false;
  vcd::Triple position{}, moment{};
  bool grid = false;
  lcd::Lattice lattice;
  std::vector<double> flux;   // B through the lattice's faces, Wb
  double low[3]{}, high[3]{};  // where the grid is read
  // the field on the lattice, once: the elements' box (and `also`, mm [P x 3]: the seeds) with `padding` mm more each side
  double grid_exact_within = 0;   // the grid: tetrahedra within this many spacings of a point read in closed form, their share of the grid removed (#464)
  void use_grid(double spacing, double padding, const std::vector<double>& also, double exact_cells = 0) {
    grid_exact_within = exact_cells;
    vcd::Triple lo{1e300, 1e300, 1e300}, hi{-1e300, -1e300, -1e300};
    const auto take = [&](const double* x, double scale) {
      for (int a = 0; a < 3; ++a) { lo[a] = std::min(lo[a], x[a] * scale); hi[a] = std::max(hi[a], x[a] * scale); }
    };
    for (std::size_t e = 0; e < elements.centre.size() / 3; ++e) take(&elements.centre[3 * e], 1e3);
    for (std::size_t q = 0; q < also.size() / 3; ++q) take(&also[3 * q], 1);
    if (dipole) take(position.data(), 1);
    if (!(hi[0] >= lo[0])) return;   // nothing to hold: no element and no point
    lattice = lcd::latticeAround(lo, hi, spacing, padding + spacing);   // one cell more, so the box's own points are read in the lattice
    flux = lcd::d1(lattice, lcd::freeSpacePotential(lattice, lcd::depositElements(lattice, elements.element, elements.centre), permeability));
    for (int a = 0; a < 3; ++a) {
      low[a] = lattice.origin[a] + lattice.spacing[a];
      high[a] = lattice.origin[a] + static_cast<double>(lattice.counts[a] - 2) * lattice.spacing[a];
    }
    grid = true;
  }
  // B at `points` (mm [P x 3]). With the grid, a point outside it is not summed: `defined` (when given) is 0 there and its B 0; without `defined` such a point is refused.
  std::vector<double> at(const std::vector<double>& points, std::vector<std::uint8_t>* defined = nullptr) const {
    std::vector<double> B;
    const std::size_t count = points.size() / 3;
    if (defined) defined->assign(count, 1);
    if (!grid) {
      B = vcd::fieldOfElements(elements, points, permeability, exact_within);
    } else {
      std::vector<double> in;
      std::vector<std::size_t> in_at;
      for (std::size_t q = 0; q < count; ++q) {
        const double* x = &points[3 * q];
        const bool inside = x[0] >= low[0] && x[0] <= high[0] && x[1] >= low[1] && x[1] <= high[1] && x[2] >= low[2] && x[2] <= high[2];
        if (inside) {
          in.insert(in.end(), {x[0], x[1], x[2]});
          in_at.push_back(q);
        } else if (defined) {
          (*defined)[q] = 0;
        } else {
          throw std::invalid_argument("a point lies outside the lattice the field was summed on");
        }
      }
      B.assign(points.size(), 0.0);
      const std::vector<double> read = in.empty() ? std::vector<double>{} : lcd::readAtPoints(lattice, flux, lcd::Measure::Face, in);
      std::vector<double> near_exact, near_share;
      if (grid_exact_within > 0 && !in.empty() && !elements.size.empty()) {
        // the near field (particle-particle particle-mesh): the tetrahedra within grid_exact_within spacings, in closed form, less what the grid made of them
        const double reach = grid_exact_within * std::min({lattice.spacing[0], lattice.spacing[1], lattice.spacing[2]}) * 1e-3;
        const vcd::NearLists near = vcd::nearTetrahedra(elements, in, reach);
        near_exact = vcd::fieldOfListedTetrahedra(elements, in, near, permeability);
        near_share = lcd::latticeShareOfElements(lattice, elements.element, elements.centre, in, near.start, near.items, permeability);
      }
      for (std::size_t k = 0; k < in_at.size(); ++k)
        for (int c = 0; c < 3; ++c) {
          const std::size_t i = 3 * k + static_cast<std::size_t>(c);
          B[3 * in_at[k] + static_cast<std::size_t>(c)] = read[i] + (near_exact.empty() ? 0.0 : near_exact[i] - near_share[i]);
        }
    }
    if (dipole) {   // the primary dipole: a current element Q at its position (L-M30's free-space field)
      const double scale = permeability / (4 * 3.14159265358979323846);
      for (std::size_t q = 0; q < points.size() / 3; ++q) {
        if (defined && !(*defined)[q]) continue;
        const double d[3] = {(points[3 * q] - position[0]) * 1e-3, (points[3 * q + 1] - position[1]) * 1e-3, (points[3 * q + 2] - position[2]) * 1e-3};
        const double n2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2], inv3 = scale / (n2 * std::sqrt(n2));
        B[3 * q] += (moment[1] * d[2] - moment[2] * d[1]) * inv3;
        B[3 * q + 1] += (moment[2] * d[0] - moment[0] * d[2]) * inv3;
        B[3 * q + 2] += (moment[0] * d[1] - moment[1] * d[0]) * inv3;
      }
    }
    return B;
  }
};
// the reader of the magnetic field from the arguments of volume_biot_savart (`current`, `permeability`, the dipole and `conductivity` when given); `operation` names the operation
Magnetic magnetic_of(const Object& object, const Json& a, const std::string& operation, const Tetrahedra& mesh, const std::vector<double>& current) {
  const Json p = biot_savart_parameters(a);
  Magnetic m;
  m.permeability = p["permeability"].get<double>();
  try {
    m.elements = vcd::currentElements(mesh.positions, mesh.tetrahedra, current);
  } catch (const std::invalid_argument& e) {
    refuse(operation, e.what());
  }
  if (p.contains("dipole_position")) {
    const auto r0 = p["dipole_position"].get<std::vector<double>>(), Q = p["dipole_moment"].get<std::vector<double>>();
    m.dipole = true;
    m.position = {r0[0], r0[1], r0[2]};
    m.moment = {Q[0], Q[1], Q[2]};
  }
  if (a.contains("conductivity")) {   // + the currents -sigma grad u_inf of every tetrahedron, as elements on the interfaces (Geselowitz's surface form, L-M34)
    const std::vector<double> sigma = conductivity_of(object, a, operation, mesh);
    const vcd::Locator locator(mesh.positions, mesh.tetrahedra);
    const vcd::Locator::Found f = locator.locate(m.position);
    if (f.tetrahedron < 0 || f.least < -1e-9) refuse(operation, "no tetrahedron holds the dipole's position");
    try {
      const vcd::CurrentElements unbounded = vcd::unboundedCurrentElements(mesh.positions, mesh.tetrahedra, sigma, vcd::vertexStar(mesh.tetrahedra, static_cast<std::int64_t>(mesh.positions.size() / 3)),
                                                                           m.position, m.moment, sigma[static_cast<std::size_t>(f.tetrahedron)], p["boundary_quadrature"].get<int>());
      m.elements.element.insert(m.elements.element.end(), unbounded.element.begin(), unbounded.element.end());
      m.elements.centre.insert(m.elements.centre.end(), unbounded.centre.begin(), unbounded.centre.end());
    } catch (const std::invalid_argument& e) {
      refuse(operation, e.what());
    }
  }
  return m;
}

// HOW B IS SUMMED over the current's elements (`field`): grid (B once on a lattice of `grid_spacing` mm, `grid_padding` mm round the current and the points, by
// the FFT, then read at each point: O(1) a point, within the bound of the operation's test) or direct (the sum over every element at every point: O(E) a point; the
// tetrahedra whose centroid is within `exact_within` of their longest edges of the point, 5 by default, in closed form, the others as point elements);
// `fallback` is the operation's default, stated in its derivation
Json sum_parameters(const Json& a, const char* operation, const char* fallback) {
  if (a.contains("field") && !(a["field"] == "grid" || a["field"] == "direct"))
    refuse(operation, "`field` is grid (B once on a lattice of `grid_spacing` mm by the FFT, read at the points) or direct (the sum over every element at every point)");
  Json p{{"field", a.value("field", std::string(fallback))}};
  if (p["field"] == "grid") {
    p["grid_spacing"] = number_or(a, "grid_spacing", kGridSpacing, "the lattice's spacing, mm");
    p["grid_padding"] = number_or(a, "grid_padding", kGridPadding, "mm of lattice round the current and the points (a point beyond it is summed directly)");
    p["grid_exact_within"] = number_or(a, "grid_exact_within", kGridExactWithin,
                                       "the tetrahedra whose centroid is within this many lattice spacings of a point: their share of the grid replaced by their closed form (0: none)");
    if (!(p["grid_spacing"].get<double>() > 0) || !(p["grid_padding"].get<double>() >= 0) || !(p["grid_exact_within"].get<double>() >= 0))
      refuse(operation, "`grid_spacing` is above 0, `grid_padding` and `grid_exact_within` at least 0");
  } else {
    p["exact_within"] = number_or(a, "exact_within", kExactWithin, "the tetrahedra summed in closed form: those whose centroid is within this many of their longest edges of the point");
    if (!(p["exact_within"].get<double>() >= 0)) refuse(operation, "`exact_within` is at least 0 (0: every tetrahedron a point element at its centroid)");
  }
  return p;
}

Made biot_savart_run(const Object& object, const Json& a, const Json& ids) {
  const auto current = field_of(object, a, "current", kBiotSavart);
  const Tetrahedra mesh = tetrahedra_of(manifold_under(current), kBiotSavart, "current's manifold");
  const std::vector<double> values = doubles(*current->array("values"));
  if (rank_of(current) != 3 || values.size() != 3 * (mesh.tetrahedra.size() / 4)) refuse(kBiotSavart, "`current` is a current density on the mesh's tetrahedra ([m x 3], A/m^2)");
  const auto target = std::dynamic_pointer_cast<cl::Manifold>(object(text_of(a, "points", kBiotSavart)));
  const std::vector<double> at = positions_of(target, kBiotSavart, "points");
  Magnetic magnetic = magnetic_of(object, a, kBiotSavart, mesh, values);
  const Json sum = sum_parameters(a, kBiotSavart, "direct");   // a sensor's reading: the direct sum by default
  if (sum["field"] == "grid") magnetic.use_grid(sum["grid_spacing"].get<double>(), sum["grid_padding"].get<double>(), at, sum["grid_exact_within"].get<double>());
  else magnetic.exact_within = sum["exact_within"].get<double>();
  std::vector<double> B = magnetic.at(at);
  const auto n = static_cast<std::int64_t>(at.size() / 3);
  std::vector<double> along;   // the component of B along each point's direction (a coil's normal): B . n / |n|
  if (a.contains("normals")) {
    const auto normals = field_of(object, a, "normals", kBiotSavart);
    const auto on = manifold_under(normals);
    if (!on || on->id() != target->id()) refuse(kBiotSavart, "`normals` (" + normals->name() + ") lies on another manifold than `points`");
    const std::vector<double> d = doubles(*normals->array("values"));
    if (d.size() != 3 * static_cast<std::size_t>(n)) refuse(kBiotSavart, "`normals` is a vector [P x 3], one a point");
    along.resize(static_cast<std::size_t>(n));
    for (std::size_t q = 0; q < along.size(); ++q) {
      const double length = std::sqrt(d[3 * q] * d[3 * q] + d[3 * q + 1] * d[3 * q + 1] + d[3 * q + 2] * d[3 * q + 2]);
      if (!(length > 0)) refuse(kBiotSavart, "`normals` holds a direction of length 0 at point " + std::to_string(q));
      along[q] = (B[3 * q] * d[3 * q] + B[3 * q + 1] * d[3 * q + 1] + B[3 * q + 2] * d[3 * q + 2]) / length;
    }
  }
  Made made;
  made.push_back(cl::Field::made(target, cl::memory_source(std::move(B), {n, 3}), "magnetic field", "vector3", "T", ids["magnetic"].get<std::string>()));
  if (a.contains("normals"))
    made.push_back(cl::Field::made(target, cl::memory_source(std::move(along), {n}), "magnetic field along the normals", "scalar", "T", ids["normal_component"].get<std::string>()));
  return made;
}

// ── the lines of a field on the mesh (L-DR04 on a tetrahedral mesh; volume_field_lines.h)
std::string kind_of(const Json& a, const char* operation, const std::vector<std::string>& allowed) {
  std::string list;
  for (const auto& k : allowed) list += (list.empty() ? "" : ", ") + k;
  if (!a.contains("kind") || !a["kind"].is_string()) refuse(operation, "`kind` is one of " + list + " (no default)");
  const std::string kind = a["kind"].get<std::string>();
  if (std::find(allowed.begin(), allowed.end(), kind) == allowed.end()) refuse(operation, "`kind` is one of " + list + ", not " + kind);
  return kind;
}
vfl::Interpolation interpolation_of(const Json& a, const char* operation) {
  if (!a.contains("interpolation")) return vfl::Interpolation::recovered;
  if (!a["interpolation"].is_string())
    refuse(operation, "`interpolation` is recovered (default: second order, the patch recovery of the vectors at the vertices, linear between them), cell (the vector of the "
                      "tetrahedron) or vertex (linear between the vertices' volume-weighted means)");
  try {
    return vfl::interpolationOf(a["interpolation"].get<std::string>());
  } catch (const std::invalid_argument& e) {
    refuse(operation, e.what());
  }
}
Json streamlines_parameters(const Json& a) {
  const std::string kind = kind_of(a, kStreamlines, {"current", "magnetic"});
  Json p{{"kind", kind}, {"step", number_of(a, "step", kStreamlines, "mm of arc a Runge-Kutta step")}, {"max_length", number_of(a, "max_length", kStreamlines, "mm of arc a way from the seed, at most")}};
  if (!(p["step"].get<double>() > 0) || !(p["max_length"].get<double>() > 0)) refuse(kStreamlines, "`step` and `max_length` are above 0");
  if (a.contains("closing") && !a["closing"].is_boolean()) refuse(kStreamlines, "`closing` is true (default: a forward way that returns to its seed ends there, the line closed) or false");
  p["closing"] = a.value("closing", true);
  if (kind == "current") {
    p["interpolation"] = vfl::interpolationName(interpolation_of(a, kStreamlines));
  } else {
    p.update(biot_savart_parameters(a));
    p.update(sum_parameters(a, kStreamlines, "grid"));   // a line's field read at every Runge-Kutta stage: the grid by default
  }
  return p;
}
Json seeds_parameters(const Json& a) {
  const std::string kind = kind_of(a, kSeeds, {"source_sphere", "moment_circles"});
  Json p{{"kind", kind}, {"dipole_position", numbers_of(a, "dipole_position", kSeeds, 3, "the source's position, mm")}};
  if (kind == "source_sphere") {
    p["radius"] = number_of(a, "radius", kSeeds, "the sphere's radius, mm");
    p["count"] = number_of(a, "count", kSeeds, "the seeds to take, a whole number of at least 1");
    p["candidates"] = a.value("candidates", 4096.0);
    p["interpolation"] = vfl::interpolationName(interpolation_of(a, kSeeds));
    if (!(p["radius"].get<double>() > 0) || p["count"].get<double>() < 1 || p["candidates"].get<double>() < p["count"].get<double>()) refuse(kSeeds, "`radius` is above 0, `count` at least 1, `candidates` (default 4096) at least `count`");
  } else {
    p["dipole_moment"] = numbers_of(a, "dipole_moment", kSeeds, 3, "the moment, A.m: the circles' axis");
    p["radii"] = numbers_of(a, "radii", kSeeds, 0, "the circles' radii from the axis, mm");
    p["heights"] = numbers_of(a, "heights", kSeeds, 0, "the circles' heights along the axis from the source, mm");
    p["around"] = a.value("around", 1.0);
    if (!(p["around"].get<double>() >= 1)) refuse(kSeeds, "`around` (points round each circle, default 1) is at least 1");
  }
  return p;
}
std::shared_ptr<cl::Manifold> seeds_manifold(const std::shared_ptr<cl::Instance>& object, const std::string& operation) {
  const auto m = std::dynamic_pointer_cast<cl::Manifold>(object);
  if (!m || !m->array("positions")) refuse(operation, "`seeds` is a manifold with positions");
  return m;
}

Made streamlines_run(const Object& object, const Json& a, const Json& ids) {
  const Json p = streamlines_parameters(a);
  const std::string kind = p["kind"].get<std::string>();
  const auto field = field_of(object, a, kind == "current" ? "field" : "current", kStreamlines);
  const Tetrahedra mesh = tetrahedra_of(manifold_under(field), kStreamlines, kind == "current" ? "field's manifold" : "current's manifold");
  std::vector<double> values = doubles(*field->array("values"));
  if (rank_of(field) != 3 || values.size() != 3 * (mesh.tetrahedra.size() / 4)) refuse(kStreamlines, "the field is a vector on the mesh's tetrahedra ([m x 3])");
  const auto seed_manifold = seeds_manifold(object(text_of(a, "seeds", kStreamlines)), kStreamlines);
  const std::vector<double> seeds = positions_of(seed_manifold, kStreamlines, "seeds");
  vfl::TraceOptions options;
  options.step = p["step"].get<double>();
  options.maxLength = p["max_length"].get<double>();
  options.closing = p["closing"].get<bool>();
  vfl::Lines lines;
  try {
    if (kind == "current") {
      const std::vector<double> regions = has(a, "conductivity") ? conductivity_of(object, a, kStreamlines, mesh) : std::vector<double>{};
      const vfl::CellVectorField reader(mesh.positions, mesh.tetrahedra, std::move(values), vfl::interpolationOf(p["interpolation"].get<std::string>()), regions);
      lines = vfl::trace(reader.reader(), seeds, options);
    } else {
      Magnetic magnetic = magnetic_of(object, a, kStreamlines, mesh, values);
      // the lattice covers the elements and the seeds and, round them, what a line can reach: at most `max_length` mm of arc from its seed (the padding, no more)
      if (p["field"] == "grid") magnetic.use_grid(p["grid_spacing"].get<double>(), std::min(p["grid_padding"].get<double>(), options.maxLength), seeds, p["grid_exact_within"].get<double>());
      else magnetic.exact_within = p["exact_within"].get<double>();
      const vfl::Reader reader = [&magnetic](const std::vector<double>& points, std::vector<double>& vectors, std::vector<std::uint8_t>& defined) { vectors = magnetic.at(points, &defined); };
      lines = vfl::trace(reader, seeds, options);
    }
  } catch (const std::invalid_argument& e) {
    refuse(kStreamlines, e.what());
  }
  const auto n = static_cast<std::int64_t>(lines.line.size()), S = static_cast<std::int64_t>(lines.length.size());
  bool any = false;
  for (const double length : lines.length) any = any || length > 0;
  if (!any) refuse(kStreamlines, "no line starts at the seeds (the field is 0 or undefined there: outside the mesh or the conductor)");
  const auto paths = cl::Manifold::points(cl::memory_source(std::move(lines.positions), {n, 3}), field->name() + " lines", mesh.manifold->property("coordinate_system"), ids["paths"].get<std::string>());
  std::vector<double> closed(lines.closed.begin(), lines.closed.end()), ends_undefined(lines.undefinedEnds.begin(), lines.undefinedEnds.end());
  Made made;
  made.push_back(paths);
  made.push_back(cl::Field::labelling(paths, cl::memory_source(std::move(lines.line), {n}), {}, 0, "line of each point", ids["line"].get<std::string>()));
  made.push_back(cl::Field::made(paths, cl::memory_source(std::move(lines.magnitude), {n}), "magnitude along the lines", "scalar", kind == "current" ? "A/m^2" : "T", ids["magnitude"].get<std::string>()));
  made.push_back(cl::Field::made(seed_manifold, cl::memory_source(std::move(closed), {S}), "line returned to its seed", "scalar", "", ids["closed"].get<std::string>()));
  made.push_back(cl::Field::made(seed_manifold, cl::memory_source(std::move(lines.length), {S}), "line length", "scalar", "mm", ids["length"].get<std::string>()));
  made.push_back(cl::Field::made(seed_manifold, cl::memory_source(std::move(ends_undefined), {S}), "line ends where the field is undefined", "scalar", "", ids["ends_undefined"].get<std::string>()));
  return made;
}

Made seeds_run(const Object& object, const Json& a, const Json& ids) {
  const Json p = seeds_parameters(a);
  const auto position = p["dipole_position"].get<std::vector<double>>();
  const std::array<double, 3> centre{position[0], position[1], position[2]};
  vfl::Seeds seeds;
  Json coordinate_system;
  try {
    if (p["kind"] == "source_sphere") {
      const auto field = field_of(object, a, "field", kSeeds);
      const Tetrahedra mesh = tetrahedra_of(manifold_under(field), kSeeds, "field's manifold");
      std::vector<double> values = doubles(*field->array("values"));
      if (rank_of(field) != 3 || values.size() != 3 * (mesh.tetrahedra.size() / 4)) refuse(kSeeds, "`field` is a vector on the mesh's tetrahedra ([m x 3])");
      coordinate_system = mesh.manifold->property("coordinate_system");
      const std::vector<double> regions = has(a, "conductivity") ? conductivity_of(object, a, kSeeds, mesh) : std::vector<double>{};
      const vfl::CellVectorField reader(mesh.positions, mesh.tetrahedra, std::move(values), vfl::interpolationOf(p["interpolation"].get<std::string>()), regions);
      seeds = vfl::sphereSeeds(reader.reader(), centre, p["radius"].get<double>(), static_cast<std::int64_t>(p["count"].get<double>()), static_cast<std::int64_t>(p["candidates"].get<double>()));
    } else {
      const auto moment = p["dipole_moment"].get<std::vector<double>>();
      seeds = vfl::circleSeeds(centre, {moment[0], moment[1], moment[2]}, p["radii"].get<std::vector<double>>(), p["heights"].get<std::vector<double>>(), static_cast<std::int64_t>(p["around"].get<double>()));
    }
  } catch (const std::invalid_argument& e) {
    refuse(kSeeds, e.what());
  }
  const auto n = static_cast<std::int64_t>(seeds.weight.size());
  const auto points = cl::Manifold::points(cl::memory_source(std::move(seeds.positions), {n, 3}), "seeds", coordinate_system, ids["seeds"].get<std::string>());
  Made made;
  made.push_back(points);
  made.push_back(cl::Field::made(points, cl::memory_source(std::move(seeds.weight), {n}), "outflow at the seeds", "scalar", p["kind"] == "source_sphere" ? "A/m^2" : "", ids["weight"].get<std::string>()));
  return made;
}
}  // namespace

std::string library_row(const std::string& name) {
  if (name == kCalculus) return "L-H04";
  if (name == kExpand) return "L-M15";
  if (name == kConduction) return "L-E09";
  if (name == kReadPoints) return "L-M25";
  if (name == kBiotSavart) return "L-M33";
  if (name == kStreamlines || name == kSeeds) return "L-DR04";
  throw std::invalid_argument(name + " is no volume operation");
}

std::vector<std::string> roles_of(const std::string& name, const Json& a) {
  if (name == kCalculus) return {"d0", "d1", "d2", "metric0", "metric1", "metric2", "metric3"};
  if (name == kExpand) return {"values"};
  if (name == kReadPoints) return {"values", "inside"};
  if (name == kConduction) {
    if (a.contains("source") && a["source"] == "subtraction") return {"source_density", "potential", "volume_current", "correction_current"};
    return {"source_density", "potential", "volume_current"};
  }
  if (name == kStreamlines) return {"paths", "line", "magnitude", "closed", "length", "ends_undefined"};
  if (name == kSeeds) return {"seeds", "weight"};
  if (name == kBiotSavart) return a.contains("normals") ? std::vector<std::string>{"magnetic", "normal_component"} : std::vector<std::string>{"magnetic"};
  return {};
}

Json ids_of(const std::string& name, const Json& a) {
  (void)library_row(name);   // an operation that is not this file's is refused
  io::Inputs inputs;
  Json parameters = Json::object();
  auto input = [&](const char* key) { inputs[key] = {text_of(a, key, name)}; };
  if (name == kCalculus) {
    input("manifold");
    if (has(a, "conductivity")) inputs["conductivity"] = {a["conductivity"].get<std::string>()};
    parameters = Json{{"metric", metric_of(a)}};
  } else if (name == kExpand) {
    input("labelling");
    parameters = expand_parameters(a);
  } else if (name == kConduction) {
    input("manifold"); input("conductivity");
    parameters = conduction_parameters(a);
  } else if (name == kReadPoints) {
    input("field"); input("points");
    parameters = read_points_parameters(a);
  } else if (name == kStreamlines) {
    parameters = streamlines_parameters(a);
    input("seeds");
    if (parameters["kind"] == "current") {
      input("field");
      if (has(a, "conductivity")) input("conductivity");   // the regions the recovery keeps apart
    } else {
      input("current");
      if (has(a, "conductivity")) input("conductivity");
    }
  } else if (name == kSeeds) {
    parameters = seeds_parameters(a);
    if (parameters["kind"] == "source_sphere") {
      input("field");
      if (has(a, "conductivity")) input("conductivity");
    }
  } else {
    input("current"); input("points");
    if (has(a, "conductivity")) input("conductivity");
    if (has(a, "normals")) input("normals");
    parameters = biot_savart_parameters(a);
    parameters.update(sum_parameters(a, kBiotSavart, "direct"));
  }
  const std::string derivation = io::derivation_id(library_row(name), inputs, parameters, name + " 1");
  Json made = Json::object();
  for (const auto& role : roles_of(name, a)) made[role] = io::made_id(derivation, role);
  if (a.contains("made") && a["made"].is_object()) {   // a pipeline names the ids itself
    bool every = true;
    for (const auto& [role, id] : made.items()) every = every && a["made"].contains(role) && a["made"][role].is_string();
    if (every) return a["made"];
  }
  return made;
}

Made call(const std::string& name, const Object& object, const Json& a) {
  const Json ids = ids_of(name, a);
  if (name == kExpand) return expand_run(object, a, ids);
  if (name == kConduction) return conduction_run(object, a, ids);
  if (name == kReadPoints) return read_points_run(object, a, ids);
  if (name == kBiotSavart) return biot_savart_run(object, a, ids);
  if (name == kStreamlines) return streamlines_run(object, a, ids);
  if (name == kSeeds) return seeds_run(object, a, ids);
  const std::string metric = metric_of(a);
  const auto mesh = std::dynamic_pointer_cast<cl::Manifold>(object(text_of(a, "manifold", name)));
  if (!mesh || mesh->kind() != std::optional<std::string>("volume") || mesh->property("topology_kind") != Json("simplicial"))
    refuse(name, "`manifold` is a tetrahedral mesh (a volume of topology simplicial)");
  const auto positions = mesh->array("positions"), tetrahedra = mesh->array("volumes");
  if (!positions || !tetrahedra) refuse(name, "`manifold` (" + mesh->name() + ") holds no positions or tetrahedra");
  const std::vector<double> P = doubles(*positions), T = doubles(*tetrahedra);
  vc::Positions placed(static_cast<Eigen::Index>(P.size() / 3), 3);
  for (std::size_t k = 0; k < P.size(); ++k) placed(static_cast<Eigen::Index>(k / 3), static_cast<Eigen::Index>(k % 3)) = P[k];
  std::vector<std::int32_t> cells(T.size());
  for (std::size_t k = 0; k < T.size(); ++k) cells[k] = static_cast<std::int32_t>(T[k]);
  const vc::VolumeComplex complex = vc::tetrahedralComplex(placed, cells);
  if (complex.count(1) != mesh->cells(1).value_or(-1) || complex.count(2) != mesh->cells(2).value_or(-1))
    refuse(name, "`manifold` (" + mesh->name() + ") states counts of edges and faces its tetrahedra do not have");
  // the conductivity: a field on the tetrahedra, a scalar or a symmetric tensor a cell
  vc::Conductivity sigma;
  if (has(a, "conductivity")) {
    const auto field = std::dynamic_pointer_cast<cl::Field>(object(a["conductivity"].get<std::string>()));
    if (!field) refuse(name, "`conductivity` is a field");
    const cl::Related related = field->relation("manifold");
    const auto on = std::get_if<std::shared_ptr<cl::Manifold>>(&related);
    if (!on || !*on || (*on)->id() != mesh->id()) refuse(name, "`conductivity` (" + field->name() + ") lies on another manifold than the mesh");
    const auto values = field->array("values");
    const auto shape = values->shape();
    const std::int64_t n3 = complex.count(3);
    if (shape.empty() || shape[0] != n3) refuse(name, "`conductivity` has a value for each of the " + std::to_string(n3) + " tetrahedra");
    const std::int64_t components = shape.size() == 1 ? 1 : shape[1];
    if (components != 1 && components != 6) refuse(name, "`conductivity` is a scalar [n_3] or a symmetric tensor [n_3 x 6] (xx, xy, xz, yy, yz, zz)");
    // the tetrahedra are the complex's in their given order (tetrahedralComplex keeps the order; it only reorders each one's vertices)
    sigma = components == 1 ? vc::Conductivity::scalar(doubles(*values)) : vc::Conductivity::tensor(doubles(*values));
  }
  std::vector<vc::Sparse> metrics;
  if (metric == "whitney") {
    for (int k = 0; k <= 3; ++k) metrics.push_back(vc::whitneyMass(complex, k, k == 1 ? sigma : vc::Conductivity::none()));
  } else {
    metrics = vc::diagonalMasses(vc::diagonalStars(complex, vc::dualOf(metric), sigma));
  }
  Made made;
  auto sparse = [&](const vc::Sparse& m, const std::string& role, const char* from_cell, const char* to_cell) {
    Eigen::SparseMatrix<double, Eigen::RowMajor> r = m;   // [to cells x from cells], CSR
    r.makeCompressed();
    const auto nnz = static_cast<std::int64_t>(r.nonZeros());
    std::vector<double> data(r.valuePtr(), r.valuePtr() + nnz);
    std::vector<std::int64_t> indices(r.innerIndexPtr(), r.innerIndexPtr() + nnz), pointer(r.outerIndexPtr(), r.outerIndexPtr() + r.rows() + 1);
    made.push_back(cl::Operator::csr(mesh, mesh, cl::memory_source(std::move(data), {nnz}), cl::memory_source(std::move(indices), {nnz}),
                                     cl::memory_source(std::move(pointer), {static_cast<std::int64_t>(r.rows()) + 1}), mesh->name() + "_" + role, from_cell, to_cell, "scalar",
                                     ids[role].get<std::string>()));
  };
  sparse(complex.complex.d[0], "d0", "0", "1");
  sparse(complex.complex.d[1], "d1", "1", "2");
  sparse(complex.complex.d[2], "d2", "2", "3");
  const char* cell[] = {"0", "1", "2", "3"};
  for (int k = 0; k <= 3; ++k) sparse(metrics[static_cast<std::size_t>(k)], "metric" + std::to_string(k), cell[k], cell[k]);
  return made;
}

void bind_implementations() {
  for (const char* function : {kCalculus, kExpand, kConduction, kReadPoints, kBiotSavart, kStreamlines, kSeeds}) {
    const std::string name = function;
    ObjectCallable callable;
    callable.roles = [name](const Json& a) { return roles_of(name, a); };
    callable.ids = [name](const Json& a) { return ids_of(name, a); };
    callable.call = [name](const Object& object, const Json& a) { return call(name, object, a); };
    bind_object_callable(library_row(name), name, std::move(callable));
  }
}

}  // namespace nxr::session::volume_operations
