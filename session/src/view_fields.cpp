// nxr::session — the space-time view fields (view_fields.h).
#include "view_fields.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstring>
#include <stdexcept>

#include <Eigen/Dense>

#include "nxr/geometry/charts.h"
#include "nxr/geometry/frames.h"
#include "nxr/geometry/geodesics.h"
#include "nxr/geometry/surface_arrays.h"
#include "nxr/io/classes/made_objects.h"
#include "nxr/io/identity.h"
#include "nxr/io/templates.h"
#include "nxr/spectral_geometry/intrinsic_forms.h"
#include "operation_callables.h"

namespace nxr::session::view_fields {

namespace cl = io::classes;
using Object = ObjectFinder;
using Made = Objects;
using cd = std::complex<double>;

namespace {

const char* kPath = "restrict_to_path";
const char* kSeed = "seed_row";
const char* kSharp = "edge_vectors";
const char* kChart = "log_map";
const char* kMesh = "restrict_to_mesh";

[[noreturn]] void refuse(const std::string& operation, const std::string& why) { throw std::invalid_argument(operation + ": " + why); }

std::string text_of(const Json& a, const char* key, const std::string& operation) {
  if (!a.contains(key) || !a[key].is_string()) refuse(operation, std::string("`") + key + "` is the id of an object");
  return a[key].get<std::string>();
}
bool has_text(const Json& a, const char* key) { return a.contains(key) && a[key].is_string(); }
std::int64_t whole_of(const Json& a, const char* key, const std::string& operation) {
  if (!a.contains(key) || !a[key].is_number_integer()) refuse(operation, std::string("`") + key + "` is a vertex index (an integer)");
  return a[key].get<std::int64_t>();
}
double number_of(const Json& a, const char* key, const std::string& operation) {
  if (!a.contains(key) || !a[key].is_number()) refuse(operation, std::string("`") + key + "` is a number (it has no default)");
  return a[key].get<double>();
}

std::shared_ptr<cl::Field> field_of(const std::shared_ptr<cl::Instance>& object, const std::string& operation, const char* role) {
  const auto f = std::dynamic_pointer_cast<cl::Field>(object);
  if (!f) refuse(operation, std::string("`") + role + "` is a field");
  return f;
}
std::shared_ptr<cl::Manifold> manifold_under(const std::shared_ptr<cl::Field>& field) {
  const cl::Related related = field->relation("manifold");
  const auto on = std::get_if<std::shared_ptr<cl::Manifold>>(&related);
  return on ? *on : nullptr;
}

// values widened to double (real) or complex, from a region of an array source
std::vector<cd> complexes_of(const cl::ArraySource& src, std::int64_t from, std::int64_t to, bool* is_complex) {
  const std::string dt = src.dtype();
  const bool wide = dt == "complex128", narrow = dt == "complex64";
  *is_complex = wide || narrow;
  // a region is a range of the first axis's flat index only for a one-dimensional array; a [cells x draws] array is read whole
  const auto bytes = src.shape().size() == 1 ? src.read({from}, {to}) : src.read();
  if (src.shape().size() != 1 && (from != 0 || to != src.size())) throw std::invalid_argument("a view operation reads a region of a one-dimensional array only");
  std::vector<cd> out(static_cast<std::size_t>(to - from));
  for (std::size_t k = 0; k < out.size(); ++k) {
    if (wide) std::memcpy(&out[k], bytes.data() + 16 * k, 16);
    else if (narrow) { std::complex<float> c; std::memcpy(&c, bytes.data() + 8 * k, 8); out[k] = cd(c); }
    else if (dt == "float64") { double v; std::memcpy(&v, bytes.data() + 8 * k, 8); out[k] = v; }
    else if (dt == "float32") { float v; std::memcpy(&v, bytes.data() + 4 * k, 4); out[k] = v; }
    else refuse("a view operation", "values of dtype " + dt + " where float32, float64, complex64 or complex128 are read");
  }
  return out;
}
std::vector<double> doubles_whole(const cl::ArraySource& src) {
  const auto bytes = src.read();
  std::vector<double> out(static_cast<std::size_t>(src.size()));
  const std::string dt = src.dtype();
  for (std::size_t k = 0; k < out.size(); ++k) {
    if (dt == "float64") std::memcpy(&out[k], bytes.data() + 8 * k, 8);
    else if (dt == "float32") { float f; std::memcpy(&f, bytes.data() + 4 * k, 4); out[k] = f; }
    else refuse("a view operation", "positions of dtype " + dt);
  }
  return out;
}
std::vector<std::int32_t> ints_whole(const cl::ArraySource& src) {
  const auto bytes = src.read();
  std::vector<std::int32_t> out(static_cast<std::size_t>(src.size()));
  const std::string dt = src.dtype();
  for (std::size_t k = 0; k < out.size(); ++k) {
    if (dt == "int32") std::memcpy(&out[k], bytes.data() + 4 * k, 4);
    else if (dt == "int64") { std::int64_t v; std::memcpy(&v, bytes.data() + 8 * k, 8); out[k] = static_cast<std::int32_t>(v); }
    else refuse("a view operation", "faces of dtype " + dt);
  }
  return out;
}

Json derived(const std::string& name, const Json& a, const std::vector<const char*>& input_keys, const Json& parameters) {
  io::Inputs inputs;
  for (const char* k : input_keys) inputs[k] = {text_of(a, k, name)};
  const std::string derivation = io::derivation_id(library_row(name), inputs, parameters, name + " 1");
  Json made = Json::object();
  for (const auto& role : roles_of(name, a)) made[role] = io::made_id(derivation, role);
  return made;
}

std::string unit_of(const std::shared_ptr<cl::Node>& n) { const Json u = n->property("unit"); return u.is_string() ? u.get<std::string>() : std::string(); }

}  // namespace

std::string library_row(const std::string& name) {
  if (name == kPath) return "L-DR01";   // the path; the read at its points is L-M14's (a restriction), named in the derivation's parameters
  if (name == kSeed) return "L-P04";
  if (name == kSharp) return "L-R02";
  if (name == kChart) return "L-M21";
  if (name == kMesh) return "L-M14";
  throw std::invalid_argument(name + " is no view operation");
}

std::vector<std::string> roles_of(const std::string& name, const Json&) {
  if (name == kPath) return {"path", "arclength", "restricted", "record", "speed"};
  if (name == kSeed) return {"coherence", "lag", "power"};
  if (name == kSharp) return {"vectors"};
  if (name == kChart) return {"chart"};
  if (name == kMesh) return {"surface"};
  return {};
}

Json ids_of(const std::string& name, const Json& a) {
  Json from_inputs;
  if (name == kPath) {
    Json parameters = {{"from", whole_of(a, "from", name)}, {"to", whole_of(a, "to", name)}, {"spacing", number_of(a, "spacing", name)}, {"part", a.value("part", std::string("values"))}, {"read", "L-M14"}};
    from_inputs = derived(name, a, {"field"}, parameters);
  } else if (name == kSeed) {
    Json parameters = {{"seed", whole_of(a, "seed", name)}, {"frequency", number_of(a, "frequency", name)}};
    from_inputs = has_text(a, "spectrum") ? derived(name, a, {"spectrum"}, parameters) : derived(name, a, {"draws"}, parameters);
  } else if (name == kSharp) {
    from_inputs = derived(name, a, {"current"}, Json::object());
  } else if (name == kChart) {
    if (!a.contains("mesh") || !a["mesh"].is_string() || (a["mesh"] != "intrinsic" && a["mesh"] != "embedded")) refuse(name, "`mesh` is intrinsic or embedded (it has no default)");
    from_inputs = derived(name, a, {"surface"}, Json{{"centre", whole_of(a, "centre", name)}, {"mesh", a["mesh"]}});
  } else if (name == kMesh) {
    from_inputs = derived(name, a, {"positions", "mesh"}, Json::object());
  } else {
    throw std::invalid_argument(name + " is no view operation");
  }
  if (a.contains("made") && a["made"].is_object()) {   // a pipeline names the ids itself
    bool every = true;
    for (const auto& [role, id] : from_inputs.items()) every = every && a["made"].contains(role) && a["made"][role].is_string();
    if (every) return a["made"];
  }
  return from_inputs;
}

namespace {

double wrapped(double d) { return d - 2 * M_PI * std::round(d / (2 * M_PI)); }

// ── restrict_to_path ─────────────────────────────────────────────────────────────────────────────────────────────────────────
// `field` on the product of a surface M and a line T (values [n_M x T], the surface fastest); `from`, `to` the path's end vertices and `spacing` (no defaults); `part` (a complex field
// only: real, imag, abs, phase). The path is the geodesic between them (L-DR01, nxr::geometry::tracePathSurface on the mesh itself); the field is read at the path's points
// by their barycentric weights (L-M14 as a read at points), at equal steps `spacing` of arclength (no default, the positions' unit). Made: the path (points), its arclength (a field on them, in the positions' unit), the restricted field on
// (path points) x T (the points fastest), and the record with the SPEED of the pattern along the path: v = -sum(f_t f_s) / sum(f_s^2) over the cells (the least-squares
// solution of f_t + v f_s = 0; exact for a wave f(s - v t) of any shape; the phase's own differences, wrapped, for part phase, weighted by the amplitude squared).
// Positive: towards increasing arclength. In the positions' unit over the line's unit.
Made path_fields(const Object& object, const Json& a) {
  const Json ids = ids_of(kPath, a);
  const auto field = field_of(object(text_of(a, "field", kPath)), kPath, "field");
  const auto on = manifold_under(field);
  if (!on || !on->made_by()) refuse(kPath, "`field` (" + field->name() + ") is not a field on a product of a surface and a line");
  const auto factors = cl::factor(on);
  if (factors.size() != 2 || factors[0]->kind() != std::optional<std::string>("surface") || factors[1]->kind() != std::optional<std::string>("line"))
    refuse(kPath, "`field` (" + field->name() + ") lies on a product that is not a surface and a line, in that order");
  const auto surface = factors[0], line = factors[1];
  const std::int64_t n = surface->array("positions")->shape()[0];
  const std::int64_t count = line->property("n_vertices").get<std::int64_t>();
  const std::int64_t from = whole_of(a, "from", kPath), to = whole_of(a, "to", kPath);
  if (from < 0 || from >= n || to < 0 || to >= n) refuse(kPath, "`from` and `to` are vertices of '" + surface->name() + "' (0 to " + std::to_string(n - 1) + ")");
  if (from == to) refuse(kPath, "`from` and `to` are the same vertex: a path has two ends");
  const auto values = field->array("values");
  if (!values || values->shape().size() != 1 || values->shape()[0] != n * count) refuse(kPath, "`field` holds [" + std::to_string(n) + " x " + std::to_string(count) + "] values, the surface fastest");
  bool complex = false;
  { (void)complexes_of(*values, 0, 1, &complex); }
  const std::string part = a.value("part", std::string("values"));
  if (complex && part != "real" && part != "imag" && part != "abs" && part != "phase") refuse(kPath, "`part` of a complex field is real, imag, abs or phase (it has no default)");
  if (!complex && part != "values") refuse(kPath, "`part` is for a complex field; a real field is read as it is");

  const std::vector<double> P = doubles_whole(*surface->array("positions"));
  const std::vector<std::int32_t> F = ints_whole(*surface->array("faces"));
  geometry::IntrinsicOptions options;
  options.intrinsic = false;
  const geometry::SurfaceArrays arrays = geometry::surfaceArrays(P.data(), static_cast<int>(n), F.data(), static_cast<int>(F.size() / 3), options);
  const geometry::query::GeodesicPath path = geometry::query::tracePathSurface(arrays, static_cast<int>(from), static_cast<int>(to));
  const std::int64_t M = path.positions.rows();
  if (M < 2) refuse(kPath, "the path has fewer than two points");
  std::vector<double> along_path(static_cast<std::size_t>(M), 0.0);
  for (std::int64_t i = 1; i < M; ++i) along_path[static_cast<std::size_t>(i)] = along_path[static_cast<std::size_t>(i - 1)] + (path.positions.row(i) - path.positions.row(i - 1)).norm();
  // the points are placed at equal steps of arclength (`spacing`): consecutive points of the path lie in one face, so the value between two of them is the linear read of both
  const double spacing = number_of(a, "spacing", kPath);
  if (!(spacing > 0)) refuse(kPath, "`spacing` is above 0 (the positions' unit)");
  const std::int64_t N = static_cast<std::int64_t>(std::floor(along_path.back() / spacing + 1e-9)) + 1;
  if (N < 2) refuse(kPath, "the path is shorter than `spacing`");
  std::vector<double> arclength(static_cast<std::size_t>(N)), positions(static_cast<std::size_t>(3 * N));
  std::vector<std::int64_t> segment(static_cast<std::size_t>(N));
  std::vector<double> fraction(static_cast<std::size_t>(N));
  for (std::int64_t k = 0, m = 0; k < N; ++k) {
    const double s = std::min(k * spacing, along_path.back());
    while (m + 2 < M && along_path[static_cast<std::size_t>(m + 1)] < s) ++m;
    const double length = along_path[static_cast<std::size_t>(m + 1)] - along_path[static_cast<std::size_t>(m)];
    const double u = length > 0 ? std::clamp((s - along_path[static_cast<std::size_t>(m)]) / length, 0.0, 1.0) : 0.0;
    segment[static_cast<std::size_t>(k)] = m;
    fraction[static_cast<std::size_t>(k)] = u;
    arclength[static_cast<std::size_t>(k)] = s;
    for (int c = 0; c < 3; ++c) positions[static_cast<std::size_t>(3 * k + c)] = (1 - u) * path.positions(m, c) + u * path.positions(m + 1, c);
  }
  // the read at the path's points, a time column at a time: only the surface's n values are held
  std::vector<cd> read(static_cast<std::size_t>(N * count));
  std::vector<cd> at_path(static_cast<std::size_t>(M));
  for (std::int64_t t = 0; t < count; ++t) {
    bool unused;
    const std::vector<cd> slab = complexes_of(*values, n * t, n * (t + 1), &unused);
    for (std::int64_t i = 0; i < M; ++i) {
      cd v = 0;
      for (int c = 0; c < 3; ++c) v += path.weights(i, c) * slab[static_cast<std::size_t>(path.vertices(i, c))];
      at_path[static_cast<std::size_t>(i)] = v;
    }
    for (std::int64_t k = 0; k < N; ++k) {
      const auto m = static_cast<std::size_t>(segment[static_cast<std::size_t>(k)]);
      read[static_cast<std::size_t>(k + N * t)] = (1 - fraction[static_cast<std::size_t>(k)]) * at_path[m] + fraction[static_cast<std::size_t>(k)] * at_path[m + 1];
    }
  }
  std::vector<double> shown(read.size()), weight(read.size(), 1.0);
  for (std::size_t k = 0; k < read.size(); ++k) {
    if (!complex) shown[k] = read[k].real();
    else if (part == "real") shown[k] = read[k].real();
    else if (part == "imag") shown[k] = read[k].imag();
    else if (part == "abs") shown[k] = std::abs(read[k]);
    else { shown[k] = std::arg(read[k]); weight[k] = std::norm(read[k]); }
  }
  const bool phase = complex && part == "phase";
  const double dt = line->property("spacing").get<double>();
  double st = 0, ss = 0;
  for (std::int64_t t = 0; t + 1 < count; ++t)
    for (std::int64_t i = 0; i + 1 < N; ++i) {
      const double ds = arclength[static_cast<std::size_t>(i + 1)] - arclength[static_cast<std::size_t>(i)];
      if (!(ds > 0)) continue;
      const auto at = [&](std::int64_t p, std::int64_t q) { return shown[static_cast<std::size_t>(p + N * q)]; };
      const auto diff = [&](double hi, double lo) { return phase ? wrapped(hi - lo) : hi - lo; };
      const double fs = 0.5 * (diff(at(i + 1, t), at(i, t)) + diff(at(i + 1, t + 1), at(i, t + 1))) / ds;
      const double ft = 0.5 * (diff(at(i, t + 1), at(i, t)) + diff(at(i + 1, t + 1), at(i + 1, t))) / dt;
      const double w = 0.25 * (weight[static_cast<std::size_t>(i + N * t)] + weight[static_cast<std::size_t>(i + 1 + N * t)] + weight[static_cast<std::size_t>(i + N * (t + 1))] +
                               weight[static_cast<std::size_t>(i + 1 + N * (t + 1))]);
      st += w * ft * fs;
      ss += w * fs * fs;
    }
  if (!(ss > 0)) refuse(kPath, "the field does not vary along the path: it has no speed");
  const double speed = -st / ss;

  const Json cs = surface->property("coordinate_system");
  Made made;
  const auto points = cl::Manifold::points(cl::memory_source(std::move(positions), {N, 3}), surface->name() + " path", cs.is_object() && cs.contains("name") ? cs : Json(), ids["path"].get<std::string>());
  made.push_back(points);
  const std::string length_unit = cs.is_object() && cs.contains("unit") && cs["unit"].is_string() ? cs["unit"].get<std::string>() : std::string();
  made.push_back(cl::Field::made(points, cl::memory_source(std::move(arclength), {N}), surface->name() + " path arclength", "scalar", length_unit, ids["arclength"].get<std::string>()));
  const auto along = cl::product({points, line});
  made.push_back(cl::Field::made(along, cl::memory_source(std::move(shown), {N * count}), field->name() + " along the path" + (complex ? " (" + part + ")" : ""), "scalar",
                                 phase ? std::string("rad") : unit_of(field), ids["restricted"].get<std::string>()));
  const std::string time_unit = unit_of(line);
  auto record = cl::Manifold::points(cl::memory_source(std::vector<double>{0, 0, 0}, {1, 3}), "speed along the path", Json(), ids["record"].get<std::string>());
  made.push_back(record);
  made.push_back(cl::Field::made(record, cl::memory_source(std::vector<double>{speed}, {1}), "speed along the path", "scalar", length_unit.empty() || time_unit.empty() ? std::string() : length_unit + "/" + time_unit,
                                 ids["speed"].get<std::string>()));
  return made;
}

// ── seed_row ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────
// The row of a cross-spectrum C(x, y) = E[u(x) conj u(y)] at one seed vertex y = s, in the units of its frequency `frequency` (Hz, no default):
//   coherence  |C(x, s)| / sqrt(C(x, x) C(s, s)), in [0, 1]                     (L-P04)
//   lag        arg C(x, s) / (2 pi f), seconds: the phase of x relative to the seed, in time (positive: x's phase ahead of the seed's), wrapped to (-1/(2f), 1/(2f)]; NOT
//              unwrapped (a lag map exists only where the phase-difference form is exact: L-D10)
//   power      C(x, x), real
// From `spectrum`, a field on M x M (values [n n], the first factor fastest, C(x, y) at x + n y: read by region, so a factored one is never formed), or, until fields on products
// are the flow's storage (#388), from `draws`: a complex field on M [n x D] (or [n]), the draws of the cross-spectrum, C(x, y) = sum_d z_d(x) conj z_d(y) (the adapter).
Made seed_fields(const Object& object, const Json& a) {
  const Json ids = ids_of(kSeed, a);
  const double f = number_of(a, "frequency", kSeed);
  if (!(f > 0)) refuse(kSeed, "`frequency` is above 0 (Hz)");
  const std::int64_t seed = whole_of(a, "seed", kSeed);
  if (has_text(a, "spectrum") == has_text(a, "draws")) refuse(kSeed, "give `spectrum` (a field on M x M) or `draws` (a field on M), not both and not neither");
  std::vector<cd> row, diagonal;
  std::shared_ptr<cl::Manifold> on;
  std::string unit;
  std::int64_t n = 0;
  if (has_text(a, "spectrum")) {
    const auto spectrum = field_of(object(text_of(a, "spectrum", kSeed)), kSeed, "spectrum");
    const auto product = manifold_under(spectrum);
    const auto factors = product && product->made_by() ? cl::factor(product) : std::vector<std::shared_ptr<cl::Manifold>>{};
    if (factors.size() != 2 || factors[0]->id() != factors[1]->id()) refuse(kSeed, "`spectrum` (" + spectrum->name() + ") is not a field on M x M: one manifold twice");
    on = factors[0];
    n = on->array("positions") ? on->array("positions")->shape()[0] : on->property("n_vertices").get<std::int64_t>();
    const auto values = spectrum->array("values");
    if (!values || values->shape().size() != 1 || values->shape()[0] != n * n) refuse(kSeed, "`spectrum` holds [" + std::to_string(n) + " x " + std::to_string(n) + "] values");
    if (seed < 0 || seed >= n) refuse(kSeed, "`seed` is a vertex of '" + on->name() + "'");
    bool complex = false;
    row = complexes_of(*values, n * seed, n * (seed + 1), &complex);
    if (!complex) refuse(kSeed, "`spectrum` holds complex values");
    diagonal.resize(static_cast<std::size_t>(n));
    for (std::int64_t x = 0; x < n; ++x) diagonal[static_cast<std::size_t>(x)] = complexes_of(*values, x + n * x, x + n * x + 1, &complex)[0];
    unit = unit_of(spectrum);
  } else {
    const auto draws = field_of(object(text_of(a, "draws", kSeed)), kSeed, "draws");
    on = manifold_under(draws);
    if (!on) refuse(kSeed, "`draws` lies on no manifold");
    const auto values = draws->array("values");
    const auto shape = values ? values->shape() : std::vector<std::int64_t>{};
    if (shape.empty() || shape.size() > 2) refuse(kSeed, "`draws` is [cells x draws] or [cells]");
    n = shape[0];
    const std::int64_t D = shape.size() == 2 ? shape[1] : 1;
    if (seed < 0 || seed >= n) refuse(kSeed, "`seed` is a vertex of '" + on->name() + "'");
    bool complex = false;
    const std::vector<cd> z = complexes_of(*values, 0, n * D, &complex);
    if (!complex) refuse(kSeed, "`draws` holds complex values");
    row.assign(static_cast<std::size_t>(n), 0);
    diagonal.assign(static_cast<std::size_t>(n), 0);
    for (std::int64_t x = 0; x < n; ++x)
      for (std::int64_t d = 0; d < D; ++d) {
        row[static_cast<std::size_t>(x)] += z[static_cast<std::size_t>(x * D + d)] * std::conj(z[static_cast<std::size_t>(seed * D + d)]);
        diagonal[static_cast<std::size_t>(x)] += std::norm(z[static_cast<std::size_t>(x * D + d)]);
      }
    unit = unit_of(draws).empty() ? std::string() : unit_of(draws) + "^2";
  }
  std::vector<double> coherence(static_cast<std::size_t>(n)), lag(static_cast<std::size_t>(n)), power(static_cast<std::size_t>(n));
  const double seed_power = diagonal[static_cast<std::size_t>(seed)].real();
  for (std::int64_t x = 0; x < n; ++x) {
    const auto k = static_cast<std::size_t>(x);
    power[k] = diagonal[k].real();
    const double scale = std::sqrt(power[k] * seed_power);
    coherence[k] = scale > 0 ? std::abs(row[k]) / scale : 0.0;
    lag[k] = std::arg(row[k]) / (2 * M_PI * f);
  }
  Made made;
  made.push_back(cl::Field::made(on, cl::memory_source(std::move(coherence), {n}), "coherence with the seed", "scalar", "1", ids["coherence"].get<std::string>()));
  made.push_back(cl::Field::made(on, cl::memory_source(std::move(lag), {n}), "lag to the seed", "scalar", "s", ids["lag"].get<std::string>()));
  made.push_back(cl::Field::made(on, cl::memory_source(std::move(power), {n}), "power", "scalar", unit, ids["power"].get<std::string>()));
  return made;
}

// ── edge_vectors ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
// THE SHARP (L-R02) of a 1-form on the NAMED edges of a surface: `current` a real field on the edges [E] (its flow along each edge, tail to tip) of a surface manifold that
// names its edges [E x 2]; made, a vector field on the vertices [n x 3]: x_v = A_v^-1 sum_e t_e (w_e / L_e) over the edges at v, in the vertex's tangent plane (the area-weighted
// vertex normal's), A_v = sum_e t_e t_e^T: the formula of nxr::spectral::sharpOperator, on the manifold's own edges (that one is on the intrinsic triangulation's).
Made sharp_fields(const Object& object, const Json& a) {
  const Json ids = ids_of(kSharp, a);
  const auto current = field_of(object(text_of(a, "current", kSharp)), kSharp, "current");
  const auto surface = manifold_under(current);
  if (!surface || surface->kind() != std::optional<std::string>("surface")) refuse(kSharp, "`current` (" + current->name() + ") lies on no surface");
  const auto named = surface->array("edges");
  if (!named || named->shape().size() != 2 || named->shape()[1] != 2) refuse(kSharp, "the surface '" + surface->name() + "' names no edges [E x 2] (tail, tip)");
  const std::vector<std::int32_t> edges = ints_whole(*named);
  const std::int64_t E = named->shape()[0];
  const auto values = current->array("values");
  if (!values || values->shape() != std::vector<std::int64_t>({E})) refuse(kSharp, "`current` holds one value an edge [" + std::to_string(E) + "]");
  bool complex = false;
  const std::vector<cd> w = complexes_of(*values, 0, E, &complex);
  if (complex) refuse(kSharp, "`current` holds real values");
  const std::vector<double> P = doubles_whole(*surface->array("positions"));
  const std::vector<std::int32_t> F = ints_whole(*surface->array("faces"));
  const std::int64_t n = static_cast<std::int64_t>(P.size() / 3);
  // the surface's own chords are the edges' directions at both ends; the sharp operator and the area-weighted vertex normals are the shared ones (compute)
  std::vector<double> lengths(static_cast<std::size_t>(E));
  std::vector<Eigen::Vector3d> tangent(static_cast<std::size_t>(2 * E), Eigen::Vector3d::Zero());
  for (std::int64_t e = 0; e < E; ++e) {
    const std::int32_t tail = edges[static_cast<std::size_t>(2 * e)], tip = edges[static_cast<std::size_t>(2 * e + 1)];
    const Eigen::Vector3d along = Eigen::Vector3d(&P[3 * tip]) - Eigen::Vector3d(&P[3 * tail]);
    lengths[static_cast<std::size_t>(e)] = along.norm();
    if (lengths[static_cast<std::size_t>(e)] > 0) tangent[static_cast<std::size_t>(2 * e)] = tangent[static_cast<std::size_t>(2 * e + 1)] = along / lengths[static_cast<std::size_t>(e)];
  }
  const Eigen::MatrixXd normals = geometry::vertexNormals(P.data(), static_cast<int>(n), F.data(), static_cast<int>(F.size() / 3), geometry::VertexNormalWeight::area);
  const Eigen::SparseMatrix<double> sharp = spectral::sharpOperator(static_cast<int>(n), edges.data(), static_cast<int>(E), lengths.data(), tangent, normals);
  Eigen::VectorXd flow(E);
  for (std::int64_t e = 0; e < E; ++e) flow[e] = w[static_cast<std::size_t>(e)].real();
  const Eigen::VectorXd vectors = sharp * flow;
  std::vector<double> out(vectors.data(), vectors.data() + vectors.size());
  Made made;
  made.push_back(cl::Field::made(surface, cl::memory_source(std::move(out), {n, 3}), current->name() + " at the vertices", "vector3", unit_of(current), ids["vectors"].get<std::string>()));
  return made;
}

// ── log_map (L-M21): the LOCAL CHART of a surface about the vertex `centre`: each vertex's geodesic polar coordinates (r, theta) about it, by the vector heat
// method (geometry-central's log map, nxr::geometry::logMap), written as the chart's Cartesian coordinates (r cos theta, r sin theta) [V x 2] in the positions'
// unit; theta 0 along the centre's reference edge. NaN off the centre's connected piece. `mesh`: intrinsic (mollified, Delaunay flips) or embedded (stated).
Made chart_fields(const Object& object, const Json& a) {
  const Json ids = ids_of(kChart, a);
  const auto surface = std::dynamic_pointer_cast<cl::Manifold>(object(text_of(a, "surface", kChart)));
  if (!surface || surface->kind() != std::optional<std::string>("surface")) refuse(kChart, "`surface` is a surface manifold");
  const std::vector<double> P = doubles_whole(*surface->array("positions"));
  const std::vector<std::int32_t> F = ints_whole(*surface->array("faces"));
  const int n = static_cast<int>(P.size() / 3), nf = static_cast<int>(F.size() / 3);
  const std::int64_t centre = whole_of(a, "centre", kChart);
  if (centre < 0 || centre >= n) refuse(kChart, "`centre` is a vertex of '" + surface->name() + "' (0 to " + std::to_string(n - 1) + ")");
  geometry::IntrinsicOptions options;
  options.intrinsic = a["mesh"] == "intrinsic";
  const geometry::ChartKit kit(P.data(), n, F.data(), nf, options);
  const geometry::LogMap polar = geometry::logMap(kit, static_cast<int>(centre));
  std::vector<double> out(static_cast<std::size_t>(2 * n));
  for (int v = 0; v < n; ++v) {
    out[static_cast<std::size_t>(2 * v)] = polar.r[v] * std::cos(polar.theta[v]);
    out[static_cast<std::size_t>(2 * v + 1)] = polar.r[v] * std::sin(polar.theta[v]);
  }
  Made made;
  made.push_back(cl::Field::made(surface, cl::memory_source(std::move(out), {static_cast<std::int64_t>(n), 2}), surface->name() + " chart about " + std::to_string(centre), "vector2",
                                 unit_of(surface), ids["chart"].get<std::string>()));
  return made;
}

// ── restrict_to_mesh (L-M14, a restriction to a block of rows): A SURFACE PLACED FROM A POSITIONS FIELD. `positions` a field [N x 3] on a manifold that holds the
// vertices of several meshes one block after another (a model's), `mesh` one of those meshes (a surface of the same package). The block is the one the package's
// description states for the positions' manifold under the mesh's name (`vertex_blocks`, io/templates.h); the made surface's positions are the field's rows of that block,
// its faces the mesh's own (the same array, not copied), its frame the positions' manifold's coordinate system and its unit the field's. Refused, with the reason, when the
// package states no block for the mesh, the block does not fit the mesh or the field, the manifold has no coordinate system, or the field has no unit.
Made mesh_fields(const Object& object, const Json& a) {
  const Json ids = ids_of(kMesh, a);
  const auto positions = field_of(object(text_of(a, "positions", kMesh)), kMesh, "positions");
  const auto mesh = std::dynamic_pointer_cast<cl::Manifold>(object(text_of(a, "mesh", kMesh)));
  if (!mesh || mesh->kind() != std::optional<std::string>("surface") || !mesh->array("faces")) refuse(kMesh, "`mesh` is a surface manifold with faces");
  const auto on = manifold_under(positions);
  if (!on) refuse(kMesh, "`positions` (" + positions->name() + ") lies on no manifold");
  const Json frame = on->property("coordinate_system");
  if (!frame.is_object() || !frame.contains("name") || !frame["name"].is_string() || frame["name"].get<std::string>().empty())
    refuse(kMesh, "the manifold of `positions` ('" + on->name() + "') states no coordinate system: the frame of the placed surface is not known");
  const std::string unit = unit_of(positions);
  if (unit.empty()) refuse(kMesh, "`positions` (" + positions->name() + ") states no unit");
  if (unit != "m" && unit != "mm") refuse(kMesh, "`positions` (" + positions->name() + ") is in '" + unit + "' where a surface's positions are in m or mm");
  const auto values = positions->array("values");
  const auto shape = values ? values->shape() : std::vector<std::int64_t>{};
  if (shape.size() != 2 || shape[1] != 3) refuse(kMesh, "`positions` holds [vertices x 3] values");
  const auto subject = on->holder() ? on->holder() : positions->holder();
  if (!subject) refuse(kMesh, "`positions` lies in no subject's package: no package states its vertex blocks");
  io::PackageRecord record;
  record.description = subject->package_description();
  const auto blocks = io::vertex_blocks_of(record, on->name());
  if (blocks.empty()) refuse(kMesh, "the package states no vertex blocks for '" + on->name() + "'");
  const auto block = std::find_if(blocks.begin(), blocks.end(), [&](const io::VertexBlock& b) { return b.mesh == mesh->name(); });
  if (block == blocks.end()) refuse(kMesh, "the package states no block of '" + on->name() + "' for the mesh '" + mesh->name() + "'");
  const std::int64_t mesh_vertices = mesh->property("n_vertices").get<std::int64_t>();
  if (block->count != mesh_vertices) refuse(kMesh, "the block of '" + mesh->name() + "' counts " + std::to_string(block->count) + " rows, the mesh has " + std::to_string(mesh_vertices) + " vertices");
  if (block->first < 0 || block->first + block->count > shape[0])
    refuse(kMesh, "the block of '" + mesh->name() + "' (rows " + std::to_string(block->first) + " to " + std::to_string(block->first + block->count - 1) + ") lies outside `positions`' " + std::to_string(shape[0]) + " rows");
  // the block's rows, one region of the array (its rows are contiguous), kept in the field's precision
  const std::string dtype = values->dtype();
  if (dtype != "float64" && dtype != "float32") refuse(kMesh, "`positions` holds values of dtype " + dtype + " where float32 or float64 are read");
  std::vector<std::uint8_t> rows = values->read({block->first, 0}, {block->first + block->count, 3});
  auto buffer = std::make_shared<std::vector<std::uint8_t>>(std::move(rows));
  const void* data = buffer->data();
  Json cs = frame;
  cs["unit"] = unit;
  Made made;
  made.push_back(cl::Manifold::surface(cl::memory_source(std::shared_ptr<const void>(buffer, data), data, dtype, {block->count, 3}), mesh->array("faces"),
                                       mesh->name() + " placed from " + positions->name(), nullptr, Json(), cs, ids["surface"].get<std::string>()));
  return made;
}

}  // namespace

Made view_call(const std::string& name, const Object& object, const Json& a) {
  if (name == kPath) return path_fields(object, a);
  if (name == kSeed) return seed_fields(object, a);
  if (name == kSharp) return sharp_fields(object, a);
  if (name == kChart) return chart_fields(object, a);
  if (name == kMesh) return mesh_fields(object, a);
  throw std::invalid_argument(name + " is no view operation");
}

void bind_implementations() {
  for (const char* function : {kPath, kSeed, kSharp, kChart, kMesh}) {
    const std::string name = function;
    ObjectCallable callable;
    callable.roles = [name](const Json& a) { return roles_of(name, a); };
    callable.ids = [name](const Json& a) { return ids_of(name, a); };
    callable.call = [name](const Object& object, const Json& a) { return view_call(name, object, a); };
    bind_object_callable(library_row(name), name, std::move(callable));
  }
}

}  // namespace nxr::session::view_fields
