// nxr::session — the operations on a field on a lattice (lattice_operations.h).
#include "lattice_operations.h"
#include "array_values.h"
#include "operation_callables.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <stdexcept>

#include "nxr/exterior_calculus/lattice_conduction.h"
#include "nxr/geometry/lattice_fill.h"
#include "nxr/geometry/lattice_tetrahedra.h"
#include "nxr/geometry/lattice_pointwise.h"
#include "nxr/geometry/lattice_sheets.h"
#include "nxr/geometry/lattice_spectrum.h"
#include "nxr/signal/shapes.h"
#include "nxr/io/classes/made_objects.h"
#include "nxr/io/identity.h"

namespace nxr::session::lattice_operations {

using Made = Objects;
using nxr::session::doubles_of;
using nxr::session::ints_of;

namespace cl = io::classes;
namespace ls = geometry::lattice_spectrum;
namespace lp = geometry::lattice_pointwise;
namespace lsh = geometry::lattice_sheets;
using Object = ObjectFinder;

namespace {

[[noreturn]] void refuse(const std::string& operation, const std::string& why) { throw std::invalid_argument(operation + ": " + why); }

std::string text_of(const Json& a, const char* key, const std::string& operation) {
  if (!a.contains(key) || !a[key].is_string()) refuse(operation, std::string("`") + key + "` is the id of an object");
  return a[key].get<std::string>();
}
std::string choice_of(const Json& a, const char* key, const std::string& operation, const std::vector<std::string>& allowed) {
  if (!a.contains(key) || !a[key].is_string()) {
    std::string list;
    for (const auto& s : allowed) list += (list.empty() ? "" : ", ") + s;
    refuse(operation, std::string("`") + key + "` is one of " + list + " (it has no default)");
  }
  const std::string v = a[key].get<std::string>();
  if (std::find(allowed.begin(), allowed.end(), v) == allowed.end()) {
    std::string list;
    for (const auto& s : allowed) list += (list.empty() ? "" : ", ") + s;
    refuse(operation, std::string("`") + key + "` is one of " + list + ", not " + v);
  }
  return v;
}

// the geometry of a volume manifold: its counts, its voxel-to-mm transform (row-major 4 x 4) and the length of each axis' step
struct Lattice {
  ls::Counts counts{};
  std::array<double, 16> voxel_to_mm{};
  ls::Spacing spacing{};
  std::shared_ptr<cl::Manifold> manifold;
};
Lattice lattice_of(const std::shared_ptr<cl::Instance>& object, const std::string& operation, const char* role) {
  const auto m = std::dynamic_pointer_cast<cl::Manifold>(object);
  if (!m || !cl::is_lattice_volume(*m)) refuse(operation, std::string("`") + role + "` is a volume manifold");
  Lattice out;
  out.manifold = m;
  const Json shape = m->property("shape");
  if (!shape.is_array() || shape.size() != 3) refuse(operation, "the volume '" + m->name() + "' states no shape");
  for (std::size_t a = 0; a < 3; ++a) out.counts[a] = shape[a].get<std::int64_t>();
  out.voxel_to_mm = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
  const Json transform = m->property("voxel_to_mm");
  if (transform.is_array() && transform.size() == 4)
    for (std::size_t r = 0; r < 4; ++r)
      for (std::size_t c = 0; c < 4; ++c) out.voxel_to_mm[4 * r + c] = transform[r][c].get<double>();
  for (std::size_t a = 0; a < 3; ++a)
    out.spacing[a] = std::sqrt(out.voxel_to_mm[a] * out.voxel_to_mm[a] + out.voxel_to_mm[4 + a] * out.voxel_to_mm[4 + a] + out.voxel_to_mm[8 + a] * out.voxel_to_mm[8 + a]);
  return out;
}

// a field on a manifold of `n` cells: its values as doubles, [n x channels] row-major (a complex value as real and imaginary parts when `complex_out`)
std::vector<double> reals_of(const cl::ArraySource& a) {
  const auto bytes = a.read();
  const std::string dt = a.dtype();
  std::size_t n = 0;
  if (dt == "float64") n = bytes.size() / 8;
  else if (dt == "float32" || dt == "int32") n = bytes.size() / 4;
  else if (dt == "int64") n = bytes.size() / 8;
  else if (dt == "uint8") n = bytes.size();
  else throw std::invalid_argument("values of dtype " + dt + " where a real field is read");
  std::vector<double> out(n);
  for (std::size_t k = 0; k < n; ++k) {
    if (dt == "float64") std::memcpy(&out[k], bytes.data() + 8 * k, 8);
    else if (dt == "float32") { float f; std::memcpy(&f, bytes.data() + 4 * k, 4); out[k] = f; }
    else if (dt == "int32") { std::int32_t i; std::memcpy(&i, bytes.data() + 4 * k, 4); out[k] = i; }
    else if (dt == "int64") { std::int64_t i; std::memcpy(&i, bytes.data() + 8 * k, 8); out[k] = static_cast<double>(i); }
    else out[k] = bytes[k];
  }
  return out;
}
std::vector<std::complex<double>> complexes_of(const cl::ArraySource& a) {
  const auto bytes = a.read();
  const std::string dt = a.dtype();
  if (dt != "complex128" && dt != "complex64") throw std::invalid_argument("values of dtype " + dt + " where a complex field is read");
  const std::size_t n = dt == "complex128" ? bytes.size() / 16 : bytes.size() / 8;
  std::vector<std::complex<double>> out(n);
  for (std::size_t k = 0; k < n; ++k) {
    if (dt == "complex128") std::memcpy(&out[k], bytes.data() + 16 * k, 16);
    else { std::complex<float> c; std::memcpy(&c, bytes.data() + 8 * k, 8); out[k] = c; }
  }
  return out;
}

std::shared_ptr<const cl::ArraySource> complex_source(std::vector<std::complex<double>> values, std::vector<std::int64_t> shape) {
  auto buffer = std::make_shared<std::vector<std::complex<double>>>(std::move(values));
  const void* data = buffer->data();
  return cl::memory_source(std::shared_ptr<const void>(buffer, data), data, "complex128", std::move(shape));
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

Json derived(const std::string& name, const Json& a, const std::vector<const char*>& input_keys, const Json& parameters) {
  const std::string op = name;
  io::Inputs inputs;
  for (const char* k : input_keys) inputs[k] = {text_of(a, k, op)};
  const std::string derivation = io::derivation_id(library_row(name), inputs, parameters, name + " 1");
  Json made = Json::object();
  for (const auto& role : roles_of(name, a)) made[role] = io::made_id(derivation, role);
  return made;
}

// ── lattice_fourier ───────────────────────────────────────────────────────────────────────────────────────────────────────────
// forward: `field` (one real channel on a volume) -> the frequencies (a points manifold, one a bin of the half spectrum, positions the signed frequencies along the lattice's
// axes in cycles per length), the spectrum (a complex field on them) and the radius (a real field: |k|). inverse: `spectrum` and `volume` -> the field read at the volume's
// own points, or at a finer lattice of `read_shape` points (zero-padded spectrum: band-limited interpolation)
const char* kFourier = "lattice_fourier";

Json fourier_parameters(const Json& a) {
  const std::string direction = choice_of(a, "direction", kFourier, {"forward", "inverse"});
  Json p{{"direction", direction}};
  if (direction == "inverse" && a.contains("read_shape") && !a["read_shape"].is_null()) {
    if (!a["read_shape"].is_array() || a["read_shape"].size() != 3) refuse(kFourier, "`read_shape` is the three counts of the lattice read, one an axis");
    Json shape = Json::array();
    for (const auto& n : a["read_shape"]) {
      if (!n.is_number_integer() || n.get<std::int64_t>() < 1) refuse(kFourier, "`read_shape` holds whole numbers of at least 1");
      shape.push_back(n.get<std::int64_t>());
    }
    p["read_shape"] = shape;
  } else if (a.contains("read_shape") && !a["read_shape"].is_null()) {
    refuse(kFourier, "`read_shape` is for the inverse transform");
  }
  return p;
}
bool fourier_reads_finer(const Json& a) { return a.value("direction", std::string()) == "inverse" && a.contains("read_shape") && a["read_shape"].is_array(); }

Made fourier_run(const Object& object, const Json& a) {
  const Json parameters = fourier_parameters(a);
  const Json ids = ids_of(kFourier, a);
  Made made;
  if (parameters["direction"] == "forward") {
    const auto field = field_of(object(text_of(a, "field", kFourier)), kFourier, "field");
    const auto on = manifold_under(field);
    const Lattice lattice = lattice_of(on, kFourier, "field's manifold");
    const auto values = field->array("values");
    if (!values || values->size() != ls::voxels(lattice.counts))
      refuse(kFourier, "`field` (" + field->name() + ") has " + std::to_string(values ? values->size() : 0) + " values, one real channel on the " + std::to_string(ls::voxels(lattice.counts)) + " voxels is read");
    const std::vector<ls::cd> spectrum = ls::forward(reals_of(*values), lattice.counts);
    const std::int64_t n = ls::bins(lattice.counts);
    const auto kx = ls::frequencyAxes(lattice.counts, lattice.spacing, 0), ky = ls::frequencyAxes(lattice.counts, lattice.spacing, 1), kz = ls::frequencyAxes(lattice.counts, lattice.spacing, 2);
    std::vector<double> positions, radius;
    positions.reserve(static_cast<std::size_t>(3 * n));
    radius.reserve(static_cast<std::size_t>(n));
    for (const double x : kx)
      for (const double y : ky)
        for (const double z : kz) {
          positions.insert(positions.end(), {x, y, z});
          radius.push_back(std::sqrt(x * x + y * y + z * z));
        }
    const std::string unit = field->property("unit").is_string() ? field->property("unit").get<std::string>() : std::string();
    const auto frequencies = cl::Manifold::points(cl::memory_source(std::move(positions), {n, 3}), on->name() + " frequencies", Json{{"name", "frequency"}}, ids["frequencies"].get<std::string>());
    made.push_back(frequencies);
    made.push_back(cl::Field::made(frequencies, complex_source(spectrum, {n}), field->name() + " spectrum", "complex", unit, ids["spectrum"].get<std::string>()));
    made.push_back(cl::Field::made(frequencies, cl::memory_source(std::move(radius), {n}), on->name() + " frequency radius", "scalar", "cycles/mm", ids["radius"].get<std::string>()));
    return made;
  }
  const auto spectrum = field_of(object(text_of(a, "spectrum", kFourier)), kFourier, "spectrum");
  const Lattice source = lattice_of(object(text_of(a, "volume", kFourier)), kFourier, "volume");
  const auto values = spectrum->array("values");
  if (!values || values->size() != ls::bins(source.counts))
    refuse(kFourier, "`spectrum` (" + spectrum->name() + ") has " + std::to_string(values ? values->size() : 0) + " bins, the half spectrum of the " + std::to_string(source.counts[0]) + " x " + std::to_string(source.counts[1]) +
                         " x " + std::to_string(source.counts[2]) + " lattice has " + std::to_string(ls::bins(source.counts)));
  ls::Counts read = source.counts;
  if (parameters.contains("read_shape"))
    for (std::size_t k = 0; k < 3; ++k) read[k] = parameters["read_shape"][k].get<std::int64_t>();
  std::vector<ls::cd> bins = complexes_of(*values);
  std::vector<double> out;
  try {
    out = ls::inverse(read == source.counts ? bins : ls::embed(bins, source.counts, read), read);
  } catch (const std::invalid_argument& e) {
    refuse(kFourier, e.what());
  }
  std::shared_ptr<cl::Manifold> on = source.manifold;
  if (read != source.counts) {
    std::vector<double> m(source.voxel_to_mm.begin(), source.voxel_to_mm.end());
    for (std::size_t c = 0; c < 3; ++c)   // the finer lattice starts at the same first point; its step is the source's times n / n_read along each axis
      for (std::size_t r = 0; r < 3; ++r) m[4 * r + c] *= static_cast<double>(source.counts[c]) / static_cast<double>(read[c]);
    on = cl::Manifold::volume({read[0], read[1], read[2]}, m, source.manifold->property("axes").get<std::vector<std::string>>(), source.manifold->name() + " read", Json(), ids["lattice"].get<std::string>());
    made.push_back(on);
  }
  const std::string unit = spectrum->property("unit").is_string() ? spectrum->property("unit").get<std::string>() : std::string();
  made.push_back(cl::Field::made(on, cl::memory_source(std::move(out), {ls::voxels(read)}), spectrum->name() + " inverse", "scalar", unit, ids["values"].get<std::string>()));
  return made;
}

// ── the reads of a bank and their pointwise steps ──────────────────────────────────────────────────────────────────────────────
// A reading is a field on the volume of [voxels x levels] values (the level fastest): a bank's member is a level.
const char* kBank = "lattice_bank";
const char* kEigen = "lattice_symmetric_eigen";
const char* kArgmax = "lattice_argmax_levels";
const char* kMonogenic = "lattice_monogenic";

const std::array<const char*, 6> kHessianRoles{"h_00", "h_11", "h_22", "h_01", "h_02", "h_12"};

int order_of(const Json& a, const char* operation) {
  if (!a.contains("riesz_order") || !a["riesz_order"].is_number_integer()) refuse(operation, "`riesz_order` is 0 (the band), 1 (the band and its three Riesz parts) or 2 (the Riesz transform twice: six components); it has no default");
  const std::int64_t order = a["riesz_order"].get<std::int64_t>();
  if (order < 0 || order > 2) refuse(operation, "`riesz_order` is 0, 1 or 2, not " + std::to_string(order));
  return static_cast<int>(order);
}

// the members as stated: {shape, parameters, multiplier}, each stated back
Json members_of(const Json& a, const char* operation) {
  if (!a.contains("members") || !a["members"].is_array() || a["members"].empty()) refuse(operation, "`members` is a list of at least one {shape, parameters, multiplier}");
  Json out = Json::array();
  for (const auto& m : a["members"]) {
    if (!m.is_object() || !m.contains("shape") || !m["shape"].is_string()) refuse(operation, "a member names its `shape` (a shape of the gain library)");
    Json parameters = Json::object();
    if (m.contains("parameters")) {
      if (!m["parameters"].is_object()) refuse(operation, "a member's `parameters` are named numbers");
      for (const auto& [key, value] : m["parameters"].items()) {
        if (!value.is_number()) refuse(operation, "the parameter '" + key + "' of the shape '" + m["shape"].get<std::string>() + "' is a number");
        parameters[key] = value.get<double>();
      }
    }
    if (!m.contains("multiplier") || !m["multiplier"].is_number()) refuse(operation, "a member states its `multiplier` (it has no default; 1 for none)");
    out.push_back(Json{{"shape", m["shape"].get<std::string>()}, {"parameters", parameters}, {"multiplier", m["multiplier"].get<double>()}});
  }
  return out;
}

std::vector<ls::BankMember> bank_members(const Json& members, const char* operation) {
  std::vector<ls::BankMember> out;
  for (const auto& m : members) {
    ls::BankMember member;
    member.shape = m["shape"].get<std::string>();
    for (const auto& [key, value] : m["parameters"].items()) member.parameters[key] = value.get<double>();
    member.multiplier = m["multiplier"].get<double>();
    try {
      (void)nxr::spectral::shapes::shape(member.shape);
    } catch (const std::invalid_argument& e) {
      refuse(operation, e.what());
    }
    out.push_back(member);
  }
  return out;
}

Json bank_parameters(const Json& a) {
  Json p{{"riesz_order", order_of(a, kBank)}, {"members", members_of(a, kBank)}};
  if (a.contains("read_shape") && !a["read_shape"].is_null()) {
    if (!a["read_shape"].is_array() || a["read_shape"].size() != 3) refuse(kBank, "`read_shape` is the three counts of the lattice read");
    Json shape = Json::array();
    for (const auto& n : a["read_shape"]) {
      if (!n.is_number_integer() || n.get<std::int64_t>() < 1) refuse(kBank, "`read_shape` holds whole numbers of at least 1");
      shape.push_back(n.get<std::int64_t>());
    }
    p["read_shape"] = shape;
  }
  return p;
}

std::vector<std::string> component_roles(int order) {
  if (order == 0) return {"band"};
  if (order == 1) return {"even", "odd_0", "odd_1", "odd_2"};
  return std::vector<std::string>(kHessianRoles.begin(), kHessianRoles.end());
}

// the same first point and the step divided by the count ratio: the lattice a finer read is on
std::shared_ptr<cl::Manifold> finer_lattice(const Lattice& source, const ls::Counts& read, const std::string& id) {
  std::vector<double> m(source.voxel_to_mm.begin(), source.voxel_to_mm.end());
  for (std::size_t c = 0; c < 3; ++c)
    for (std::size_t r = 0; r < 3; ++r) m[4 * r + c] *= static_cast<double>(source.counts[c]) / static_cast<double>(read[c]);
  return cl::Manifold::volume({read[0], read[1], read[2]}, m, source.manifold->property("axes").get<std::vector<std::string>>(), source.manifold->name() + " read", Json(), id);
}

std::shared_ptr<cl::Field> level_field(const std::shared_ptr<cl::Manifold>& on, std::vector<double> values, std::int64_t voxels, std::int64_t levels, const std::string& name, const std::string& unit, const std::string& id) {
  if (levels == 1) return cl::Field::made(on, cl::memory_source(std::move(values), {voxels}), name, "scalar", unit, id);
  return cl::Field::made(on, cl::memory_source(std::move(values), {voxels, levels}), name, "scalar", unit, id);
}

Made bank_run(const Object& object, const Json& a) {
  const Json parameters = bank_parameters(a);
  const Json ids = ids_of(kBank, a);
  const auto spectrum = field_of(object(text_of(a, "spectrum", kBank)), kBank, "spectrum");
  const Lattice source = lattice_of(object(text_of(a, "volume", kBank)), kBank, "volume");
  const auto values = spectrum->array("values");
  if (!values || values->size() != ls::bins(source.counts)) refuse(kBank, "`spectrum` (" + spectrum->name() + ") is not the half spectrum of the volume's lattice");
  ls::Counts read = source.counts;
  if (parameters.contains("read_shape"))
    for (std::size_t k = 0; k < 3; ++k) read[k] = parameters["read_shape"][k].get<std::int64_t>();
  const int order = parameters["riesz_order"].get<int>();
  ls::BankReading reading;
  try {
    reading = ls::readBank(complexes_of(*values), source.counts, source.spacing, read, bank_members(parameters["members"], kBank), order);
  } catch (const std::invalid_argument& e) {
    refuse(kBank, e.what());
  }
  Made made;
  std::shared_ptr<cl::Manifold> on = source.manifold;
  if (read != source.counts) {
    on = finer_lattice(source, read, ids["lattice"].get<std::string>());
    made.push_back(on);
  }
  const std::int64_t n = ls::voxels(read), L = reading.levels;
  const std::string unit = spectrum->property("unit").is_string() ? spectrum->property("unit").get<std::string>() : std::string();
  const auto roles = component_roles(order);
  for (std::size_t c = 0; c < roles.size(); ++c) made.push_back(level_field(on, std::move(reading.values[c]), n, L, spectrum->name() + " " + roles[c], unit, ids[roles[c]].get<std::string>()));
  std::vector<double> positions(static_cast<std::size_t>(3 * L), 0.0);
  for (std::int64_t l = 0; l < L; ++l) positions[static_cast<std::size_t>(3 * l)] = static_cast<double>(l);
  const auto levels = cl::Manifold::points(cl::memory_source(std::move(positions), {L, 3}), spectrum->name() + " levels", Json{{"name", "level"}}, ids["levels"].get<std::string>());
  made.push_back(levels);
  made.push_back(cl::Field::made(levels, cl::memory_source(std::move(reading.band_gain), {L}), spectrum->name() + " noise gain", "scalar", "", ids["noise_gain"].get<std::string>()));
  return made;
}

// the fields on one volume that a pointwise operation reads, [voxels x levels] each
struct Levels {
  std::shared_ptr<cl::Manifold> on;
  std::int64_t voxels = 0, levels = 0;
  std::string unit;
};
std::vector<double> read_levels(const Object& object, const Json& a, const char* key, const char* operation, Levels& shape) {
  const auto field = field_of(object(text_of(a, key, operation)), operation, key);
  const auto on = manifold_under(field);
  const Lattice lattice = lattice_of(on, operation, key);
  const auto values = field->array("values");
  const std::int64_t n = ls::voxels(lattice.counts);
  if (!values || values->size() < n || values->size() % n != 0) refuse(operation, std::string("`") + key + "` (" + field->name() + ") holds a whole number of levels over the volume's " + std::to_string(n) + " voxels");
  const std::int64_t levels = values->size() / n;
  if (shape.on) {
    if (shape.on->id() != on->id()) refuse(operation, std::string("`") + key + "` is on another volume than the first input");
    if (shape.levels != levels) refuse(operation, std::string("`") + key + "` has " + std::to_string(levels) + " levels, the first input " + std::to_string(shape.levels));
  } else {
    shape.on = on;
    shape.voxels = n;
    shape.levels = levels;
    shape.unit = field->property("unit").is_string() ? field->property("unit").get<std::string>() : std::string();
  }
  return reals_of(*values);
}

Made eigen_run(const Object& object, const Json& a) {
  const Json ids = ids_of(kEigen, a);
  Levels shape;
  std::array<std::vector<double>, 6> h;
  for (std::size_t c = 0; c < 6; ++c) h[c] = read_levels(object, a, kHessianRoles[c], kEigen, shape);
  const auto e = lp::symmetricEigen(h, shape.voxels * shape.levels);
  Made made;
  const auto push = [&](const char* role, std::vector<double> v) { made.push_back(level_field(shape.on, std::move(v), shape.voxels, shape.levels, std::string(role), shape.unit, ids[role].get<std::string>())); };
  push("largest", e.largest);
  push("middle", e.middle);
  push("smallest", e.smallest);
  std::array<std::vector<double>, 3> direction;
  for (auto& d : direction) d.resize(e.largest.size());
  for (std::size_t i = 0; i < e.largest.size(); ++i)
    for (std::size_t k = 0; k < 3; ++k) direction[k][i] = e.direction[3 * i + k];
  push("direction_0", direction[0]);
  push("direction_1", direction[1]);
  push("direction_2", direction[2]);
  return made;
}

Json argmax_parameters(const Json& a) {
  if (!a.contains("level_values") || !a["level_values"].is_array() || a["level_values"].empty()) refuse(kArgmax, "`level_values` is the value of each level, one number a level");
  Json values = Json::array();
  for (const auto& v : a["level_values"]) {
    if (!v.is_number()) refuse(kArgmax, "`level_values` holds numbers");
    values.push_back(v.get<double>());
  }
  if (!a.contains("logarithmic") || !a["logarithmic"].is_boolean()) refuse(kArgmax, "`logarithmic` is true or false (it has no default): whether the refinement between levels is on the logarithm of their values");
  return Json{{"level_values", values}, {"logarithmic", a["logarithmic"].get<bool>()}};
}

Made argmax_run(const Object& object, const Json& a) {
  const Json parameters = argmax_parameters(a);
  const Json ids = ids_of(kArgmax, a);
  Levels shape;
  const std::vector<double> score = read_levels(object, a, "score", kArgmax, shape);
  const std::vector<double> values = parameters["level_values"].get<std::vector<double>>();
  if (static_cast<std::int64_t>(values.size()) != shape.levels) refuse(kArgmax, "`level_values` has " + std::to_string(values.size()) + " values, the score has " + std::to_string(shape.levels) + " levels");
  lp::LevelArgmax r;
  try {
    r = lp::argmaxLevels(score, shape.voxels, values, parameters["logarithmic"].get<bool>());
  } catch (const std::invalid_argument& e) {
    refuse(kArgmax, e.what());
  }
  Made made;
  made.push_back(level_field(shape.on, std::move(r.best), shape.voxels, 1, "best", shape.unit, ids["best"].get<std::string>()));
  made.push_back(level_field(shape.on, std::move(r.level), shape.voxels, 1, "level", "", ids["level"].get<std::string>()));
  made.push_back(cl::Field::made(shape.on, cl::memory_source(std::move(r.index), {shape.voxels}), "level index", "scalar", "", ids["index"].get<std::string>()));
  return made;
}

Made monogenic_run(const Object& object, const Json& a) {
  const Json ids = ids_of(kMonogenic, a);
  Levels shape;
  const std::vector<double> even = read_levels(object, a, "even", kMonogenic, shape);
  std::array<std::vector<double>, 3> odd;
  for (std::size_t d = 0; d < 3; ++d) odd[d] = read_levels(object, a, ("odd_" + std::to_string(d)).c_str(), kMonogenic, shape);
  const auto m = lp::monogenic(even, odd, shape.voxels, shape.levels);
  Made made;
  made.push_back(level_field(shape.on, m.amplitude, shape.voxels, shape.levels, "amplitude", shape.unit, ids["amplitude"].get<std::string>()));
  made.push_back(level_field(shape.on, m.phase, shape.voxels, shape.levels, "phase", "rad", ids["phase"].get<std::string>()));
  for (std::size_t d = 0; d < 3; ++d) made.push_back(level_field(shape.on, m.orientation[d], shape.voxels, shape.levels, "orientation " + std::to_string(d), "", ids["orientation_" + std::to_string(d)].get<std::string>()));
  return made;
}

// ── the sheet detector's stages ────────────────────────────────────────────────────────────────────────────────────────────────
const char* kClip = "lattice_clip";
const char* kPosition = "sheet_position";
const char* kWidth = "sheet_width";

double number_of(const Json& a, const char* key, const char* operation, const char* meaning) {
  if (!a.contains(key) || !a[key].is_number()) refuse(operation, std::string("`") + key + "` is a number (it has no default): " + meaning);
  return a[key].get<double>();
}

Json clip_parameters(const Json& a) { return Json{{"level", number_of(a, "level", kClip, "the value above which the field is cut (the grey-matter level)")}}; }

Made clip_run(const Object& object, const Json& a) {
  const Json parameters = clip_parameters(a);
  const Json ids = ids_of(kClip, a);
  Levels shape;
  const std::vector<double> values = read_levels(object, a, "field", kClip, shape);
  return {level_field(shape.on, lsh::clip(values, parameters["level"].get<double>()), shape.voxels, shape.levels, "clipped", shape.unit, ids["clipped"].get<std::string>())};
}

Json position_parameters(const Json& a) {
  Json p{{"members", members_of(a, kPosition)}};
  const std::vector<std::pair<const char*, const char*>> numbers = {
      {"noise_sigma", "the standard deviation of the volume's noise, in its own units"}, {"noise_multiple", "how many noise levels an energy must exceed to count"},
      {"regularisation", "added to the total amplitude so that quiet places read zero, above 0"}, {"energy_tie_break", "the share of the dark-even energy added to the score to order equal congruencies"},
      {"structure_sigma", "the width of the Gaussian that smooths the structure tensor, in the lattice's length unit"}, {"suppression_step", "the distance along the normal at which a ridge is compared, in the lattice's length unit"},
      {"congruency_threshold", "the congruency a ridge must exceed"}};
  for (const auto& [key, meaning] : numbers) p[key] = number_of(a, key, kPosition, meaning);
  return p;
}

Made position_run(const Object& object, const Json& a) {
  const Json parameters = position_parameters(a);
  const Json ids = ids_of(kPosition, a);
  Levels shape;
  const std::vector<double> even = read_levels(object, a, "even", kPosition, shape);
  std::array<std::vector<double>, 3> odd;
  for (std::size_t d = 0; d < 3; ++d) odd[d] = read_levels(object, a, ("odd_" + std::to_string(d)).c_str(), kPosition, shape);
  const Lattice read = lattice_of(shape.on, kPosition, "even");
  const Lattice source = lattice_of(object(text_of(a, "noise_volume", kPosition)), kPosition, "noise_volume");
  const std::vector<ls::BankMember> members = bank_members(parameters["members"], kPosition);
  if (static_cast<std::int64_t>(members.size()) != shape.levels) refuse(kPosition, "`members` has " + std::to_string(members.size()) + " members, the reads have " + std::to_string(shape.levels) + " levels");
  std::vector<double> gains;
  for (const auto& m : members) gains.push_back(ls::bandGain(m, source.counts, source.spacing));   // the white noise of the SOURCE lattice, whatever lattice the bank was read on
  lsh::SheetPositionOptions options;
  options.noise_sigma = parameters["noise_sigma"];
  options.noise_multiple = parameters["noise_multiple"];
  options.regularisation = parameters["regularisation"];
  options.energy_tie_break = parameters["energy_tie_break"];
  options.structure_sigma = parameters["structure_sigma"];
  options.suppression_step = parameters["suppression_step"];
  options.congruency_threshold = parameters["congruency_threshold"];
  lsh::SheetPosition r;
  try {
    r = lsh::sheetPosition(even, odd, gains, shape.levels, read.counts, read.spacing, options);
  } catch (const std::invalid_argument& e) {
    refuse(kPosition, e.what());
  }
  Made made;
  made.push_back(level_field(shape.on, std::move(r.congruency), shape.voxels, 1, "congruency", "", ids["congruency"].get<std::string>()));
  made.push_back(level_field(shape.on, std::move(r.score), shape.voxels, 1, "score", "", ids["score"].get<std::string>()));
  made.push_back(cl::Field::made(shape.on, cl::memory_source(std::move(r.position), {shape.voxels}), "position", "scalar", "", ids["position"].get<std::string>()));
  for (std::size_t d = 0; d < 3; ++d) made.push_back(level_field(shape.on, std::move(r.normal[d]), shape.voxels, 1, "normal " + std::to_string(d), "", ids["normal_" + std::to_string(d)].get<std::string>()));
  return made;
}

Json width_parameters(const Json& a) {
  Json p;
  const std::vector<std::pair<const char*, const char*>> numbers = {
      {"reference_sigma", "the width of the Gaussian the Hessian was read at, in the lattice's length unit"}, {"blur_sigma", "the width of the volume's own blur (its voxel and point spread), in the same unit"},
      {"outside_ratio", "the intensity of the sheet's tissue over that around it (what the contrast is taken of), below 1"}, {"probe_distance", "how far either side along the normal the low-passed volume is read"},
      {"minimum_contrast", "the smallest contrast divided by, above 0"}, {"lookup_points", "the points of the mass-to-width table, at least 2"}};
  for (const auto& [key, meaning] : numbers) p[key] = number_of(a, key, kWidth, meaning);
  return p;
}

Made width_run(const Object& object, const Json& a) {
  const Json parameters = width_parameters(a);
  const Json ids = ids_of(kWidth, a);
  Levels shape;
  const std::vector<double> position = read_levels(object, a, "position", kWidth, shape);
  std::array<std::vector<double>, 3> normal;
  for (std::size_t d = 0; d < 3; ++d) normal[d] = read_levels(object, a, ("normal_" + std::to_string(d)).c_str(), kWidth, shape);
  const std::vector<double> largest = read_levels(object, a, "largest", kWidth, shape), lowpass = read_levels(object, a, "lowpass", kWidth, shape);
  if (shape.levels != 1) refuse(kWidth, "every input is one value a voxel");
  const Lattice lattice = lattice_of(shape.on, kWidth, "position");
  lsh::SheetWidthOptions options;
  options.reference_sigma = parameters["reference_sigma"];
  options.blur_sigma = parameters["blur_sigma"];
  options.outside_ratio = parameters["outside_ratio"];
  options.probe_distance = parameters["probe_distance"];
  options.minimum_contrast = parameters["minimum_contrast"];
  options.lookup_points = parameters["lookup_points"].get<double>() == std::floor(parameters["lookup_points"].get<double>()) ? static_cast<std::int64_t>(parameters["lookup_points"].get<double>()) : 0;
  std::vector<std::int32_t> flags(position.size());
  for (std::size_t v = 0; v < position.size(); ++v) flags[v] = position[v] > 0.5 ? 1 : 0;
  std::vector<double> width;
  try {
    width = lsh::sheetWidth(flags, normal, largest, lowpass, lattice.counts, lattice.spacing, options);
  } catch (const std::invalid_argument& e) {
    refuse(kWidth, e.what());
  }
  return {level_field(shape.on, std::move(width), shape.voxels, 1, "width", "mm", ids["width"].get<std::string>())};
}


// ── the volume conductor on a lattice (nxr/exterior_calculus/lattice_conduction.h, nxr/geometry/lattice_fill.h) ─────────────────────────────────────────────────
// lattice_fill        volume, surfaces [ids, innermost first], supersampling -> inside_0 .. inside_{S-1}: each surface's inside fraction per cube (3-cells)
// lattice_conduction  volume, inside [ids], conductivity [S + 1, S/m], mixing (arithmetic | harmonic: how a cube of several regions mixes them; cut_cell: each edge's
//                     conductance from the sub-points of its dual face, tissue lengths in series, columns in parallel: also `surfaces` [ids, the fill's] and an even
//                     `supersampling`), dipole_position [mm],
//                     dipole_moment [A.m], tolerance, max_iterations -> conductivity (3-cells),
//                     primary (J_p, 1-cells: the flux through the dual faces, A), source_density (d0^T J_p, 0-cells, A), potential (phi, 0-cells, V), electric
//                     (E = -d0 phi, 1-cells, V), volume_current (J_v, 1-cells, A), current (J = J_p + J_v, 1-cells, A)
// lattice_biot_savart current [id, 1-cells], permeability -> vector_potential (A, 1-cells, Wb), magnetic (B = d1 A, 2-cells, Wb)
// lattice_read_points field [id on a volume], measure (point | edge | dual_face | face), points [a manifold with positions] -> values (on the points' manifold)
// lattice_streamlines field [id on a volume], measure (edge | dual_face | face), seeds [a manifold with positions], step [mm], max_steps, stop_fraction
//                     -> paths (points), line (the seed a point's line starts from), magnitude (the density along it)
namespace lcd = geometry::lattice_conduction;
const char* kFill = "lattice_fill";
const char* kConduction = "lattice_conduction";
const char* kBiotSavart = "lattice_biot_savart";
const char* kReadPoints = "lattice_read_points";
const char* kStreamlines = "lattice_streamlines";

// the lattice of a volume whose voxel-to-mm is axis-aligned (a diagonal of spacings and a translation): the complex's cells are the volume's own
lcd::Lattice complex_of(const Lattice& l, const char* operation) {
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c)
      if (r != c && l.voxel_to_mm[4 * r + c] != 0) refuse(operation, "the volume '" + l.manifold->name() + "' is not axis-aligned (its voxel-to-mm has off-diagonal terms)");
  lcd::Lattice g;
  for (int a = 0; a < 3; ++a) {
    if (!(l.voxel_to_mm[5 * a] > 0)) refuse(operation, "the volume's voxel-to-mm has a diagonal term not above 0");
    g.counts[a] = l.counts[a];
    g.spacing[a] = l.voxel_to_mm[5 * a];
    g.origin[a] = l.voxel_to_mm[4 * a + 3];
  }
  return g;
}
std::vector<std::string> id_list_of(const Json& a, const char* key, const char* operation) {
  if (!a.contains(key) || !a[key].is_array() || a[key].empty()) refuse(operation, std::string("`") + key + "` is a list of object ids");
  std::vector<std::string> out;
  for (const auto& x : a[key]) {
    if (!x.is_string()) refuse(operation, std::string("`") + key + "` holds object ids");
    out.push_back(x.get<std::string>());
  }
  return out;
}
std::vector<double> numbers_of(const Json& a, const char* key, const char* operation, std::size_t count, const char* meaning) {
  if (!a.contains(key) || !a[key].is_array() || (count > 0 && a[key].size() != count)) refuse(operation, std::string("`") + key + "` is a list of numbers (no default): " + meaning);
  std::vector<double> out;
  for (const auto& x : a[key]) {
    if (!x.is_number()) refuse(operation, std::string("`") + key + "` holds numbers: " + meaning);
    out.push_back(x.get<double>());
  }
  return out;
}
lcd::Measure measure_of(const Json& a, const char* operation, bool point_allowed) {
  std::vector<std::string> allowed = {"edge", "dual_face", "face"};
  if (point_allowed) allowed.insert(allowed.begin(), "point");
  const std::string m = choice_of(a, "measure", operation, allowed);
  return m == "point" ? lcd::Measure::Point : m == "edge" ? lcd::Measure::Edge : m == "dual_face" ? lcd::Measure::DualFace : lcd::Measure::Face;
}
// a field on a volume: its values (one channel, on the cells of its own rank) and the volume
struct LatticeValues {
  std::vector<double> values;
  Lattice lattice;
  std::shared_ptr<cl::Field> field;
};
LatticeValues lattice_values(const Object& object, const Json& a, const char* key, const char* operation) {
  LatticeValues out;
  out.field = field_of(object(text_of(a, key, operation)), operation, key);
  out.lattice = lattice_of(manifold_under(out.field), operation, key);
  const auto values = out.field->array("values");
  if (!values) refuse(operation, "`" + std::string(key) + "` holds no values");
  out.values = reals_of(*values);
  return out;
}
std::vector<double> positions_of(const std::shared_ptr<cl::Instance>& object, const char* operation, const char* role) {
  const auto m = std::dynamic_pointer_cast<cl::Manifold>(object);
  if (!m || !m->array("positions")) refuse(operation, std::string("`") + role + "` is a manifold with positions");
  return reals_of(*m->array("positions"));
}

// ── lattice_gain ({spectrum, volume, factors}; L-F02 on a lattice's spectrum): the spectrum times the product of the factors (lattice_spectrum.h, applyGain), each
// {kind: shape (with shape, parameters, multiplier as a bank's member) | riesz (axis) | derivative (axis) | inverse_laplacian | box (width: three lengths) |
// power (exponent) | stored (gain: a field of one value a bin on the spectrum's frequencies)} -> made.spectrum, on the same frequencies
const char* kGain = "lattice_gain";
Json gain_parameters(const Json& a) {
  if (!a.contains("factors") || !a["factors"].is_array() || a["factors"].empty()) refuse(kGain, "`factors` is a list of at least one {kind, ...}");
  Json out = Json::array();
  for (const auto& f : a["factors"]) {
    if (!f.is_object() || !f.contains("kind") || !f["kind"].is_string()) refuse(kGain, "a factor names its `kind`: shape, riesz, derivative, inverse_laplacian, box, power or stored");
    const std::string kind = f["kind"].get<std::string>();
    Json g{{"kind", kind}};
    if (kind == "shape") {
      g["member"] = members_of(Json{{"members", Json::array({f})}}, kGain)[0];
    } else if (kind == "riesz" || kind == "derivative") {
      if (!f.contains("axis") || !f["axis"].is_number_integer()) refuse(kGain, "a " + kind + " factor states its `axis` (0, 1 or 2)");
      g["axis"] = f["axis"];
    } else if (kind == "box") {
      g["width"] = numbers_of(f, "width", kGain, 3, "the box's widths along the three axes, in the lattice's length unit");
    } else if (kind == "power") {
      g["exponent"] = number_of(f, "exponent", kGain, "the power of |k|");
    } else if (kind == "stored") {
      g["gain"] = text_of(f, "gain", kGain);
    } else if (kind != "inverse_laplacian") {
      refuse(kGain, "no factor '" + kind + "' (shape, riesz, derivative, inverse_laplacian, box, power, stored)");
    }
    out.push_back(g);
  }
  return Json{{"factors", out}};
}
Made gain_run(const Object& object, const Json& a) {
  const Json parameters = gain_parameters(a);
  const Json ids = ids_of(kGain, a);
  const auto spectrum = field_of(object(text_of(a, "spectrum", kGain)), kGain, "spectrum");
  const Lattice source = lattice_of(object(text_of(a, "volume", kGain)), kGain, "volume");
  const auto values = spectrum->array("values");
  if (!values || values->size() != ls::bins(source.counts)) refuse(kGain, "`spectrum` (" + spectrum->name() + ") is not the half spectrum of the volume's lattice");
  std::vector<ls::GainFactor> factors;
  for (const auto& f : parameters["factors"]) {
    ls::GainFactor g;
    g.kind = f["kind"].get<std::string>();
    if (g.kind == "shape") g.member = bank_members(Json::array({f["member"]}), kGain)[0];
    if (f.contains("axis")) g.axis = f["axis"].get<int>();
    if (f.contains("width")) for (int k = 0; k < 3; ++k) g.width[static_cast<std::size_t>(k)] = f["width"][static_cast<std::size_t>(k)].get<double>();
    if (f.contains("exponent")) g.exponent = f["exponent"].get<double>();
    if (g.kind == "stored") {
      const auto stored = field_of(object(f["gain"].get<std::string>()), kGain, "gain");
      const auto gv = stored->array("values");
      if (!gv) refuse(kGain, "a stored gain holds no values");
      g.gain = gv->dtype().rfind("complex", 0) == 0 ? complexes_of(*gv) : [&] { std::vector<ls::cd> c; for (const double r : reals_of(*gv)) c.emplace_back(r, 0); return c; }();
    }
    factors.push_back(std::move(g));
  }
  std::vector<ls::cd> out;
  try {
    out = ls::applyGain(complexes_of(*values), source.counts, source.spacing, factors);
  } catch (const std::invalid_argument& e) {
    refuse(kGain, e.what());
  }
  const std::int64_t n = static_cast<std::int64_t>(out.size());
  const std::string unit = spectrum->property("unit").is_string() ? spectrum->property("unit").get<std::string>() : std::string();
  return {cl::Field::made(manifold_under(spectrum), complex_source(std::move(out), {n}), spectrum->name() + " with a gain", "complex", unit, ids["spectrum"].get<std::string>())};
}

Json fill_parameters(const Json& a) {
  const double s = number_of(a, "supersampling", kFill, "the sub-points along each axis of a cube (s^3 a cube), a whole number of at least 1");
  if (s < 1 || s != std::floor(s)) refuse(kFill, "`supersampling` is a whole number of at least 1");
  return Json{{"supersampling", static_cast<std::int64_t>(s)}};
}
Json conduction_parameters(const Json& a) {
  const auto inside = id_list_of(a, "inside", kConduction);
  const std::string mixing = choice_of(a, "mixing", kConduction, {"arithmetic", "harmonic", "cut_cell"});
  Json cut = Json::object();   // cut_cell reads the surfaces themselves (the sub-points' regions, not the cubes' fractions): their sampling is stated with it
  if (mixing == "cut_cell") {
    const double s = number_of(a, "supersampling", kConduction, "mixing cut_cell: the sub-points along each axis of a cube, an even whole number of at least 2");
    if (s < 2 || s != std::floor(s) || std::fmod(s, 2.0) != 0) refuse(kConduction, "`supersampling` is an even whole number of at least 2");
    cut["supersampling"] = static_cast<std::int64_t>(s);
    if (id_list_of(a, "surfaces", kConduction).size() != inside.size()) refuse(kConduction, "mixing cut_cell: `surfaces` are the same surfaces as `inside`, one each");
  }
  Json out{{"conductivity", numbers_of(a, "conductivity", kConduction, inside.size() + 1, "S/m of each region, inside the first surface first, the outside last")},
              {"dipole_position", numbers_of(a, "dipole_position", kConduction, 3, "the dipole's position, mm")},
              {"dipole_moment", numbers_of(a, "dipole_moment", kConduction, 3, "the dipole's moment, A.m")},
              {"tolerance", number_of(a, "tolerance", kConduction, "the relative residual the conjugate gradients stop at")},
              {"max_iterations", number_of(a, "max_iterations", kConduction, "the most conjugate-gradient iterations")},
              {"mixing", mixing}};
  for (const auto& [k, v] : cut.items()) out[k] = v;
  return out;
}
Json biot_savart_parameters(const Json& a) { return Json{{"permeability", number_of(a, "permeability", kBiotSavart, "mu_0, T.m/A")}}; }
Json read_points_parameters(const Json& a) { return Json{{"measure", choice_of(a, "measure", kReadPoints, {"point", "edge", "dual_face", "face"})}}; }
Json streamlines_parameters(const Json& a) {
  return Json{{"measure", choice_of(a, "measure", kStreamlines, {"edge", "dual_face", "face"})}, {"step", number_of(a, "step", kStreamlines, "the step along a line, mm")},
              {"max_steps", number_of(a, "max_steps", kStreamlines, "the most steps each way from a seed")},
              {"stop_fraction", number_of(a, "stop_fraction", kStreamlines, "a line ends where the density falls below this fraction of its seed's")}};
}

Json derived_lists(const std::string& name, const Json& a, const std::vector<const char*>& single, const std::vector<const char*>& lists, const Json& parameters) {
  io::Inputs inputs;
  for (const char* k : single) inputs[k] = {text_of(a, k, name)};
  for (const char* k : lists) inputs[k] = id_list_of(a, k, name.c_str());
  const std::string derivation = io::derivation_id(library_row(name), inputs, parameters, name + " 1");
  Json made = Json::object();
  for (const auto& role : roles_of(name, a)) made[role] = io::made_id(derivation, role);
  return made;
}

Made fill_run(const Object& object, const Json& a) {
  const Json parameters = fill_parameters(a);
  const Json ids = ids_of(kFill, a);
  const Lattice volume = lattice_of(object(text_of(a, "volume", kFill)), kFill, "volume");
  const lcd::Lattice g = complex_of(volume, kFill);
  Made made;
  const auto surfaces = id_list_of(a, "surfaces", kFill);
  for (std::size_t s = 0; s < surfaces.size(); ++s) {
    const auto surface = std::dynamic_pointer_cast<cl::Manifold>(object(surfaces[s]));
    if (!surface || !surface->array("positions") || !surface->array("faces")) refuse(kFill, "`surfaces` are surfaces of triangles (positions and faces)");
    const std::vector<double> positions = reals_of(*surface->array("positions")), face_values = reals_of(*surface->array("faces"));
    std::vector<std::int64_t> faces(face_values.size());
    for (std::size_t k = 0; k < faces.size(); ++k) faces[k] = static_cast<std::int64_t>(face_values[k]);
    std::vector<double> inside;
    try {
      inside = geometry::lattice_fill::insideFractions(g.counts, g.origin, g.spacing, positions, faces, parameters["supersampling"].get<int>());
    } catch (const std::invalid_argument& e) {
      refuse(kFill, e.what());
    }
    const std::string role = "inside_" + std::to_string(s);
    made.push_back(cl::Field::made(volume.manifold, cl::memory_source(std::move(inside), {lcd::cubes(g)}), "inside " + surface->name(), "scalar", "1", ids[role].get<std::string>(), 3));
  }
  return made;
}

Made conduction_run(const Object& object, const Json& a) {
  const Json parameters = conduction_parameters(a);
  const Json ids = ids_of(kConduction, a);
  const Lattice volume = lattice_of(object(text_of(a, "volume", kConduction)), kConduction, "volume");
  const lcd::Lattice g = complex_of(volume, kConduction);
  const auto inside_ids = id_list_of(a, "inside", kConduction);
  const std::int64_t S = static_cast<std::int64_t>(inside_ids.size()), cubes = lcd::cubes(g);
  std::vector<double> inside(static_cast<std::size_t>(cubes * S));
  for (std::int64_t s = 0; s < S; ++s) {
    const auto f = field_of(object(inside_ids[static_cast<std::size_t>(s)]), kConduction, "inside");
    const auto values = reals_of(*f->array("values"));
    if (static_cast<std::int64_t>(values.size()) != cubes) refuse(kConduction, "an inside fraction (" + f->name() + ") has " + std::to_string(values.size()) + " values, the volume " + std::to_string(cubes) + " cubes");
    for (std::int64_t c = 0; c < cubes; ++c) inside[static_cast<std::size_t>(c * S + s)] = values[static_cast<std::size_t>(c)];
  }
  const auto conductivity = parameters["conductivity"].get<std::vector<double>>();
  const auto position = parameters["dipole_position"].get<std::vector<double>>(), moment = parameters["dipole_moment"].get<std::vector<double>>();
  std::vector<double> sigma, star, primary, rhs;
  lcd::ConductionSolution solved;
  try {
    const bool cut_cell = parameters["mixing"] == "cut_cell";
    sigma = lcd::insideToConductivity(inside, S, conductivity, parameters["mixing"] == "harmonic" ? lcd::Mixing::Harmonic : lcd::Mixing::Arithmetic);   // cut_cell: shown as the cubes' arithmetic mean
    if (cut_cell) {
      std::vector<geometry::lattice_fill::Mesh> meshes;
      for (const auto& id : id_list_of(a, "surfaces", kConduction)) {
        const auto surface = std::dynamic_pointer_cast<cl::Manifold>(object(id));
        if (!surface || !surface->array("positions") || !surface->array("faces")) refuse(kConduction, "`surfaces` are surfaces of triangles (positions and faces)");
        geometry::lattice_fill::Mesh mesh;
        mesh.positions = reals_of(*surface->array("positions"));
        const std::vector<double> face_values = reals_of(*surface->array("faces"));
        mesh.faces.assign(face_values.begin(), face_values.end());
        meshes.push_back(std::move(mesh));
      }
      star = geometry::lattice_fill::cutCellEdgeStar(g.counts, g.origin, g.spacing, meshes, conductivity, parameters["supersampling"].get<int>());
    } else {
      star = lcd::edgeStar(g, sigma);
    }
    primary = lcd::dipoleCurrent(g, {position[0], position[1], position[2]}, {moment[0], moment[1], moment[2]});
    rhs = lcd::coboundary0(g, primary);
    solved = lcd::solveConduction(g, star, rhs, parameters["tolerance"].get<double>(), parameters["max_iterations"].get<int>());
  } catch (const std::invalid_argument& e) {
    refuse(kConduction, e.what());
  }
  std::vector<double> electric = lcd::d0(g, solved.potential);
  for (auto& v : electric) v = -v;
  std::vector<double> volume_current(electric.size()), current(electric.size());
  for (std::size_t e = 0; e < electric.size(); ++e) {
    volume_current[e] = star[e] * electric[e];
    current[e] = primary[e] + volume_current[e];
  }
  char solve[200];
  std::snprintf(solve, sizeof solve, "potential (conjugate gradients: %d iterations, relative residual %.2e, %lld conductor points)", solved.iterations, solved.relativeResidual,
                static_cast<long long>(solved.conductorPoints));
  const auto on = volume.manifold;
  const std::int64_t ne = lcd::edges(g), np = lcd::points(g);
  Made made;
  made.push_back(cl::Field::made(on, cl::memory_source(std::move(sigma), {cubes}), "conductivity", "scalar", "S/m", ids["conductivity"].get<std::string>(), 3));
  made.push_back(cl::Field::made(on, cl::memory_source(std::move(primary), {ne}), "primary current", "scalar", "A", ids["primary"].get<std::string>(), 1));
  made.push_back(cl::Field::made(on, cl::memory_source(std::move(rhs), {np}), "source density", "scalar", "A", ids["source_density"].get<std::string>(), 0));
  made.push_back(cl::Field::made(on, cl::memory_source(std::move(solved.potential), {np}), solve, "scalar", "V", ids["potential"].get<std::string>(), 0));
  made.push_back(cl::Field::made(on, cl::memory_source(std::move(electric), {ne}), "electric field", "scalar", "V", ids["electric"].get<std::string>(), 1));
  made.push_back(cl::Field::made(on, cl::memory_source(std::move(volume_current), {ne}), "volume current", "scalar", "A", ids["volume_current"].get<std::string>(), 1));
  made.push_back(cl::Field::made(on, cl::memory_source(std::move(current), {ne}), "total current", "scalar", "A", ids["current"].get<std::string>(), 1));
  return made;
}

Made biot_savart_run(const Object& object, const Json& a) {
  const Json parameters = biot_savart_parameters(a);
  const Json ids = ids_of(kBiotSavart, a);
  const LatticeValues j = lattice_values(object, a, "current", kBiotSavart);
  const lcd::Lattice g = complex_of(j.lattice, kBiotSavart);
  if (static_cast<std::int64_t>(j.values.size()) != lcd::edges(g)) refuse(kBiotSavart, "`current` is one value an edge of the volume (a flux through each dual face)");
  std::vector<double> potential, flux;
  try {
    potential = lcd::freeSpacePotential(g, j.values, parameters["permeability"].get<double>());
    flux = lcd::d1(g, potential);
  } catch (const std::invalid_argument& e) {
    refuse(kBiotSavart, e.what());
  }
  Made made;
  made.push_back(cl::Field::made(j.lattice.manifold, cl::memory_source(std::move(potential), {lcd::edges(g)}), "vector potential", "scalar", "Wb", ids["vector_potential"].get<std::string>(), 1));
  made.push_back(cl::Field::made(j.lattice.manifold, cl::memory_source(std::move(flux), {lcd::faces(g)}), "magnetic flux", "scalar", "Wb", ids["magnetic"].get<std::string>(), 2));
  return made;
}

Made read_points_run(const Object& object, const Json& a) {
  read_points_parameters(a);
  const Json ids = ids_of(kReadPoints, a);
  const lcd::Measure m = measure_of(a, kReadPoints, true);
  const LatticeValues f = lattice_values(object, a, "field", kReadPoints);
  const lcd::Lattice g = complex_of(f.lattice, kReadPoints);
  const auto target = std::dynamic_pointer_cast<cl::Manifold>(object(text_of(a, "points", kReadPoints)));
  const std::vector<double> at = positions_of(target, kReadPoints, "points");
  std::vector<double> values;
  try {
    values = lcd::readAtPoints(g, f.values, m, at);
  } catch (const std::invalid_argument& e) {
    refuse(kReadPoints, e.what());
  }
  const std::int64_t n = static_cast<std::int64_t>(at.size() / 3);
  const std::string unit = f.field->property("unit").is_string() ? f.field->property("unit").get<std::string>() : std::string();
  const std::string density = m == lcd::Measure::Point ? unit : unit + (m == lcd::Measure::Edge ? "/m" : "/m^2");
  if (m == lcd::Measure::Point) return {cl::Field::made(target, cl::memory_source(std::move(values), {n}), f.field->name() + " at points", "scalar", density, ids["values"].get<std::string>())};
  return {cl::Field::made(target, cl::memory_source(std::move(values), {n, 3}), f.field->name() + " at points", "vector3", density, ids["values"].get<std::string>())};
}

Made streamlines_run(const Object& object, const Json& a) {
  const Json parameters = streamlines_parameters(a);
  const Json ids = ids_of(kStreamlines, a);
  const lcd::Measure m = measure_of(a, kStreamlines, false);
  const LatticeValues f = lattice_values(object, a, "field", kStreamlines);
  const lcd::Lattice g = complex_of(f.lattice, kStreamlines);
  const std::vector<double> seeds = positions_of(object(text_of(a, "seeds", kStreamlines)), kStreamlines, "seeds");
  lcd::Streamlines s;
  try {
    s = lcd::streamlines(g, f.values, m, seeds, parameters["step"].get<double>(), parameters["max_steps"].get<int>(), parameters["stop_fraction"].get<double>());
  } catch (const std::invalid_argument& e) {
    refuse(kStreamlines, e.what());
  }
  const std::int64_t n = static_cast<std::int64_t>(s.line.size());
  if (n == 0) refuse(kStreamlines, "no line starts at the seeds (the density is 0 there, or they are outside the lattice)");
  const auto paths = cl::Manifold::points(cl::memory_source(std::move(s.positions), {n, 3}), f.field->name() + " lines", f.lattice.manifold->property("coordinate_system"), ids["paths"].get<std::string>());
  Made made;
  made.push_back(paths);
  made.push_back(cl::Field::labelling(paths, cl::memory_source(std::move(s.line), {n}), {}, 0, f.field->name() + " line", ids["line"].get<std::string>()));
  made.push_back(cl::Field::made(paths, cl::memory_source(std::move(s.magnitude), {n}), f.field->name() + " density along the lines", "scalar", "", ids["magnitude"].get<std::string>()));
  return made;
}

// ── lattice_tetrahedra (L-M45, proposed; lattice_tetrahedra.h): volume [an axis-aligned lattice], surfaces [ids: closed, nested, innermost first], snap (a fraction
// of the least spacing in [0, 0.5): vertices nearer a surface move onto it), outside (keep | drop: the region outside the last surface), region_names (optional:
// one name a region, inside the first surface first) -> mesh (a tetrahedral mesh), tissue (a labelling of its tetrahedra: the number of surfaces each lies
// outside of), quality (its tetrahedra's least and greatest dihedral angles, degrees, [m x 2])
const char* kTetrahedra = "lattice_tetrahedra";
Json tetrahedra_parameters(const Json& a) {
  const double snap = number_of(a, "snap", kTetrahedra, "a fraction of the least spacing in [0, 0.5): vertices nearer a surface than it move onto the surface");
  if (!(snap >= 0 && snap < 0.5)) refuse(kTetrahedra, "`snap` is a fraction of the spacing in [0, 0.5)");
  Json p{{"snap", snap}, {"outside", choice_of(a, "outside", kTetrahedra, {"keep", "drop"})}};
  if (a.contains("region_names")) {
    const std::size_t S = id_list_of(a, "surfaces", kTetrahedra).size();
    if (!a["region_names"].is_array() || a["region_names"].size() != S + 1) refuse(kTetrahedra, "`region_names` names each region, inside the first surface first and the outside last (" + std::to_string(S + 1) + " names)");
    for (const auto& n : a["region_names"]) if (!n.is_string()) refuse(kTetrahedra, "`region_names` are names");
    p["region_names"] = a["region_names"];
  }
  return p;
}
Made tetrahedra_run(const Object& object, const Json& a) {
  const Json parameters = tetrahedra_parameters(a);
  const Json ids = ids_of(kTetrahedra, a);
  const Lattice volume = lattice_of(object(text_of(a, "volume", kTetrahedra)), kTetrahedra, "volume");
  const lcd::Lattice g = complex_of(volume, kTetrahedra);
  std::vector<geometry::lattice_fill::Mesh> meshes;
  for (const auto& id : id_list_of(a, "surfaces", kTetrahedra)) {
    const auto surface = std::dynamic_pointer_cast<cl::Manifold>(object(id));
    if (!surface || !surface->array("positions") || !surface->array("faces")) refuse(kTetrahedra, "`surfaces` are surfaces of triangles (positions and faces)");
    geometry::lattice_fill::Mesh mesh;
    mesh.positions = reals_of(*surface->array("positions"));
    const std::vector<double> face_values = reals_of(*surface->array("faces"));
    mesh.faces.assign(face_values.begin(), face_values.end());
    meshes.push_back(std::move(mesh));
  }
  geometry::lattice_tetrahedra::CutMesh cut;
  try {
    cut = geometry::lattice_tetrahedra::cutLattice(g.counts, g.origin, g.spacing, meshes, parameters["snap"].get<double>(), parameters["outside"] == "keep");
  } catch (const std::invalid_argument& e) {
    refuse(kTetrahedra, e.what());
  }
  const auto angles = geometry::lattice_tetrahedra::dihedralAngles(cut.positions, cut.tetrahedra);
  const auto n = static_cast<std::int64_t>(cut.positions.size() / 3), m = static_cast<std::int64_t>(cut.tetrahedra.size() / 4);
  std::vector<double> quality(2 * static_cast<std::size_t>(m));
  for (std::size_t t = 0; t < static_cast<std::size_t>(m); ++t) { quality[2 * t] = angles.least[t]; quality[2 * t + 1] = angles.greatest[t]; }
  char record[240];
  std::snprintf(record, sizeof record, "tetrahedra of %s cut at %zu surfaces (%lld snapped, %lld snaps refused, %lld cut vertices, %lld cut tetrahedra)", volume.manifold->name().c_str(),
                meshes.size(), static_cast<long long>(cut.snapped), static_cast<long long>(cut.snaps_refused), static_cast<long long>(cut.cut_vertices), static_cast<long long>(cut.cut_tetrahedra));
  const auto mesh = cl::Manifold::tetrahedral(cl::memory_source(std::move(cut.positions), {n, 3}), cl::memory_source(std::move(cut.tetrahedra), {m, 4}), record,
                                              volume.manifold->property("coordinate_system"), ids["mesh"].get<std::string>());
  std::vector<std::string> names;
  if (parameters.contains("region_names")) for (const auto& x : parameters["region_names"]) names.push_back(x.get<std::string>());
  Made made;
  made.push_back(mesh);
  made.push_back(cl::Field::labelling(mesh, cl::memory_source(std::move(cut.region), {m}), names, 3, "tissue", ids["tissue"].get<std::string>()));
  made.push_back(cl::Field::made(mesh, cl::memory_source(std::move(quality), {m, 2}), "dihedral angles (least, greatest)", "scalar", "degree", ids["quality"].get<std::string>(), 3));
  return made;
}


}  // namespace

std::string library_row(const std::string& name) {
  if (name == kFourier) return "L-B01";
  if (name == kBank) return "L-F02";
  if (name == kEigen) return "L-P12";
  if (name == kArgmax) return "L-P13";
  if (name == kMonogenic) return "L-T02";
  if (name == kClip) return "L-P02";
  if (name == kPosition) return "L-S13";
  if (name == kWidth) return "L-ME20";
  if (name == kGain) return "L-F02";
  if (name == kFill) return "L-M35";
  if (name == kConduction) return "L-E09";
  if (name == kBiotSavart) return "L-M33";
  if (name == kReadPoints) return "L-M25";
  if (name == kStreamlines) return "L-DR04";
  if (name == kTetrahedra) return "L-M45";
  throw std::invalid_argument(name + " is no lattice operation");
}


namespace {
std::vector<std::string> roles_unchecked(const std::string& name, const Json& a);
}

std::vector<std::string> roles_of(const std::string& name, const Json& a) {
  try {
    return roles_unchecked(name, a);
  } catch (const std::invalid_argument&) {
    return {};   // arguments that do not fit: the operation refuses them when it is applied, with the reason
  }
}

namespace {
std::vector<std::string> roles_unchecked(const std::string& name, const Json& a) {
  if (name == kFourier) {
    if (a.value("direction", std::string()) == "inverse") return fourier_reads_finer(a) ? std::vector<std::string>{"lattice", "values"} : std::vector<std::string>{"values"};
    return {"frequencies", "spectrum", "radius"};
  }
  if (name == kBank) {
    std::vector<std::string> roles;
    if (a.contains("read_shape") && a["read_shape"].is_array()) roles.push_back("lattice");
    for (const auto& r : component_roles(order_of(a, kBank))) roles.push_back(r);
    roles.push_back("levels");
    roles.push_back("noise_gain");
    return roles;
  }
  if (name == kEigen) return {"largest", "middle", "smallest", "direction_0", "direction_1", "direction_2"};
  if (name == kArgmax) return {"best", "level", "index"};
  if (name == kMonogenic) return {"amplitude", "phase", "orientation_0", "orientation_1", "orientation_2"};
  if (name == kClip) return {"clipped"};
  if (name == kPosition) return {"congruency", "score", "position", "normal_0", "normal_1", "normal_2"};
  if (name == kWidth) return {"width"};
  if (name == kGain) return {"spectrum"};
  if (name == kFill) {
    std::vector<std::string> roles;
    for (std::size_t s = 0; s < id_list_of(a, "surfaces", kFill).size(); ++s) roles.push_back("inside_" + std::to_string(s));
    return roles;
  }
  if (name == kConduction) return {"conductivity", "primary", "source_density", "potential", "electric", "volume_current", "current"};
  if (name == kBiotSavart) return {"vector_potential", "magnetic"};
  if (name == kReadPoints) return {"values"};
  if (name == kStreamlines) return {"paths", "line", "magnitude"};
  if (name == kTetrahedra) return {"mesh", "tissue", "quality"};
  return {};
}
}  // namespace

namespace {
Json derived_ids(const std::string& name, const Json& a) {
  if (name == kFourier) {
    const Json p = fourier_parameters(a);
    return p["direction"] == "forward" ? derived(name, a, {"field"}, p) : derived(name, a, {"spectrum", "volume"}, p);
  }
  if (name == kBank) return derived(name, a, {"spectrum", "volume"}, bank_parameters(a));
  if (name == kEigen) return derived(name, a, {"h_00", "h_11", "h_22", "h_01", "h_02", "h_12"}, Json::object());
  if (name == kArgmax) return derived(name, a, {"score"}, argmax_parameters(a));
  if (name == kMonogenic) return derived(name, a, {"even", "odd_0", "odd_1", "odd_2"}, Json::object());
  if (name == kClip) return derived(name, a, {"field"}, clip_parameters(a));
  if (name == kPosition) return derived(name, a, {"even", "odd_0", "odd_1", "odd_2", "noise_volume"}, position_parameters(a));
  if (name == kWidth) return derived(name, a, {"position", "normal_0", "normal_1", "normal_2", "largest", "lowpass"}, width_parameters(a));
  if (name == kGain) return derived(name, a, {"spectrum", "volume"}, gain_parameters(a));
  if (name == kFill) return derived_lists(name, a, {"volume"}, {"surfaces"}, fill_parameters(a));
  if (name == kConduction) {
    const Json p = conduction_parameters(a);
    return p["mixing"] == "cut_cell" ? derived_lists(name, a, {"volume"}, {"inside", "surfaces"}, p) : derived_lists(name, a, {"volume"}, {"inside"}, p);
  }
  if (name == kBiotSavart) return derived(name, a, {"current"}, biot_savart_parameters(a));
  if (name == kReadPoints) return derived(name, a, {"field", "points"}, read_points_parameters(a));
  if (name == kStreamlines) return derived(name, a, {"field", "seeds"}, streamlines_parameters(a));
  if (name == kTetrahedra) return derived_lists(name, a, {"volume"}, {"surfaces"}, tetrahedra_parameters(a));
  throw std::invalid_argument(name + " is no lattice operation");
}
}  // namespace

Json ids_of(const std::string& name, const Json& a) {
  const Json derived_from_inputs = derived_ids(name, a);
  // a pipeline names the made objects' ids itself (its node's outputs, derived from the node's inputs and parameters): they are used as given when `made` holds every role
  if (a.contains("made") && a["made"].is_object()) {
    bool every = true;
    for (const auto& [role, id] : derived_from_inputs.items()) every = every && a["made"].contains(role) && a["made"][role].is_string();
    if (every) return a["made"];
  }
  return derived_from_inputs;
}

Made call(const std::string& name, const Object& object, const Json& a) {
  if (name == kFourier) return fourier_run(object, a);
  if (name == kBank) return bank_run(object, a);
  if (name == kEigen) return eigen_run(object, a);
  if (name == kArgmax) return argmax_run(object, a);
  if (name == kMonogenic) return monogenic_run(object, a);
  if (name == kClip) return clip_run(object, a);
  if (name == kPosition) return position_run(object, a);
  if (name == kWidth) return width_run(object, a);
  if (name == kGain) return gain_run(object, a);
  if (name == kFill) return fill_run(object, a);
  if (name == kConduction) return conduction_run(object, a);
  if (name == kBiotSavart) return biot_savart_run(object, a);
  if (name == kReadPoints) return read_points_run(object, a);
  if (name == kStreamlines) return streamlines_run(object, a);
  if (name == kTetrahedra) return tetrahedra_run(object, a);
  throw std::invalid_argument(name + " is no lattice operation");
}

void bind_implementations() {
  for (const char* function : {kFourier, kBank, kEigen, kArgmax, kMonogenic, kClip, kPosition, kWidth, kFill, kConduction, kBiotSavart, kReadPoints, kStreamlines, kGain, kTetrahedra}) {
    const std::string name = function;
    ObjectCallable callable;
    callable.roles = [name](const Json& a) { return roles_of(name, a); };
    callable.ids = [name](const Json& a) { return ids_of(name, a); };
    callable.call = [name](const Object& object, const Json& a) { return call(name, object, a); };
    bind_object_callable(library_row(name), name, std::move(callable));
  }
}

}  // namespace nxr::session::lattice_operations
