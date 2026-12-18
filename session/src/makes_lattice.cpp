// nxr::session — the makes of a volume's spectrum (makes_lattice.h).
#include "makes_lattice.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>

#include "nxr/geometry/lattice_pointwise.h"
#include "nxr/geometry/lattice_spectrum.h"
#include "nxr/signal/shapes.h"
#include "nxr/io/classes/made_objects.h"
#include "nxr/io/identity.h"

namespace nxr::session::makes {

namespace cl = io::classes;
namespace ls = geometry::lattice_spectrum;
namespace lp = geometry::lattice_pointwise;
using Object = std::function<std::shared_ptr<cl::Instance>(const std::string&)>;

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
  if (!m || m->kind() != std::optional<std::string>("volume")) refuse(operation, std::string("`") + role + "` is a volume manifold");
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
  const std::string derivation = io::derivation_id(lattice_library_row(name), inputs, parameters, name + " 1");
  Json made = Json::object();
  for (const auto& role : lattice_roles(name, a)) made[role] = io::made_id(derivation, role);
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

Made fourier_make(const Object& object, const Json& a) {
  const Json parameters = fourier_parameters(a);
  const Json ids = lattice_ids(kFourier, a);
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

Made bank_make(const Object& object, const Json& a) {
  const Json parameters = bank_parameters(a);
  const Json ids = lattice_ids(kBank, a);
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

// the fields on one volume that a pointwise make reads, [voxels x levels] each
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

Made eigen_make(const Object& object, const Json& a) {
  const Json ids = lattice_ids(kEigen, a);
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

Made argmax_make(const Object& object, const Json& a) {
  const Json parameters = argmax_parameters(a);
  const Json ids = lattice_ids(kArgmax, a);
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

Made monogenic_make(const Object& object, const Json& a) {
  const Json ids = lattice_ids(kMonogenic, a);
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

}  // namespace

bool is_lattice_make(const std::string& name) { return name == kFourier || name == kBank || name == kEigen || name == kArgmax || name == kMonogenic; }

std::string lattice_library_row(const std::string& name) {
  if (name == kFourier) return "L-B01";
  if (name == kBank) return "L-F02";
  if (name == kEigen) return "L-P12";
  if (name == kArgmax) return "L-P13";
  if (name == kMonogenic) return "L-T02";
  throw std::invalid_argument(name + " is no lattice make");
}

namespace {
std::vector<std::string> lattice_roles_of(const std::string& name, const Json& a);
}

std::vector<std::string> lattice_roles(const std::string& name, const Json& a) {
  try {
    return lattice_roles_of(name, a);
  } catch (const std::invalid_argument&) {
    return {};   // arguments that do not fit: the make refuses them when it is applied, with the reason
  }
}

namespace {
std::vector<std::string> lattice_roles_of(const std::string& name, const Json& a) {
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
  return {};
}
}  // namespace

Json lattice_ids(const std::string& name, const Json& a) {
  if (name == kFourier) {
    const Json p = fourier_parameters(a);
    return p["direction"] == "forward" ? derived(name, a, {"field"}, p) : derived(name, a, {"spectrum", "volume"}, p);
  }
  if (name == kBank) return derived(name, a, {"spectrum", "volume"}, bank_parameters(a));
  if (name == kEigen) return derived(name, a, {"h_00", "h_11", "h_22", "h_01", "h_02", "h_12"}, Json::object());
  if (name == kArgmax) return derived(name, a, {"score"}, argmax_parameters(a));
  if (name == kMonogenic) return derived(name, a, {"even", "odd_0", "odd_1", "odd_2"}, Json::object());
  throw std::invalid_argument(name + " is no lattice make");
}

Made lattice_make(const std::string& name, const Object& object, const Json& a) {
  if (name == kFourier) return fourier_make(object, a);
  if (name == kBank) return bank_make(object, a);
  if (name == kEigen) return eigen_make(object, a);
  if (name == kArgmax) return argmax_make(object, a);
  if (name == kMonogenic) return monogenic_make(object, a);
  throw std::invalid_argument(name + " is no lattice make");
}

}  // namespace nxr::session::makes
