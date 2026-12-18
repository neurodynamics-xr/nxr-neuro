// nxr::session — the makes of a volume's spectrum (makes_lattice.h).
#include "makes_lattice.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>

#include "nxr/geometry/lattice_spectrum.h"
#include "nxr/io/classes/made_objects.h"
#include "nxr/io/identity.h"

namespace nxr::session::makes {

namespace cl = io::classes;
namespace ls = geometry::lattice_spectrum;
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

}  // namespace

bool is_lattice_make(const std::string& name) { return name == kFourier; }

std::string lattice_library_row(const std::string& name) {
  if (name == kFourier) return "L-B01";
  throw std::invalid_argument(name + " is no lattice make");
}

std::vector<std::string> lattice_roles(const std::string& name, const Json& a) {
  if (name == kFourier) {
    if (a.value("direction", std::string()) == "inverse") return fourier_reads_finer(a) ? std::vector<std::string>{"lattice", "values"} : std::vector<std::string>{"values"};
    return {"frequencies", "spectrum", "radius"};
  }
  return {};
}

Json lattice_ids(const std::string& name, const Json& a) {
  if (name == kFourier) {
    const Json p = fourier_parameters(a);
    return p["direction"] == "forward" ? derived(name, a, {"field"}, p) : derived(name, a, {"spectrum", "volume"}, p);
  }
  throw std::invalid_argument(name + " is no lattice make");
}

Made lattice_make(const std::string& name, const Object& object, const Json& a) {
  if (name == kFourier) return fourier_make(object, a);
  throw std::invalid_argument(name + " is no lattice make");
}

}  // namespace nxr::session::makes
