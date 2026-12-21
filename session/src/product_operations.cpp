// nxr::session — the operations on a field on a product M x M (product_operations.h).
#include "product_operations.h"
#include "array_values.h"
#include "operation_callables.h"
#include "runtime_fields.h"

#include <algorithm>
#include <atomic>
#include <complex>
#include <cstring>
#include <stdexcept>

#include "nxr/exterior_calculus/dec.h"
#include "nxr/exterior_calculus/product_complex.h"
#include "nxr/geometry/surface_arrays.h"
#include "nxr/io/classes/made_objects.h"
#include "nxr/io/identity.h"
#include "nxr/linear_algebra/crossspectral_decomposition.h"
#include "nxr/signal/mode_power.h"
#include "nxr/signal/shapes.h"
#include "nxr/spectral_geometry/flow_readout.h"
#include "nxr/spectral_geometry/intrinsic_forms.h"

namespace nxr::session::product_operations {

// the stored modes, the kept bindings and a recording spectrum's chunking, shared with the runtime fields (runtime_fields.h)
using runtime_fields::kept_binding;
using runtime_fields::recording_chunking;
using runtime_fields::surface_modes;
using runtime_fields::SurfaceModes;

namespace cl = io::classes;
namespace pr = geometry::product;
using Object = ObjectFinder;
using Made = Objects;
using Eigen::MatrixXcd;

namespace {

const char* kCross = "cross_spectrum";
const char* kSwap = "product_swap";
const char* kDiagonal = "diagonal_pullback";
const char* kCurrent = "phase_current";
const char* kNear = "near_diagonal";
const char* kGain = "product_gain";
const char* kLaplacian = "product_laplacian";
const char* kComplex = "product_complex";
const char* kBand = "cross_spectrum_band";
const char* kModePower = "mode_power";
const char* kSplit = "flow_split";
const char* kStanding = "standing_patterns";

[[noreturn]] void refuse(const std::string& operation, const std::string& why) { throw std::invalid_argument(operation + ": " + why); }

std::string text_of(const Json& a, const char* key, const std::string& operation) {
  if (!a.contains(key) || !a[key].is_string()) refuse(operation, std::string("`") + key + "` is the id of an object");
  return a[key].get<std::string>();
}
bool has(const Json& a, const char* key) { return a.contains(key) && a[key].is_string(); }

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

// the draws of a field on M: complex values [n x D] (or [n]: one draw), as a matrix
MatrixXcd draws_of(const std::shared_ptr<cl::Field>& field, const std::string& operation, const char* role) {
  const auto values = field->array("values");
  if (!values || (values->dtype() != "complex128" && values->dtype() != "complex64")) refuse(operation, std::string("`") + role + "` (" + field->name() + ") holds complex values");
  const auto shape = values->shape();
  if (shape.empty() || shape.size() > 2) refuse(operation, std::string("`") + role + "` is [cells x draws] or [cells]");
  const std::int64_t n = shape[0], d = shape.size() == 2 ? shape[1] : 1;
  const auto bytes = values->read();
  const bool wide = values->dtype() == "complex128";
  MatrixXcd out(n, d);
  for (std::int64_t x = 0; x < n; ++x)
    for (std::int64_t k = 0; k < d; ++k) {
      const std::size_t at = static_cast<std::size_t>(x * d + k);
      if (wide) { std::complex<double> c; std::memcpy(&c, bytes.data() + 16 * at, 16); out(x, k) = c; }
      else { std::complex<float> c; std::memcpy(&c, bytes.data() + 8 * at, 8); out(x, k) = std::complex<double>(c); }
    }
  return out;
}

// the product field behind a field on a product: the draws it was made from (held factored, in this session), or, read back from the store, its stored values [n n] as a dense field
// (the draws are not stored: the values are, as the first run wrote them; every operation reads either). The values are read whole: the field is stored whole.
std::shared_ptr<const pr::ProductField> product_field_of(const std::shared_ptr<cl::Field>& field, const std::shared_ptr<cl::Manifold>& factor, const std::string& operation, const char* role) {
  const auto values = field->array("values");
  if (const auto source = std::dynamic_pointer_cast<const FactoredSource>(values)) return std::shared_ptr<const pr::ProductField>(source, &source->field());
  if (values) {
    // READ BACK (a store, an object file) AS ITS FACTORED LAYOUT (its draws, right draws, weights): the factored field again, no dense values read
    std::shared_ptr<const pr::ProductField> factored;
    try { factored = factored_field_of(*values); } catch (const std::invalid_argument& e) { refuse(operation, std::string("`") + role + "` (" + field->name() + "): " + e.what()); }
    if (factored) {
      if (factored->rest != 1)
        refuse(operation, std::string("`") + role + "` (" + field->name() + ") holds one cross-spectrum a frequency bin (" + std::to_string(factored->rest) +
                              "): this operation reads one; a bin or a band of them is read first");
      return factored;
    }
  }
  const Json cells = factor->property("n_vertices");
  const std::int64_t n = cells.is_number_integer() ? cells.get<std::int64_t>() : 0;
  std::int64_t count = 1;
  if (values)
    for (const auto extent : values->shape()) count *= extent;
  // a stored complex field's values are complex numbers, or their parts (real, imaginary) as io stores them: the same bytes
  const std::string dtype = values ? values->dtype() : std::string();
  const bool wide = dtype == "complex128" || dtype == "float64", parts = dtype == "float32" || dtype == "float64";
  if (!values || !(wide || dtype == "complex64" || dtype == "float32") || n <= 0 || count != (parts ? 2 : 1) * n * n)
    refuse(operation, std::string("`") + role + "` (" + field->name() + ") is not a cross-spectrum: complex values, one a pair of cells of its factor (cross_spectrum makes one)");
  const auto bytes = values->read();
  MatrixXcd dense(n, n);   // the product's cells in the first factor's fastest order: C(x, y) at x + n y
  for (std::int64_t k = 0; k < n * n; ++k) {
    if (wide) std::memcpy(&dense.data()[k], bytes.data() + 16 * static_cast<std::size_t>(k), 16);
    else { std::complex<float> c; std::memcpy(&c, bytes.data() + 8 * static_cast<std::size_t>(k), 8); dense.data()[k] = std::complex<double>(c); }
  }
  return std::make_shared<const pr::ProductField>(pr::denseField({std::move(dense)}));
}

std::shared_ptr<cl::Field> on_product(const std::shared_ptr<cl::Field>& spectrum, const std::string& operation, std::shared_ptr<cl::Manifold>* factor) {
  const auto on = manifold_under(spectrum);
  if (!on || !on->made_by()) refuse(operation, "`spectrum` (" + spectrum->name() + ") is not a field on a product");
  const auto factors = cl::factor(on);
  if (factors.size() == 3 && factors[0]->id() == factors[1]->id())
    refuse(operation, "`spectrum` (" + spectrum->name() + ") is on M x M x " + factors[2]->name() + ", one cross-spectrum a frequency bin: this operation reads one on M x M; a bin or a band of them is read first");
  if (factors.size() != 2 || factors[0]->id() != factors[1]->id()) refuse(operation, "`spectrum` lies on a product of two different manifolds: a cross-spectrum is on M x M");
  *factor = factors[0];
  return spectrum;
}

Json derived(const std::string& name, const Json& a, const std::vector<const char*>& input_keys, const Json& parameters = Json::object()) {
  io::Inputs inputs;
  for (const char* k : input_keys) inputs[k] = {text_of(a, k, name)};
  const std::string derivation = io::derivation_id(library_row(name), inputs, parameters, name + " 1");
  Json made = Json::object();
  for (const auto& role : roles_of(name, a)) made[role] = io::made_id(derivation, role);
  return made;
}

// the named edges [E x 2] (tail, tip) of the factor of a product: the orientation the manifold states, never a choice made here
std::vector<std::int32_t> edges_of(const std::shared_ptr<cl::Manifold>& factor, const std::string& operation) {
  std::shared_ptr<const cl::ArraySource> named;
  try { named = factor->array("edges"); } catch (const std::exception&) {}
  if (!named || named->shape().size() != 2 || named->shape()[1] != 2) refuse(operation, "the manifold '" + factor->name() + "' names no edges [E x 2] (tail, tip)");
  const auto bytes = named->read();
  std::vector<std::int32_t> edges(static_cast<std::size_t>(2 * named->shape()[0]));
  const std::string dt = named->dtype();
  for (std::size_t k = 0; k < edges.size(); ++k) {
    if (dt == "int32") std::memcpy(&edges[k], bytes.data() + 4 * k, 4);
    else if (dt == "int64") { std::int64_t v; std::memcpy(&v, bytes.data() + 8 * k, 8); edges[k] = static_cast<std::int32_t>(v); }
    else refuse(operation, "the edges of '" + factor->name() + "' are integers, not " + dt);
  }
  return edges;
}

// a real field on the factor: one value a cell
Eigen::VectorXd real_values_of(const std::shared_ptr<cl::Field>& field, const std::shared_ptr<cl::Manifold>& factor, const std::string& operation, const char* role) {
  const auto on = manifold_under(field);
  if (!on || on->id() != factor->id()) refuse(operation, std::string("`") + role + "` lies on another manifold than the factors of the spectrum");
  const auto values = field->array("values");
  if (!values || values->dtype() != "float64") refuse(operation, std::string("`") + role + "` holds float64 values, one a cell");
  const auto bytes = values->read();
  Eigen::VectorXd out(static_cast<Eigen::Index>(bytes.size() / 8));
  std::memcpy(out.data(), bytes.data(), bytes.size());
  return out;
}

std::shared_ptr<cl::Field> spectrum_field(const std::shared_ptr<cl::Manifold>& on_m, pr::ProductField field, const std::string& name, const std::string& unit, const std::string& id,
                                          const std::shared_ptr<cl::Manifold>& members = nullptr) {
  const auto product = members ? cl::product({on_m, on_m, members}) : cl::product({on_m, on_m});
  return cl::Field::made(product, std::make_shared<FactoredSource>(std::move(field)), name, "complex", unit, id);
}

}  // namespace

FactoredSource::FactoredSource(pr::ProductField field) : field_(std::move(field)), n_(field_.leftCells()), m_(field_.rightCells()) {
  if (field_.rest < 1 || (field_.rest != 1 && field_.storage != pr::ProductField::Storage::factored) || field_.leftBasis.size() || field_.rightBasis.size())
    throw std::invalid_argument("a cross-spectrum source holds the draws (or the dense values) of one cross-spectrum, or the draws of one a member, on the cells themselves");
}

std::vector<std::uint8_t> FactoredSource::read(const std::vector<std::int64_t>& start, const std::vector<std::int64_t>& stop) const {
  if (start.size() != 1 || stop.size() != 1) throw std::invalid_argument("a region of a cross-spectrum is a range of the product's cells");
  const std::int64_t k0 = start[0], k1 = stop[0];
  if (k0 < 0 || k1 > n_ * m_ * field_.rest || k1 < k0) throw std::invalid_argument("a region outside the cross-spectrum");
  std::vector<std::uint8_t> out(static_cast<std::size_t>(16 * (k1 - k0)));
  if (k1 == k0) return out;
  if (field_.storage == pr::ProductField::Storage::dense) {   // read back from the store: the values themselves, [n x m] column-major, the region's own order
    std::memcpy(out.data(), field_.values.front().data() + k0, out.size());
    return out;
  }
  const MatrixXcd& l = field_.left;
  const MatrixXcd& r = field_.right.size() ? field_.right : field_.left;
  // C_member = (L w) R^H over the member's draws, for the columns y the region reaches: one product a member, column-major [n x columns], the first factor fastest
  // as the product's cells are (cell k = x + n y + n m member); the region is a contiguous run of it
  const std::int64_t block = n_ * m_, first_member = k0 / block, last_member = (k1 - 1) / block;
  std::vector<std::vector<Eigen::Index>> draws_of(static_cast<std::size_t>(last_member - first_member + 1));
  for (Eigen::Index s = 0; s < l.cols(); ++s) {
    const std::int64_t member = field_.rest == 1 ? 0 : field_.restOf[static_cast<std::size_t>(s)];
    if (member >= first_member && member <= last_member) draws_of[static_cast<std::size_t>(member - first_member)].push_back(s);
  }
  for (std::int64_t member = first_member; member <= last_member; ++member) {
    const std::int64_t from = std::max(k0, member * block), to = std::min(k1, (member + 1) * block);   // the region's cells of this member
    const std::int64_t y0 = (from - member * block) / n_, y1 = (to - 1 - member * block) / n_;          // the columns they reach
    const auto& draws = draws_of[static_cast<std::size_t>(member - first_member)];
    const Eigen::Index D = static_cast<Eigen::Index>(draws.size());
    MatrixXcd weighted(n_, D), right(y1 - y0 + 1, D);
    for (Eigen::Index j = 0; j < D; ++j) {
      weighted.col(j) = field_.weights(draws[static_cast<std::size_t>(j)]) * l.col(draws[static_cast<std::size_t>(j)]);
      right.col(j) = r.col(draws[static_cast<std::size_t>(j)]).segment(y0, y1 - y0 + 1);
    }
    const MatrixXcd values = D ? MatrixXcd(weighted * right.adjoint()) : MatrixXcd::Zero(n_, y1 - y0 + 1);
    std::memcpy(out.data() + 16 * static_cast<std::size_t>(from - k0), values.data() + (from - member * block - y0 * n_), 16 * static_cast<std::size_t>(to - from));
  }
  return out;
}

namespace {
// a [cells x draws] matrix (column-major: a draw's cells contiguous) as [draws x cells] complex128, the cells fastest: the same bytes
std::shared_ptr<const cl::ArraySource> draws_source(const MatrixXcd& m) {
  auto held = std::make_shared<std::vector<std::complex<double>>>(m.data(), m.data() + m.size());
  const void* data = held->data();
  return cl::memory_source(std::shared_ptr<const void>(held, held.get()), data, "complex128", {static_cast<std::int64_t>(m.cols()), static_cast<std::int64_t>(m.rows())});
}
}  // namespace

std::shared_ptr<const pr::ProductField> factored_field_of(const io::classes::ArraySource& values) {
  const auto parts = values.parts();
  if (parts.empty()) return nullptr;
  std::shared_ptr<const cl::ArraySource> draws, right, weights, members;
  for (const auto& [part, source] : parts) {
    if (part == "draws") draws = source;
    else if (part == "right_draws") right = source;
    else if (part == "weights") weights = source;
    else if (part == "members") members = source;
  }
  if (!draws) throw std::invalid_argument("a factored layout without its draws");
  // [T x F x n] (or [T x n]) complex, or with a last axis of two parts, as [n x T F]: column t F + f
  std::int64_t chunks = 0, bins = 1;
  const auto as_columns = [&](const cl::ArraySource& a, const char* what) {
    auto shape = a.shape();
    const std::string dt = a.dtype();
    const bool parts_axis = (dt == "float64" || dt == "float32") && !shape.empty() && shape.back() == 2;
    if (parts_axis) shape.pop_back();
    const bool wide = dt == "complex128" || dt == "float64";
    if ((shape.size() != 2 && shape.size() != 3) || !(wide || dt == "complex64" || dt == "float32"))
      throw std::invalid_argument(std::string("its ") + what + " are not [draws x cells] or [draws x bins x cells] complex");
    const std::int64_t t = shape[0], f = shape.size() == 3 ? shape[1] : 1, n = shape.back();
    if (chunks == 0) { chunks = t; bins = f; }
    else if (t != chunks || f != bins) throw std::invalid_argument(std::string("its ") + what + " have other draws or bins than the draws");
    const auto bytes = a.read();
    MatrixXcd out(n, t * f);   // column-major: a column's n cells contiguous, as [T x F x n] with the cells fastest
    for (Eigen::Index k = 0; k < out.size(); ++k) {
      if (wide) std::memcpy(&out.data()[k], bytes.data() + 16 * static_cast<std::size_t>(k), 16);
      else { std::complex<float> c; std::memcpy(&c, bytes.data() + 8 * static_cast<std::size_t>(k), 8); out.data()[k] = std::complex<double>(c); }
    }
    return out;
  };
  MatrixXcd left = as_columns(*draws, "draws"), r;
  if (right) r = as_columns(*right, "right draws");
  Eigen::VectorXd w = Eigen::VectorXd::Ones(chunks * bins);
  if (members) {   // one member a draw (a field on M x M x members, held by FactoredSource): the weights are one a draw
    if (bins != 1 || members->shape() != std::vector<std::int64_t>{chunks}) throw std::invalid_argument("its members are one a draw of [draws x cells] draws");
    std::vector<std::int64_t> member_of;
    for (const auto v : ints_of(*members)) member_of.push_back(v);
    std::int64_t count = 0;
    for (const auto m : member_of) count = std::max(count, m + 1);
    if (weights) {
      if (weights->shape() != std::vector<std::int64_t>{chunks}) throw std::invalid_argument("its weights are one a draw");
      const auto per = doubles_of(*weights);
      w = Eigen::Map<const Eigen::VectorXd>(per.data(), chunks);
    }
    return std::make_shared<const pr::ProductField>(pr::factoredField(std::move(left), std::move(r), std::move(w), std::move(member_of), count));
  }
  if (weights) {
    if (weights->shape() != std::vector<std::int64_t>{chunks} || weights->dtype() != "float64") throw std::invalid_argument("its weights are float64, one a draw");
    const auto bytes = weights->read();
    std::vector<double> per_chunk(static_cast<std::size_t>(chunks));
    std::memcpy(per_chunk.data(), bytes.data(), bytes.size());
    for (std::int64_t t = 0; t < chunks; ++t)
      for (std::int64_t f = 0; f < bins; ++f) w(t * bins + f) = per_chunk[static_cast<std::size_t>(t)];
  }
  std::vector<std::int64_t> rest_of(static_cast<std::size_t>(chunks * bins));
  for (std::int64_t c = 0; c < chunks * bins; ++c) rest_of[static_cast<std::size_t>(c)] = c % bins;
  return std::make_shared<const pr::ProductField>(pr::factoredField(std::move(left), std::move(r), std::move(w), std::move(rest_of), bins));
}

std::vector<std::pair<std::string, std::shared_ptr<const io::classes::ArraySource>>> FactoredSource::parts() const {
  if (field_.storage != pr::ProductField::Storage::factored) return {};
  std::vector<std::pair<std::string, std::shared_ptr<const io::classes::ArraySource>>> out{{"draws", draws_source(field_.left)}};
  if (field_.right.size()) out.emplace_back("right_draws", draws_source(field_.right));
  bool ones = true;
  for (Eigen::Index s = 0; s < field_.weights.size(); ++s) ones = ones && field_.weights(s) == 1.0;
  if (!ones) out.emplace_back("weights", cl::memory_source(std::vector<double>(field_.weights.data(), field_.weights.data() + field_.weights.size()), {field_.weights.size()}));
  if (field_.rest != 1) out.emplace_back("members", cl::memory_source(std::vector<std::int64_t>(field_.restOf), {static_cast<std::int64_t>(field_.restOf.size())}));
  return out;
}

std::string library_row(const std::string& name) {
  if (name == kCross) return "L-M40";
  if (name == kSwap) return "L-E14";
  if (name == kDiagonal) return "L-M41";
  if (name == kCurrent) return "L-D12";
  if (name == kNear) return "L-M42";
  if (name == kGain) return "L-E15";
  if (name == kLaplacian) return "L-E13";
  if (name == kComplex) return "L-M40";
  if (name == kModePower) return "L-ME06";   // power per mode (the spatial spectrum): the diagonal of A C A^H (L-M18), A the analysis (L-B05) composed with a map (L-O02)
  if (name == kSplit) return "L-E10";   // the Hodge split of an edge current: the coefficients on the stored edge rows (L-B05), the remainder by the two Poisson solves (L-E09)
  if (name == kStanding) return "L-M04";   // the leading eigenvectors of the standing part Re C of a cross-spectrum (its eigensolve), with the standing and travelling parts' energies
  if (name == kBand) return "L-ME04";   // a cross-spectrum summed over a cell (a band is a cell in frequency): coarser reads are sums of the stored draws
  throw std::invalid_argument(name + " is no product operation");
}

std::vector<std::string> roles_of(const std::string& name, const Json& a) {
  if (name == kCross) return {"spectrum"};
  if (name == kSwap) return {"swapped"};
  if (name == kDiagonal) return {"power"};
  if (name == kCurrent) return {"current"};
  if (name == kNear) return {"pairs", "values"};
  if (name == kGain) return {"gained"};
  if (name == kLaplacian) return {"laplacian"};
  if (name == kComplex) return {"degrees", "cells", "betti", "residual"};
  if (name == kBand) return a.contains("events") ? std::vector<std::string>{"band", "members"} : std::vector<std::string>{"band"};
  if (name == kModePower) return {"modes", "eigenvalues", "power"};
  if (name == kStanding) return {"patterns", "pattern_numbers", "eigenvalues", "shares", "parts", "energies", "balance", "events", "event_energies", "event_balance", "sums",
                                 "travelling_energies"};
  if (name == kSplit) return {"potential", "stream", "gradient_part", "rotational_part", "vertex_current", "magnitude", "coefficients", "parts", "energies"};
  return {};
}

namespace {
std::int64_t rings_of(const Json& a) {
  if (!a.contains("rings") || !a["rings"].is_number_integer() || a["rings"].get<std::int64_t>() < 0) refuse(kNear, "`rings` is a whole number of at least 0 (it has no default)");
  return a["rings"].get<std::int64_t>();
}
std::vector<std::string> factor_ids_of(const Json& a) {
  if (!a.contains("factors") || !a["factors"].is_array() || a["factors"].empty()) refuse(kComplex, "`factors` is a list of manifold ids");
  std::vector<std::string> ids;
  for (const auto& f : a["factors"]) {
    if (!f.is_string()) refuse(kComplex, "`factors` holds ids of manifolds");
    ids.push_back(f.get<std::string>());
  }
  return ids;
}
// cross_spectrum_band: the band as stated, exactly one of `bin` (a whole number), `gains` (one number a bin) or `shape` (with its `parameters`), stated back
Json band_parameters(const Json& a) {
  const int given = int(a.contains("bin")) + int(a.contains("gains")) + int(a.contains("shape"));
  if (given != 1) refuse(kBand, "the band is exactly one of `bin` (a bin's index), `gains` (one gain a bin) or `shape` (a shape of the gain library, with its `parameters`): it has no default");
  if (a.contains("bin")) {
    if (!a["bin"].is_number_integer() || a["bin"].get<std::int64_t>() < 0) refuse(kBand, "`bin` is a whole number of at least 0");
    return Json{{"bin", a["bin"].get<std::int64_t>()}};
  }
  if (a.contains("gains")) {
    if (!a["gains"].is_array() || a["gains"].empty()) refuse(kBand, "`gains` is a list of numbers, one a bin");
    Json gains = Json::array();
    for (const auto& g : a["gains"]) {
      if (!g.is_number()) refuse(kBand, "`gains` holds numbers");
      gains.push_back(g.get<double>());
    }
    return Json{{"gains", gains}};
  }
  if (!a["shape"].is_string()) refuse(kBand, "`shape` names a shape of the gain library (a real shape of the frequency)");
  Json parameters = Json::object();
  if (a.contains("parameters")) {
    if (!a["parameters"].is_object()) refuse(kBand, "`parameters` are named numbers");
    for (const auto& [key, value] : a["parameters"].items()) {
      if (!value.is_number()) refuse(kBand, "the parameter '" + key + "' of the shape '" + a["shape"].get<std::string>() + "' is a number");
      parameters[key] = value.get<double>();
    }
  }
  return Json{{"shape", a["shape"].get<std::string>()}, {"parameters", parameters}};
}
// cross_spectrum_band with `events`: which chunks an event (a span) holds (no default: the caller states it). centre: a chunk whose own samples' centre lies in the span;
// overlapping: a chunk whose own samples meet the span; inside: a chunk whose own samples lie wholly in the span
std::string band_event_chunks(const Json& a) {
  if (!a.contains("events")) {
    if (a.contains("event_chunks")) refuse(kBand, "`event_chunks` is read with `events` only");
    return {};
  }
  if (!a["events"].is_string()) refuse(kBand, "`events` is the id of a selection of spans on the recording's time line (each span an event)");
  const std::string rule = a.value("event_chunks", std::string());
  if (rule != "centre" && rule != "overlapping" && rule != "inside")
    refuse(kBand, "`event_chunks` says which chunks an event holds: centre (a chunk whose own samples' centre lies in the span), overlapping (a chunk whose own samples meet it) or inside "
                  "(a chunk whose own samples lie wholly in it); it has no default");
  return rule;
}
// cross_spectrum_band on THE BAND'S OWN TIME CELLS: `coefficients` (a filterbank analysis's coefficients on sensors x its time grid) and `member` (which band of its bank, no
// default) in place of `spectrum` and a band of bins; `events` (optional) selects the cells whose time lies in each span, so `event_chunks` (a chunk rule) is not read
Json band_cell_parameters(const Json& a) {
  for (const char* other : {"spectrum", "bin", "gains", "shape", "parameters", "event_chunks"})
    if (a.contains(other)) refuse(kBand, std::string("`") + other + "` is not read with `coefficients`: the band is a member of the analysis's bank (`member`) and an event holds the time cells in its span");
  if (!a.contains("member") || !a["member"].is_number_integer() || a["member"].get<std::int64_t>() < 0)
    refuse(kBand, "`member` is the band of the analysis's bank to read, a whole number of at least 0 (it has no default)");
  if (a.contains("events") && !a["events"].is_string()) refuse(kBand, "`events` is the id of a selection of spans on the recording's time line (each span an event)");
  return Json{{"member", a["member"].get<std::int64_t>()}};
}
// standing_patterns: how many leading patterns (no default: the caller states it)
std::int64_t standing_count(const Json& a) {
  if (!a.contains("count") || !a["count"].is_number_integer() || a["count"].get<std::int64_t>() < 1)
    refuse(kStanding, "`count` is the number of leading patterns to give, an integer of at least 1 (no default)");
  return a["count"].get<std::int64_t>();
}
// flow_split: the construction options of the solve's triangulation (the eigensolve's own, with its defaults), stated back
Json split_parameters(const Json& a) {
  Json p{{"mollify", a.value("mollify", 1e-6)}, {"flip_eps", a.value("flip_eps", 1e-6)}, {"star1_floor", a.value("star1_floor", 0.0)}};
  for (const auto& [key, value] : p.items())
    if (!value.is_number() || value.get<double>() < 0) refuse(kSplit, "`" + key + "` is a number of at least 0 (the option the solve's triangulation was made with)");
  return p;
}
}  // namespace

Json ids_of(const std::string& name, const Json& a) {
  Json from_inputs;
  if (name == kCross) from_inputs = has(a, "right_draws") ? derived(name, a, {"draws", "right_draws"}) : derived(name, a, {"draws"});
  else if (name == kSwap || name == kDiagonal) from_inputs = derived(name, a, {"spectrum"});
  else if (name == kCurrent) from_inputs = has(a, "interpolation") || has(a, "triangulation") ? derived(name, a, {"spectrum", "interpolation", "triangulation"}) : derived(name, a, {"spectrum"});
  else if (name == kNear) from_inputs = derived(name, a, {"spectrum"}, Json{{"rings", rings_of(a)}});
  else if (name == kGain) from_inputs = derived(name, a, {"spectrum", "left_gain", "right_gain"});
  else if (name == kLaplacian) from_inputs = derived(name, a, {"spectrum", "eigenvalues"});
  else if (name == kBand && a.contains("coefficients")) {
    const Json parameters = band_cell_parameters(a);
    from_inputs = a.contains("events") ? derived(name, a, {"coefficients", "events"}, parameters) : derived(name, a, {"coefficients"}, parameters);
  }
  else if (name == kBand) {
    Json parameters = band_parameters(a);
    if (a.contains("events")) {
      parameters["event_chunks"] = band_event_chunks(a);
      from_inputs = derived(name, a, {"spectrum", "events"}, parameters);
    } else from_inputs = derived(name, a, {"spectrum"}, parameters);
  }
  else if (name == kModePower) from_inputs = derived(name, a, {"spectrum", "interpolation", "eigenvalues", "kinds", "eigenvectors", "mass"});
  else if (name == kStanding) from_inputs = derived(name, a, {"spectrum"}, Json{{"count", standing_count(a)}});
  else if (name == kSplit) from_inputs = derived(name, a, {"current", "surface", "eigenvalues", "kinds", "eigenvectors"}, split_parameters(a));
  else if (name == kComplex) {
    io::Inputs inputs;
    inputs["factors"] = factor_ids_of(a);
    const std::string derivation = io::derivation_id(library_row(name), inputs, Json::object(), name + " 1");
    from_inputs = Json::object();
    for (const auto& role : roles_of(name, a)) from_inputs[role] = io::made_id(derivation, role);
  }
  else throw std::invalid_argument(name + " is no product operation");
  if (a.contains("made") && a["made"].is_object()) {   // a pipeline names the ids itself
    bool every = true;
    for (const auto& [role, id] : from_inputs.items()) every = every && a["made"].contains(role) && a["made"][role].is_string();
    if (every) return a["made"];
  }
  return from_inputs;
}

// ── cross_spectrum ───────────────────────────────────────────────────────────────────────────────────────────────────────────
// `draws`: a complex field on M, [cells x draws]; the cross-spectrum C(x, y) = sum over the draws of z(x) conj(z(y)), HERMITIAN by construction, as a field on M x M held factored (L-M40).
// `right_draws` (optional): a second field of draws of the same shape, C(x, y) = sum l(x) conj(r(y)) (not Hermitian)
Made cross_fields(const Object& object, const Json& a) {
  const Json ids = ids_of(kCross, a);
  const auto draws = field_of(object(text_of(a, "draws", kCross)), kCross, "draws");
  const auto on = manifold_under(draws);
  if (!on) refuse(kCross, "`draws` (" + draws->name() + ") lies on no manifold");
  MatrixXcd left = draws_of(draws, kCross, "draws"), right;
  if (has(a, "right_draws")) {
    const auto other = field_of(object(text_of(a, "right_draws", kCross)), kCross, "right_draws");
    const auto on_other = manifold_under(other);
    if (!on_other || on_other->id() != on->id()) refuse(kCross, "`right_draws` lies on another manifold than `draws`: both factors of the product are the same manifold");
    right = draws_of(other, kCross, "right_draws");
    if (right.rows() != left.rows() || right.cols() != left.cols()) refuse(kCross, "`right_draws` and `draws` have different shapes");
  }
  const std::string unit = draws->property("unit").is_string() ? draws->property("unit").get<std::string>() : std::string();
  pr::ProductField field;
  try {
    field = pr::factoredField(std::move(left), std::move(right), Eigen::VectorXd(), {}, 1);
  } catch (const std::invalid_argument& e) {
    refuse(kCross, e.what());
  }
  Made made;
  made.push_back(spectrum_field(on, std::move(field), draws->name() + " cross-spectrum", unit.empty() ? unit : unit + "^2", ids["spectrum"].get<std::string>()));
  return made;
}

Made swap_fields(const Object& object, const Json& a) {
  const Json ids = ids_of(kSwap, a);
  const auto spectrum = field_of(object(text_of(a, "spectrum", kSwap)), kSwap, "spectrum");
  std::shared_ptr<cl::Manifold> factor;
  on_product(spectrum, kSwap, &factor);
  Made made;
  made.push_back(spectrum_field(factor, pr::swap(*product_field_of(spectrum, factor, kSwap, "spectrum")), spectrum->name() + " swapped",
                                spectrum->property("unit").is_string() ? spectrum->property("unit").get<std::string>() : std::string(), ids["swapped"].get<std::string>()));
  return made;
}

// the pullback to the diagonal, C(x, x): the power of a cross-spectrum, a field on M (real when the draws are Hermitian)
Made diagonal_fields(const Object& object, const Json& a) {
  const Json ids = ids_of(kDiagonal, a);
  const auto spectrum = field_of(object(text_of(a, "spectrum", kDiagonal)), kDiagonal, "spectrum");
  std::shared_ptr<cl::Manifold> factor;
  on_product(spectrum, kDiagonal, &factor);
  const auto held = product_field_of(spectrum, factor, kDiagonal, "spectrum");
  const pr::ProductField& c = *held;
  const MatrixXcd d = pr::diagonal(c);   // [n x 1]
  const std::string unit = spectrum->property("unit").is_string() ? spectrum->property("unit").get<std::string>() : std::string();
  const std::int64_t n = d.rows();
  Made made;
  if (c.hermitian() || (c.storage == pr::ProductField::Storage::dense && pr::isHermitian(c, 1e-12))) {   // a dense one (read back) is Hermitian by its values
    std::vector<double> power(static_cast<std::size_t>(n));
    for (std::int64_t x = 0; x < n; ++x) power[static_cast<std::size_t>(x)] = d(x, 0).real();
    made.push_back(cl::Field::made(factor, cl::memory_source(std::move(power), {n}), spectrum->name() + " power", "scalar", unit, ids["power"].get<std::string>()));
  } else {
    auto buffer = std::make_shared<std::vector<std::complex<double>>>(static_cast<std::size_t>(n));
    for (std::int64_t x = 0; x < n; ++x) (*buffer)[static_cast<std::size_t>(x)] = d(x, 0);
    const void* data = buffer->data();
    made.push_back(cl::Field::made(factor, cl::memory_source(std::shared_ptr<const void>(buffer, data), data, "complex128", {n}), spectrum->name() + " diagonal", "complex", unit,
                                   ids["power"].get<std::string>()));
  }
  return made;
}

// the phase current j_e = Im C(tip, tail) on the factor's NAMED edges (L-D12): a field on the edges, one real value each. A surface that does not name its edges is refused: which
// of its pairs of vertices are edges, and which end is the tail, is the orientation the manifold states, never a choice made here.
// CARRIED TO ANOTHER SURFACE: with `interpolation` (a dense operator T [V x n] from the factor to a surface) and `triangulation` (a surface of those V vertices that names its edges,
// e.g. the one a solve is on), the current is read on the triangulation's edges: j_e = Im (T C T^T)(tip, tail) (L-M18 then L-D12; T is real). COMPOSE FIRST: T is applied to the draws
// (or the dense C read through T once, [V x n]) and only the E edge pairs are read, as batched row reductions (geometry::product::readPairs); T C T^T [V x V] is never formed.
Made current_fields(const Object& object, const Json& a) {
  const Json ids = ids_of(kCurrent, a);
  const auto spectrum = field_of(object(text_of(a, "spectrum", kCurrent)), kCurrent, "spectrum");
  std::shared_ptr<cl::Manifold> factor;
  on_product(spectrum, kCurrent, &factor);
  const std::string unit = spectrum->property("unit").is_string() ? spectrum->property("unit").get<std::string>() : std::string();
  std::shared_ptr<cl::Manifold> on = factor;
  std::vector<std::int32_t> edges;
  Eigen::VectorXd j;
  if (!has(a, "interpolation") && !has(a, "triangulation")) {
    edges = edges_of(factor, kCurrent);
    try {
      j = pr::transverseDerivative(*product_field_of(spectrum, factor, kCurrent, "spectrum"), edges).col(0);   // [E]
    } catch (const std::invalid_argument& err) {
      refuse(kCurrent, err.what());
    }
  } else {
    if (!has(a, "interpolation") || !has(a, "triangulation"))
      refuse(kCurrent, "`interpolation` and `triangulation` are given together: the map from the spectrum's factor to a surface and the surface whose edges the current is read on");
    const auto interpolation = std::dynamic_pointer_cast<cl::Operator>(object(text_of(a, "interpolation", kCurrent)));
    if (!interpolation) refuse(kCurrent, "`interpolation` is an operator from the spectrum's factor to a surface (interpolate_sensors makes one)");
    if (interpolation->row().value("from_manifold_id", std::string()) != factor->id())
      refuse(kCurrent, "`interpolation` (" + interpolation->name() + ") maps from another manifold than the spectrum's factor '" + factor->name() + "'");
    on = std::dynamic_pointer_cast<cl::Manifold>(object(text_of(a, "triangulation", kCurrent)));
    if (!on || on->kind() != std::optional<std::string>("surface")) refuse(kCurrent, "`triangulation` is a surface that names its edges");
    edges = edges_of(on, kCurrent);
    const auto held = product_field_of(spectrum, factor, kCurrent, "spectrum");
    const pr::ProductField& c = *held;
    const std::int64_t n = c.leftCells(), V = on->array("positions")->shape()[0];
    const auto map_values = interpolation->array("values");
    if (!map_values || map_values->shape() != std::vector<std::int64_t>{V, n})
      refuse(kCurrent, "`interpolation` (" + interpolation->name() + ") is a dense [" + std::to_string(V) + " x " + std::to_string(n) + "] matrix: one row a vertex of '" + on->name() + "', one column a cell of the spectrum's factor");
    const std::vector<double> map = doubles_of(*map_values);
    using RowMajor = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    const Eigen::MatrixXd T = Eigen::Map<const RowMajor>(map.data(), V, n);
    if (c.hermitian() && c.rest == 1 && c.leftBasis.size() == 0) {
      try { j = pr::readPairs(c, {T}, 1, edges, false, pr::kCurrentRead).current.col(0); } catch (const std::invalid_argument& e) { refuse(kCurrent, e.what()); }
    } else if (c.storage == pr::ProductField::Storage::dense && c.values.size() == 1 && c.leftBasis.size() == 0) {   // read back from a store: the dense values once
      const Eigen::Index E = static_cast<Eigen::Index>(edges.size() / 2);
      Eigen::VectorXi tails(E), tips(E);
      for (Eigen::Index e = 0; e < E; ++e) { tails(e) = edges[static_cast<std::size_t>(2 * e)]; tips(e) = edges[static_cast<std::size_t>(2 * e + 1)]; }
      const Eigen::MatrixXd B = T * c.values[0].imag();   // [V x n] once: T real, so Im (T C T^T) = T Im(C) T^T
      j = B(tips, Eigen::all).cwiseProduct(T(tails, Eigen::all)).rowwise().sum();
    } else {
      refuse(kCurrent, "`spectrum` (" + spectrum->name() + ") is not a Hermitian cross-spectrum of one cell of the rest on the cells of its factor (cross_spectrum and cross_spectrum_band make one)");
    }
  }
  const std::int64_t e = j.size();
  Made made;
  made.push_back(cl::Field::made(on, cl::memory_source(std::vector<double>(j.data(), j.data() + e), {e}), spectrum->name() + " phase current", "scalar", unit, ids["current"].get<std::string>(), 1));
  return made;
}

// ── near_diagonal (L-M42) ──────────────────────────────────────────────────────────────────────────────────────────────────────
// the pairs (x, y) within `rings` edges of each other (both orders, the diagonal included; the factor's named edges): `pairs` a points manifold of them (positions (x, y, 0): the two
// cells' indices) and `values` the cross-spectrum's complex values there, read from the draws for those pairs alone
Made near_fields(const Object& object, const Json& a) {
  const Json ids = ids_of(kNear, a);
  const auto spectrum = field_of(object(text_of(a, "spectrum", kNear)), kNear, "spectrum");
  std::shared_ptr<cl::Manifold> factor;
  on_product(spectrum, kNear, &factor);
  const std::vector<std::int32_t> edges = edges_of(factor, kNear);
  const auto held = product_field_of(spectrum, factor, kNear, "spectrum");
  const pr::ProductField& c = *held;
  std::vector<std::int32_t> list;
  try {
    list = pr::nearDiagonalPairs(c.leftCells(), edges, static_cast<int>(rings_of(a)));
  } catch (const std::invalid_argument& e) { refuse(kNear, e.what()); }
  const std::int64_t p = static_cast<std::int64_t>(list.size() / 2);
  const MatrixXcd v = pr::pairs(c, list);   // [P x 1]
  std::vector<double> positions(static_cast<std::size_t>(3 * p), 0.0);
  auto buffer = std::make_shared<std::vector<std::complex<double>>>(static_cast<std::size_t>(p));
  for (std::int64_t k = 0; k < p; ++k) {
    positions[static_cast<std::size_t>(3 * k)] = list[static_cast<std::size_t>(2 * k)];
    positions[static_cast<std::size_t>(3 * k + 1)] = list[static_cast<std::size_t>(2 * k + 1)];
    (*buffer)[static_cast<std::size_t>(k)] = v(k, 0);
  }
  const auto pairs = cl::Manifold::points(cl::memory_source(std::move(positions), {p, 3}), factor->name() + " near-diagonal pairs", Json(), ids["pairs"].get<std::string>());
  const void* data = buffer->data();
  Made made;
  made.push_back(pairs);
  made.push_back(cl::Field::made(pairs, cl::memory_source(std::shared_ptr<const void>(buffer, data), data, "complex128", {p}), spectrum->name() + " near the diagonal", "complex",
                                 spectrum->property("unit").is_string() ? spectrum->property("unit").get<std::string>() : std::string(), ids["values"].get<std::string>()));
  return made;
}

// ── product_gain (L-E15): a separable gain h_left(x) h_right(y) on the cells (the coefficients of the factors: the cells are modes when the spectrum is on a line of modes), the draws scaled
Made gain_fields(const Object& object, const Json& a) {
  const Json ids = ids_of(kGain, a);
  const auto spectrum = field_of(object(text_of(a, "spectrum", kGain)), kGain, "spectrum");
  std::shared_ptr<cl::Manifold> factor;
  on_product(spectrum, kGain, &factor);
  const Eigen::VectorXd left = real_values_of(field_of(object(text_of(a, "left_gain", kGain)), kGain, "left_gain"), factor, kGain, "left_gain");
  const Eigen::VectorXd right = real_values_of(field_of(object(text_of(a, "right_gain", kGain)), kGain, "right_gain"), factor, kGain, "right_gain");
  pr::ProductField out;
  try { out = pr::separableGain(*product_field_of(spectrum, factor, kGain, "spectrum"), left, right); } catch (const std::invalid_argument& e) { refuse(kGain, e.what()); }
  Made made;
  made.push_back(spectrum_field(factor, std::move(out), spectrum->name() + " gained", spectrum->property("unit").is_string() ? spectrum->property("unit").get<std::string>() : std::string(),
                                ids["gained"].get<std::string>()));
  return made;
}

// ── product_laplacian (L-E13): on a spectrum on a line of eigenmodes, the gain lambda_a + lambda_b: (Lambda l) r^H + l (Lambda r)^H, twice the draws, never the dense field
Made laplacian_fields(const Object& object, const Json& a) {
  const Json ids = ids_of(kLaplacian, a);
  const auto spectrum = field_of(object(text_of(a, "spectrum", kLaplacian)), kLaplacian, "spectrum");
  std::shared_ptr<cl::Manifold> factor;
  on_product(spectrum, kLaplacian, &factor);
  const Eigen::VectorXd lambda = real_values_of(field_of(object(text_of(a, "eigenvalues", kLaplacian)), kLaplacian, "eigenvalues"), factor, kLaplacian, "eigenvalues");
  pr::ProductField out;
  try { out = pr::productLaplacian(*product_field_of(spectrum, factor, kLaplacian, "spectrum"), lambda, lambda); } catch (const std::invalid_argument& e) { refuse(kLaplacian, e.what()); }
  Made made;
  made.push_back(spectrum_field(factor, std::move(out), spectrum->name() + " Laplacian", spectrum->property("unit").is_string() ? spectrum->property("unit").get<std::string>() : std::string(),
                                ids["laplacian"].get<std::string>()));
  return made;
}

// ── product_complex (L-M40): the cells, the Betti numbers and the residual of d d of the PRODUCT of the `factors` (points, lines as paths, surfaces), assembled: small products only
// `degrees` (a points manifold, one a degree), and on it `cells` and `betti` (integers) and `residual` (the largest |d_(k+1) d_k|, 0 above the second to last degree)
pr::CellComplex complex_of(const std::shared_ptr<cl::Manifold>& m) {
  const auto kind = m->kind();
  if (kind == std::optional<std::string>("points")) return pr::pointsComplex(m->property("n_vertices").get<std::int64_t>());
  if (kind == std::optional<std::string>("line")) return pr::lineComplex(m->property("n_vertices").get<std::int64_t>(), m->property("spacing").get<double>());
  if (kind == std::optional<std::string>("surface")) {
    const auto positions = m->array("positions");
    const auto faces = m->array("faces");
    const auto pb = positions->read(), fb = faces->read();
    const std::int64_t n = positions->shape()[0], nf = faces->shape()[0];
    std::vector<double> p(static_cast<std::size_t>(3 * n));
    for (std::size_t k = 0; k < p.size(); ++k) {
      if (positions->dtype() == "float64") std::memcpy(&p[k], pb.data() + 8 * k, 8);
      else { float f; std::memcpy(&f, pb.data() + 4 * k, 4); p[k] = f; }
    }
    std::vector<std::int32_t> f(static_cast<std::size_t>(3 * nf));
    for (std::size_t k = 0; k < f.size(); ++k) {
      if (faces->dtype() == "int32") std::memcpy(&f[k], fb.data() + 4 * k, 4);
      else { std::int64_t v; std::memcpy(&v, fb.data() + 8 * k, 8); f[k] = static_cast<std::int32_t>(v); }
    }
    return pr::surfaceComplex(geometry::embeddedDEC(geometry::surfaceArrays(p.data(), static_cast<int>(n), f.data(), static_cast<int>(nf))));
  }
  refuse(kComplex, "'" + m->name() + "' is a points, line or surface manifold: the factors of a product complex");
}

Made complex_fields(const Object& object, const Json& a) {
  const Json ids = ids_of(kComplex, a);
  std::vector<pr::CellComplex> factors;
  for (const auto& id : factor_ids_of(a)) {
    const auto m = std::dynamic_pointer_cast<cl::Manifold>(object(id));
    if (!m) refuse(kComplex, "`factors` holds manifolds");
    factors.push_back(complex_of(m));
  }
  std::int64_t cells = 1;
  for (const auto& f : factors) {
    std::int64_t total = 0;
    for (const auto c : f.counts) total += c;
    cells *= std::max<std::int64_t>(total, 1);
  }
  if (cells > 2000000) refuse(kComplex, "the product has about " + std::to_string(cells) + " cells: it is assembled for small products only (the factors' own rows carry its Betti numbers by Kuenneth)");
  const pr::CellComplex product = pr::productComplex(factors);
  const geometry::homology::Betti betti = pr::bettiOf(product);
  const std::int64_t r = product.rank() + 1;
  std::vector<std::int64_t> counts(product.counts.begin(), product.counts.end()), b(betti.begin(), betti.end());
  std::vector<double> residual(static_cast<std::size_t>(r), 0.0), degrees(static_cast<std::size_t>(r));
  for (std::int64_t k = 0; k < r; ++k) {
    degrees[static_cast<std::size_t>(k)] = static_cast<double>(k);
    if (k + 1 < static_cast<std::int64_t>(product.d.size())) {
      const Eigen::SparseMatrix<double> dd = product.d[static_cast<std::size_t>(k + 1)] * product.d[static_cast<std::size_t>(k)];
      double worst = 0;
      for (int c = 0; c < dd.outerSize(); ++c)
        for (Eigen::SparseMatrix<double>::InnerIterator it(dd, c); it; ++it) worst = std::max(worst, std::abs(it.value()));
      residual[static_cast<std::size_t>(k)] = worst;
    }
  }
  b.resize(static_cast<std::size_t>(r), 0);
  const auto on = cl::Manifold::points(cl::memory_source(std::move(degrees), {r}), "degrees of the product complex", Json(), ids["degrees"].get<std::string>());
  Made made;
  made.push_back(on);
  made.push_back(cl::Field::made(on, cl::memory_source(std::move(counts), {r}), "cells of the product complex", "integer", "", ids["cells"].get<std::string>()));
  made.push_back(cl::Field::made(on, cl::memory_source(std::move(b), {r}), "Betti numbers of the product complex", "integer", "", ids["betti"].get<std::string>()));
  made.push_back(cl::Field::made(on, cl::memory_source(std::move(residual), {r}), "largest d d entry of the product complex", "scalar", "", ids["residual"].get<std::string>()));
  return made;
}

// ── cross_spectrum_band (L-ME04: a cross-spectrum summed over a cell, here a band of frequency bins): a bin or a band of a cross-spectrum on M x M x F (one a frequency bin, held as its draws [T x F x n]), a cross-spectrum on
// M x M: C_g(x, y) = sum_f g(f)^2 C(x, y, f) = sum_t sum_f w_t g(f)^2 z_t(x, f) conj z_t(y, f). Only the band's bins are read from the draws, by region (one region a run of bins with a
// gain), never the whole part and never a dense K x K x F; the result stays factored (its draws: T times the band's bins). The band: `bin` (gain 1 there), `gains` (g(f), one a bin) or
// `shape` with its `parameters` (a shape of the gain library at each bin's frequency, the line's origin + f spacing).
// EVENTS (a selection's members as a level of the rest, as the bins are: L-ME04 summed over a time selection): with `events` (spans on the recording's time line) and `event_chunks`
// (no default), C_e = sum over the event's chunks t and the band's bins of w_t g(f)^2 z z^H: the same stored draws, each kept once a member it belongs to (geometry::product::reduceRest
// with gains [E x chunks*bins]), on M x M x members. A chunk in no event is not read into any member; an event holding no chunk is refused.
static std::atomic<std::int64_t> band_bytes_read{0};

std::int64_t cross_spectrum_band_bytes_read() { return band_bytes_read.load(); }

// THE BAND'S OWN TIME CELLS (L-ME04 summed over a time selection, on L-B02's grid): `coefficients` z_m(x, tau) of a filterbank analysis (a field on sensors x its time grid, [cells
// x bands] with the time slowest, as filterbank_analysis makes it), the band `member` m. C = sum over the cells tau of dtau z(tau) z(tau)^H, dtau the grid's spacing; with `events`, C_e
// sums the cells whose time lies in the span e, so an event is resolved at the band's own time cells, whatever the chunks of the transform were. Each event's cells are one run of the
// sorted grid, found from its span by arithmetic (no events x cells comparison or gain matrix); the member's column is read by region and the event's cells are gathered once
// into the draws of a factored field on M x M x members (the sums are formed where it is read, one product a member). A cell in no event is not kept; an event holding no cell is refused.
Made band_cells_fields(const Object& object, const Json& a) {
  const Json ids = ids_of(kBand, a);
  const std::int64_t m = a["member"].get<std::int64_t>();
  const auto coefficients = field_of(object(text_of(a, "coefficients", kBand)), kBand, "coefficients");
  const auto on = manifold_under(coefficients);
  const auto factors = on && on->made_by() ? cl::factor(on) : std::vector<std::shared_ptr<cl::Manifold>>{};
  if (factors.size() != 2 || !factors[1]->property("spacing").is_number())
    refuse(kBand, "`coefficients` (" + coefficients->name() + ") is not on sensors x a time grid (filterbank_analysis over every channel makes one)");
  const auto& sensors = factors[0];
  const auto& grid = factors[1];
  const std::int64_t K = sensors->property("n_vertices").get<std::int64_t>(), S = grid->property("n_vertices").get<std::int64_t>();
  const double dtau = grid->property("spacing").get<double>(), origin = grid->property("origin").is_number() ? grid->property("origin").get<double>() : 0.0;
  const auto values = coefficients->array("values");
  if (!values || values->dtype() != "complex128" || values->shape().size() != 2 || values->shape()[0] != S * K)
    refuse(kBand, "the values of `coefficients` are complex [time cells x sensors, bands] (filterbank_analysis's coefficients)");
  const std::int64_t B = values->shape()[1];
  if (m >= B) refuse(kBand, "`member` " + std::to_string(m) + " is outside the " + std::to_string(B) + " bands of the analysis");
  // the cells each member keeps: the whole grid, or each event's run [first, stop) of cells whose time lies in its span
  std::vector<std::pair<std::int64_t, std::int64_t>> runs;
  std::shared_ptr<cl::Selection> events;
  std::vector<double> spans;
  if (a.contains("events")) {
    events = std::dynamic_pointer_cast<cl::Selection>(object(text_of(a, "events", kBand)));
    if (!events || events->row().value("type", std::string()) != "spans") refuse(kBand, "`events` is a selection of spans on the recording's time line (each span an event)");
    spans = doubles_of(*events->array("values"));
    if (spans.size() < 2) refuse(kBand, "`events` (" + events->name() + ") holds no span");
    const auto cell_at = [&](double time) { return std::clamp<std::int64_t>(static_cast<std::int64_t>(std::ceil((time - origin) / dtau - 1e-9)), 0, S); };   // the first cell at or after a time
    for (std::size_t e = 0; 2 * e + 1 < spans.size(); ++e) {
      runs.emplace_back(cell_at(spans[2 * e]), cell_at(spans[2 * e + 1]));
      if (runs.back().second <= runs.back().first)
        refuse(kBand, "the event " + std::to_string(e) + " of `events` (" + events->name() + ", " + std::to_string(spans[2 * e]) + " to " + std::to_string(spans[2 * e + 1]) +
                          ") holds no time cell of the analysis (its cells are " + std::to_string(dtau) + " s apart)");
    }
  } else runs.emplace_back(0, S);
  std::int64_t first = S, stop = 0, kept = 0;
  for (const auto& [f0, f1] : runs) { first = std::min(first, f0); stop = std::max(stop, f1); kept += f1 - f0; }
  // the member's column over the cells the events span, read by region (time slowest, then the sensor)
  const auto bytes = values->read({first * K, m}, {stop * K, m + 1});
  band_bytes_read += static_cast<std::int64_t>(bytes.size());
  const Eigen::Map<const MatrixXcd> read(reinterpret_cast<const std::complex<double>*>(bytes.data()), K, stop - first);   // [sensors x cells]
  MatrixXcd left(K, kept);
  std::vector<std::int64_t> rest_of(static_cast<std::size_t>(kept));
  std::int64_t at = 0;
  for (std::size_t e = 0; e < runs.size(); ++e) {
    const auto [f0, f1] = runs[e];
    left.middleCols(at, f1 - f0) = read.middleCols(f0 - first, f1 - f0);
    std::fill(rest_of.begin() + at, rest_of.begin() + at + (f1 - f0), static_cast<std::int64_t>(e));
    at += f1 - f0;
  }
  pr::ProductField out;
  try {
    out = pr::factoredField(std::move(left), MatrixXcd(), Eigen::VectorXd::Constant(kept, dtau), std::move(rest_of), static_cast<std::int64_t>(runs.size()));
  } catch (const std::invalid_argument& e) { refuse(kBand, e.what()); }
  const std::string unit = coefficients->property("unit").is_string() ? coefficients->property("unit").get<std::string>() : std::string();
  Made made;
  std::shared_ptr<cl::Manifold> members;
  if (events) {
    std::vector<double> index(runs.size());
    for (std::size_t e = 0; e < runs.size(); ++e) index[e] = static_cast<double>(e);
    members = cl::Manifold::points(cl::memory_source(std::move(index), {static_cast<std::int64_t>(runs.size())}), coefficients->name() + " band " + std::to_string(m) + ": the events of " + events->name(),
                                   Json{{"name", "cross_spectrum_band members"}}, ids["members"].get<std::string>());
    made.push_back(members);
  }
  made.push_back(spectrum_field(sensors, std::move(out), coefficients->name() + " band " + std::to_string(m) + (events ? ", one member an event of " + events->name() : std::string()),
                                unit.empty() ? std::string("s") : unit + "^2 s", ids["band"].get<std::string>(), members));
  return made;
}

Made band_fields(const Object& object, const Json& a) {
  if (a.contains("coefficients")) return band_cells_fields(object, a);
  const Json ids = ids_of(kBand, a), parameters = band_parameters(a);
  const auto spectrum = field_of(object(text_of(a, "spectrum", kBand)), kBand, "spectrum");
  const auto on = manifold_under(spectrum);
  if (!on || !on->made_by()) refuse(kBand, "`spectrum` (" + spectrum->name() + ") is not a field on a product");
  const auto factors = cl::factor(on);
  if (factors.size() != 3 || factors[0]->id() != factors[1]->id()) refuse(kBand, "`spectrum` (" + spectrum->name() + ") is not on M x M x F, one cross-spectrum a frequency bin");
  const auto& factor = factors[0];
  const auto& line = factors[2];
  const auto values = spectrum->array("values");
  std::shared_ptr<const cl::ArraySource> draws, right, weights;
  if (values)
    for (const auto& [part, source] : values->parts()) {
      if (part == "draws") draws = source;
      else if (part == "right_draws") right = source;
      else if (part == "weights") weights = source;
    }
  if (!draws) refuse(kBand, "`spectrum` (" + spectrum->name() + ") is not held as its draws (a factored layout): its bins are read from the draws");
  auto shape = draws->shape();
  const std::string dt = draws->dtype();
  const bool parts_axis = (dt == "float64" || dt == "float32") && shape.size() == 4 && shape.back() == 2;
  const bool wide = dt == "complex128" || dt == "float64";
  if (parts_axis) shape.pop_back();
  if (shape.size() != 3 || !(wide || dt == "complex64" || dt == "float32")) refuse(kBand, "the draws of `spectrum` are not [chunks x bins x cells] complex");
  const std::int64_t chunks = shape[0], bins = shape[1], n = shape[2];
  if (right && right->shape() != draws->shape()) refuse(kBand, "the right draws of `spectrum` have another shape than its draws");

  // THE GAINS g(f), one a bin
  std::vector<double> g(static_cast<std::size_t>(bins), 0.0);
  if (parameters.contains("bin")) {
    const std::int64_t b = parameters["bin"].get<std::int64_t>();
    if (b >= bins) refuse(kBand, "`bin` " + std::to_string(b) + " is outside the " + std::to_string(bins) + " bins of the spectrum");
    g[static_cast<std::size_t>(b)] = 1.0;
  } else if (parameters.contains("gains")) {
    if (static_cast<std::int64_t>(parameters["gains"].size()) != bins) refuse(kBand, "`gains` holds " + std::to_string(parameters["gains"].size()) + " numbers for " + std::to_string(bins) + " bins");
    for (std::int64_t f = 0; f < bins; ++f) g[static_cast<std::size_t>(f)] = parameters["gains"][static_cast<std::size_t>(f)].get<double>();
  } else {
    const Json origin = line->property("origin"), spacing = line->property("spacing");
    if (!spacing.is_number()) refuse(kBand, "the frequency line '" + line->name() + "' states no spacing: a shape is read at each bin's frequency");
    nxr::spectral::shapes::Parameters p;
    for (const auto& [key, value] : parameters["parameters"].items()) p[key] = value.get<double>();
    std::function<double(double)> gain;
    try { gain = nxr::spectral::shapes::gainOf(parameters["shape"].get<std::string>(), p); } catch (const std::invalid_argument& e) { refuse(kBand, e.what()); }
    const double o = origin.is_number() ? origin.get<double>() : 0.0, h = spacing.get<double>();
    for (std::int64_t f = 0; f < bins; ++f) g[static_cast<std::size_t>(f)] = gain(o + h * static_cast<double>(f));
  }
  // the band's bins: runs of bins with a gain, each read as one region of the draws
  std::vector<std::pair<std::int64_t, std::int64_t>> runs;
  for (std::int64_t f = 0; f < bins; ++f)
    if (g[static_cast<std::size_t>(f)] != 0.0) {
      if (!runs.empty() && runs.back().second == f) runs.back().second = f + 1;
      else runs.emplace_back(f, f + 1);
    }
  if (runs.empty()) refuse(kBand, "the band has no gain on any bin of the spectrum");
  std::vector<std::int64_t> kept;
  for (const auto& [f0, f1] : runs)
    for (std::int64_t f = f0; f < f1; ++f) kept.push_back(f);
  const std::int64_t width = static_cast<std::int64_t>(kept.size());
  // columns: draw t of kept bin k at t width + k, its rest cell k
  const auto columns_of = [&](const cl::ArraySource& part) {
    MatrixXcd out(n, chunks * width);
    std::int64_t k0 = 0;
    for (const auto& [f0, f1] : runs) {
      std::vector<std::int64_t> start{0, f0, 0}, stop{chunks, f1, n};
      if (parts_axis) { start.push_back(0); stop.push_back(2); }
      const auto bytes = part.read(start, stop);
      band_bytes_read += static_cast<std::int64_t>(bytes.size());
      const std::int64_t span = f1 - f0;
      for (std::int64_t t = 0; t < chunks; ++t)
        for (std::int64_t b = 0; b < span; ++b)
          for (std::int64_t x = 0; x < n; ++x) {
            const std::size_t at = static_cast<std::size_t>((t * span + b) * n + x);
            std::complex<double> v;
            if (wide) std::memcpy(&v, bytes.data() + 16 * at, 16);
            else { std::complex<float> c; std::memcpy(&c, bytes.data() + 8 * at, 8); v = std::complex<double>(c); }
            out(x, t * width + k0 + b) = v;
          }
      k0 += span;
    }
    return out;
  };
  MatrixXcd left = columns_of(*draws), r;
  if (right) r = columns_of(*right);
  Eigen::VectorXd w = Eigen::VectorXd::Ones(chunks * width);
  if (weights) {
    if (weights->shape() != std::vector<std::int64_t>{chunks} || weights->dtype() != "float64") refuse(kBand, "the weights of `spectrum` are float64, one a chunk");
    const auto bytes = weights->read();
    band_bytes_read += static_cast<std::int64_t>(bytes.size());
    std::vector<double> per_chunk(static_cast<std::size_t>(chunks));
    std::memcpy(per_chunk.data(), bytes.data(), bytes.size());
    for (std::int64_t t = 0; t < chunks; ++t) w.segment(t * width, width).setConstant(per_chunk[static_cast<std::size_t>(t)]);
  }
  Eigen::RowVectorXd band_gains(width);
  for (std::int64_t k = 0; k < width; ++k) band_gains(k) = g[static_cast<std::size_t>(kept[static_cast<std::size_t>(k)])];
  std::vector<std::int64_t> rest_of(static_cast<std::size_t>(chunks * width));
  Eigen::MatrixXd gains;
  std::int64_t rest = width;
  std::shared_ptr<cl::Selection> events;
  if (!a.contains("events")) {   // the whole run: one member, the band's gains on the kept bins (rest cell: the bin)
    for (std::int64_t c = 0; c < chunks * width; ++c) rest_of[static_cast<std::size_t>(c)] = c % width;
    gains = band_gains;
  } else {
    // THE EVENTS AS MEMBERS (a level of the rest, as the bins are): each draw its own rest cell (chunk t, bin k) and the gains [E x chunks*width] g_e(t, k) = g(k) when the chunk t
    // belongs to the event e, so that reduceRest gives C_e = sum over the event's chunks and the band's bins of g(k)^2 z z^H: the sums of the stored draws, never recomputed.
    const std::string rule = band_event_chunks(a);
    events = std::dynamic_pointer_cast<cl::Selection>(object(text_of(a, "events", kBand)));
    if (!events || events->row().value("type", std::string()) != "spans") refuse(kBand, "`events` is a selection of spans on the recording's time line (each span an event)");
    const Json* chunking = recording_chunking(*values);
    if (!chunking) refuse(kBand, "`spectrum` (" + spectrum->name() + ") is not a recording's spectrum made by recording_spectrum: its chunks have no times to place the events");
    const auto spans_source = events->array("values");
    const auto spans = doubles_of(*spans_source);
    const std::int64_t E = static_cast<std::int64_t>(spans.size() / 2);
    if (E < 1) refuse(kBand, "`events` (" + events->name() + ") holds no span");
    const double rate = (*chunking)["rate"].get<double>(), origin = (*chunking)["origin"].get<double>();
    const std::int64_t chunk = (*chunking)["samples_a_chunk"].get<std::int64_t>(), samples = (*chunking)["samples"].get<std::int64_t>();
    // each chunk's own samples [start, stop) in seconds (the last chunk may be short); membership [E x chunks] by the caller's rule: E x chunks comparisons, no arithmetic on data
    Eigen::MatrixXd member = Eigen::MatrixXd::Zero(E, chunks);
    for (std::int64_t t = 0; t < chunks; ++t) {
      const double start = origin + static_cast<double>(t * chunk) / rate, stop = origin + static_cast<double>(std::min((t + 1) * chunk, samples)) / rate, centre = 0.5 * (start + stop);
      for (std::int64_t e = 0; e < E; ++e) {
        const double a0 = spans[static_cast<std::size_t>(2 * e)], a1 = spans[static_cast<std::size_t>(2 * e + 1)];
        const bool in = rule == "centre" ? (centre >= a0 && centre < a1) : rule == "overlapping" ? (start < a1 && stop > a0) : (start >= a0 && stop <= a1);
        if (in) member(e, t) = 1.0;
      }
    }
    for (std::int64_t e = 0; e < E; ++e)
      if (member.row(e).sum() == 0)
        refuse(kBand, "the event " + std::to_string(e) + " of `events` (" + events->name() + ", " + std::to_string(spans[static_cast<std::size_t>(2 * e)]) + " to " +
                          std::to_string(spans[static_cast<std::size_t>(2 * e + 1)]) + ") holds no chunk of the spectrum under `event_chunks` " + rule);
    for (std::int64_t c = 0; c < chunks * width; ++c) rest_of[static_cast<std::size_t>(c)] = c;
    gains.resize(E, chunks * width);
    for (std::int64_t t = 0; t < chunks; ++t) gains.middleCols(t * width, width) = member.col(t) * band_gains;   // placement: the outer product of membership and gains
    rest = chunks * width;
  }
  pr::ProductField out;
  try {
    out = pr::reduceRest(pr::factoredField(std::move(left), std::move(r), std::move(w), std::move(rest_of), rest), gains);
  } catch (const std::invalid_argument& e) { refuse(kBand, e.what()); }
  Made made;
  std::shared_ptr<cl::Manifold> members;
  if (events) {   // the members' line: one point an event, at the event's index (the field lies on M x M x members, the members slowest)
    std::vector<double> at(static_cast<std::size_t>(out.rest));
    for (std::int64_t e = 0; e < out.rest; ++e) at[static_cast<std::size_t>(e)] = static_cast<double>(e);
    members = cl::Manifold::points(cl::memory_source(std::move(at), {out.rest}), spectrum->name() + " band: the events of " + events->name(),
                                   Json{{"name", "cross_spectrum_band members"}}, ids["members"].get<std::string>());
    made.push_back(members);
  }
  made.push_back(spectrum_field(factor, std::move(out), spectrum->name() + (events ? " band, one member an event of " + events->name() : " band"), spectrum->property("unit").is_string() ? spectrum->property("unit").get<std::string>() : std::string(),
                                ids["band"].get<std::string>(), members));
  return made;
}

// ── mode_power ───────────────────────────────────────────────────────────────────────────────────────────────────────────────
// THE POWER OF A CROSS-SPECTRUM ON THE MODES OF A SURFACE (L-ME06, the spatial spectrum): p_k = (A C A^H)_kk, A = R T. `spectrum`: a cross-spectrum C on M x M (one cell of the rest:
// a bin or a band); `interpolation`: a dense operator T [V x n] from M to the surface (interpolate_sensors makes one); `eigenvalues`, `kinds`, `eigenvectors`: the surface's solve; `mass`: its
// vertex mass. R [K' x V] are the analysis rows of the constant and the exact modes at unit mass norm (surface_modes, as eigenmode_gain reads them), so with every mode kept
// sum_k p_k = tr(T C T^H M) (Parseval) and with fewer it is at most that (Bessel). A scalar field has no coexact 0-form part: the coexact modes are not read.
// COMPOSE FIRST: A = R T is formed once at its smallest size [K' x n] (O(K' V n)); C is read through it on the diagonal only (geometry::product::readPairs: A on the draws, O(K' n D), or the
// dense C once when the draws outnumber half the cells; a spectrum read back dense: spectral::modePower); C never reaches the vertices, and no [V x V] array is formed. Made: `modes`, a line of the K' kept modes (its coordinate mu: the
// constant at 0 first, then the exact modes' mu = sqrt(lambda)), `eigenvalues` (lambda on it, the solve's unit) and `power` (p on it, the spectrum's unit).
Made mode_power_fields(const Object& object, const Json& a) {
  const Json ids = ids_of(kModePower, a);
  const auto spectrum = field_of(object(text_of(a, "spectrum", kModePower)), kModePower, "spectrum");
  std::shared_ptr<cl::Manifold> factor;
  on_product(spectrum, kModePower, &factor);
  const auto interpolation = std::dynamic_pointer_cast<cl::Operator>(object(text_of(a, "interpolation", kModePower)));
  if (!interpolation) refuse(kModePower, "`interpolation` is an operator from the spectrum's factor to the surface (interpolate_sensors makes one)");
  if (interpolation->row().value("from_manifold_id", std::string()) != factor->id())
    refuse(kModePower, "`interpolation` (" + interpolation->name() + ") maps from another manifold than the spectrum's factor '" + factor->name() + "'");
  const auto surface_held = surface_modes(object, a, kModePower);
  const SurfaceModes& surface = *surface_held;
  const std::int64_t V = surface.vertices;
  const auto map_values = interpolation->array("values");
  const auto held = product_field_of(spectrum, factor, kModePower, "spectrum");
  const std::int64_t n = held->leftCells();
  if (!map_values || map_values->shape() != std::vector<std::int64_t>{V, n})
    refuse(kModePower, "`interpolation` (" + interpolation->name() + ") is a dense [" + std::to_string(V) + " x " + std::to_string(n) + "] matrix: one row a vertex of the mass's triangulation, one column a cell of the spectrum's factor");
  const std::vector<double> map = doubles_of(*map_values);
  using RowMajor = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  const Eigen::MatrixXd A = surface.analysis.rows * Eigen::Map<const RowMajor>(map.data(), V, n);   // [K' x n], once
  const pr::ProductField& c = *held;
  const Eigen::Index K = A.rows();
  Eigen::VectorXd power(K);
  if (c.hermitian() && c.rest == 1 && c.leftBasis.size() == 0) {
    try { power = pr::readPairs(c, {A}, 1, {}, false, pr::kPowerRead).power.col(0); } catch (const std::invalid_argument& e) { refuse(kModePower, e.what()); }
  } else if (c.storage == pr::ProductField::Storage::dense && c.values.size() == 1 && c.leftBasis.size() == 0) {   // read back from a store: the dense values once
    power = nxr::spectral::modePower(A, {c.values[0].real()}).col(0);   // A real, C Hermitian: diag(A C A^T) = diag(A Re(C) A^T)
  } else {
    refuse(kModePower, "`spectrum` (" + spectrum->name() + ") is not a Hermitian cross-spectrum of one cell of the rest on the cells of its factor (cross_spectrum and cross_spectrum_band make one)");
  }
  // the kept modes' line: mu 0 for the constant, sqrt(lambda) for each exact mode
  std::vector<double> mu(static_cast<std::size_t>(K)), lambda(static_cast<std::size_t>(K));
  for (Eigen::Index i = 0; i < K; ++i) {
    const std::int64_t m = surface.analysis.modes[static_cast<std::size_t>(i)];
    const double l = m < 0 ? 0.0 : surface.lambda[static_cast<std::size_t>(m)];
    lambda[static_cast<std::size_t>(i)] = l;
    mu[static_cast<std::size_t>(i)] = std::sqrt(std::max(l, 0.0));
  }
  Json frame = surface.line ? surface.line->property("coordinate_system") : Json();
  if (!frame.is_object() || !frame.contains("name")) frame = Json{{"name", "eigenvalue:mode_power"}};
  const std::string unit = spectrum->property("unit").is_string() ? spectrum->property("unit").get<std::string>() : std::string();
  Made made;
  auto line = cl::Manifold::points(cl::memory_source(std::move(mu), {K}), spectrum->name() + " modes", frame, ids["modes"].get<std::string>());
  made.push_back(line);
  made.push_back(cl::Field::made(line, cl::memory_source(std::move(lambda), {K}), spectrum->name() + " eigenvalues", "scalar", surface.eigenvalues_unit, ids["eigenvalues"].get<std::string>()));
  made.push_back(cl::Field::made(line, cl::memory_source(std::vector<double>(power.data(), power.data() + K), {K}), spectrum->name() + " power per mode", "scalar", unit,
                                 ids["power"].get<std::string>()));
  return made;
}

// what flow_split binds ONCE for a solve (kept_binding, keyed by the ids of the solve's objects, the surface, the triangulation and the options): the complex rebuilt, the
// stored forms read as the modes' matrices, the two Poisson systems factored, the face-to-vertex operator and the sharp; every band after the first reads only products
struct BoundSplit {
  nxr::spectral::IntrinsicComplex complex;
  nxr::spectral::Modes modes;
  std::unique_ptr<nxr::spectral::OneFormRemainderSplit> remainder;   // points at `complex` (this object is never moved once made)
  Eigen::SparseMatrix<double> sharp;                                  // [3V x E]
};

std::shared_ptr<const BoundSplit> bound_split(const Object& object, const Json& a, const Json& p, const std::shared_ptr<cl::Manifold>& on) {
  const std::string key = std::string(kSplit) + " " + text_of(a, "surface", kSplit) + " " + text_of(a, "eigenvalues", kSplit) + " " + text_of(a, "kinds", kSplit) + " " +
                          text_of(a, "eigenvectors", kSplit) + " " + on->id() + " " + p.dump();
  return std::static_pointer_cast<const BoundSplit>(kept_binding(key, [&]() -> std::shared_ptr<const void> {
    const auto surface = std::dynamic_pointer_cast<cl::Manifold>(object(text_of(a, "surface", kSplit)));
    if (!surface || surface->kind() != std::optional<std::string>("surface")) refuse(kSplit, "`surface` is the surface the solve was made from");
    const auto eigenvalues = field_of(object(text_of(a, "eigenvalues", kSplit)), kSplit, "eigenvalues");
    const auto kinds = field_of(object(text_of(a, "kinds", kSplit)), kSplit, "kinds");
    const auto eigenvectors = std::dynamic_pointer_cast<cl::Operator>(object(text_of(a, "eigenvectors", kSplit)));
    if (!eigenvectors) refuse(kSplit, "`eigenvectors` is the eigenvectors operator of a solve");
    auto b = std::make_shared<BoundSplit>();
    // the complex, rebuilt with the solve's construction options; it must be the current's triangulation
    const std::vector<double> P = doubles_of(*surface->array("positions"));
    const std::vector<std::int32_t> F = ints_of(*surface->array("faces"));
    geometry::DelaunayOptions delaunay;
    delaunay.mollify = p["mollify"].get<double>();
    delaunay.flipEps = p["flip_eps"].get<double>();
    try {
      const geometry::SurfaceArrays arrays = geometry::surfaceArrays(P.data(), static_cast<int>(P.size() / 3), F.data(), static_cast<int>(F.size() / 3), geometry::intrinsicOptions(true, delaunay));
      b->complex = nxr::spectral::intrinsicComplex(arrays, p["star1_floor"].get<double>());
    } catch (const std::exception& e) { refuse(kSplit, e.what()); }
    if (edges_of(on, kSplit) != b->complex.edges)
      refuse(kSplit, "the current's surface '" + on->name() + "' is not the triangulation the construction makes from '" + surface->name() + "' with these options (its edges differ)");
    nxr::spectral::attachFaceToVertex(b->complex);   // ψ at the vertices: one sparse product a reading
    const nxr::spectral::IntrinsicComplex& cx = b->complex;
    const Eigen::Index V = cx.nV, E = cx.nE, Fn = cx.nF;
    const auto stored = eigenvectors->array("values");
    if (!stored || stored->shape().size() != 2 || stored->shape()[0] != V + E + Fn)
      refuse(kSplit, "`eigenvectors` (" + eigenvectors->name() + ") is not [(V + E + F) x K] mixed forms of this complex (" + std::to_string(V + E + Fn) + " rows)");
    const Eigen::Index K = stored->shape()[1];
    const std::vector<double> lambda = doubles_of(*eigenvalues->array("values")), kind_values = doubles_of(*kinds->array("values"));
    if (static_cast<Eigen::Index>(lambda.size()) != K || static_cast<Eigen::Index>(kind_values.size()) != K) refuse(kSplit, "the eigenvalues and the kinds are one value a mode (" + std::to_string(K) + " modes)");
    {
      const std::vector<double> stacked = doubles_of(*stored);   // read once for the solve
      using RowMajor = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
      const Eigen::Map<const RowMajor> forms(stacked.data(), V + E + Fn, K);
      b->modes.P = forms.topRows(V);
      b->modes.X1 = forms.middleRows(V, E).cast<float>();   // the stored edge rows, read as they are
      b->modes.X2 = forms.bottomRows(Fn);
    }
    b->modes.mu = Eigen::Map<const Eigen::VectorXd>(lambda.data(), K).cwiseMax(0.0).cwiseSqrt();
    b->modes.kind.resize(static_cast<std::size_t>(K));
    for (Eigen::Index k = 0; k < K; ++k) {
      const int kind = static_cast<int>(kind_values[static_cast<std::size_t>(k)]);
      if (kind != 0 && kind != 2) refuse(kSplit, "mode " + std::to_string(k) + " is harmonic: the split reads exact and coexact modes (a surface with harmonic forms is not split here)");
      if (!(b->modes.mu(k) > 0)) refuse(kSplit, "mode " + std::to_string(k) + " has mu 0");
      b->modes.kind[static_cast<std::size_t>(k)] = kind;
    }
    try {
      b->remainder = std::make_unique<nxr::spectral::OneFormRemainderSplit>(b->complex);   // the two Poisson systems, factored once
    } catch (const std::exception& e) { refuse(kSplit, e.what()); }
    b->sharp = nxr::spectral::sharpOperator(b->complex);
    return b;
  }));
}

// ── flow_split ───────────────────────────────────────────────────────────────────────────────────────────────────────────────
// THE HODGE SPLIT OF AN EDGE CURRENT (L-E10) on a surface's STORED Hodge-Dirac modes: `current` a real field on the edges of the solve's triangulation (phase_current makes one);
// `surface` the surface the solve was made from, `eigenvalues`, `kinds`, `eigenvectors` the solve's (the mixed forms [(V + E + F) x K]: rows 0-forms, 1-forms, 2-forms), and the
// options its triangulation was built with (`mollify`, `flip_eps`, `star1_floor`; the eigensolve's defaults). The complex is rebuilt from the surface with those options and must name
// the current's edges exactly (else refused: another triangulation). What depends only on the solve (the complex, the modes' matrices, the factored Poisson systems, the face-to-vertex
// operator, the sharp) is bound once and kept (bound_split); a call then is products only. THE PARTS FROM THE STORED EDGE ROWS (L-B05): the coefficients c = 2 X1^T star1 j, the
// gradient potential alpha = sum over the exact modes of (c_k / mu_k) P_k and the rotational stream function psi = the coexact modes' 2-form parts read the same way, at the vertices
// (spectral::flowSplit); the part beyond the kept modes by the two Poisson solves (L-E09: Neumann for alpha, Dirichlet for psi on an open surface), added. Made: `potential` alpha and
// `stream` psi at the vertices; `gradient_part` = d0 alpha and `rotational_part` = j - d0 alpha on the edges (no harmonic part: the solve refuses a surface that has one);
// `vertex_current` the current at the vertices (the sharp, L-R02) and its `magnitude` |P|; `coefficients` on the solve's line; `parts` (a line of four points) and `energies` on it,
// the star1 energies of the current, its gradient part, its rotational part and its part beyond the kept modes (the first is the sum of the next two).
Made split_fields(const Object& object, const Json& a) {
  const Json ids = ids_of(kSplit, a), p = split_parameters(a);
  const auto current = field_of(object(text_of(a, "current", kSplit)), kSplit, "current");
  const auto on = manifold_under(current);
  if (!on || on->kind() != std::optional<std::string>("surface")) refuse(kSplit, "`current` (" + current->name() + ") lies on the edges of a surface");
  const auto bound = bound_split(object, a, p, on);
  const nxr::spectral::IntrinsicComplex& complex = bound->complex;
  const Eigen::Index V = complex.nV, E = complex.nE;
  const std::vector<double> values = doubles_of(*current->array("values"));
  if (static_cast<Eigen::Index>(values.size()) != E) refuse(kSplit, "`current` (" + current->name() + ") is one value an edge (" + std::to_string(E) + ")");
  const Eigen::Map<const Eigen::VectorXd> j(values.data(), E);
  nxr::spectral::FlowSplit split;
  try {
    split = nxr::spectral::flowSplit(complex, bound->modes, j, bound->remainder.get());
  } catch (const std::exception& e) { refuse(kSplit, e.what()); }
  const Eigen::VectorXd alpha = split.potential.col(0) + split.remainderPotential.col(0), psi = split.stream.col(0) + split.remainderStream.col(0);
  const Eigen::VectorXd gradient = complex.d0 * alpha, rotational = j - gradient;
  const Eigen::VectorXd vectors = bound->sharp * j;   // [3V] x y z a vertex
  using RowMajor = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  const Eigen::VectorXd magnitude = Eigen::Map<const RowMajor>(vectors.data(), V, 3).rowwise().norm();
  const std::vector<double> energies{split.flowEnergy(0), gradient.cwiseAbs2().dot(complex.star1), rotational.cwiseAbs2().dot(complex.star1), split.remainderEnergy(0)};
  const std::string unit = current->property("unit").is_string() ? current->property("unit").get<std::string>() : std::string();
  auto vec = [](const Eigen::VectorXd& x) { return std::vector<double>(x.data(), x.data() + x.size()); };
  const auto line = manifold_under(field_of(object(text_of(a, "eigenvalues", kSplit)), kSplit, "eigenvalues"));
  const std::string stem = current->name();
  Made made;
  made.push_back(cl::Field::made(on, cl::memory_source(vec(alpha), {V}), stem + ": gradient potential", "scalar", unit, ids["potential"].get<std::string>()));
  made.push_back(cl::Field::made(on, cl::memory_source(vec(psi), {V}), stem + ": rotational stream function", "scalar", unit, ids["stream"].get<std::string>()));
  made.push_back(cl::Field::made(on, cl::memory_source(vec(gradient), {E}), stem + ": gradient part", "scalar", unit, ids["gradient_part"].get<std::string>(), 1));
  made.push_back(cl::Field::made(on, cl::memory_source(vec(rotational), {E}), stem + ": rotational part", "scalar", unit, ids["rotational_part"].get<std::string>(), 1));
  made.push_back(cl::Field::made(on, cl::memory_source(vec(vectors), {V, 3}), stem + " at the vertices", "vector3", unit, ids["vertex_current"].get<std::string>()));
  made.push_back(cl::Field::made(on, cl::memory_source(vec(magnitude), {V}), stem + ": magnitude", "scalar", unit, ids["magnitude"].get<std::string>()));
  made.push_back(cl::Field::made(line, cl::memory_source(vec(split.coefficients.col(0)), {split.coefficients.rows()}), stem + ": coefficients on the modes", "scalar", unit, ids["coefficients"].get<std::string>()));
  // the four parts: the whole current, the gradient part, the rotational part, the part beyond the kept modes
  auto parts = cl::Manifold::points(cl::memory_source(std::vector<double>{0, 0, 0, 1, 0, 0, 2, 0, 0, 3, 0, 0}, {4, 3}), stem + ": parts (whole, gradient, rotational, beyond the kept modes)",
                                    Json{{"name", "flow_split parts"}}, ids["parts"].get<std::string>());
  made.push_back(parts);
  made.push_back(cl::Field::made(parts, cl::memory_source(std::vector<double>(energies), {4}), stem + ": star1 energies of the parts", "scalar", unit.empty() ? std::string() : "(" + unit + ")^2",
                                 ids["energies"].get<std::string>()));
  return made;
}

// ── standing_patterns ────────────────────────────────────────────────────────────────────────────────────────────────────────
// THE STANDING PART OF A CROSS-SPECTRUM, SPLIT FROM THE TRAVELLING PART AND ANALYSED APART (L-M04: the eigensolve of a cross-spectrum). `spectrum`: a Hermitian cross-spectrum C on
// M x M of one cell of the rest (a bin or a band); `count`: how many leading patterns (no default). The standing part is Re C (symmetric, the in-phase coupling), the travelling part
// Im C (antisymmetric, the quadrature coupling the phase current reads). C is made dense ONCE on M's cells (factored: one product L diag(w) L^H, O(n^2 D); a small factor such as the
// sensors, the caller's choice), then: the leading `count` eigenvectors of Re C (spectral::leading, one dense symmetric eigensolve, O(n^3)), each real at unit norm with its largest
// entry positive, and its eigenvalue's share of tr Re C (= tr C: the diagonal is the power and is real); and the two parts' energies over the off-diagonal pairs,
// ||Re C||_F^2 - sum_x C(x, x)^2 and ||Im C||_F^2 (Im C has no diagonal), and their shares. Nothing else reaches the host: the outputs are [n x count] + 2 count + 4 numbers.
// Made: `patterns` on M ([n x count], column i the pattern i + 1); `pattern_numbers` a line of count points (1, 2, ...) with `eigenvalues` (the spectrum's unit) and `shares` on it;
// `parts` a line of two points (standing, travelling) with `energies` (the unit squared) and `balance` (their shares, summing to 1) on it.
// THE EVENT-RESOLVED SPLIT (the whole-run C keeps only the net quadrature: motion that cancels between events appears standing). `spectrum` may hold one cross-spectrum a member on
// M x M x members (cross_spectrum_band's `events`: C_e the sum of the event's chunks); the patterns and `parts` are then of C = sum_e C_e, and per member: `events` (a line of the
// members) with `event_energies` and `event_balance` on parts x events; `sums` (a line: summed, net) with `travelling_energies` sum_e ||Im C_e||_F^2 and ||Im C||_F^2. With one member
// (the whole run) summed = net.
Made standing_fields(const Object& object, const Json& a) {
  const Json ids = ids_of(kStanding, a);
  const std::int64_t count = standing_count(a);
  const auto spectrum = field_of(object(text_of(a, "spectrum", kStanding)), kStanding, "spectrum");
  std::shared_ptr<cl::Manifold> factor;
  {   // a cross-spectrum on M x M, or one a member on M x M x members (cross_spectrum_band's `events`)
    const auto under = manifold_under(spectrum);
    const auto factors = under && under->made_by() ? cl::factor(under) : std::vector<std::shared_ptr<cl::Manifold>>{};
    const auto by_draws = std::dynamic_pointer_cast<const FactoredSource>(spectrum->array("values"));
    const bool by_member = factors.size() == 3 && factors[0]->id() == factors[1]->id() && by_draws && by_draws->field().rest > 1;
    if (by_member) factor = factors[0];
    else on_product(spectrum, kStanding, &factor);
  }
  const auto held = product_field_of(spectrum, factor, kStanding, "spectrum");
  const pr::ProductField& c = *held;
  // THE MEMBERS C_e (one a cell of the rest: the whole run, or the events of cross_spectrum_band's `events`), each the sum of its stored draws: denseValues' one GEMM a member
  // (draws grouped by member, geometry::product::coefficientsOf), stacked as the columns of ONE [n^2 x E] array; every reduction below is over that array at once (column norms, a
  // row sum), no loop over the members doing arithmetic. Alive: the E slices and the stack, 2 x 16 n^2 E bytes (n = 102 sensors: 0.33 MB a member).
  const std::vector<MatrixXcd> members = pr::denseValues(c);
  const std::int64_t E = static_cast<std::int64_t>(members.size());
  const std::int64_t n = members[0].rows();
  if (members[0].cols() != n) refuse(kStanding, "`spectrum` (" + spectrum->name() + ") is a cross-spectrum of a manifold with itself");
  MatrixXcd stack(n * n, E);
  for (std::int64_t e = 0; e < E; ++e) stack.col(e) = Eigen::Map<const Eigen::VectorXcd>(members[static_cast<std::size_t>(e)].data(), n * n);   // placement (a copy a member)
  const Eigen::VectorXcd summed = stack.rowwise().sum();                       // C = sum over the members of C_e
  const MatrixXcd C = Eigen::Map<const MatrixXcd>(summed.data(), n, n);
  // per member: the standing part's energy off the diagonal ||Re C_e||^2 - sum_x Re C_e(x, x)^2, the travelling part's ||Im C_e||^2 (column norms of the stack; the diagonal
  // rows x (n + 1) of the stack picked by one strided map)
  const Eigen::MatrixXd re = stack.real(), im = stack.imag();
  const Eigen::Map<const Eigen::MatrixXd, 0, Eigen::Stride<Eigen::Dynamic, Eigen::Dynamic>> diagonal_rows(re.data(), n, E, Eigen::Stride<Eigen::Dynamic, Eigen::Dynamic>(re.rows(), n + 1));
  const Eigen::RowVectorXd member_standing = re.colwise().squaredNorm() - diagonal_rows.colwise().squaredNorm(), member_travelling = im.colwise().squaredNorm();
  if (count > n) refuse(kStanding, "`count` (" + std::to_string(count) + ") is at most the cells of the spectrum's factor (" + std::to_string(n) + ")");
  const Eigen::MatrixXd standing = 0.5 * (C.real() + C.real().transpose()), travelling = 0.5 * (C.imag() - C.imag().transpose());
  nxr::spectral::Leading lead;
  try { lead = nxr::spectral::leading(standing.cast<std::complex<double>>(), static_cast<int>(count)); } catch (const std::exception& e) { refuse(kStanding, e.what()); }
  Eigen::MatrixXd patterns = lead.vectors.real();   // real up to rounding: the eigenvectors of a real symmetric matrix after their free phase is fixed
  const Eigen::RowVectorXd norms = patterns.colwise().norm();
  Eigen::RowVectorXd sign(count);
  for (std::int64_t i = 0; i < count; ++i) {   // the sign convention a pattern (count numbers): its largest entry positive
    Eigen::Index at = 0;
    patterns.col(i).cwiseAbs().maxCoeff(&at);
    sign(i) = (patterns(at, i) < 0 ? -1.0 : 1.0) / std::max(norms(i), 1e-300);
  }
  patterns = patterns * sign.asDiagonal();
  const double trace = standing.trace();
  const Eigen::VectorXd shares = lead.values / (trace > 0 ? trace : 1.0);
  const double standing_energy = standing.squaredNorm() - standing.diagonal().squaredNorm(), travelling_energy = travelling.squaredNorm();
  const double total = standing_energy + travelling_energy;
  const std::string unit = spectrum->property("unit").is_string() ? spectrum->property("unit").get<std::string>() : std::string();
  const std::string stem = spectrum->name();
  using RowMajor = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  const RowMajor rows = patterns;
  std::vector<double> numbers(static_cast<std::size_t>(count));
  for (std::int64_t i = 0; i < count; ++i) numbers[static_cast<std::size_t>(i)] = static_cast<double>(i + 1);
  Made made;
  made.push_back(cl::Field::made(factor, cl::memory_source(std::vector<double>(rows.data(), rows.data() + rows.size()), {n, count}), stem + ": standing patterns", "scalar", "",
                                 ids["patterns"].get<std::string>()));
  auto line = cl::Manifold::points(cl::memory_source(std::move(numbers), {count}), stem + ": standing pattern numbers", Json{{"name", "standing_patterns patterns"}},
                                   ids["pattern_numbers"].get<std::string>());
  made.push_back(line);
  made.push_back(cl::Field::made(line, cl::memory_source(std::vector<double>(lead.values.data(), lead.values.data() + count), {count}), stem + ": standing pattern eigenvalues", "scalar", unit,
                                 ids["eigenvalues"].get<std::string>()));
  made.push_back(cl::Field::made(line, cl::memory_source(std::vector<double>(shares.data(), shares.data() + count), {count}), stem + ": standing pattern shares of the trace", "scalar", "",
                                 ids["shares"].get<std::string>()));
  auto parts = cl::Manifold::points(cl::memory_source(std::vector<double>{0, 1}, {2}), stem + ": parts (standing, travelling)", Json{{"name", "standing_patterns parts"}},
                                    ids["parts"].get<std::string>());
  made.push_back(parts);
  made.push_back(cl::Field::made(parts, cl::memory_source(std::vector<double>{standing_energy, travelling_energy}, {2}), stem + ": off-diagonal energies of the standing and travelling parts",
                                 "scalar", unit.empty() ? std::string() : "(" + unit + ")^2", ids["energies"].get<std::string>()));
  made.push_back(cl::Field::made(parts, cl::memory_source(std::vector<double>{total > 0 ? standing_energy / total : 0.0, total > 0 ? travelling_energy / total : 0.0}, {2}),
                                 stem + ": shares of the standing and travelling parts", "scalar", "", ids["balance"].get<std::string>()));
  // THE EVENT-RESOLVED SPLIT: per member [E x 2] (standing, travelling) energies and shares; and the travelling energy that cancels between members: summed = sum_e ||Im C_e||^2
  // against net = ||Im sum_e C_e||^2 (both off the diagonal: Im C has none). With one member (the whole run) the two are equal.
  std::vector<double> event_numbers(static_cast<std::size_t>(E)), event_energies(static_cast<std::size_t>(2 * E)), event_balance(static_cast<std::size_t>(2 * E));
  const Eigen::RowVectorXd member_total = member_standing + member_travelling;
  for (std::int64_t e = 0; e < E; ++e) {   // placement into [E x 2] row-major (E numbers each), no arithmetic beyond the share's one division
    const auto k = static_cast<std::size_t>(e);
    event_numbers[k] = static_cast<double>(e);
    event_energies[2 * k] = member_standing(e); event_energies[2 * k + 1] = member_travelling(e);
    event_balance[2 * k] = member_total(e) > 0 ? member_standing(e) / member_total(e) : 0.0;
    event_balance[2 * k + 1] = member_total(e) > 0 ? member_travelling(e) / member_total(e) : 0.0;
  }
  auto event_line = cl::Manifold::points(cl::memory_source(std::move(event_numbers), {E}), stem + ": members (events, or the whole run)", Json{{"name", "standing_patterns members"}},
                                         ids["events"].get<std::string>());
  made.push_back(event_line);
  // on members x parts (the parts fastest: [E x 2] row-major), the four classes' way of a table of numbers
  const auto by_member = cl::product({parts, event_line});
  made.push_back(cl::Field::made(by_member, cl::memory_source(std::move(event_energies), {2 * E}), stem + ": each member's off-diagonal energies of the standing and travelling parts",
                                 "scalar", unit.empty() ? std::string() : "(" + unit + ")^2", ids["event_energies"].get<std::string>()));
  made.push_back(cl::Field::made(by_member, cl::memory_source(std::move(event_balance), {2 * E}), stem + ": each member's shares of the standing and travelling parts", "scalar", "",
                                 ids["event_balance"].get<std::string>()));
  auto sums = cl::Manifold::points(cl::memory_source(std::vector<double>{0, 1}, {2}), stem + ": travelling energy (summed over the members, net of their sum)",
                                   Json{{"name", "standing_patterns sums"}}, ids["sums"].get<std::string>());
  made.push_back(sums);
  made.push_back(cl::Field::made(sums, cl::memory_source(std::vector<double>{member_travelling.sum(), travelling_energy}, {2}),
                                 stem + ": the travelling part's energy summed over the members and net (of the members' sum)", "scalar", unit.empty() ? std::string() : "(" + unit + ")^2",
                                 ids["travelling_energies"].get<std::string>()));
  return made;
}

Made product_call(const std::string& name, const Object& object, const Json& a) {
  if (name == kCross) return cross_fields(object, a);
  if (name == kSwap) return swap_fields(object, a);
  if (name == kDiagonal) return diagonal_fields(object, a);
  if (name == kCurrent) return current_fields(object, a);
  if (name == kNear) return near_fields(object, a);
  if (name == kGain) return gain_fields(object, a);
  if (name == kLaplacian) return laplacian_fields(object, a);
  if (name == kComplex) return complex_fields(object, a);
  if (name == kBand) return band_fields(object, a);
  if (name == kModePower) return mode_power_fields(object, a);
  if (name == kSplit) return split_fields(object, a);
  if (name == kStanding) return standing_fields(object, a);
  throw std::invalid_argument(name + " is no product operation");
}

bool is_unlisted_operation(const std::string& name) { return name == kBand; }
std::vector<std::string> unlisted_operation_names() { return {kBand}; }
Made unlisted_call(const std::string& name, const Object& object, const Json& a) {
  if (!is_unlisted_operation(name)) throw std::invalid_argument(name + " is not run by this route");
  return product_call(name, object, a);
}

void bind_implementations() {
  for (const char* function : {kCross, kSwap, kDiagonal, kCurrent, kNear, kGain, kLaplacian, kComplex, kModePower, kSplit, kStanding}) {   // kBand: no library row declares it yet
    const std::string name = function;
    ObjectCallable callable;
    callable.roles = [name](const Json& a) { return roles_of(name, a); };
    callable.ids = [name](const Json& a) { return ids_of(name, a); };
    callable.call = [name](const Object& object, const Json& a) { return product_call(name, object, a); };
    bind_object_callable(library_row(name), name, std::move(callable));
  }
}

}  // namespace nxr::session::product_operations
