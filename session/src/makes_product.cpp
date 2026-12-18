// nxr::session — the makes of a field on a product M x M (makes_product.h).
#include "makes_product.h"

#include <algorithm>
#include <complex>
#include <cstring>
#include <stdexcept>

#include "nxr/io/classes/made_objects.h"
#include "nxr/io/identity.h"

namespace nxr::session::makes {

namespace cl = io::classes;
namespace pr = geometry::product;
using Object = std::function<std::shared_ptr<cl::Instance>(const std::string&)>;
using Eigen::MatrixXcd;

namespace {

const char* kCross = "cross_spectrum";
const char* kSwap = "product_swap";
const char* kDiagonal = "diagonal_pullback";
const char* kCurrent = "phase_current";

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

// the factored field behind a field on a product (refused when its values are not held factored)
const pr::ProductField& factored_of(const std::shared_ptr<cl::Field>& field, const std::string& operation, const char* role) {
  const auto source = std::dynamic_pointer_cast<const FactoredSource>(field->array("values"));
  if (!source) refuse(operation, std::string("`") + role + "` (" + field->name() + ") is not held as the draws of a cross-spectrum (cross_spectrum makes one)");
  return source->field();
}

std::shared_ptr<cl::Field> on_product(const std::shared_ptr<cl::Field>& spectrum, const std::string& operation, std::shared_ptr<cl::Manifold>* factor) {
  const auto on = manifold_under(spectrum);
  if (!on || !on->made_by()) refuse(operation, "`spectrum` (" + spectrum->name() + ") is not a field on a product");
  const auto factors = cl::factor(on);
  if (factors.size() != 2 || factors[0]->id() != factors[1]->id()) refuse(operation, "`spectrum` lies on a product of two different manifolds: a cross-spectrum is on M x M");
  *factor = factors[0];
  return spectrum;
}

Json derived(const std::string& name, const Json& a, const std::vector<const char*>& input_keys) {
  io::Inputs inputs;
  for (const char* k : input_keys) inputs[k] = {text_of(a, k, name)};
  const std::string derivation = io::derivation_id(product_library_row(name), inputs, Json::object(), name + " 1");
  Json made = Json::object();
  for (const auto& role : product_roles(name, a)) made[role] = io::made_id(derivation, role);
  return made;
}

std::shared_ptr<cl::Field> spectrum_field(const std::shared_ptr<cl::Manifold>& on_m, pr::ProductField field, const std::string& name, const std::string& unit, const std::string& id) {
  const auto product = cl::product({on_m, on_m});
  return cl::Field::made(product, std::make_shared<FactoredSource>(std::move(field)), name, "complex", unit, id);
}

}  // namespace

FactoredSource::FactoredSource(pr::ProductField field) : field_(std::move(field)), n_(field_.leftCells()), m_(field_.rightCells()) {
  if (field_.storage != pr::ProductField::Storage::factored || field_.rest != 1 || field_.leftBasis.size() || field_.rightBasis.size())
    throw std::invalid_argument("a factored source holds the draws of one cross-spectrum, on the cells themselves");
}

std::vector<std::uint8_t> FactoredSource::read(const std::vector<std::int64_t>& start, const std::vector<std::int64_t>& stop) const {
  if (start.size() != 1 || stop.size() != 1) throw std::invalid_argument("a region of a cross-spectrum is a range of the product's cells");
  const std::int64_t k0 = start[0], k1 = stop[0];
  if (k0 < 0 || k1 > n_ * m_ || k1 < k0) throw std::invalid_argument("a region outside the cross-spectrum");
  const MatrixXcd& l = field_.left;
  const MatrixXcd& r = field_.right.size() ? field_.right : field_.left;
  // the product's cells in the first factor's fastest order: cell k is (x, y) = (k mod n, k div n); C(x, y) = sum_s w_s l_s(x) conj(r_s(y)) summed for the cells asked for alone
  std::vector<std::uint8_t> out(static_cast<std::size_t>(16 * (k1 - k0)));
  for (std::int64_t k = k0; k < k1; ++k) {
    const std::int64_t x = k % n_, y = k / n_;
    std::complex<double> v = 0;
    for (Eigen::Index s = 0; s < l.cols(); ++s) v += field_.weights(s) * l(x, s) * std::conj(r(y, s));
    std::memcpy(out.data() + 16 * static_cast<std::size_t>(k - k0), &v, 16);
  }
  return out;
}

bool is_product_make(const std::string& name) { return name == kCross || name == kSwap || name == kDiagonal || name == kCurrent; }

std::string product_library_row(const std::string& name) {
  if (name == kCross) return "L-M40";
  if (name == kSwap) return "L-E14";
  if (name == kDiagonal) return "L-M41";
  if (name == kCurrent) return "L-D12";
  throw std::invalid_argument(name + " is no product make");
}

std::vector<std::string> product_roles(const std::string& name, const Json&) {
  if (name == kCross) return {"spectrum"};
  if (name == kSwap) return {"swapped"};
  if (name == kDiagonal) return {"power"};
  if (name == kCurrent) return {"current"};
  return {};
}

Json product_ids(const std::string& name, const Json& a) {
  Json from_inputs;
  if (name == kCross) from_inputs = has(a, "right_draws") ? derived(name, a, {"draws", "right_draws"}) : derived(name, a, {"draws"});
  else if (name == kSwap || name == kDiagonal) from_inputs = derived(name, a, {"spectrum"});
  else if (name == kCurrent) from_inputs = derived(name, a, {"spectrum"});
  else throw std::invalid_argument(name + " is no product make");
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
Made cross_make(const Object& object, const Json& a) {
  const Json ids = product_ids(kCross, a);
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

Made swap_make(const Object& object, const Json& a) {
  const Json ids = product_ids(kSwap, a);
  const auto spectrum = field_of(object(text_of(a, "spectrum", kSwap)), kSwap, "spectrum");
  std::shared_ptr<cl::Manifold> factor;
  on_product(spectrum, kSwap, &factor);
  Made made;
  made.push_back(spectrum_field(factor, pr::swap(factored_of(spectrum, kSwap, "spectrum")), spectrum->name() + " swapped",
                                spectrum->property("unit").is_string() ? spectrum->property("unit").get<std::string>() : std::string(), ids["swapped"].get<std::string>()));
  return made;
}

// the pullback to the diagonal, C(x, x): the power of a cross-spectrum, a field on M (real when the draws are Hermitian)
Made diagonal_make(const Object& object, const Json& a) {
  const Json ids = product_ids(kDiagonal, a);
  const auto spectrum = field_of(object(text_of(a, "spectrum", kDiagonal)), kDiagonal, "spectrum");
  std::shared_ptr<cl::Manifold> factor;
  on_product(spectrum, kDiagonal, &factor);
  const pr::ProductField& c = factored_of(spectrum, kDiagonal, "spectrum");
  const MatrixXcd d = pr::diagonal(c);   // [n x 1]
  const std::string unit = spectrum->property("unit").is_string() ? spectrum->property("unit").get<std::string>() : std::string();
  const std::int64_t n = d.rows();
  Made made;
  if (c.hermitian()) {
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
// of its pairs of vertices are edges, and which end is the tail, is the orientation the manifold states, never a choice made here
Made current_make(const Object& object, const Json& a) {
  const Json ids = product_ids(kCurrent, a);
  const auto spectrum = field_of(object(text_of(a, "spectrum", kCurrent)), kCurrent, "spectrum");
  std::shared_ptr<cl::Manifold> factor;
  on_product(spectrum, kCurrent, &factor);
  std::shared_ptr<const cl::ArraySource> named;
  try { named = factor->array("edges"); } catch (const std::exception&) {}
  if (!named || named->shape().size() != 2 || named->shape()[1] != 2) refuse(kCurrent, "the manifold '" + factor->name() + "' names no edges [E x 2] (tail, tip): the phase current is on its oriented edges");
  const auto bytes = named->read();
  const std::int64_t e = named->shape()[0];
  std::vector<std::int32_t> edges(static_cast<std::size_t>(2 * e));
  const std::string dt = named->dtype();
  for (std::size_t k = 0; k < edges.size(); ++k) {
    if (dt == "int32") std::memcpy(&edges[k], bytes.data() + 4 * k, 4);
    else if (dt == "int64") { std::int64_t v; std::memcpy(&v, bytes.data() + 8 * k, 8); edges[k] = static_cast<std::int32_t>(v); }
    else refuse(kCurrent, "the edges of '" + factor->name() + "' are integers, not " + dt);
  }
  Eigen::MatrixXd j;
  try {
    j = pr::transverseDerivative(factored_of(spectrum, kCurrent, "spectrum"), edges);   // [E x 1]
  } catch (const std::invalid_argument& err) {
    refuse(kCurrent, err.what());
  }
  std::vector<double> values(static_cast<std::size_t>(e));
  for (std::int64_t k = 0; k < e; ++k) values[static_cast<std::size_t>(k)] = j(k, 0);
  const std::string unit = spectrum->property("unit").is_string() ? spectrum->property("unit").get<std::string>() : std::string();
  Made made;
  made.push_back(cl::Field::made(factor, cl::memory_source(std::move(values), {e}), spectrum->name() + " phase current", "scalar", unit, ids["current"].get<std::string>(), 1));
  return made;
}

Made product_make(const std::string& name, const Object& object, const Json& a) {
  if (name == kCross) return cross_make(object, a);
  if (name == kSwap) return swap_make(object, a);
  if (name == kDiagonal) return diagonal_make(object, a);
  if (name == kCurrent) return current_make(object, a);
  throw std::invalid_argument(name + " is no product make");
}

}  // namespace nxr::session::makes
