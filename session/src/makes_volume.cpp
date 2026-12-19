// nxr::session — the makes of a volume cell complex (makes_volume.h).
#include "makes_volume.h"

#include <cstring>
#include <stdexcept>

#include "nxr/exterior_calculus/volume_complex.h"
#include "nxr/io/classes/made_objects.h"
#include "nxr/io/identity.h"

namespace nxr::session::makes {

namespace cl = io::classes;
namespace vc = geometry::volume;
using Object = std::function<std::shared_ptr<cl::Instance>(const std::string&)>;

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

}  // namespace

bool is_volume_make(const std::string& name) { return name == kCalculus; }

std::vector<std::string> volume_make_names() { return {kCalculus}; }

std::string volume_library_row(const std::string& name) {
  if (name == kCalculus) return "L-H04";
  throw std::invalid_argument(name + " is no volume make");
}

std::vector<std::string> volume_roles(const std::string& name, const Json&) {
  if (name == kCalculus) return {"d0", "d1", "d2", "metric0", "metric1", "metric2", "metric3"};
  return {};
}

Json volume_ids(const std::string& name, const Json& a) {
  if (name != kCalculus) throw std::invalid_argument(name + " is no volume make");
  io::Inputs inputs;
  inputs["manifold"] = {text_of(a, "manifold", name)};
  if (has(a, "conductivity")) inputs["conductivity"] = {a["conductivity"].get<std::string>()};
  const std::string derivation = io::derivation_id(volume_library_row(name), inputs, Json{{"metric", metric_of(a)}}, name + " 1");
  Json made = Json::object();
  for (const auto& role : volume_roles(name, a)) made[role] = io::made_id(derivation, role);
  if (a.contains("made") && a["made"].is_object()) {   // a pipeline names the ids itself
    bool every = true;
    for (const auto& [role, id] : made.items()) every = every && a["made"].contains(role) && a["made"][role].is_string();
    if (every) return a["made"];
  }
  return made;
}

Made volume_make(const std::string& name, const Object& object, const Json& a) {
  const Json ids = volume_ids(name, a);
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

}  // namespace nxr::session::makes
