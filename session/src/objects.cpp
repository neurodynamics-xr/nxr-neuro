// nxr::session — the maths on the classes' objects (objects.h): the selection algebra, an operator's LinearOperator and its application to a field.
#include "nxr/session/objects.h"

#include <complex>
#include <cstring>
#include <stdexcept>

#include "nxr/io/errors.h"
#include "nxr/io/task/handle.h"
#include "nxr/io/writer.h"
#include "nxr/pipelines/face.h"
#include "nxr/pipelines/input.h"
#include "nxr/selection/combine.h"
#include "nxr/spectral/linear_forms.h"
#include "nxr/spectral/surface/mode_spectrum.h"

namespace nxr::session {

namespace cl = nxr::io::classes;
namespace sel = nxr::selection;
using nxr::io::Error;
using nxr::io::Json;
namespace code = nxr::io::code;

namespace {

template <class T>
std::vector<T> typed(const cl::ArraySource& a) {   // a small array's values in one type (int or real)
  const auto bytes = a.read();
  const std::string dt = a.dtype();
  const std::size_t n = static_cast<std::size_t>(a.size());
  std::vector<T> out(n);
  auto take = [&](auto zero) {
    using S = decltype(zero);
    for (std::size_t k = 0; k < n; ++k) { S v; std::memcpy(&v, bytes.data() + k * sizeof(S), sizeof(S)); out[k] = static_cast<T>(v); }
  };
  if (dt == "float64") take(double{});
  else if (dt == "float32") take(float{});
  else if (dt == "int64") take(std::int64_t{});
  else if (dt == "int32") take(std::int32_t{});
  else throw Error(code::invalid_argument, "an array of " + dt + " where integers or real numbers are read");
  return out;
}

std::shared_ptr<cl::Manifold> manifold_of(const cl::Node& n, const std::string& relation = "manifold") {
  const cl::Related r = n.relation(relation);
  const auto* m = std::get_if<std::shared_ptr<cl::Manifold>>(&r);
  if (!m || !*m) throw Error(code::invalid_argument, "'" + n.name() + "' names no " + relation);
  return *m;
}

// a selection as compute's value: cells (indices, sorted, each once) or spans on a line (listed spans)
sel::Selection value_of(const cl::Selection& s) {
  const std::string type = s.row().value("type", std::string());
  sel::Selection v;
  if (type == "indices") {
    v.type = sel::Type::indices;
    for (const auto c : typed<std::int64_t>(*s.array("values"))) v.indices.push_back(static_cast<std::int32_t>(c));
    std::sort(v.indices.begin(), v.indices.end());
    v.indices.erase(std::unique(v.indices.begin(), v.indices.end()), v.indices.end());
    return v;
  }
  if (type == "spans") {
    const auto src = s.array("values");
    const auto k = src->shape()[0], w = src->shape()[1];
    const auto x = typed<double>(*src);
    v.type = sel::Type::set;
    const Json unit = manifold_of(s)->property("unit");
    v.unit = unit.is_string() ? unit.get<std::string>() : std::string();
    for (std::int64_t i = 0; i < k; ++i) {
      sel::Selection m;
      m.type = sel::Type::span;
      m.unit = v.unit;
      m.extents.push_back(sel::Extent{0, x[static_cast<std::size_t>(i * w)], x[static_cast<std::size_t>(i * w + 1)]});
      v.members.push_back(std::move(m));
    }
    return v;
  }
  throw Error(code::invalid_argument, "'" + s.name() + "' is a " + type + " selection: the algebra takes cells (indices) or spans on a line; pick a labelling's members as cells first");
}

std::shared_ptr<cl::Selection> made_of(const sel::Selection& v, const std::shared_ptr<cl::Manifold>& on, int rank, const std::string& name) {
  if (v.type == sel::Type::indices) {
    std::vector<std::int64_t> cells(v.indices.begin(), v.indices.end());
    const auto n = static_cast<std::int64_t>(cells.size());
    return cl::Selection::cells(on, cl::memory_source(std::move(cells), {n}), rank, name);
  }
  std::vector<double> spans;
  auto add = [&](const sel::Selection& m) {
    if (m.type != sel::Type::span || m.extents.size() != 1) throw Error(code::invalid_argument, "the algebra gave a selection that is not spans on a line");
    spans.push_back(m.extents[0].start);
    spans.push_back(m.extents[0].stop);
  };
  if (v.type == sel::Type::span) add(v);
  else for (const auto& m : v.members) add(m);
  const auto k = static_cast<std::int64_t>(spans.size() / 2);
  return cl::Selection::spans(on, cl::memory_source(std::move(spans), {k, 2}), {}, name);
}

std::shared_ptr<cl::Selection> combine(const std::shared_ptr<cl::Selection>& a, const std::shared_ptr<cl::Selection>& b, const char* how, const char* sign, const std::string& name) {
  if (!a || !b) throw Error(code::invalid_argument, std::string(how) + ": two selections");
  const auto on = manifold_of(*a);
  if (manifold_of(*b)->id() != on->id()) throw Error(code::invalid_argument, "'" + a->name() + "' and '" + b->name() + "' lie on different manifolds");
  const std::string ra = a->row().value("cell", std::string("0")), rb = b->row().value("cell", std::string("0"));
  if (ra != rb) throw Error(code::invalid_argument, "'" + a->name() + "' and '" + b->name() + "' select cells of different ranks");
  const sel::Selection va = value_of(*a), vb = value_of(*b);
  sel::Selection v;
  const std::string h = how;
  try {
    if (h == "union") v = sel::union_of(va, vb);
    else if (h == "intersection") v = sel::intersection_of(va, vb);
    else if (h == "difference") v = sel::difference_of(va, vb);
    else v = sel::union_of(sel::difference_of(va, vb), sel::difference_of(vb, va));
  } catch (const std::invalid_argument& e) {
    throw Error(code::invalid_argument, e.what());
  }
  return made_of(v, on, std::stoi(ra), name.empty() ? a->name() + " " + sign + " " + b->name() : name);
}

nxr::operators::Space space_of(const cl::Operator& op, const std::string& which, std::int64_t size) {
  nxr::operators::Space s;
  s.manifold = manifold_of(op, which + "_manifold")->name();
  s.cells = op.row().value(which + "_cell", std::string("0"));
  s.value = op.row().value(which + "_value_type", std::string("scalar")) == "complex" ? nxr::operators::ValueType::complex : nxr::operators::ValueType::real;
  s.size = size;
  return s;
}

nxr::operators::LinearOperator mode_form(const cl::Operator& op, const cl::Eigenmodes& modes) {
  const Json params = op.row().value("params", Json::object());
  const std::string kinds = params.value("kinds", std::string("exact_and_constant")), norm = params.value("normalisation", std::string("unit_mass"));
  const auto holder = modes.eigenvectors()->holder();
  nxr::pipelines::HodgePackageData package;
  {
    nxr::io::task::Lease lease = nxr::io::task::open_reader(holder->dataset_instance()->folder().string(), holder->name());
    nxr::io::SubjectWriter sub = nxr::io::SubjectWriter::open(*lease, holder->name());
    package = nxr::pipelines::hodge_package_data(sub, modes.eigenvectors()->name(), std::nullopt);
  }
  const auto& b = package.basis;
  const nxr::spectral::ModeKinds k = kinds == "exact" ? nxr::spectral::ModeKinds::exact : kinds == "coexact" ? nxr::spectral::ModeKinds::coexact
                                     : kinds == "all" ? nxr::spectral::ModeKinds::all : nxr::spectral::ModeKinds::exact_and_constant;
  const nxr::spectral::ModeNormalisation n = norm == "as_stored" ? nxr::spectral::ModeNormalisation::as_stored : nxr::spectral::ModeNormalisation::unit_mass;
  auto analysis = std::make_shared<const nxr::spectral::ModeAnalysis>(nxr::spectral::modeAnalysis(b.P.transpose(), b.mass, b.kind, k, n));
  const bool synthesis = op.row().value("kind", std::string()) == "mode_synthesis";
  const std::string surface = manifold_of(op, synthesis ? "to_manifold" : "from_manifold")->name(), line = modes.line()->name();
  nxr::operators::Space s;
  s.manifold = surface;
  s.size = b.mass.size();
  return synthesis ? nxr::spectral::modeSynthesis(analysis, s, line, n) : nxr::spectral::modeAnalysis(analysis, s, line, n);
}

}  // namespace

std::shared_ptr<cl::Selection> union_of(const std::shared_ptr<cl::Selection>& a, const std::shared_ptr<cl::Selection>& b, const std::string& name) { return combine(a, b, "union", "∪", name); }
std::shared_ptr<cl::Selection> intersection_of(const std::shared_ptr<cl::Selection>& a, const std::shared_ptr<cl::Selection>& b, const std::string& name) { return combine(a, b, "intersection", "∩", name); }
std::shared_ptr<cl::Selection> difference_of(const std::shared_ptr<cl::Selection>& a, const std::shared_ptr<cl::Selection>& b, const std::string& name) { return combine(a, b, "difference", "−", name); }
std::shared_ptr<cl::Selection> toggle(const std::shared_ptr<cl::Selection>& a, const std::shared_ptr<cl::Selection>& b, const std::string& name) { return combine(a, b, "toggle", "△", name); }

nxr::operators::LinearOperator linear(const cl::Operator& op) {
  if (const auto modes = op.modes()) return mode_form(op, *modes);
  if (op.stored()) {
    nxr::pipelines::face::ReadNodeRequest r;
    r.dataset = op.holder()->dataset_instance()->folder().string();
    r.subject = op.holder()->name();
    r.name = op.id();
    return nxr::pipelines::face::linear(r);
  }
  const std::int64_t rows = op.row().at("n_rows").get<std::int64_t>(), cols = op.row().at("n_cols").get<std::int64_t>();
  const auto from = space_of(op, "from", cols), to = space_of(op, "to", rows);
  if (op.row().value("layout", std::string()) == "dense") {
    const auto src = op.array("values");
    const auto bytes = src->read();
    const std::string dt = src->dtype();
    auto map = [&](auto zero) {
      using T = decltype(zero);
      return Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(reinterpret_cast<const T*>(bytes.data()), rows, cols);
    };
    if (dt == "complex128") return nxr::operators::dense(Eigen::MatrixXcd(map(std::complex<double>{})), from, to);
    if (dt == "complex64") return nxr::operators::dense(Eigen::MatrixXcd(map(std::complex<float>{}).template cast<std::complex<double>>()), from, to);
    if (dt == "float32") return nxr::operators::dense(Eigen::MatrixXd(map(float{}).template cast<double>()), from, to);
    return nxr::operators::dense(Eigen::MatrixXd(map(double{})), from, to);
  }
  const auto data = typed<double>(*op.array("data"));
  const auto indices = typed<std::int64_t>(*op.array("indices")), indptr = typed<std::int64_t>(*op.array("indptr"));
  std::vector<Eigen::Triplet<double>> t;
  t.reserve(data.size());
  for (std::size_t i = 0; i + 1 < indptr.size(); ++i)
    for (std::int64_t k = indptr[i]; k < indptr[i + 1]; ++k) t.emplace_back(static_cast<int>(i), static_cast<int>(indices[static_cast<std::size_t>(k)]), data[static_cast<std::size_t>(k)]);
  nxr::operators::Sparse m(rows, cols);
  m.setFromTriplets(t.begin(), t.end());
  return nxr::operators::sparse(std::move(m), from, to);
}

std::shared_ptr<cl::Field> apply(const cl::Operator& op, const cl::Field& field, const std::string& name) {
  const auto source = manifold_of(op, "from_manifold"), target = manifold_of(op, "to_manifold");
  if (manifold_of(field)->id() != source->id())
    throw Error(code::invalid_argument, "'" + field.name() + "' lies on '" + manifold_of(field)->name() + "', not on the operator's source '" + source->name() + "'");
  const nxr::operators::LinearOperator L = linear(op);
  const auto src = field.array("values");
  const auto shape = src->shape();
  const std::int64_t n = shape[0];
  std::int64_t columns = 1;
  for (std::size_t k = 1; k < shape.size(); ++k) columns *= shape[k];
  if (n != L.domain().size) throw Error(code::invalid_argument, "'" + field.name() + "' has " + std::to_string(n) + " values a column; the operator takes " + std::to_string(L.domain().size));
  const auto bytes = src->read();
  const std::string dt = src->dtype();
  nxr::operators::Block x(n, columns);
  for (std::int64_t i = 0; i < n; ++i)
    for (std::int64_t j = 0; j < columns; ++j) {
      const std::size_t at = static_cast<std::size_t>(i * columns + j);
      if (dt == "complex128") { std::complex<double> v; std::memcpy(&v, bytes.data() + at * 16, 16); x(i, j) = v; }
      else if (dt == "complex64") { std::complex<float> v; std::memcpy(&v, bytes.data() + at * 8, 8); x(i, j) = std::complex<double>(v); }
      else if (dt == "float32") { float v; std::memcpy(&v, bytes.data() + at * 4, 4); x(i, j) = v; }
      else if (dt == "float64") { double v; std::memcpy(&v, bytes.data() + at * 8, 8); x(i, j) = v; }
      else throw Error(code::invalid_argument, "'" + field.name() + "' holds " + dt + " values: an operator applies to real or complex values");
    }
  const nxr::operators::Block y = L.apply(x);
  const bool real = dt.rfind("complex", 0) != 0 && L.codomain().value == nxr::operators::ValueType::real && L.domain().value == nxr::operators::ValueType::real;
  std::vector<std::int64_t> out_shape = shape;
  out_shape[0] = y.rows();
  const std::string out_name = name.empty() ? op.name() + "(" + field.name() + ")" : name;
  if (real) {
    std::vector<double> v(static_cast<std::size_t>(y.size()));
    for (std::int64_t i = 0; i < y.rows(); ++i)
      for (std::int64_t j = 0; j < y.cols(); ++j) v[static_cast<std::size_t>(i * y.cols() + j)] = y(i, j).real();
    return cl::Field::made(target, cl::memory_source(std::move(v), out_shape), out_name, field.row().value("value_type", std::string("scalar")) == "complex" ? "scalar" : field.row().value("value_type", std::string("scalar")));
  }
  auto buffer = std::make_shared<std::vector<std::complex<double>>>(static_cast<std::size_t>(y.size()));
  for (std::int64_t i = 0; i < y.rows(); ++i)
    for (std::int64_t j = 0; j < y.cols(); ++j) (*buffer)[static_cast<std::size_t>(i * y.cols() + j)] = y(i, j);
  const void* data = buffer->data();
  return cl::Field::made(target, cl::memory_source(std::shared_ptr<const void>(buffer, data), data, "complex128", out_shape), out_name);
}

}  // namespace nxr::session
