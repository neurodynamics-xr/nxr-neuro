// nxr::session — the maths on the classes' objects (objects.h): the selection algebra, an operator's LinearOperator and its application to a field.
#include "nxr/session/objects.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstring>
#include <set>
#include <stdexcept>
#include <thread>

#include "nxr/io/errors.h"
#include "nxr/io/task/handle.h"
#include "nxr/io/writer.h"
#include "nxr/pipelines/face.h"
#include "nxr/pipelines/input.h"
#include "nxr/grids/combine.h"
#include "nxr/spectral_geometry/linear_forms.h"
#include "nxr/spectral_geometry/mode_spectrum.h"

namespace nxr::session {

namespace cl = nxr::io::classes;
namespace sel = nxr::selection;
using nxr::io::Error;
using nxr::io::Json;
namespace code = nxr::io::code;

CellKey parse_cell_key(const std::string& key) {
  CellKey k;
  std::size_t at = 0;
  while (at <= key.size()) {
    const std::size_t comma = key.find(',', at);
    k.bidegree.push_back(std::stoi(key.substr(at, comma == std::string::npos ? std::string::npos : comma - at)));
    if (comma == std::string::npos) break;
    at = comma + 1;
  }
  if (k.bidegree.size() == 1) {
    k.rank = k.bidegree.front();
    k.bidegree.clear();
  } else {
    for (const int r : k.bidegree) k.rank += r;
  }
  return k;
}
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

std::shared_ptr<cl::Selection> made_of(const sel::Selection& v, const std::shared_ptr<cl::Manifold>& on, const CellKey& key, const std::string& name) {
  if (v.type == sel::Type::indices) {
    std::vector<std::int64_t> cells(v.indices.begin(), v.indices.end());
    const auto n = static_cast<std::int64_t>(cells.size());
    return cl::Selection::cells(on, cl::memory_source(std::move(cells), {n}), key.bidegree.empty() ? key.rank : 0, name, "", key.bidegree);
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
  return made_of(v, on, parse_cell_key(ra), name.empty() ? a->name() + " " + sign + " " + b->name() : name);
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
  // the basis: read once for these modes (the analysis and the synthesis share it); the exact and constant forms read no coexact stream function
  const bool coexact = kinds == "coexact" || kinds == "all";
  const auto basis = std::static_pointer_cast<const nxr::pipelines::HodgePackageData>(modes.kept(coexact ? "basis all" : "basis exact", [&]() -> std::shared_ptr<const void> {
  auto package = std::make_shared<nxr::pipelines::HodgePackageData>();
  {
    nxr::io::task::Lease lease = nxr::io::task::open_reader(holder->dataset_instance()->folder().string(), holder->name());
    nxr::io::SubjectWriter sub = nxr::io::SubjectWriter::open(*lease, holder->name());
    *package = nxr::pipelines::hodge_package_data(sub, modes.eigenvectors()->name(), std::nullopt, coexact);
  }
  return package;
  }));
  const auto& b = basis->basis;
  const nxr::spectral::ModeKinds k = kinds == "exact" ? nxr::spectral::ModeKinds::exact : kinds == "coexact" ? nxr::spectral::ModeKinds::coexact
                                     : kinds == "all" ? nxr::spectral::ModeKinds::all : nxr::spectral::ModeKinds::exact_and_constant;
  const nxr::spectral::ModeNormalisation n = norm == "as_stored" ? nxr::spectral::ModeNormalisation::as_stored : nxr::spectral::ModeNormalisation::unit_mass;
  auto analysis = std::make_shared<const nxr::spectral::ModeAnalysis>(nxr::spectral::modeAnalysis(b.P.transpose(), b.mass, b.kind, k, n));
  const bool synthesis = op.row().value("kind", std::string()) == "mode_synthesis";
  const std::string surface = manifold_of(op, synthesis ? "to_manifold" : "from_manifold")->name(), line = modes.line()->name();
  nxr::operators::Space s;
  s.manifold = surface;
  s.size = b.mass.size();
  // which modes the coefficients are: the kinds labelling's members of the kind asked, the constant first for a surface field's coordinates (all: every mode, no within)
  const std::string labelling = modes.kinds()->name();
  const std::optional<std::string> within = kinds == "all" ? std::nullopt
                                          : std::optional<std::string>(kinds == "exact_and_constant" ? "constant + " + labelling + " exact" : labelling + " " + kinds);
  return synthesis ? nxr::spectral::modeSynthesis(analysis, s, line, n, within) : nxr::spectral::modeAnalysis(analysis, s, line, n, within);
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

// ── the operator applied to a time-resolved field, chunk by chunk ──
namespace {

// an attribute as text (the class's property: a stored row's column or a made object's own; numbers as their digits), `otherwise` when absent
std::string attr(const cl::Instance& o, const std::string& name, const std::string& otherwise) {
  const Json v = o.property(name);
  return v.is_null() ? otherwise : v.is_string() ? v.get<std::string>() : v.dump();
}

std::string id_named(const cl::Instance& o) { return "'" + o.name() + "' (" + o.id() + ")"; }

std::vector<float> floats_of(const std::vector<std::uint8_t>& bytes, const std::string& dt, const std::string& what) {
  std::vector<float> out;
  if (dt == "float32") {
    out.resize(bytes.size() / 4);
    std::memcpy(out.data(), bytes.data(), out.size() * 4);
  } else if (dt == "float64") {
    out.resize(bytes.size() / 8);
    for (std::size_t k = 0; k < out.size(); ++k) { double v; std::memcpy(&v, bytes.data() + k * 8, 8); out[k] = static_cast<float>(v); }
  } else {
    throw Error(code::invalid_argument, what + " holds " + dt + " values: real values (float32, float64) are applied");
  }
  return out;
}

}  // namespace

ApplyOverTime::ApplyOverTime(std::shared_ptr<cl::Operator> op, std::shared_ptr<cl::Field> field, std::shared_ptr<cl::Selection> channels, std::int64_t samples_a_chunk,
                             std::int64_t budget_bytes)
    : op_(std::move(op)), field_(std::move(field)) {
  if (!op_ || !field_ || !channels) throw Error(code::invalid_argument, "an operator applied over time takes an operator, a field and a selection of its channels");
  // ── the plan, from attributes only ──
  const auto time = field_->time_line(), on = field_->channels();
  if (!time || !on) throw Error(code::invalid_argument, "'" + field_->name() + "' is not time-resolved: no time line among its manifold's factors");
  const auto source = manifold_of(*op_, "from_manifold");
  target_ = manifold_of(*op_, "to_manifold");
  if (source->id() != on->id())
    throw Error(code::invalid_argument, "'" + op_->name() + "' maps from " + id_named(*source) + "; '" + field_->name() + "' lies on " + id_named(*on) + " x its time line '" +
                                            time->name() + "': the operator does not apply to this field");
  if (manifold_of(*channels)->id() != on->id())
    throw Error(code::invalid_argument, "the selection '" + channels->name() + "' lies on " + id_named(*manifold_of(*channels)) + ", not on the field's channels " + id_named(*on));
  if (attr(*channels, "type", std::string()) != "indices")
    throw Error(code::invalid_argument, "the selection '" + channels->name() + "' is a " + attr(*channels, "type", std::string()) + " selection: the channels are picked as cells (indices)");
  for (const auto& [what, cell] : {std::pair<std::string, std::string>{"'" + field_->name() + "'", attr(*field_, "cell", std::string("0"))},
                                   {"the selection '" + channels->name() + "'", attr(*channels, "cell", std::string("0"))},
                                   {"'" + op_->name() + "' (from)", attr(*op_, "from_cell", std::string("0"))},
                                   {"'" + op_->name() + "' (to)", attr(*op_, "to_cell", std::string("0"))}})
    if (cell != "0") throw Error(code::invalid_argument, what + " is on cells " + cell + ": a recording's channels and the operator's ends are vertices (cells 0)");
  if (attr(*field_, "value_type", std::string("scalar")) != "scalar")
    throw Error(code::invalid_argument, "'" + field_->name() + "' holds " + attr(*field_, "value_type", std::string()) + " values: the operator applies to real (scalar) samples");
  if (attr(*op_, "from_value_type", std::string("scalar")) != "scalar")
    throw Error(code::invalid_argument, "'" + op_->name() + "' reads " + attr(*op_, "from_value_type", std::string()) + " values; the field's are scalar");
  value_type_ = attr(*op_, "to_value_type", std::string("scalar"));
  if (value_type_ != "scalar" && value_type_ != "vector3")
    throw Error(code::invalid_argument, "'" + op_->name() + "' gives " + value_type_ + " values: scalar or vector3 here");
  components_ = value_type_ == "vector3" ? 3 : 1;
  if (samples_a_chunk < 1 || (samples_a_chunk & (samples_a_chunk - 1)) != 0)
    throw Error(code::invalid_argument, "a chunk is 2^n samples of the time line's grid, not " + std::to_string(samples_a_chunk));
  samples_a_chunk_ = samples_a_chunk;
  rate_ = field_->property("rate").get<double>();
  samples_ = field_->property("n_samples").get<std::int64_t>();
  const Json origin = time->property("origin");
  origin_ = origin.is_number() ? origin.get<double>() : 0.0;
  chunks_ = (samples_ + samples_a_chunk_ - 1) / samples_a_chunk_;
  const std::int64_t n_rows = op_->property("n_rows").get<std::int64_t>(), n_cols = op_->property("n_cols").get<std::int64_t>();
  const std::int64_t n_targets = target_->property("n_vertices").get<std::int64_t>();
  if (n_rows != components_ * n_targets)
    throw Error(code::invalid_argument, "'" + op_->name() + "' has " + std::to_string(n_rows) + " rows: " + std::to_string(components_) + " a vertex of '" + target_->name() + "' (" +
                                            std::to_string(n_targets) + ") gives " + std::to_string(components_ * n_targets));
  const Json producer = op_->property("producer");
  unit_ = producer.is_object() && producer.contains("units") && producer["units"].is_string() ? producer["units"].get<std::string>() : std::string();

  // ── the operator's own channels and the selection's: values (the cells), the same channels ──
  std::vector<std::int64_t> own;
  const cl::Related fr = op_->relation("from_selection");
  const auto* fs = std::get_if<std::shared_ptr<cl::Selection>>(&fr);
  if (fs && *fs) own = typed<std::int64_t>(*(*fs)->array("values"));
  else for (std::int64_t j = 0; j < n_cols; ++j) own.push_back(j);
  if (static_cast<std::int64_t>(own.size()) != n_cols)
    throw Error(code::invalid_argument, "'" + op_->name() + "' has " + std::to_string(n_cols) + " columns and names " + std::to_string(own.size()) + " channels");
  rows_ = typed<std::int64_t>(*channels->array("values"));
  const Json names = on->property("names");
  auto channel = [&](std::int64_t c) { return names.is_array() && c >= 0 && c < static_cast<std::int64_t>(names.size()) ? names[static_cast<std::size_t>(c)].get<std::string>() : "channel " + std::to_string(c); };
  const std::set<std::int64_t> own_set(own.begin(), own.end()), picked(rows_.begin(), rows_.end());
  for (const auto c : own)
    if (!picked.count(c)) throw Error(code::invalid_argument, "the selection '" + channels->name() + "' lacks " + channel(c) + ", a channel '" + op_->name() + "' reads");
  for (const auto c : rows_)
    if (!own_set.count(c)) throw Error(code::invalid_argument, "the selection '" + channels->name() + "' holds " + channel(c) + ", a channel '" + op_->name() + "' does not read");
  if (picked.size() != rows_.size()) throw Error(code::invalid_argument, "the selection '" + channels->name() + "' names a channel twice");
  bool labels_checked = false;
  if (producer.is_object() && producer.contains("ch_names") && producer["ch_names"].is_array() && names.is_array()) {   // the operator's channels by label, as the manifold names them
    const Json& labels = producer["ch_names"];
    if (labels.size() != own.size()) throw Error(code::invalid_argument, "'" + op_->name() + "' names " + std::to_string(labels.size()) + " channels by label and reads " + std::to_string(own.size()));
    for (std::size_t j = 0; j < own.size(); ++j)
      if (labels[j] != channel(own[j]))
        throw Error(code::invalid_argument, "'" + op_->name() + "' column " + std::to_string(j) + " is " + labels[j].dump() + " by its label, the channels manifold's " + channel(own[j]));
    labels_checked = true;
  }

  // ── composed ONCE: the operator after the selection's matching (second ∘ first, the first a selection of the operator's columns): the composition of a
  //    selection is the selection of the second's columns, so it is formed by taking them (no product, no node registry) ──
  const std::int64_t S = static_cast<std::int64_t>(rows_.size());
  std::map<std::int64_t, std::int64_t> column_of;
  for (std::int64_t j = 0; j < n_cols; ++j) column_of[own[static_cast<std::size_t>(j)]] = j;
  {
    const auto values = op_->array("values");
    const auto f = floats_of(values->read(), values->dtype(), "'" + op_->name() + "'");
    const Eigen::Map<const Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> second(f.data(), n_rows, n_cols);
    composed_t_.resize(S, n_rows);   // the composed operator [n_rows x S], held transposed, in double as the composition was
    for (std::int64_t i = 0; i < S; ++i) composed_t_.row(i) = second.col(column_of.at(rows_[static_cast<std::size_t>(i)])).transpose().cast<double>();
  }
  const Json composition = Json{
      {"description", "the composition " + op_->name() + " ∘ " + channels->name() + ": [" + std::to_string(n_rows) + " x " + std::to_string(S) + "], the operator's columns of the selected channels"},
      {"precision", "float64"}, {"from_value_type", "scalar"}, {"to_value_type", value_type_},
      {"params", Json{{"factors", Json::array({Json{{"applied", 0}, {"name", channels->name()}, {"id", channels->id()}, {"rows", "all"}},
                                               Json{{"applied", 1}, {"name", op_->name()}, {"id", op_->id()}}})},
                      {"meeting", "the selection's channels are the operator's source elements, matched by the channels manifold's ids"},
                      {"sizes", Json{{"first", Json::array({n_cols, S})}, {"second", Json::array({n_rows, n_cols})}, {"composed", Json::array({n_rows, S})}, {"multiplications", 0},
                                     {"order", "the second's columns taken at the selection (a selection composes by taking columns)"}}}}}};

  // ── the memory plan: every array alive for one chunk ──
  const std::int64_t first_row = *std::min_element(rows_.begin(), rows_.end()), read_rows = *std::max_element(rows_.begin(), rows_.end()) - first_row + 1;
  const std::int64_t bytes_a_chunk = samples_a_chunk_ * (4 * read_rows + 8 * S + 8 * n_rows + 4 * n_rows + 4 * n_targets);
  if (bytes_a_chunk > budget_bytes)
    throw Error(code::invalid_argument, "one chunk of " + std::to_string(samples_a_chunk_) + " samples needs " + std::to_string(bytes_a_chunk) + " bytes, over the budget of " +
                                            std::to_string(budget_bytes) + ": a smaller chunk (2^n samples) or a larger budget");
  batch_ = std::max<std::int64_t>(1, std::min(chunks_, budget_bytes / bytes_a_chunk));

  const std::string time_text = time->name();
  const std::string out_on = target_->name() + " x " + time_text + " (a chunk of " + std::to_string(samples_a_chunk_) + " samples)";
  plan_ = Json{
      {"nodes",
       Json::array({
           Json{{"node", "recording"}, {"class", "field"}, {"id", field_->id()}, {"name", field_->name()}, {"on", on->name() + " x " + time_text}, {"value_type", "scalar"},
                {"rate", rate_}, {"samples", samples_}, {"channels", on->property("n_vertices")}},
           Json{{"node", "channels"}, {"class", "selection"}, {"id", channels->id()}, {"name", channels->name()}, {"on", on->name()}, {"members", S},
                {"labels_checked", labels_checked}},
           Json{{"node", "restrict to the channels"}, {"operation", "restrict"}, {"in", Json::array({"recording", "channels"})},
                {"makes", Json{{"class", "field"}, {"on", channels->name() + " x " + time_text}, {"value_type", "scalar"}, {"rows", S}}}},
           Json{{"node", "chunks"}, {"class", "selection"}, {"on", time_text}, {"grid", "2^n samples"}, {"samples_a_chunk", samples_a_chunk_}, {"chunks", chunks_},
                {"seconds_a_chunk", samples_a_chunk_ / rate_}},
           Json{{"node", "restrict to a chunk"}, {"operation", "restrict"}, {"in", Json::array({"restrict to the channels", "chunks"})},
                {"makes", Json{{"class", "field"}, {"on", channels->name() + " x a chunk of " + time_text}, {"value_type", "scalar"}}}},
           Json{{"node", "kernel"}, {"class", "operator"}, {"id", op_->id()}, {"name", op_->name()}, {"kind", op_->property("kind")}, {"from", source->name()},
                {"to", target_->name()}, {"from_value_type", "scalar"}, {"to_value_type", value_type_}, {"channels", n_cols}, {"rows", n_rows}},
           Json{{"node", "compose"}, {"operation", "operators.compose"}, {"in", Json::array({"channels", "kernel"})}, {"once", true}, {"record", composition}},
           Json{{"node", "apply"}, {"operation", "apply"}, {"in", Json::array({"restrict to a chunk", "compose"})},
                {"makes", Json{{"class", "field"}, {"on", out_on}, {"value_type", value_type_}, {"unit", unit_}, {"values", Json::array({n_targets * samples_a_chunk_, components_})}}},
                {"multiplications_a_chunk", static_cast<double>(samples_a_chunk_) * static_cast<double>(S) * static_cast<double>(n_rows)}},
           Json{{"node", "norm"}, {"operation", "norm"}, {"in", Json::array({"apply"})},
                {"makes", Json{{"class", "field"}, {"on", out_on}, {"value_type", "scalar"}, {"unit", unit_}, {"values", Json::array({n_targets * samples_a_chunk_})}}}},
       })},
      {"memory", Json{{"bytes_a_chunk", bytes_a_chunk}, {"budget_bytes", budget_bytes}, {"chunks_a_batch", batch_}, {"batches", (chunks_ + batch_ - 1) / batch_},
                      {"held", Json{{"composed_operator_bytes", 8 * S * n_rows}}}}},
  };
}

std::int64_t ApplyOverTime::chunk_at(std::int64_t sample) const {
  if (sample < 0 || sample >= samples_) throw Error(code::invalid_argument, "sample " + std::to_string(sample) + " is outside 0.." + std::to_string(samples_ - 1));
  return sample / samples_a_chunk_;
}

std::vector<ApplyOverTime::Chunk> ApplyOverTime::batch(std::int64_t first, std::int64_t count) const {
  if (first < 0 || count < 1 || count > batch_ || first + count > chunks_)
    throw Error(code::invalid_argument, "chunks [" + std::to_string(first) + ", " + std::to_string(first + count) + "): a batch is 1.." + std::to_string(batch_) + " of the " +
                                            std::to_string(chunks_) + " chunks");
  const std::int64_t t0 = first * samples_a_chunk_, t1 = std::min(samples_, (first + count) * samples_a_chunk_), T = t1 - t0, S = static_cast<std::int64_t>(rows_.size());
  // ONE read: the selected rows' span over the batch's samples
  const std::int64_t r0 = *std::min_element(rows_.begin(), rows_.end()), r1 = *std::max_element(rows_.begin(), rows_.end()) + 1;
  const auto values = field_->array("values");
  Eigen::MatrixXd X(T, S);   // [samples x selected], the selection's order
  if (values->shape().size() == 2) {   // stored: [channels x samples]
    const auto samples = floats_of(values->read({r0, t0}, {r1, t1}), values->dtype(), "'" + field_->name() + "'");
    for (std::int64_t i = 0; i < S; ++i) {
      const float* row = samples.data() + (rows_[static_cast<std::size_t>(i)] - r0) * T;
      for (std::int64_t t = 0; t < T; ++t) X(t, i) = row[t];
    }
  } else {                             // made: one value a point of channels x time, the channels fastest
    const std::int64_t C = field_->channels()->property("n_vertices").get<std::int64_t>();
    const auto samples = floats_of(values->read({t0 * C}, {t1 * C}), values->dtype(), "'" + field_->name() + "'");
    for (std::int64_t t = 0; t < T; ++t)
      for (std::int64_t i = 0; i < S; ++i) X(t, i) = samples[static_cast<std::size_t>(t * C + rows_[static_cast<std::size_t>(i)])];
  }
  // ONE product, [samples x selected] · [selected x target rows], in double; the target rows split between the threads (the result does not depend on it)
  const std::int64_t R = composed_t_.cols();
  Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> Y(T, R);
  const std::int64_t parts = std::max<std::int64_t>(1, std::min<std::int64_t>(std::thread::hardware_concurrency(), R / components_));
  std::vector<std::thread> threads;
  for (std::int64_t p = 0; p < parts; ++p) {
    const std::int64_t c0 = R / components_ * p / parts * components_, c1 = R / components_ * (p + 1) / parts * components_;
    threads.emplace_back([&, c0, c1] { Y.middleCols(c0, c1 - c0).noalias() = X * composed_t_.middleCols(c0, c1 - c0); });
  }
  for (auto& t : threads) t.join();
  // each chunk's made fields: the output [points x components] (the target fastest) and its norm [points], on the target x the chunk's line
  const std::int64_t V = R / components_;
  std::vector<Chunk> out;
  for (std::int64_t k = 0; k < count; ++k) {
    Chunk c;
    c.index = first + k;
    c.first_sample = c.index * samples_a_chunk_;
    c.samples = std::min(samples_a_chunk_, samples_ - c.first_sample);
    const std::int64_t at = c.first_sample - t0;
    std::vector<float> y(static_cast<std::size_t>(c.samples * R)), norm(static_cast<std::size_t>(c.samples * V));
    for (std::int64_t t = 0; t < c.samples; ++t) {
      const double* r = Y.row(at + t).data();
      float* o = y.data() + t * R;
      for (std::int64_t j = 0; j < R; ++j) o[j] = static_cast<float>(r[j]);
      for (std::int64_t v = 0; v < V; ++v) {
        double s = 0;
        for (std::int64_t q = 0; q < components_; ++q) s += r[v * components_ + q] * r[v * components_ + q];
        norm[static_cast<std::size_t>(t * V + v)] = static_cast<float>(std::sqrt(s));
      }
    }
    const auto line = cl::Manifold::line(c.samples, 1.0 / rate_, "s", origin_ + static_cast<double>(c.first_sample) / rate_, field_->time_line()->name() + " chunk " + std::to_string(c.index));
    const auto on = cl::product({target_, line});
    const std::string name = op_->name() + "(" + field_->name() + ") chunk " + std::to_string(c.index);
    const std::vector<std::int64_t> shape = components_ == 1 ? std::vector<std::int64_t>{V * c.samples} : std::vector<std::int64_t>{V * c.samples, components_};
    c.output = cl::Field::made(on, cl::memory_source(std::move(y), shape), name, value_type_, unit_);
    c.norm = cl::Field::made(on, cl::memory_source(std::move(norm), {V * c.samples}), "|" + name + "|", "scalar", unit_);
    out.push_back(std::move(c));
  }
  return out;
}

void ApplyOverTime::walk(std::int64_t first, std::int64_t stop, const std::function<void(const Chunk&)>& each) const {
  if (first < 0 || stop > chunks_ || first > stop) throw Error(code::invalid_argument, "chunks [" + std::to_string(first) + ", " + std::to_string(stop) + ") of 0.." + std::to_string(chunks_));
  for (std::int64_t b = first; b < stop; b += batch_)   // the loop over batches: the only serialisation
    for (const auto& c : batch(b, std::min(batch_, stop - b))) each(c);
}

}  // namespace nxr::session
