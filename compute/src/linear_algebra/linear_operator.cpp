// nxr::operators::LinearOperator: the operator type, its forms, its combinators, its fusion and its checks (nxr/linear_algebra/linear_operator.h).
#include "nxr/linear_algebra/linear_operator.h"

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>
#include <utility>

#include "nxr/exterior_calculus/factorization.h"

namespace nxr::operators {

namespace {

using cd = std::complex<double>;

Block mulReal(const Eigen::MatrixXd& A, const Block& X) {
  Block out(A.rows(), X.cols());
  out.real() = A * X.real();
  out.imag() = A * X.imag();
  return out;
}
Block mulRealTransposed(const Eigen::MatrixXd& A, const Block& X) {
  Block out(A.cols(), X.cols());
  out.real() = A.transpose() * X.real();
  out.imag() = A.transpose() * X.imag();
  return out;
}
Block mulSparseTransposed(const Sparse& A, const Block& X) {
  Block out(A.cols(), X.cols());
  out.real() = A.transpose() * X.real();
  out.imag() = A.transpose() * X.imag();
  return out;
}
Block mulSparse(const Sparse& A, const Block& X) {
  Block out(A.rows(), X.cols());
  out.real() = A * X.real();
  out.imag() = A * X.imag();
  return out;
}
Block scaleRows(const Eigen::VectorXcd& d, const Block& X) { return d.asDiagonal() * X; }

void need(bool ok, const std::string& what) {
  if (!ok) throw std::invalid_argument("LinearOperator: " + what);
}
std::string sizeText(std::int64_t m, std::int64_t n) { return "[" + std::to_string(m) + " x " + std::to_string(n) + "]"; }

// two metrics are one when they are the same object or hold the same values (stacked and product metrics are made afresh by each combinator)
bool metricsEqual(const MetricRef& a, const MetricRef& b) {
  if (a == b) return true;
  if (!a || !b || a->kind != b->kind || a->sizes != b->sizes) return false;
  switch (a->kind) {
    case Metric::Kind::diagonal: return a->values == b->values;
    case Metric::Kind::sparse: return a->mass.rows() == b->mass.rows() && Sparse(a->mass - b->mass).squaredNorm() == 0.0;
    default:
      for (std::size_t i = 0; i < a->parts.size(); ++i)
        if (!metricsEqual(a->parts[i], b->parts[i])) return false;
      return true;
  }
}

// The Kronecker product applied to a block whose FIRST factor varies fastest: column c of X is X_c [n1 x n2] column-major, Y_c = F(X_c) Sᵀ, where F and S apply the
// two factors to blocks (S applied to X_cᵀ, then transposed back). A reshuffle of memory between two batched applications; nothing formed.
template <class First, class Second>
Block kroneckerApply(const First& applyFirst, const Second& applySecond, const Block& X, std::int64_t n1, std::int64_t n2, std::int64_t m1, std::int64_t m2) {
  const std::int64_t C = X.cols();
  const Block Y1 = applyFirst(Eigen::Map<const Block>(X.data(), n1, n2 * C));   // [m1 x n2 C]
  Block T(n2, m1 * C);
  for (std::int64_t c = 0; c < C; ++c)
    T.middleCols(c * m1, m1) = Y1.middleCols(c * n2, n2).transpose();
  const Block U = applySecond(T);                                              // [m2 x m1 C]
  Block out(m1 * m2, C);
  for (std::int64_t c = 0; c < C; ++c)
    Eigen::Map<Block>(out.col(c).data(), m1, m2) = U.middleCols(c * m1, m1).transpose();
  return out;
}

double frobenius(const Block& x) { return x.norm(); }

}  // namespace

// ── metrics ──────────────────────────────────────────────────────────────────────────────────────────────────────────────

MetricRef Metric::diagonal(Eigen::VectorXd values) {
  need((values.array() > 0).all(), "a diagonal metric is positive");
  auto m = std::make_shared<Metric>();
  m->kind = Kind::diagonal;
  m->values = std::move(values);
  return m;
}
MetricRef Metric::sparse(Sparse mass) {
  need(mass.rows() == mass.cols(), "a sparse metric is square");
  auto m = std::make_shared<Metric>();
  m->kind = Kind::sparse;
  m->mass = std::move(mass);
  m->mass.makeCompressed();
  auto f = std::make_shared<Eigen::SimplicialLDLT<Sparse>>(m->mass);
  need(f->info() == Eigen::Success, "a sparse metric is symmetric positive definite (its factorisation failed)");
  m->factor = f;
  return m;
}
MetricRef Metric::blockDiagonal(std::vector<MetricRef> parts, std::vector<std::int64_t> sizes) {
  if (std::all_of(parts.begin(), parts.end(), [](const MetricRef& p) { return !p; })) return nullptr;
  auto m = std::make_shared<Metric>();
  m->kind = Kind::block_diagonal;
  m->parts = std::move(parts);
  m->sizes = std::move(sizes);
  return m;
}
MetricRef Metric::kronecker(MetricRef first, std::int64_t firstSize, MetricRef second, std::int64_t secondSize) {
  if (!first && !second) return nullptr;
  auto m = std::make_shared<Metric>();
  m->kind = Kind::kronecker;
  m->parts = {std::move(first), std::move(second)};
  m->sizes = {firstSize, secondSize};
  return m;
}

namespace {
Block metricDo(const MetricRef& m, const Block& x, bool solve) {
  if (!m) return x;
  switch (m->kind) {
    case Metric::Kind::diagonal: {
      const Eigen::VectorXcd d = (solve ? m->values.cwiseInverse() : m->values).cast<cd>();
      return scaleRows(d, x);
    }
    case Metric::Kind::sparse: {
      if (!solve) return mulSparse(m->mass, x);
      Block out(x.rows(), x.cols());
      out.real() = m->factor->solve(Eigen::MatrixXd(x.real()));
      out.imag() = m->factor->solve(Eigen::MatrixXd(x.imag()));
      return out;
    }
    case Metric::Kind::block_diagonal: {
      Block out(x.rows(), x.cols());
      std::int64_t at = 0;
      for (std::size_t i = 0; i < m->parts.size(); ++i) {
        out.middleRows(at, m->sizes[i]) = metricDo(m->parts[i], x.middleRows(at, m->sizes[i]), solve);
        at += m->sizes[i];
      }
      return out;
    }
    case Metric::Kind::kronecker: {
      const std::int64_t n1 = m->sizes[0], n2 = m->sizes[1];
      return kroneckerApply([&](const Block& b) { return metricDo(m->parts[0], b, solve); }, [&](const Block& b) { return metricDo(m->parts[1], b, solve); }, x, n1, n2, n1,
                            n2);
    }
  }
  return x;
}
MetricRef restrictMetric(const MetricRef& m, const std::vector<std::int64_t>& members) {
  if (!m) return nullptr;
  if (m->kind == Metric::Kind::diagonal) {
    Eigen::VectorXd v(static_cast<Eigen::Index>(members.size()));
    for (std::size_t i = 0; i < members.size(); ++i) v(static_cast<Eigen::Index>(i)) = m->values(members[i]);
    return Metric::diagonal(std::move(v));
  }
  if (m->kind == Metric::Kind::sparse) {
    Eigen::VectorXi where = Eigen::VectorXi::Constant(m->mass.rows(), -1);
    for (std::size_t i = 0; i < members.size(); ++i) where(members[i]) = static_cast<int>(i);
    std::vector<Eigen::Triplet<double>> t;
    for (int k = 0; k < m->mass.outerSize(); ++k)
      for (Sparse::InnerIterator it(m->mass, k); it; ++it)
        if (where(it.row()) >= 0 && where(it.col()) >= 0) t.emplace_back(where(it.row()), where(it.col()), it.value());
    Sparse sub(static_cast<Eigen::Index>(members.size()), static_cast<Eigen::Index>(members.size()));
    sub.setFromTriplets(t.begin(), t.end());
    return Metric::sparse(std::move(sub));
  }
  throw std::invalid_argument("LinearOperator: a selection of a stacked or product space is not restricted (restrict a factor)");
}
}  // namespace

Block metricApply(const MetricRef& metric, const Block& x) { return metricDo(metric, x, false); }
Block metricSolve(const MetricRef& metric, const Block& x) { return metricDo(metric, x, true); }

// ── spaces, names ────────────────────────────────────────────────────────────────────────────────────────────────────────

bool Space::sameAs(const Space& o) const {
  return manifold == o.manifold && cells == o.cells && value == o.value && within == o.within && size == o.size && metricsEqual(metric, o.metric);
}
std::string Space::describe() const {
  return manifold + "[" + cells + "]" + (within ? " within " + *within : std::string()) + " (" + std::to_string(size) + (value == ValueType::complex ? ", complex" : ", real") +
         (metric ? ", with a metric" : "") + ")";
}

std::vector<std::string> structureNames(Structures s) {
  static const std::pair<Structure, const char*> names[] = {
      {Structure::square, "square"}, {Structure::self_adjoint, "self_adjoint"}, {Structure::positive_definite, "positive_definite"}, {Structure::diagonal, "diagonal"},
      {Structure::sparse, "sparse"}, {Structure::dense, "dense"}, {Structure::low_rank, "low_rank"}, {Structure::block_diagonal, "block_diagonal"},
      {Structure::kronecker, "kronecker"}, {Structure::factored, "factored"}, {Structure::orthogonal, "orthogonal"}, {Structure::tight_frame, "tight_frame"},
      {Structure::projector, "projector"}, {Structure::algorithm, "algorithm"}, {Structure::polynomial, "polynomial"}, {Structure::real_linear_only, "real_linear_only"},
      {Structure::identity, "identity"}};
  std::vector<std::string> out;
  for (const auto& [tag, name] : names)
    if (s & static_cast<Structures>(tag)) out.emplace_back(name);
  return out;
}
const char* inverseKindName(InverseKind k) {
  switch (k) {
    case InverseKind::exact: return "exact";
    case InverseKind::left: return "left";
    case InverseKind::right: return "right";
    case InverseKind::regularised: return "regularised";
  }
  return "exact";
}

std::optional<LinearOperator> Form::fuseAfter(const LinearOperator&, const LinearOperator&, std::vector<std::string>*) const { return std::nullopt; }
std::optional<LinearOperator> Form::withChildren(const LinearOperator&, const std::vector<LinearOperator>&) const { return std::nullopt; }
FormParts Form::parts() const {
  FormParts p;
  if (const auto* m = realMatrix()) p.real["matrix"] = *m;
  if (const auto* m = complexMatrix()) p.complex["matrix"] = *m;
  if (const auto* m = sparseMatrix()) {   // compressed ROWS (inner: the columns, outer: each row's start): an executor reads a row a thread, a gather
    Eigen::SparseMatrix<double, Eigen::RowMajor> c = *m;
    c.makeCompressed();
    p.real["values"] = Eigen::Map<const Eigen::VectorXd>(c.valuePtr(), c.nonZeros());
    p.indices["inner"].assign(c.innerIndexPtr(), c.innerIndexPtr() + c.nonZeros());
    p.indices["outer"].assign(c.outerIndexPtr(), c.outerIndexPtr() + c.outerSize() + 1);
    p.words["layout"] = "csr";
  }
  if (const auto* g = diagonalValues()) p.complex["gains"] = *g;
  return p;
}

// ── the operator ─────────────────────────────────────────────────────────────────────────────────────────────────────────

LinearOperator::LinearOperator(std::shared_ptr<const Form> form, Space domain, Space codomain, Structures structure)
    : form_(std::move(form)), domain_(std::move(domain)), codomain_(std::move(codomain)), structure_(structure) {
  need(form_ != nullptr, "an operator has a form");
  if (domain_.sameAs(codomain_)) structure_ |= static_cast<Structures>(Structure::square);
  if (domain_.value != codomain_.value) structure_ |= static_cast<Structures>(Structure::real_linear_only);
}

Block LinearOperator::apply(const Block& x) const {
  need(x.rows() == domain_.size, form_->name() + " acts on " + domain_.describe() + ", the block has " + std::to_string(x.rows()) + " rows");
  return form_->apply(x);
}
Block LinearOperator::transposeApply(const Block& y) const {
  need(y.rows() == codomain_.size, form_->name() + "ᴴ acts on " + codomain_.describe() + ", the block has " + std::to_string(y.rows()) + " rows");
  return form_->transposeApply(y);
}
Block LinearOperator::adjoint(const Block& y) const {
  need(y.rows() == codomain_.size, form_->name() + "* acts on " + codomain_.describe() + ", the block has " + std::to_string(y.rows()) + " rows");
  if (auto a = form_->adjoint(*this, y)) return *a;
  return metricSolve(domain_.metric, form_->transposeApply(metricApply(codomain_.metric, y)));
}

std::optional<LinearOperator> LinearOperator::inverse() const {
  if (!inverse_) return std::nullopt;
  return *inverse_;
}
std::optional<InverseKind> LinearOperator::inverseKind() const { return inverse_kind_; }
LinearOperator LinearOperator::withInverse(const LinearOperator& inverse, InverseKind kind) const {
  need(inverse.domain().sameAs(codomain_) && inverse.codomain().sameAs(domain_),
       "an inverse maps " + codomain_.describe() + " to " + domain_.describe() + ", not " + inverse.domain().describe() + " to " + inverse.codomain().describe());
  LinearOperator out = *this;
  out.inverse_ = std::make_shared<const LinearOperator>(inverse);
  out.inverse_kind_ = kind;
  return out;
}
LinearOperator LinearOperator::withStructure(Structures added) const {
  LinearOperator out = *this;
  out.structure_ |= added;
  return out;
}

namespace {

constexpr double kComplexBytes = 16;

Space stacked(const std::vector<Space>& spaces) {
  Space s;
  std::vector<MetricRef> metrics;
  std::vector<std::int64_t> sizes;
  for (std::size_t i = 0; i < spaces.size(); ++i) {
    s.manifold += (i ? "|" : "") + spaces[i].manifold;
    s.cells += (i ? "|" : "") + spaces[i].cells;
    if (spaces[i].value == ValueType::complex) s.value = ValueType::complex;
    s.size += spaces[i].size;
    metrics.push_back(spaces[i].metric);
    sizes.push_back(spaces[i].size);
  }
  s.cells = s.cells.substr(1);   // the default "0" taken off
  s.metric = Metric::blockDiagonal(metrics, sizes);
  return s;
}
Space product(const Space& a, const Space& b) {
  Space s;
  s.manifold = a.manifold + "," + b.manifold;
  s.cells = a.cells + "," + b.cells;
  s.value = (a.value == ValueType::complex || b.value == ValueType::complex) ? ValueType::complex : ValueType::real;
  if (a.within || b.within) s.within = a.within.value_or("") + "," + b.within.value_or("");
  s.size = a.size * b.size;
  s.metric = Metric::kronecker(a.metric, a.size, b.metric, b.size);
  return s;
}

// ── the forms ────────────────────────────────────────────────────────────────────────────────────────────────────────────

struct IdentityForm : Form {
  std::string name() const override { return "identity"; }
  Block apply(const Block& x) const override { return x; }
  Block transposeApply(const Block& y) const override { return y; }
  Cost cost(const LinearOperator& s) const override { return {0, kComplexBytes * static_cast<double>(s.domain().size)}; }
  std::optional<Block> adjoint(const LinearOperator&, const Block& y) const override { return y; }
};

struct DenseForm : Form {
  Eigen::MatrixXd real;
  Eigen::MatrixXcd complex;
  bool isComplex = false;
  std::string name() const override { return "dense"; }
  Block apply(const Block& x) const override { return isComplex ? Block(complex * x) : mulReal(real, x); }
  Block transposeApply(const Block& y) const override { return isComplex ? Block(complex.adjoint() * y) : mulRealTransposed(real, y); }
  Cost cost(const LinearOperator& s) const override {
    return {static_cast<double>(s.domain().size) * static_cast<double>(s.codomain().size), kComplexBytes * static_cast<double>(s.domain().size + s.codomain().size)};
  }
  const Eigen::MatrixXd* realMatrix() const override { return isComplex ? nullptr : &real; }
  const Eigen::MatrixXcd* complexMatrix() const override { return isComplex ? &complex : nullptr; }
};

struct SparseForm : Form {
  Sparse matrix;
  std::string name() const override { return "sparse"; }
  Block apply(const Block& x) const override { return mulSparse(matrix, x); }
  Block transposeApply(const Block& y) const override { return mulSparseTransposed(matrix, y); }
  Cost cost(const LinearOperator& s) const override {
    return {static_cast<double>(matrix.nonZeros()), kComplexBytes * static_cast<double>(s.domain().size + s.codomain().size)};
  }
  const Sparse* sparseMatrix() const override { return &matrix; }
};

struct DiagonalForm : Form {
  Eigen::VectorXcd gains;
  std::string name() const override { return "diagonal"; }
  Block apply(const Block& x) const override { return scaleRows(gains, x); }
  Block transposeApply(const Block& y) const override { return scaleRows(gains.conjugate(), y); }
  Cost cost(const LinearOperator& s) const override { return {static_cast<double>(gains.size()), 2 * kComplexBytes * static_cast<double>(s.domain().size)}; }
  const Eigen::VectorXcd* diagonalValues() const override { return &gains; }
  std::optional<LinearOperator> fuseAfter(const LinearOperator& self, const LinearOperator& inner, std::vector<std::string>* record) const override {
    const Eigen::VectorXcd* g = inner.form().diagonalValues();
    if (!g || !inner.domain().sameAs(self.domain())) return std::nullopt;
    if (record) record->push_back("diagonal ∘ diagonal -> one diagonal (the product of the gains) on " + self.domain().describe());
    return diagonal(Eigen::VectorXcd(gains.cwiseProduct(*g)), self.domain());
  }
};

struct RestrictionForm : Form {
  std::vector<std::int64_t> members;
  std::int64_t full = 0;
  std::string selection;
  std::vector<std::int64_t> labels, codes;   // made from a labelling: its code per cell of the space and the codes chosen (the members are their cells)
  std::string name() const override { return "restriction"; }
  FormParts parts() const override {
    FormParts p; p.indices["members"] = members; p.numbers["full"] = static_cast<double>(full); p.words["selection"] = selection;
    if (!labels.empty()) { p.indices["labels"] = labels; p.indices["codes"] = codes; }
    return p;
  }
  Block apply(const Block& x) const override {
    Block out(static_cast<Eigen::Index>(members.size()), x.cols());
    for (std::size_t i = 0; i < members.size(); ++i) out.row(static_cast<Eigen::Index>(i)) = x.row(members[i]);
    return out;
  }
  Block transposeApply(const Block& y) const override {
    Block out = Block::Zero(full, y.cols());
    for (std::size_t i = 0; i < members.size(); ++i) out.row(members[i]) = y.row(static_cast<Eigen::Index>(i));
    return out;
  }
  Cost cost(const LinearOperator& s) const override {
    return {static_cast<double>(members.size()), kComplexBytes * static_cast<double>(s.domain().size + s.codomain().size)};
  }
  std::optional<LinearOperator> fuseAfter(const LinearOperator& self, const LinearOperator& inner, std::vector<std::string>* record) const override;
};

struct EmbeddingForm : Form {
  RestrictionForm restriction;   // the same members: embedding is its transpose
  std::string name() const override { return "embedding"; }
  FormParts parts() const override { return restriction.parts(); }
  Block apply(const Block& x) const override { return restriction.transposeApply(x); }
  Block transposeApply(const Block& y) const override { return restriction.apply(y); }
  Cost cost(const LinearOperator& s) const override { return restriction.cost(s); }
  std::optional<LinearOperator> fuseAfter(const LinearOperator& self, const LinearOperator& inner, std::vector<std::string>* record) const override {
    const auto* r = dynamic_cast<const RestrictionForm*>(&inner.form());
    if (!r || r->members != restriction.members || !inner.domain().sameAs(self.codomain())) return std::nullopt;
    Eigen::VectorXd mask = Eigen::VectorXd::Zero(restriction.full);
    for (std::int64_t m : restriction.members) mask(m) = 1;
    if (record) record->push_back("embedding ∘ restriction of '" + restriction.selection + "' -> the diagonal mask of its members");
    return diagonal(mask, self.codomain());
  }
};

std::optional<LinearOperator> RestrictionForm::fuseAfter(const LinearOperator& self, const LinearOperator& inner, std::vector<std::string>* record) const {
  if (const auto* r = dynamic_cast<const RestrictionForm*>(&inner.form())) {
    std::vector<std::int64_t> composed(members.size());
    for (std::size_t i = 0; i < members.size(); ++i) composed[i] = r->members[static_cast<std::size_t>(members[i])];
    if (record) record->push_back("restriction ∘ restriction -> one restriction (the members' indices composed)");
    return restriction(inner.domain(), composed, selection);
  }
  if (const auto* e = dynamic_cast<const EmbeddingForm*>(&inner.form())) {
    if (e->restriction.members != members) return std::nullopt;
    if (record) record->push_back("restriction ∘ embedding of '" + selection + "' -> identity");
    return identity(self.codomain());
  }
  if (const Eigen::MatrixXd* m = inner.form().realMatrix()) {
    Eigen::MatrixXd rows(static_cast<Eigen::Index>(members.size()), m->cols());
    for (std::size_t i = 0; i < members.size(); ++i) rows.row(static_cast<Eigen::Index>(i)) = m->row(members[i]);
    if (record) record->push_back("restriction ∘ dense -> the matrix's rows of '" + selection + "' " + sizeText(rows.rows(), rows.cols()));
    return dense(std::move(rows), inner.domain(), self.codomain());
  }
  if (const Eigen::MatrixXcd* m = inner.form().complexMatrix()) {
    Eigen::MatrixXcd rows(static_cast<Eigen::Index>(members.size()), m->cols());
    for (std::size_t i = 0; i < members.size(); ++i) rows.row(static_cast<Eigen::Index>(i)) = m->row(members[i]);
    if (record) record->push_back("restriction ∘ dense -> the matrix's rows of '" + selection + "' " + sizeText(rows.rows(), rows.cols()));
    return dense(std::move(rows), inner.domain(), self.codomain());
  }
  if (const Sparse* m = inner.form().sparseMatrix()) {
    Sparse select(static_cast<Eigen::Index>(members.size()), m->rows());
    std::vector<Eigen::Triplet<double>> t;
    for (std::size_t i = 0; i < members.size(); ++i) t.emplace_back(static_cast<int>(i), static_cast<int>(members[i]), 1.0);
    select.setFromTriplets(t.begin(), t.end());
    if (record) record->push_back("restriction ∘ sparse -> the matrix's rows of '" + selection + "'");
    return sparse(Sparse(select * *m), inner.domain(), self.codomain());
  }
  return std::nullopt;
}

struct LowRankForm : Form {
  Eigen::MatrixXcd U, V;
  std::string name() const override { return "low_rank"; }
  FormParts parts() const override { FormParts p; p.complex["U"] = U; p.complex["V"] = V; return p; }
  Block apply(const Block& x) const override { return U * (V.adjoint() * x); }
  Block transposeApply(const Block& y) const override { return V * (U.adjoint() * y); }
  Cost cost(const LinearOperator& s) const override {
    return {static_cast<double>(U.cols()) * static_cast<double>(U.rows() + V.rows()), kComplexBytes * static_cast<double>(s.domain().size + s.codomain().size + U.cols())};
  }
  std::optional<LinearOperator> fuseAfter(const LinearOperator& self, const LinearOperator& inner, std::vector<std::string>* record) const override {
    if (inner.has(Structure::identity)) return std::nullopt;
    if (record) record->push_back("low rank ∘ " + inner.form().name() + " -> low rank (the operator pushed into the thin factor, rank " + std::to_string(U.cols()) + ")");
    return lowRank(U, inner.transposeApply(V), inner.domain(), self.codomain());
  }
};

struct FactoredInverseForm : Form {
  Sparse matrix;
  std::shared_ptr<const geometry::CholeskyFactor> factor;
  std::string name() const override { return "factored_inverse"; }
  FormParts parts() const override { FormParts p; p.words["algorithm"] = "a solve with a stored Cholesky factor"; return p; }
  Block apply(const Block& x) const override {
    Block out(x.rows(), x.cols());
    out.real() = factor->solve(Eigen::MatrixXd(x.real()));
    out.imag() = factor->solve(Eigen::MatrixXd(x.imag()));
    return out;
  }
  Block transposeApply(const Block& y) const override { return apply(y); }   // A symmetric: A⁻ᵀ = A⁻¹
  Cost cost(const LinearOperator& s) const override {
    return {2.0 * static_cast<double>(factor->matrixL().nestedExpression().nonZeros()), 2 * kComplexBytes * static_cast<double>(s.domain().size)};
  }
};

// ── combinators ──────────────────────────────────────────────────────────────────────────────────────────────────────────

struct CompositionForm : Form {
  LinearOperator outer, inner;
  CompositionForm(LinearOperator o, LinearOperator i) : outer(std::move(o)), inner(std::move(i)) {}
  std::string name() const override { return "composition"; }
  Block apply(const Block& x) const override { return outer.apply(inner.apply(x)); }
  Block transposeApply(const Block& y) const override { return inner.transposeApply(outer.transposeApply(y)); }
  std::optional<Block> adjoint(const LinearOperator&, const Block& y) const override { return inner.adjoint(outer.adjoint(y)); }   // (A ∘ B)* = B* ∘ A*
  Cost cost(const LinearOperator&) const override {
    const Cost a = outer.cost(), b = inner.cost();
    return {a.operations + b.operations, std::max(a.bytes, b.bytes)};
  }
  std::vector<LinearOperator> children() const override { return {outer, inner}; }
  std::optional<LinearOperator> withChildren(const LinearOperator&, const std::vector<LinearOperator>& c) const override { return compose(c[0], c[1]); }
};

struct SumForm : Form {
  LinearOperator a, b;
  SumForm(LinearOperator x, LinearOperator y) : a(std::move(x)), b(std::move(y)) {}
  std::string name() const override { return "sum"; }
  Block apply(const Block& x) const override { return a.apply(x) + b.apply(x); }
  Block transposeApply(const Block& y) const override { return a.transposeApply(y) + b.transposeApply(y); }
  std::optional<Block> adjoint(const LinearOperator&, const Block& y) const override { return Block(a.adjoint(y) + b.adjoint(y)); }
  Cost cost(const LinearOperator& s) const override {
    const Cost p = a.cost(), q = b.cost();
    return {p.operations + q.operations + static_cast<double>(s.codomain().size), p.bytes + q.bytes};
  }
  std::vector<LinearOperator> children() const override { return {a, b}; }
  std::optional<LinearOperator> withChildren(const LinearOperator&, const std::vector<LinearOperator>& c) const override { return sum(c[0], c[1]); }
};

struct ScaledForm : Form {
  cd factor;
  LinearOperator a;
  ScaledForm(cd f, LinearOperator x) : factor(f), a(std::move(x)) {}
  std::string name() const override { return "scaled"; }
  FormParts parts() const override { FormParts p; p.numbers["factor_re"] = factor.real(); p.numbers["factor_im"] = factor.imag(); return p; }
  Block apply(const Block& x) const override { return factor * a.apply(x); }
  Block transposeApply(const Block& y) const override { return std::conj(factor) * a.transposeApply(y); }
  std::optional<Block> adjoint(const LinearOperator&, const Block& y) const override { return Block(std::conj(factor) * a.adjoint(y)); }
  Cost cost(const LinearOperator& s) const override {
    const Cost p = a.cost();
    return {p.operations + static_cast<double>(s.codomain().size), p.bytes};
  }
  std::vector<LinearOperator> children() const override { return {a}; }
  std::optional<LinearOperator> withChildren(const LinearOperator&, const std::vector<LinearOperator>& c) const override { return scaled(factor, c[0]); }
};

// vertical: one domain, codomains stacked; horizontal: one codomain, domains stacked; block diagonal: both stacked
struct StackForm : Form {
  enum class Kind { vertical, horizontal, block_diagonal } kind;
  std::vector<LinearOperator> parts;
  StackForm(Kind k, std::vector<LinearOperator> p) : kind(k), parts(std::move(p)) {}
  std::string name() const override { return kind == Kind::vertical ? "vertical_stack" : kind == Kind::horizontal ? "horizontal_stack" : "block_diagonal"; }
  template <class F>
  Block run(const Block& x, bool forward, F&& f) const {
    // forward: vertical splits nothing and stacks the outputs; horizontal splits the input and sums; block diagonal splits and stacks. Backward (transpose or adjoint) swaps.
    const bool splitInput = kind == Kind::block_diagonal || (kind == Kind::horizontal) == forward;
    const bool stackOutput = kind == Kind::block_diagonal || (kind == Kind::vertical) == forward;
    std::vector<Block> outs;
    std::int64_t at = 0;
    for (const LinearOperator& p : parts) {
      const std::int64_t n = forward ? p.domain().size : p.codomain().size;
      outs.push_back(f(p, splitInput ? Block(x.middleRows(at, n)) : x));
      if (splitInput) at += n;
    }
    if (!stackOutput) {
      Block total = outs[0];
      for (std::size_t i = 1; i < outs.size(); ++i) total += outs[i];
      return total;
    }
    std::int64_t rows = 0;
    for (const Block& o : outs) rows += o.rows();
    Block out(rows, x.cols());
    at = 0;
    for (const Block& o : outs) {
      out.middleRows(at, o.rows()) = o;
      at += o.rows();
    }
    return out;
  }
  Block apply(const Block& x) const override { return run(x, true, [](const LinearOperator& p, const Block& b) { return p.apply(b); }); }
  Block transposeApply(const Block& y) const override { return run(y, false, [](const LinearOperator& p, const Block& b) { return p.transposeApply(b); }); }
  std::optional<Block> adjoint(const LinearOperator&, const Block& y) const override {
    return run(y, false, [](const LinearOperator& p, const Block& b) { return p.adjoint(b); });
  }
  Cost cost(const LinearOperator&) const override {
    Cost c;
    for (const LinearOperator& p : parts) {
      const Cost q = p.cost();
      c.operations += q.operations;
      c.bytes += q.bytes;
    }
    return c;
  }
  std::vector<LinearOperator> children() const override { return parts; }
  std::optional<LinearOperator> withChildren(const LinearOperator&, const std::vector<LinearOperator>& c) const override {
    return kind == Kind::vertical ? verticalStack(c) : kind == Kind::horizontal ? horizontalStack(c) : blockDiagonal(c);
  }
  std::optional<LinearOperator> fuseAfter(const LinearOperator&, const LinearOperator& inner, std::vector<std::string>* record) const override {
    if (kind != Kind::block_diagonal) return std::nullopt;
    const auto* other = dynamic_cast<const StackForm*>(&inner.form());
    if (!other || other->kind != Kind::block_diagonal || other->parts.size() != parts.size()) return std::nullopt;
    std::vector<LinearOperator> fused;
    for (std::size_t i = 0; i < parts.size(); ++i) {
      if (!other->parts[i].codomain().sameAs(parts[i].domain())) return std::nullopt;
      fused.push_back(fuse(compose(parts[i], other->parts[i]), record));
    }
    if (record) record->push_back("block diagonal ∘ block diagonal -> block diagonal, block by block (" + std::to_string(parts.size()) + " blocks)");
    return blockDiagonal(fused);
  }
};

struct KroneckerForm : Form {
  LinearOperator first, second;
  KroneckerForm(LinearOperator a, LinearOperator b) : first(std::move(a)), second(std::move(b)) {}
  std::string name() const override { return "kronecker"; }
  Block apply(const Block& x) const override {
    return kroneckerApply([&](const Block& b) { return first.apply(b); }, [&](const Block& b) { return second.apply(b); }, x, first.domain().size, second.domain().size,
                          first.codomain().size, second.codomain().size);
  }
  Block transposeApply(const Block& y) const override {
    return kroneckerApply([&](const Block& b) { return first.transposeApply(b); }, [&](const Block& b) { return second.transposeApply(b); }, y, first.codomain().size,
                          second.codomain().size, first.domain().size, second.domain().size);
  }
  std::optional<Block> adjoint(const LinearOperator&, const Block& y) const override {
    return kroneckerApply([&](const Block& b) { return first.adjoint(b); }, [&](const Block& b) { return second.adjoint(b); }, y, first.codomain().size,
                          second.codomain().size, first.domain().size, second.domain().size);
  }
  Cost cost(const LinearOperator&) const override {
    const Cost a = first.cost(), b = second.cost();
    const double n1 = static_cast<double>(first.domain().size), n2 = static_cast<double>(second.domain().size), m1 = static_cast<double>(first.codomain().size),
                 m2 = static_cast<double>(second.codomain().size);
    return {a.operations * n2 + b.operations * m1, kComplexBytes * (n1 * n2 + 2 * m1 * n2 + m1 * m2)};
  }
  std::vector<LinearOperator> children() const override { return {first, second}; }
  std::optional<LinearOperator> withChildren(const LinearOperator&, const std::vector<LinearOperator>& c) const override { return kronecker(c[0], c[1]); }
  std::optional<LinearOperator> fuseAfter(const LinearOperator&, const LinearOperator& inner, std::vector<std::string>* record) const override {
    const auto* other = dynamic_cast<const KroneckerForm*>(&inner.form());
    if (!other || !other->first.codomain().sameAs(first.domain()) || !other->second.codomain().sameAs(second.domain())) return std::nullopt;
    if (record) record->push_back("kronecker ∘ kronecker -> kronecker of the factors' products (never formed)");
    return kronecker(fuse(compose(first, other->first), record), fuse(compose(second, other->second), record));
  }
};

struct AdjointForm : Form {
  LinearOperator of;
  explicit AdjointForm(LinearOperator o) : of(std::move(o)) {}
  std::string name() const override { return "adjoint"; }
  Block apply(const Block& x) const override { return of.adjoint(x); }
  // the Euclidean adjoint of A* = M_d⁻¹ Aᴴ M_c is M_c A M_d⁻¹
  Block transposeApply(const Block& y) const override { return metricApply(of.codomain().metric, of.apply(metricSolve(of.domain().metric, y))); }
  std::optional<Block> adjoint(const LinearOperator&, const Block& y) const override { return of.apply(y); }
  Cost cost(const LinearOperator&) const override { return of.cost(); }
  std::vector<LinearOperator> children() const override { return {of}; }
  std::optional<LinearOperator> withChildren(const LinearOperator&, const std::vector<LinearOperator>& c) const override { return c[0].H(); }
};

struct TransposeForm : Form {
  LinearOperator of;
  explicit TransposeForm(LinearOperator o) : of(std::move(o)) {}
  std::string name() const override { return "transpose"; }
  Block apply(const Block& x) const override { return of.transposeApply(x.conjugate()).conjugate(); }
  Block transposeApply(const Block& y) const override { return of.apply(y.conjugate()).conjugate(); }
  Cost cost(const LinearOperator&) const override { return of.cost(); }
  std::vector<LinearOperator> children() const override { return {of}; }
  std::optional<LinearOperator> withChildren(const LinearOperator&, const std::vector<LinearOperator>& c) const override { return c[0].T(); }
};

InverseKind swapped(InverseKind k) { return k == InverseKind::left ? InverseKind::right : k == InverseKind::right ? InverseKind::left : k; }

// the kind of a chain's inverse from its links' (exact with exact is exact; left or exact with left or exact is left; the same for right; otherwise none)
std::optional<InverseKind> chainKind(InverseKind a, InverseKind b) {
  if (a == InverseKind::regularised || b == InverseKind::regularised) return std::nullopt;
  if (a == InverseKind::exact) return b;
  if (b == InverseKind::exact) return a;
  if (a == b) return a;
  return std::nullopt;
}

constexpr Structures kKeptByAdjoint = static_cast<Structures>(Structure::self_adjoint) | static_cast<Structures>(Structure::positive_definite) |
                                      static_cast<Structures>(Structure::projector) | static_cast<Structures>(Structure::diagonal) |
                                      static_cast<Structures>(Structure::sparse) | static_cast<Structures>(Structure::dense) | static_cast<Structures>(Structure::low_rank) |
                                      static_cast<Structures>(Structure::identity);

}  // namespace

LinearOperator LinearOperator::H() const {
  Structures s = structure_ & kKeptByAdjoint;
  if (has(Structure::orthogonal) && has(Structure::square)) s |= static_cast<Structures>(Structure::orthogonal);
  LinearOperator out(std::make_shared<AdjointForm>(*this), codomain_, domain_, s);
  if (inverse_) out = out.withInverse(inverse_->H(), swapped(*inverse_kind_));
  return out;
}
LinearOperator LinearOperator::T() const {
  return LinearOperator(std::make_shared<TransposeForm>(*this), codomain_, domain_, structure_ & static_cast<Structures>(Structure::diagonal));
}

// ── the factories ────────────────────────────────────────────────────────────────────────────────────────────────────────

LinearOperator identity(const Space& space) {
  LinearOperator id(std::make_shared<IdentityForm>(), space, space, Structure::identity | Structure::self_adjoint | Structure::diagonal);
  return id.withInverse(id, InverseKind::exact);
}

LinearOperator dense(Eigen::MatrixXd matrix, const Space& domain, const Space& codomain) {
  need(matrix.rows() == codomain.size && matrix.cols() == domain.size,
       "a dense matrix " + sizeText(matrix.rows(), matrix.cols()) + " maps " + domain.describe() + " to " + codomain.describe());
  auto f = std::make_shared<DenseForm>();
  f->real = std::move(matrix);
  return LinearOperator(f, domain, codomain, static_cast<Structures>(Structure::dense));
}
LinearOperator dense(Eigen::MatrixXcd matrix, const Space& domain, const Space& codomain) {
  need(matrix.rows() == codomain.size && matrix.cols() == domain.size,
       "a dense matrix " + sizeText(matrix.rows(), matrix.cols()) + " maps " + domain.describe() + " to " + codomain.describe());
  auto f = std::make_shared<DenseForm>();
  f->complex = std::move(matrix);
  f->isComplex = true;
  return LinearOperator(f, domain, codomain, static_cast<Structures>(Structure::dense));
}
LinearOperator sparse(Sparse matrix, const Space& domain, const Space& codomain) {
  need(matrix.rows() == codomain.size && matrix.cols() == domain.size,
       "a sparse matrix " + sizeText(matrix.rows(), matrix.cols()) + " maps " + domain.describe() + " to " + codomain.describe());
  auto f = std::make_shared<SparseForm>();
  f->matrix = std::move(matrix);
  f->matrix.makeCompressed();
  return LinearOperator(f, domain, codomain, static_cast<Structures>(Structure::sparse));
}
LinearOperator diagonal(Eigen::VectorXcd gains, const Space& space) {
  need(gains.size() == space.size, "gains " + std::to_string(gains.size()) + " on " + space.describe());
  const bool realGains = gains.imag().cwiseAbs().maxCoeff() == 0.0;
  const bool commutes = !space.metric || space.metric->kind == Metric::Kind::diagonal;
  const bool invertible = (gains.array() != cd(0)).all();
  auto f = std::make_shared<DiagonalForm>();
  f->gains = std::move(gains);
  Structures s = static_cast<Structures>(Structure::diagonal);
  if (realGains && commutes) s |= static_cast<Structures>(Structure::self_adjoint);
  LinearOperator op(f, space, space, s);
  if (!invertible) return op;
  auto g = std::make_shared<DiagonalForm>();
  g->gains = f->gains.cwiseInverse();
  return op.withInverse(LinearOperator(g, space, space, s), InverseKind::exact);
}
LinearOperator diagonal(const Eigen::VectorXd& gains, const Space& space) { return diagonal(Eigen::VectorXcd(gains.cast<cd>()), space); }

namespace {
std::pair<LinearOperator, LinearOperator> restrictionPair(const Space& space, const std::vector<std::int64_t>& members, const std::string& selection) {
  for (std::int64_t m : members) need(m >= 0 && m < space.size, "member " + std::to_string(m) + " of '" + selection + "' is outside " + space.describe());
  Space sub = space;
  sub.within = selection;
  sub.size = static_cast<std::int64_t>(members.size());
  sub.metric = restrictMetric(space.metric, members);
  auto r = std::make_shared<RestrictionForm>();
  r->members = members;
  r->full = space.size;
  r->selection = selection;
  auto e = std::make_shared<EmbeddingForm>();
  e->restriction = *r;
  const bool diagonalMetric = !space.metric || space.metric->kind == Metric::Kind::diagonal;
  LinearOperator R(r, space, sub, static_cast<Structures>(Structure::sparse));
  LinearOperator E(e, sub, space, static_cast<Structures>(Structure::sparse));
  if (diagonalMetric) E = E.withStructure(static_cast<Structures>(Structure::orthogonal));
  return {R, E};
}
}  // namespace

LinearOperator restriction(const Space& space, const std::vector<std::int64_t>& members, const std::string& selection) {
  auto [R, E] = restrictionPair(space, members, selection);
  return R.withInverse(E, InverseKind::right);
}
LinearOperator embedding(const Space& space, const std::vector<std::int64_t>& members, const std::string& selection) {
  auto [R, E] = restrictionPair(space, members, selection);
  return E.withInverse(R, InverseKind::left);
}

namespace {
// the cells of a labelling whose code is chosen, in order; the pair made from them carries the labelling and the codes (an executor binds the codes, not the members)
std::pair<LinearOperator, LinearOperator> codesPair(const Space& space, const std::vector<std::int64_t>& labels, const std::vector<std::int64_t>& codes, const std::string& selection) {
  need(static_cast<std::int64_t>(labels.size()) == space.size, "a labelling of " + std::to_string(labels.size()) + " cells on " + space.describe());
  need(!codes.empty(), "the codes chosen of '" + selection + "' are none");
  std::vector<std::int64_t> members;
  for (std::size_t i = 0; i < labels.size(); ++i)
    if (std::find(codes.begin(), codes.end(), labels[i]) != codes.end()) members.push_back(static_cast<std::int64_t>(i));
  need(!members.empty(), "no cell of the labelling has a code chosen for '" + selection + "'");
  auto [R, E] = restrictionPair(space, members, selection);
  auto r = std::make_shared<RestrictionForm>(static_cast<const RestrictionForm&>(R.form()));
  r->labels = labels; r->codes = codes;
  auto e = std::make_shared<EmbeddingForm>();
  e->restriction = *r;
  return {LinearOperator(r, R.domain(), R.codomain(), R.structure()), LinearOperator(e, E.domain(), E.codomain(), E.structure())};
}
}  // namespace

LinearOperator restrictionOfCodes(const Space& space, const std::vector<std::int64_t>& labels, const std::vector<std::int64_t>& codes, const std::string& selection) {
  auto [R, E] = codesPair(space, labels, codes, selection);
  return R.withInverse(E, InverseKind::right);
}
LinearOperator embeddingOfCodes(const Space& space, const std::vector<std::int64_t>& labels, const std::vector<std::int64_t>& codes, const std::string& selection) {
  auto [R, E] = codesPair(space, labels, codes, selection);
  return E.withInverse(R, InverseKind::left);
}

LinearOperator lowRank(Eigen::MatrixXcd U, Eigen::MatrixXcd V, const Space& domain, const Space& codomain) {
  need(U.rows() == codomain.size && V.rows() == domain.size && U.cols() == V.cols(),
       "low rank U " + sizeText(U.rows(), U.cols()) + ", V " + sizeText(V.rows(), V.cols()) + " maps " + domain.describe() + " to " + codomain.describe());
  auto f = std::make_shared<LowRankForm>();
  f->U = std::move(U);
  f->V = std::move(V);
  return LinearOperator(f, domain, codomain, static_cast<Structures>(Structure::low_rank));
}

LinearOperator factoredInverse(const Sparse& A, const Space& space) {
  need(A.rows() == space.size && A.cols() == space.size, "a factored matrix " + sizeText(A.rows(), A.cols()) + " on " + space.describe());
  auto f = std::make_shared<FactoredInverseForm>();
  f->matrix = A;
  auto factor = std::make_shared<geometry::CholeskyFactor>(A);
  need(factor->info() == Eigen::Success, "the factored matrix is symmetric positive definite (its Cholesky factorisation failed)");
  f->factor = factor;
  Structures s = static_cast<Structures>(Structure::factored);
  if (!space.metric) s |= Structure::self_adjoint | Structure::positive_definite;
  return LinearOperator(f, space, space, s).withInverse(sparse(A, space, space), InverseKind::exact);
}

LinearOperator prolongation(const Sparse& P, const Space& coarse, const Space& fine) {
  auto starOf = [](const Space& s) -> Eigen::VectorXd {
    if (!s.metric) return Eigen::VectorXd::Ones(s.size);
    need(s.metric->kind == Metric::Kind::diagonal, "a prolongation's cells carry a diagonal star (" + s.describe() + ")");
    return s.metric->values;
  };
  LinearOperator op = sparse(P, coarse, fine);
  const Eigen::VectorXd mc = starOf(coarse), mf = starOf(fine);
  const double gap = (Eigen::VectorXd(P.transpose() * mf) - mc).cwiseAbs().maxCoeff();
  need(gap <= 1e-9 * mc.cwiseAbs().maxCoeff(), "a coarse cell's star is the sum of its fine cells' (off by " + std::to_string(gap) + ")");
  op = op.withStructure(static_cast<Structures>(Structure::orthogonal));
  return op.withInverse(op.H(), InverseKind::left);
}

LinearOperator compose(const LinearOperator& outer, const LinearOperator& inner) {
  need(inner.codomain().sameAs(outer.domain()), "composition: " + inner.form().name() + " gives " + inner.codomain().describe() + ", " + outer.form().name() +
                                                     " takes " + outer.domain().describe());
  Structures s = 0;
  if (outer.has(Structure::orthogonal) && inner.has(Structure::orthogonal)) s |= static_cast<Structures>(Structure::orthogonal);
  LinearOperator op(std::make_shared<CompositionForm>(outer, inner), inner.domain(), outer.codomain(), s);
  if (outer.inverse() && inner.inverse())
    if (auto k = chainKind(*outer.inverseKind(), *inner.inverseKind())) op = op.withInverse(compose(*inner.inverse(), *outer.inverse()), *k);
  return op;
}
LinearOperator compose(const std::vector<LinearOperator>& chain) {
  need(!chain.empty(), "a chain has an operator");
  LinearOperator op = chain.back();
  for (std::size_t i = chain.size() - 1; i-- > 0;) op = compose(chain[i], op);
  return op;
}
LinearOperator sum(const LinearOperator& a, const LinearOperator& b) {
  need(a.domain().sameAs(b.domain()) && a.codomain().sameAs(b.codomain()),
       "a sum of operators with one domain and one codomain (" + a.domain().describe() + " and " + b.domain().describe() + ")");
  const Structures s = a.structure() & b.structure() & static_cast<Structures>(Structure::self_adjoint);
  return LinearOperator(std::make_shared<SumForm>(a, b), a.domain(), a.codomain(), s);
}
LinearOperator scaled(std::complex<double> factor, const LinearOperator& a) {
  Structures s = a.structure() & (static_cast<Structures>(Structure::diagonal) | static_cast<Structures>(Structure::sparse) | static_cast<Structures>(Structure::dense) |
                                  static_cast<Structures>(Structure::low_rank));
  if (factor.imag() == 0 && a.has(Structure::self_adjoint)) s |= static_cast<Structures>(Structure::self_adjoint);
  LinearOperator op(std::make_shared<ScaledForm>(factor, a), a.domain(), a.codomain(), s);
  if (a.inverse() && factor != cd(0)) op = op.withInverse(scaled(1.0 / factor, *a.inverse()), *a.inverseKind());
  return op;
}
LinearOperator verticalStack(const std::vector<LinearOperator>& parts) {
  need(!parts.empty(), "a stack has an operator");
  std::vector<Space> codomains;
  for (const LinearOperator& p : parts) {
    need(p.domain().sameAs(parts[0].domain()), "a vertical stack's operators have one domain");
    codomains.push_back(p.codomain());
  }
  return LinearOperator(std::make_shared<StackForm>(StackForm::Kind::vertical, parts), parts[0].domain(), stacked(codomains));
}
LinearOperator horizontalStack(const std::vector<LinearOperator>& parts) {
  need(!parts.empty(), "a stack has an operator");
  std::vector<Space> domains;
  for (const LinearOperator& p : parts) {
    need(p.codomain().sameAs(parts[0].codomain()), "a horizontal stack's operators have one codomain");
    domains.push_back(p.domain());
  }
  return LinearOperator(std::make_shared<StackForm>(StackForm::Kind::horizontal, parts), stacked(domains), parts[0].codomain());
}
LinearOperator blockDiagonal(const std::vector<LinearOperator>& parts) {
  need(!parts.empty(), "a block diagonal has an operator");
  std::vector<Space> domains, codomains;
  Structures s = ~Structures{0};
  bool inverses = true;
  for (const LinearOperator& p : parts) {
    domains.push_back(p.domain());
    codomains.push_back(p.codomain());
    s &= p.structure();
    inverses = inverses && p.inverse() && *p.inverseKind() == *parts[0].inverseKind();
  }
  s &= static_cast<Structures>(Structure::self_adjoint) | static_cast<Structures>(Structure::positive_definite) | static_cast<Structures>(Structure::orthogonal);
  LinearOperator op(std::make_shared<StackForm>(StackForm::Kind::block_diagonal, parts), stacked(domains), stacked(codomains), s | Structure::block_diagonal);
  if (inverses) {
    std::vector<LinearOperator> inv;
    for (const LinearOperator& p : parts) inv.push_back(*p.inverse());
    op = op.withInverse(blockDiagonal(inv), *parts[0].inverseKind());
  }
  return op;
}
LinearOperator kronecker(const LinearOperator& first, const LinearOperator& second) {
  Structures s = first.structure() & second.structure() &
                 (static_cast<Structures>(Structure::self_adjoint) | static_cast<Structures>(Structure::orthogonal) | static_cast<Structures>(Structure::positive_definite));
  LinearOperator op(std::make_shared<KroneckerForm>(first, second), product(first.domain(), second.domain()), product(first.codomain(), second.codomain()),
                    s | Structure::kronecker);
  if (first.inverse() && second.inverse() && *first.inverseKind() == *second.inverseKind())
    op = op.withInverse(kronecker(*first.inverse(), *second.inverse()), *first.inverseKind());
  return op;
}

// ── fusion ───────────────────────────────────────────────────────────────────────────────────────────────────────────────

namespace {

// a matrix product formed when its cost a column is not above the chain's (m n against m k + k n, nonzeros counted for a sparse factor); two sparse factors when the
// product has no more nonzeros than the two together
std::optional<LinearOperator> fuseMatrices(const LinearOperator& outer, const LinearOperator& inner, std::vector<std::string>* record) {
  const Form& a = outer.form();
  const Form& b = inner.form();
  const double m = static_cast<double>(outer.codomain().size), k = static_cast<double>(outer.domain().size), n = static_cast<double>(inner.domain().size);
  auto note = [&](const std::string& what) {
    if (record) record->push_back(a.name() + " ∘ " + b.name() + " -> " + what + " " + sizeText(outer.codomain().size, inner.domain().size));
  };
  const bool aDense = a.realMatrix() || a.complexMatrix(), bDense = b.realMatrix() || b.complexMatrix();
  auto asComplex = [](const Form& f) { return f.complexMatrix() ? *f.complexMatrix() : Eigen::MatrixXcd(f.realMatrix()->cast<cd>()); };
  if (aDense && bDense) {
    if (m * n > m * k + k * n) return std::nullopt;
    note("one dense matrix (formed once, cheaper a column)");
    if (a.realMatrix() && b.realMatrix()) return dense(Eigen::MatrixXd(*a.realMatrix() * *b.realMatrix()), inner.domain(), outer.codomain());
    return dense(Eigen::MatrixXcd(asComplex(a) * asComplex(b)), inner.domain(), outer.codomain());
  }
  if (aDense && b.sparseMatrix()) {
    if (m * n > m * k + static_cast<double>(b.sparseMatrix()->nonZeros())) return std::nullopt;
    note("one dense matrix");
    if (a.realMatrix()) return dense(Eigen::MatrixXd(*a.realMatrix() * *b.sparseMatrix()), inner.domain(), outer.codomain());
    Eigen::MatrixXcd p(outer.codomain().size, inner.domain().size);
    p.real() = a.complexMatrix()->real() * *b.sparseMatrix();
    p.imag() = a.complexMatrix()->imag() * *b.sparseMatrix();
    return dense(std::move(p), inner.domain(), outer.codomain());
  }
  if (a.sparseMatrix() && bDense) {
    if (m * n > static_cast<double>(a.sparseMatrix()->nonZeros()) + k * n) return std::nullopt;
    note("one dense matrix");
    if (b.realMatrix()) return dense(Eigen::MatrixXd(*a.sparseMatrix() * *b.realMatrix()), inner.domain(), outer.codomain());
    return dense(Eigen::MatrixXcd(mulSparse(*a.sparseMatrix(), *b.complexMatrix())), inner.domain(), outer.codomain());
  }
  if (a.sparseMatrix() && b.sparseMatrix()) {
    Sparse p = (*a.sparseMatrix() * *b.sparseMatrix()).pruned();
    if (p.nonZeros() > a.sparseMatrix()->nonZeros() + b.sparseMatrix()->nonZeros()) return std::nullopt;
    note("one sparse matrix (no more nonzeros than its factors)");
    return sparse(std::move(p), inner.domain(), outer.codomain());
  }
  return std::nullopt;
}

void flatten(const LinearOperator& op, std::vector<LinearOperator>& chain, std::vector<std::string>* record) {
  if (const auto* c = dynamic_cast<const CompositionForm*>(&op.form())) {
    flatten(c->outer, chain, record);
    flatten(c->inner, chain, record);
    return;
  }
  const std::vector<LinearOperator> children = op.form().children();
  if (children.empty()) {
    chain.push_back(op);
    return;
  }
  std::vector<LinearOperator> fused;
  for (const LinearOperator& c : children) fused.push_back(fuse(c, record));
  const std::optional<LinearOperator> rebuilt = op.form().withChildren(op, fused);
  chain.push_back(rebuilt ? *rebuilt : op);
}

}  // namespace

LinearOperator fuse(const LinearOperator& op, std::vector<std::string>* record) {
  std::vector<LinearOperator> chain;
  flatten(op, chain, record);
  for (bool changed = true; changed;) {
    changed = false;
    for (std::size_t i = 0; chain.size() > 1 && i < chain.size(); ++i)
      if (chain[i].has(Structure::identity)) {
        chain.erase(chain.begin() + static_cast<std::ptrdiff_t>(i));
        changed = true;
        break;
      }
    for (std::size_t i = 0; !changed && i + 1 < chain.size(); ++i) {
      std::optional<LinearOperator> f = chain[i].form().fuseAfter(chain[i], chain[i + 1], record);
      if (!f) f = fuseMatrices(chain[i], chain[i + 1], record);
      if (f) {
        chain[i] = *f;
        chain.erase(chain.begin() + static_cast<std::ptrdiff_t>(i) + 1);
        changed = true;
      }
    }
  }
  return compose(chain);
}

// ── checks ───────────────────────────────────────────────────────────────────────────────────────────────────────────────

Block randomBlock(const Space& space, std::int64_t columns, unsigned seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<double> g(0.0, 1.0);
  Block x(space.size, columns);
  for (Eigen::Index j = 0; j < x.cols(); ++j)
    for (Eigen::Index i = 0; i < x.rows(); ++i) {
      const double re = g(rng);
      x(i, j) = space.value == ValueType::complex ? cd(re, g(rng)) : cd(re, 0.0);
    }
  return x;
}
std::complex<double> inner(const Space& space, const Block& x, const Block& y) { return x.conjugate().cwiseProduct(metricApply(space.metric, y)).sum(); }

DotTest dotTest(const LinearOperator& op, std::int64_t columns, unsigned seed, double tolerance) {
  const Block x = randomBlock(op.domain(), columns, seed), y = randomBlock(op.codomain(), columns, seed + 1);
  const Block Ax = op.apply(x), Ay = op.adjoint(y);
  DotTest t;
  t.forward = inner(op.codomain(), Ax, y);
  t.adjoint = inner(op.domain(), x, Ay);
  const double scale = std::sqrt(std::abs(inner(op.codomain(), Ax, Ax)) * std::abs(inner(op.codomain(), y, y)));
  const bool realOnly = op.has(Structure::real_linear_only);
  const double gap = realOnly ? std::abs(t.forward.real() - t.adjoint.real()) : std::abs(t.forward - t.adjoint);
  t.error = scale > 0 ? gap / scale : gap;
  t.passed = t.error <= tolerance;
  return t;
}

InverseCheck inverseCheck(const LinearOperator& op, std::int64_t columns, unsigned seed, double tolerance) {
  const std::optional<LinearOperator> inv = op.inverse();
  need(inv.has_value(), op.form().name() + " declares no inverse");
  InverseCheck c;
  c.kind = *op.inverseKind();
  auto rel = [](const Block& a, const Block& b) { return frobenius(a - b) / std::max(frobenius(b), 1e-300); };
  if (c.kind != InverseKind::right) {
    const Block x = randomBlock(op.domain(), columns, seed);
    c.error = std::max(c.error, rel(inv->apply(op.apply(x)), x));
  }
  if (c.kind == InverseKind::right || c.kind == InverseKind::exact) {
    const Block y = randomBlock(op.codomain(), columns, seed + 1);
    c.error = std::max(c.error, rel(op.apply(inv->apply(y)), y));
  }
  c.passed = c.kind == InverseKind::regularised || c.error <= tolerance;
  return c;
}

StructureCheck structureCheck(const LinearOperator& op, std::int64_t columns, unsigned seed, double tolerance) {
  StructureCheck c;
  const Block x = randomBlock(op.domain(), columns, seed);
  auto rel = [](const Block& a, const Block& b) { return frobenius(a - b) / std::max(frobenius(b), 1e-300); };
  const Block Ax = op.apply(x);
  if (op.has(Structure::self_adjoint)) {
    c.checked.push_back("self_adjoint");
    c.error = std::max(c.error, rel(op.adjoint(x), Ax));
  }
  if (op.has(Structure::projector)) {
    c.checked.push_back("projector");
    c.error = std::max(c.error, rel(op.apply(Ax), Ax));
  }
  if (op.has(Structure::orthogonal)) {
    c.checked.push_back("orthogonal");
    c.error = std::max(c.error, rel(op.adjoint(Ax), x));
  }
  c.passed = c.error <= tolerance;
  return c;
}

double difference(const LinearOperator& a, const LinearOperator& b, std::int64_t columns, unsigned seed) {
  const Block x = randomBlock(a.domain(), columns, seed);
  const Block ya = a.apply(x), yb = b.apply(x);
  return frobenius(ya - yb) / std::max(frobenius(ya), 1e-300);
}

}  // namespace nxr::operators
