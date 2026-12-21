// nxr-pipelines — THE OPERATOR ALGEBRA as graph nodes (a node of nxr::expression::registry(), grouped name).
//
//   operators.compose  array  first (an operator A -> B) + second (an operator B -> C)  ->  composed: second ∘ first, A -> C, ONE stored operator
//
// The plan checks the composition from the two operators' attributes only (no array is read): the first's target (manifold and cells) is the second's source, the value
// types meet by the product rule. The realisation is compute's operator algebra (nxr::operators::compose, then fuse: the product formed once, when it is cheaper a column
// than its factors). A restriction of the first to some of its cells is a SELECTION of its rows (an eigenvectors operator's 0-form rows: its vertex rows, read on the surface
// its solve was made on), never a copy of the operator.
#include "nxr/pipelines/operator_steps.h"

#include <algorithm>
#include <sstream>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include "nxr/expression/node.h"
#include "nxr/linear_algebra/linear_operator.h"
#include "source_flow_readers.h"

namespace nxr::pipelines::expression {

namespace ng = nxr::expression;
using nxr::expression::Json;
using RowMajor = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

namespace {

const char* const kCompose = "operators.compose";

std::vector<std::string> cell_parts(const std::string& cells) {
  std::vector<std::string> out;
  std::stringstream s(cells);
  for (std::string part; std::getline(s, part, '+');) out.push_back(part);
  return out;
}
const char* schema_value(ng::ValueType v) { return v == ng::ValueType::vector3 ? "vector3" : v == ng::ValueType::real ? "scalar" : ng::to_string(v); }
std::string ends(const ng::PortType& t) { return ng::print(t.domain) + " -> " + ng::print(t.target); }
Eigen::MatrixXd matrix_of(const ng::Array& a) {
  const std::vector<double> v = a.values();
  return Eigen::Map<const RowMajor>(v.data(), a.rows, a.cols);
}

struct Prepared {
  ng::Array first, second;
  std::string from_cell, to_cell, first_cells;
  bool lift = false;
};

ng::NodeSpec compose_node() {
  ng::NodeSpec n;
  n.name = kCompose;
  n.kind = ng::Kind::array;
  n.inputs = {{"first", "the operator applied first, A -> B (an eigenvectors operator is handed as its vertex rows: name first_cells 0)", false},
              {"second", "the operator applied second, B -> C: its source is the first's target (manifold and cells)", false}};
  n.outputs = {{"composed", "second ∘ first, A -> C: one operator, formed once at its smallest size", false}};
  n.parameters = {{"first_cells", Json(), "a restriction of the first's target to the cells of one rank, read as a selection of its rows (0: an eigenvectors operator's vertex rows, on the surface "
                                          "its solve was made on); null: the whole target",
                   "-", {"0"}, true}};
  n.traits = ng::node_traits(ng::TimeBehaviour::pointwise, ng::Precision::float64, ng::OutputPrecision::float64,
                             "once a run, in double, from the two operators handed over: one product (per component when the second reads vector3 and the first is scalar)");
  n.matches = "compute nxr::operators::compose and fuse (the dense product formed once when cheaper a column, m n <= m k + k n); the schema's composed operator (operator_factor: application order)";
  n.description = "the composition of two operators, first then second, checked from their attributes (the first's target is the second's source; value types by the product rule: a "
                  "scalar first under a vector3 second acts on each component, first ⊗ I3, never formed) and formed once as one operator: sizes [C x B]·[B x A], cost C·B·A "
                  "multiplications (3 C·B·A per component lift), stated in its provenance";
  n.plan = [](const ng::Types& in, const Json& p) {
    for (const char* k : {"first", "second"}) {
      if (!in.count(k)) ng::refuse(std::string(kCompose) + ": " + k + " is not given");
      if (in.at(k).cls != ng::PortClass::operator_) ng::refuse(std::string(kCompose) + ": " + k + " is not an operator");
    }
    const ng::PortType& f = in.at("first");
    const ng::PortType& s = in.at("second");
    const std::string first_cells = p.contains("first_cells") && p["first_cells"].is_string() ? p["first_cells"].get<std::string>() : std::string();
    const bool eigenvectors = f.quantity == "eigenvectors";
    // the runner hands an eigenvectors operator as its vertex rows (the Hodge-Dirac package); its 1- and 2-form rows are never read here
    if (eigenvectors && first_cells != "0")
      ng::refuse(std::string(kCompose) + ": first is an eigenvectors operator (" + ends(f) + ", cells 0 -> " + f.target.cells + "): name first_cells 0 (its vertex rows, a selection)");
    if (!eigenvectors && !first_cells.empty())
      ng::refuse(std::string(kCompose) + ": first_cells restricts an eigenvectors operator's rows only (its vertex rows); first is " + (f.quantity.empty() ? std::string("an operator") : f.quantity));
    if (f.typed && !first_cells.empty()) {
      const std::vector<std::string> parts = cell_parts(f.target.cells);
      if (std::find(parts.begin(), parts.end(), first_cells) == parts.end())
        ng::refuse(std::string(kCompose) + ": first_cells " + first_cells + " is not among the first's target cells " + f.target.cells);
    }
    const bool lift = f.from_value == ng::ValueType::real && f.value == ng::ValueType::real && s.from_value == ng::ValueType::vector3;
    if (f.typed && s.typed) {
      const std::string meet = first_cells.empty() ? f.target.cells : first_cells;
      if (meet != s.domain.cells)
        ng::refuse(std::string(kCompose) + ": the first maps to cells " + meet + " of " + ng::print(f.target) + ", the second maps from cells " + s.domain.cells + " of " + ng::print(s.domain) +
                   ": they do not meet");
      // an eigenvectors operator's target is its triangulation; its vertex rows lie on the surface the solve was made on, which the rows relate by ids at preparation
      bool same = eigenvectors || f.target.factors.size() == s.domain.factors.size();
      for (std::size_t i = 0; !eigenvectors && same && i < f.target.factors.size(); ++i) same = ng::same(f.target.factors[i], s.domain.factors[i]);
      if (!same) ng::refuse(std::string(kCompose) + ": the first maps to " + ng::print(f.target) + ", the second maps from " + ng::print(s.domain) + ": not the same manifold");
    }
    for (const ng::PortType* t : {&f, &s})
      if (t->value == ng::ValueType::complex || t->from_value == ng::ValueType::complex || t->complex_parts)
        ng::refuse(std::string(kCompose) + ": a complex operator (" + ends(*t) + "): the operators handed to a node are real");
    if (!lift && f.value != s.from_value)
      ng::refuse(std::string(kCompose) + ": the first gives " + schema_value(f.value) + ", the second reads " + schema_value(s.from_value) + " (only a scalar first under a vector3 second meets, on each component)");
    ng::Planned out;
    ng::PortType t;
    t.cls = ng::PortClass::operator_;
    t.facts["cls"] = "operator";
    t.typed = f.typed && s.typed;
    t.domain = f.domain;
    t.target = s.target;
    t.from_value = lift ? ng::ValueType::vector3 : f.from_value;
    t.value = s.value;
    t.facts["attributes"] = Json{{"from_cells", f.domain.cells}, {"to_cells", s.target.cells}, {"value_type", schema_value(t.value)}, {"from_value_type", schema_value(t.from_value)}};
    out.out["composed"] = t;
    return out;
  };
  n.prepare = [](const ng::Types& in, const ng::Arrays& c, const Json& p, ng::Shared&) {
    Prepared pr;
    for (const char* k : {"first", "second"}) {
      const auto it = c.find(k);
      if (it == c.end() || it->second.meta.value("placeholder", false)) ng::refuse(std::string(kCompose) + ": " + k + " was not handed over");
    }
    pr.first = c.at("first");
    pr.second = c.at("second");
    pr.first_cells = p.contains("first_cells") && p["first_cells"].is_string() ? p["first_cells"].get<std::string>() : std::string();
    pr.from_cell = in.count("first") && !in.at("first").domain.cells.empty() ? in.at("first").domain.cells : "0";
    pr.to_cell = in.count("second") && !in.at("second").target.cells.empty() ? in.at("second").target.cells : "0";
    pr.lift = pr.first.meta.value("hodge", false) ? pr.second.meta.value("from_value_type", std::string("scalar")) == "vector3"
                                                   : pr.first.meta.value("from_value_type", std::string("scalar")) == "scalar" && pr.first.meta.value("to_value_type", std::string("scalar")) == "scalar" &&
                                                         pr.second.meta.value("from_value_type", std::string("scalar")) == "vector3";
    if (pr.first_cells == "0" && !pr.first.meta.value("hodge", false)) ng::refuse(std::string(kCompose) + ": first_cells 0: first was not handed as an eigenvectors operator's vertex rows");
    return std::any(std::move(pr));
  };
  n.run = [](const std::any& prepared, const ng::Arrays&) {
    namespace op = nxr::operators;
    const Prepared& pr = std::any_cast<const Prepared&>(prepared);
    const std::int64_t comps = pr.lift ? 3 : 1;
    const ng::Array& S = pr.second;
    const Eigen::MatrixXd second = matrix_of(S);                                    // [C x comps·B]
    const bool hodge = pr.first.meta.value("hodge", false);
    // the first [B x A]: an eigenvectors operator's vertex rows (the package's potentials, mode-major [K x V], transposed), or the operator as handed
    Eigen::MatrixXd first = hodge ? Eigen::MatrixXd(matrix_of(pr.first).transpose()) : matrix_of(pr.first);
    if (hodge) {   // the package carries a coexact mode's stream function (from its 2-form rows); its stored 0-form rows are zero, and those are what is composed
      const std::vector<int> kind = pr.first.meta.value("kind", std::vector<int>());
      for (std::size_t k = 0; k < kind.size() && static_cast<Eigen::Index>(k) < first.cols(); ++k) if (kind[k] == 2) first.col(static_cast<Eigen::Index>(k)).setZero();
    }
    const std::int64_t A = first.cols(), B = first.rows(), C = second.rows();
    std::vector<std::int64_t> column(static_cast<std::size_t>(B));                 // the second's source element each of the first's target rows reads (-1: none)
    std::string meeting = "the first's target rows are the second's source elements, in order";
    if (hodge) {
      // THE GLUE IS A SELECTION: each vertex of the package's surface reads its vertex of the second's source surface (by ids: the package's input surface, a component of
      // it, or its own glued surface; the bridge vertices read none). The rule reads only the surface's id and its vertex count from this header.
      ng::Array header;
      header.rows = 3 * (S.cols / comps);
      header.cols = C;
      header.meta = Json{{"name", S.meta.value("name", std::string())}, {"to_value_type", "vector3"}, {"to_manifold_id", S.meta.value("from_manifold_id", std::string())}};
      std::vector<std::int32_t> rows(static_cast<std::size_t>(C));
      for (std::int64_t i = 0; i < C; ++i) rows[static_cast<std::size_t>(i)] = static_cast<std::int32_t>(i);
      header.meta["channels"] = rows;
      const KernelSelection sel = kernel_rows_for_package(header, pr.first, kCompose);
      column = sel.source_vertex;
      meeting = "the package's vertices on the second's source surface: " + sel.description;
    } else {
      if (S.cols != comps * B)
        ng::refuse(std::string(kCompose) + ": the first has " + std::to_string(B) + " target rows, the second " + std::to_string(S.cols) + " source columns (" + std::to_string(comps) + " a source element): they do not meet");
      for (std::int64_t b = 0; b < B; ++b) column[static_cast<std::size_t>(b)] = b;
    }
    // per component c (one, or x y z): the second's columns of c at the meeting elements [C x B], composed with the first [B x A] by compute's operator algebra
    const op::Space from{"from", "0", op::ValueType::real, std::nullopt, A, nullptr}, meet{"meet", "0", op::ValueType::real, std::nullopt, B, nullptr}, to{"to", "0", op::ValueType::real, std::nullopt, C, nullptr};
    const op::LinearOperator inner = op::dense(first, from, meet);
    Eigen::MatrixXd composed(C, comps * A);
    std::vector<std::string> record;
    for (std::int64_t c = 0; c < comps; ++c) {
      Eigen::MatrixXd part = Eigen::MatrixXd::Zero(C, B);
      for (std::int64_t b = 0; b < B; ++b)
        if (column[static_cast<std::size_t>(b)] >= 0) part.col(b) = second.col(comps * column[static_cast<std::size_t>(b)] + c);
      std::vector<std::string> lines;
      const op::LinearOperator fused = op::fuse(op::compose(op::dense(std::move(part), meet, to), inner), &lines);
      Eigen::MatrixXd product;
      if (const Eigen::MatrixXd* formed = fused.form().realMatrix()) product = *formed;
      else {   // the factors are cheaper a column than their product (m n > m k + k n): stored formed as asked, and said
        product = fused.apply(Eigen::MatrixXcd::Identity(A, A)).real();
        lines.push_back("the factors are cheaper a column than their product [" + std::to_string(C) + " x " + std::to_string(A) + "]: formed as asked");
      }
      for (std::int64_t a = 0; a < A; ++a) composed.col(comps * a + c) = product.col(a);
      if (c == 0) record = lines;
    }
    const double multiplications = static_cast<double>(comps) * static_cast<double>(C) * static_cast<double>(B) * static_cast<double>(A);
    const Json sizes = Json{{"first", Json::array({B, A})}, {"second", Json::array({C, comps * B})}, {"composed", Json::array({C, comps * A})},
                            {"multiplications", multiplications}, {"rank_at_most", std::min<std::int64_t>(C, comps * std::min(A, B))},
                            {"order", pr.lift ? "per component c: (the second's columns of c) · first; first ⊗ I3 [3B x 3A] is never formed (it would cost 3 times the multiplications)"
                                              : "second · first, once"}};
    const std::string first_name = pr.first.meta.value("name", std::string()), second_name = S.meta.value("name", std::string());
    ng::Array out;
    out.rows = C;
    out.cols = comps * A;
    out.data.resize(static_cast<std::size_t>(C * comps * A));
    Eigen::Map<RowMajor>(out.data.data(), C, comps * A) = composed;
    out.meta["name"] = first_name + "+" + second_name;
    out.meta["describe"] = Json{
        {"description", "the composition " + second_name + " ∘ " + first_name + (hodge ? " (its vertex rows)" : std::string()) + ": [" + std::to_string(C) + " x " + std::to_string(comps * A) + "]" +
                            (pr.lift ? ", columns 3a+c: each source element's x y z" : std::string())},
        {"precision", "float64"},
        {"from_value_type", pr.lift ? "vector3" : pr.first.meta.value("from_value_type", std::string("scalar"))},
        {"to_value_type", S.meta.value("to_value_type", std::string("scalar"))},
        {"from_cell", pr.from_cell},
        {"to_cell", pr.to_cell},
        {"params", Json{{"factors", Json::array({Json{{"applied", 0}, {"name", first_name}, {"id", pr.first.meta.value("id", std::string())}, {"rows", hodge ? "the vertex rows (cells 0)" : "all"}},
                                                 Json{{"applied", 1}, {"name", second_name}, {"id", S.meta.value("id", std::string())}}})},
                        {"meeting", meeting}, {"sizes", sizes}, {"fusion", record}}}};
    return ng::Arrays{{"composed", std::move(out)}};
  };
  return n;
}

}  // namespace

void register_operator_nodes() {
  ng::Registry& r = ng::registry();
  for (ng::NodeSpec n : {compose_node()})
    if (!r.find(n.name)) r.add(std::move(n));
}

}  // namespace nxr::pipelines::expression
