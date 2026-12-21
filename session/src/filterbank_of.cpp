// A manifold's filterbank (nxr/session/grid_of.h): the three filterbanks with their arguments read from the grid.
#include "nxr/session/grid_of.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace nxr::session {

namespace fb = nxr::spectral::graphfilterbank;
using nxr::io::Json;
namespace tf = nxr::spectral::timefilterbank;
namespace jf = nxr::spectral::jointfilterbank;

namespace {
constexpr double kInfinity = std::numeric_limits<double>::infinity();

// the factors in the order of an atom's index: the graph member fastest (the joint bank's order)
std::vector<int> strideOrder(const Filterbank& b) {
  std::vector<int> out;
  if (b.graphFactor >= 0) out.push_back(b.graphFactor);
  if (b.timeFactor >= 0) out.push_back(b.timeFactor);
  return out;
}
}  // namespace

std::int64_t Filterbank::size() const {
  std::int64_t s = levels.empty() ? 0 : 1;
  for (const auto& l : levels) s *= static_cast<std::int64_t>(l.size());
  return s;
}

std::vector<int> Filterbank::filtersOf(std::int64_t atom) const {
  if (atom < 0 || atom >= size()) throw std::invalid_argument("filterbank: no atom " + std::to_string(atom) + " (" + std::to_string(size()) + " atoms)");
  std::vector<int> out(levels.size());
  for (const int f : strideOrder(*this)) {
    const auto n = static_cast<std::int64_t>(levels[static_cast<std::size_t>(f)].size());
    out[static_cast<std::size_t>(f)] = static_cast<int>(atom % n);
    atom /= n;
  }
  return out;
}

std::vector<int> Filterbank::levelsOf(std::int64_t atom) const {
  std::vector<int> f = filtersOf(atom);
  for (std::size_t i = 0; i < f.size(); ++i) f[i] = levels[i][static_cast<std::size_t>(f[i])];
  return f;
}

std::int64_t Filterbank::atomOf(const std::vector<int>& filters) const {
  if (filters.size() != levels.size()) throw std::invalid_argument("filterbank: an atom names one filter in each of the " + std::to_string(levels.size()) + " factors");
  std::int64_t atom = 0, stride = 1;
  for (const int f : strideOrder(*this)) {
    const auto n = static_cast<int>(levels[static_cast<std::size_t>(f)].size());
    const int i = filters[static_cast<std::size_t>(f)];
    if (i < 0 || i >= n) throw std::invalid_argument("filterbank: factor " + std::to_string(f) + " has no filter " + std::to_string(i));
    atom += i * stride;
    stride *= n;
  }
  return atom;
}

std::vector<std::int64_t> Filterbank::atomsAt(const std::vector<int>& at) const {
  if (at.size() != levels.size()) throw std::invalid_argument("filterbank: name one grid level in each of the " + std::to_string(levels.size()) + " factors");
  std::vector<std::vector<int>> each(levels.size());
  for (std::size_t f = 0; f < levels.size(); ++f)
    for (std::size_t i = 0; i < levels[f].size(); ++i)
      if (levels[f][i] == at[f]) each[f].push_back(static_cast<int>(i));
  std::vector<std::int64_t> out;
  for (const auto& e : each) if (e.empty()) return out;
  std::vector<std::size_t> k(each.size(), 0);
  while (true) {
    std::vector<int> filters;
    for (std::size_t f = 0; f < each.size(); ++f) filters.push_back(each[f][k[f]]);
    out.push_back(atomOf(filters));
    std::size_t f = 0;
    while (f < each.size() && ++k[f] == each[f].size()) k[f++] = 0;
    if (f == each.size()) break;
  }
  std::sort(out.begin(), out.end());
  return out;
}

Filterbank filterbank_on(const std::vector<FilterDomain>& domains, std::optional<double> halfWidthOption) {
  if (domains.empty() || domains.size() > 2) throw std::invalid_argument("filterbank: one factor, or a product of an eigenvalue factor and a line");
  if (!halfWidthOption) throw std::invalid_argument("filterbank: a meyer filterbank states its half-width (octaves, positive): it has no default");
  if (!(*halfWidthOption > 0)) throw std::invalid_argument("filterbank: the half-width must be positive");
  const double halfWidth = *halfWidthOption;
  Filterbank bank;
  bank.domains = domains;
  for (std::size_t i = 0; i < domains.size(); ++i) {
    const FilterDomain& d = domains[i];
    const std::size_t n = d.levels.size();
    if (n == 0 || d.scales.size() != n) throw std::invalid_argument("filterbank: the domain needs one scale a grid level (" + std::to_string(n) + " levels)");
    if (!(d.top > 0)) throw std::invalid_argument("filterbank: the domain's top must be positive");
    if (d.mode != "dyadic" && d.mode != "uniform") throw std::invalid_argument("filterbank: no mode '" + d.mode + "' (dyadic | uniform)");
    // the edges: the levels' scales but the finest's; the finest level's filter is the frame's open-ended top member
    std::vector<double> edges;
    std::vector<int> levelOf;
    // one grid level (or a uniform mode's level at the top): no edge, a one-member bank, the all-pass filter [0, top] (a filterbank with one member is a filter)
    if (d.mode == "uniform") {
      const bool top = !(d.scales.front() < d.top * (1 - 1e-12));
      if (!top) edges = {d.scales.front()};
      levelOf = top ? std::vector<int>{d.levels.front()} : std::vector<int>{d.levels.front(), -1};
    } else {
      edges.assign(d.scales.begin(), d.scales.end() - 1);
      levelOf = d.levels;
    }
    for (std::size_t k = 0; k < edges.size(); ++k)
      if (!(edges[k] > 0) || (k && !(edges[k] > edges[k - 1]))) throw std::invalid_argument("filterbank: the levels' scales must be positive and ascending");
    bank.levels.push_back(levelOf);
    if (d.coordinate == "eigenvalue") {
      if (bank.graphFactor >= 0) throw std::invalid_argument("filterbank: a product of two eigenvalue factors has no joint filterbank");
      // each edge's half-width: the stated one, or half the narrower neighbouring span (octaves), so transitions never overlap
      auto span = [&](std::size_t b) { return (b == 0 || b == edges.size()) ? kInfinity : std::log2(edges[b] / edges[b - 1]); };
      std::vector<double> widths;
      for (std::size_t k = 0; k < edges.size(); ++k) widths.push_back(std::min({halfWidth, span(k) / 2, span(k + 1) / 2}));
      bank.graph = fb::dyadic(edges, widths);
      bank.graphFactor = static_cast<int>(i);
    } else if (d.coordinate == "frequency") {
      if (bank.timeFactor >= 0) throw std::invalid_argument("filterbank: a product of two lines has no joint filterbank");
      if (d.count < 1) throw std::invalid_argument("filterbank: a line needs its count of samples");
      tf::Design design(tf::Family::Meyer, 1.0, tf::Sides::Analytic);
      design.edges = edges;
      design.oneFilter = edges.empty();
      design.halfWidth = halfWidth;
      bank.time = tf::timeBank(design, static_cast<std::size_t>(d.count), 2 * d.top);
      bank.timeFactor = static_cast<int>(i);
    } else {
      throw std::invalid_argument("filterbank: no coordinate '" + d.coordinate + "' (frequency | eigenvalue)");
    }
  }
  if (bank.graph && bank.time) bank.joint = jf::make(*bank.graph, *bank.time);
  return bank;
}

Eigen::MatrixXd filterbank_gains(const Filterbank& bank, const std::vector<Eigen::VectorXd>& coordinates, const std::optional<std::vector<std::int64_t>>& members) {
  if (coordinates.size() != bank.levels.size()) throw std::invalid_argument("filterbank: one coordinate a factor");
  std::vector<std::int64_t> chosen;
  if (members) chosen = *members;
  else for (std::int64_t m = 0; m < bank.size(); ++m) chosen.push_back(m);
  for (const auto m : chosen)
    if (m < 0 || m >= bank.size()) throw std::invalid_argument("filterbank: no filter " + std::to_string(m) + " (" + std::to_string(bank.size()) + " filters)");
  const auto cols = static_cast<Eigen::Index>(chosen.size());
  if (!bank.joint) {   // one factor: only the chosen members' gains are evaluated
    const Eigen::VectorXd& x = coordinates[0];
    Eigen::MatrixXd G(x.size(), cols);
    for (Eigen::Index j = 0; j < cols; ++j) {
      const auto m = static_cast<std::size_t>(chosen[static_cast<std::size_t>(j)]);
      for (Eigen::Index k = 0; k < x.size(); ++k) G(k, j) = bank.graph ? bank.graph->members[m].gain(x(k)) : bank.time->members[m].gain(x(k));
    }
    return G;
  }
  const Eigen::VectorXd& lambda = coordinates[static_cast<std::size_t>(bank.graphFactor)];
  const Eigen::VectorXd& f = coordinates[static_cast<std::size_t>(bank.timeFactor)];
  const jf::Plane plane{fb::gains(*bank.graph, lambda), tf::gains(*bank.time, f), f};   // the factors' gains: [K x graph filters], [F x time filters]
  Eigen::MatrixXd G(lambda.size() * f.size(), cols);
  for (Eigen::Index j = 0; j < cols; ++j) {
    Eigen::MatrixXd W = jf::jointfilters(*bank.joint, plane, lambda, static_cast<int>(chosen[static_cast<std::size_t>(j)])).real();   // [lambda x f]
    if (bank.graphFactor != 0) W.transposeInPlace();                               // the first factor fastest
    G.col(j) = Eigen::Map<const Eigen::VectorXd>(W.data(), W.size());
  }
  return G;
}

std::vector<Eigen::MatrixXcd> filterbank_analysis(const Filterbank& bank, const std::vector<Eigen::VectorXd>& coordinates, const Eigen::MatrixXcd& coefficients,
                                                  const std::optional<std::vector<std::int64_t>>& members) {
  const Eigen::MatrixXd G = filterbank_gains(bank, coordinates, members);
  if (coefficients.rows() != G.rows()) throw std::invalid_argument("filterbank analysis: the coefficients have " + std::to_string(coefficients.rows()) + " rows, the factors' points are " + std::to_string(G.rows()));
  std::vector<Eigen::MatrixXcd> W;
  for (Eigen::Index m = 0; m < G.cols(); ++m) W.emplace_back(Eigen::VectorXcd(G.col(m).cast<std::complex<double>>()).asDiagonal() * coefficients);
  return W;
}

Eigen::MatrixXcd filterbank_synthesis(const Filterbank& bank, const std::vector<Eigen::VectorXd>& coordinates, const std::vector<Eigen::MatrixXcd>& blocks) {
  const Eigen::MatrixXd G = filterbank_gains(bank, coordinates);
  if (static_cast<Eigen::Index>(blocks.size()) != G.cols()) throw std::invalid_argument("filterbank synthesis: one block a filter (" + std::to_string(G.cols()) + " filters, " + std::to_string(blocks.size()) + " blocks)");
  const Eigen::VectorXd S = G.rowwise().squaredNorm();                 // the frame operator at each point
  const double floor = 1e-12 * (S.size() ? S.maxCoeff() : 0.0);
  Eigen::MatrixXcd C = Eigen::MatrixXcd::Zero(G.rows(), blocks.empty() ? 0 : blocks[0].cols());
  for (Eigen::Index m = 0; m < G.cols(); ++m) {
    const Eigen::MatrixXcd& w = blocks[static_cast<std::size_t>(m)];
    if (w.rows() != C.rows() || w.cols() != C.cols()) throw std::invalid_argument("filterbank synthesis: every block is [points x columns]");
    const Eigen::VectorXd dual = (S.array() > floor).select(G.col(m).array() / S.array(), 0.0);
    C += Eigen::VectorXcd(dual.cast<std::complex<double>>()).asDiagonal() * w;
  }
  return C;
}

namespace {
FilterDomain domain_of(const Json& st, const grid::GridMode& mode) {
  FilterDomain d;
  d.kind = st.at("kind").get<std::string>();
  d.mode = mode.kind;
  d.source = st.value("source", std::string("rows"));
  std::vector<std::pair<double, int>> levels;   // (scale, level), ascending by scale
  double nyquist = 0;
  for (const auto& l : st.at("levels")) {
    levels.emplace_back(l.at("scale").get<double>(), l.at("level").get<int>());
    nyquist = l.at("scale").get<double>() * l.at("size").get<double>();   // a line's level k: 1 / (2 2^k dt), 2^k samples a grid cell
  }
  std::sort(levels.begin(), levels.end());
  for (const auto& [scale, level] : levels) { d.scales.push_back(scale); d.levels.push_back(level); }
  if (d.kind == "line") { d.coordinate = "frequency"; d.top = nyquist; d.count = std::llround(st.at("measure").get<double>() * 2 * nyquist); }
  else { d.coordinate = "eigenvalue"; d.top = st.at("lambda_max").get<double>(); }
  return d;
}
}  // namespace

Filterbank filterbank_of(const std::shared_ptr<io::classes::Manifold>& m, const grid::GridMode& mode, std::optional<double> halfWidth) {
  const Json st = structure_of(m, mode);
  std::vector<FilterDomain> domains;
  if (st.at("kind") == "product") for (const auto& f : st.at("factors")) domains.push_back(domain_of(f, mode));
  else domains.push_back(domain_of(st, mode));
  return filterbank_on(domains, halfWidth);
}

}  // namespace nxr::session
