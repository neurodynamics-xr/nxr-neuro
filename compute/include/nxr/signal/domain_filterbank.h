#pragma once
// nxr::spectral::domainfilterbank — A FILTERBANK ON GIVEN DOMAINS (L-F01 filterbank design, L-M13 gains, L-B02 analysis): one of the three filterbanks (graph, time,
// joint) on the domain of each factor, one filter per grid level. PURE MATHS on numbers and arrays: the domains are stated by the caller (a manifold's grid reads
// them from its attributes); nothing is read from a stored object. Built on the existing graphfilterbank, timefilterbank and jointfilterbank; no second design.
//
// A factor's DOMAIN: a line's frequency [0, Nyquist]; a surface's eigenvalue of the pencil (L, star0), [0, 4 pi n / measure] (Weyl); a graph manifold's, [0, Gershgorin's
// bound]; its grid's levels in a mode with each level's scale (the top of the band it stands for), ascending.
// ONE FILTER PER GRID LEVEL: the Meyer frame's edges are the levels' scales but the finest's (the finest level's filter is the open-ended top member); a uniform mode's
// level j: edges {s_j}, its filter and the top filter (level -1) above it. An eigenvalue factor: graphfilterbank::dyadic(edges, each edge's half-width the stated one or
// half the narrower neighbouring span, so the frame stays tight when levels are closer than an octave); a line: the time filterbank's Meyer frame on its own grid
// (nfft its count, fs twice its Nyquist); a product of an eigenvalue factor and a line: jointfilterbank::make of the two. ONE GRID LEVEL (or a uniform mode's level at
// the domain's top) gives a ONE-MEMBER bank, the all-pass filter [0, top]: a filterbank with one member is a filter.
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <Eigen/Core>

#include "nxr/signal/graphfilterbank.h"
#include "nxr/signal/jointfilterbank.h"
#include "nxr/signal/timefilterbank.h"

namespace nxr::spectral::domainfilterbank {

struct FilterDomain {
  std::string kind;                 // line | surface | graph
  std::string coordinate;           // frequency (Hz) | eigenvalue
  double top = 0;                   // the domain is [0, top]
  std::int64_t count = 0;           // a line's samples (its time bank's grid)
  std::string mode = "dyadic";      // dyadic | uniform
  std::vector<int> levels;          // the grid's levels in the mode, by ascending scale
  std::vector<double> scales;       // each level's scale, ascending (> 0)
  std::string source = "rows";      // where the structure came from: "rows", or what was computed
};
/** one level of a grid's stated structure: its index, its scale (the top of the band it stands for) and its size (the samples or vertices of a grid cell) */
struct GridLevelStated {
  int level = 0;
  double scale = 0;
  double size = 0;
};
/** THE DOMAIN A GRID'S STATED STRUCTURE GIVES a factor: a line's (`kind` "line") is the frequency [0, Nyquist] with Nyquist = scale x size of the LAST level stated (a
 *  level k stands for 1 / (2 2^k dt), 2^k samples a cell) and `count` = round(`measure` x 2 x Nyquist) samples; any other kind's is the eigenvalue [0, `lambdaMax`]. The levels
 *  are kept by ascending scale. std::invalid_argument for a line with no `measure` or another kind with no `lambdaMax`, or no level. */
FilterDomain domainOfGridStructure(const std::string& kind, const std::string& mode, const std::string& source, const std::vector<GridLevelStated>& levels,
                                   std::optional<double> measure, std::optional<double> lambdaMax);
struct Filterbank {
  std::vector<FilterDomain> domains;
  std::vector<std::vector<int>> levels;   // each factor's filters' grid levels, in its bank's member order (-1: above the uniform mode's level)
  std::optional<graphfilterbank::GraphFilterbank> graph;
  std::optional<timefilterbank::TimeFilterbank> time;
  std::optional<jointfilterbank::JointFilterbank> joint;   // a product's: an atom a (graph, time) pair, the graph member fastest
  int graphFactor = -1, timeFactor = -1;  // which factor each bank is (-1: none)
  std::int64_t size() const;
  std::vector<int> filtersOf(std::int64_t atom) const;               // an atom's filter in each factor
  std::vector<int> levelsOf(std::int64_t atom) const;                // an atom's grid level in each factor
  std::int64_t atomOf(const std::vector<int>& filters) const;        // the atom of one filter in each factor
  std::vector<std::int64_t> atomsAt(const std::vector<int>& levels) const;   // the atoms of one grid level in each factor, ascending
};
/** the banks on given domains (one factor, or an eigenvalue factor and a line); std::invalid_argument with the reason. The Meyer transition half-width (octaves) has no default:
 *  a (Meyer) bank refuses to be made without one. */
Filterbank filterbank_on(const std::vector<FilterDomain>& domains, std::optional<double> halfWidth = std::nullopt);
/** the gains of the filters (atoms) wanted, `members` in the order given (default: every one), on the product of the factors' points: [prod points x members],
 *  the first factor fastest on the points; only those filters are evaluated */
Eigen::MatrixXd filterbank_gains(const Filterbank& bank, const std::vector<Eigen::VectorXd>& coordinates,
                                 const std::optional<std::vector<std::int64_t>>& members = std::nullopt);
/** FILTER, ANALYSIS AND SYNTHESIS IN THE SPECTRAL FORM (the default): a field's coefficients on the factors' spectral points (a surface's stored modes at their
 *  eigenvalues, a line's stored FFT bins at their frequencies; a product's points the first factor fastest), [points x columns], real or complex.
 *  filterbank_analysis: one block a filter wanted (default: every one), W_m = g_m (.) C, the bank's members an axis; one filter is a FILTER.
 *  filterbank_synthesis: C = sum over EVERY filter m of d_m (.) W_m, d_m = g_m / sum_m' g_m'^2 the canonical dual (0 where no filter covers the point): exact where the
 *  bank covers, so filterbank_synthesis(filterbank_analysis(C)) = C there. The cell forms (the Chebyshev series in the operator, taps in time) are the
 *  banks' own transforms (gwt, igwt; wt, iwt) on the bank's members. std::invalid_argument on sizes that disagree. */
std::vector<Eigen::MatrixXcd> filterbank_analysis(const Filterbank& bank, const std::vector<Eigen::VectorXd>& coordinates, const Eigen::MatrixXcd& coefficients,
                                                  const std::optional<std::vector<std::int64_t>>& members = std::nullopt);
Eigen::MatrixXcd filterbank_synthesis(const Filterbank& bank, const std::vector<Eigen::VectorXd>& coordinates, const std::vector<Eigen::MatrixXcd>& blocks);

}  // namespace nxr::spectral::domainfilterbank
