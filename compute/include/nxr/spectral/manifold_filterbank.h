#pragma once
// nxr::spectral::manifoldfilterbank — THE FILTERBANK OF A MANIFOLD: a bank designed on the manifold's own spectral domain, one band per grid level.
//
// PURE MATHS: the domain is handed in (the session layer reads it from the manifold's rows: nxr/session/filterbank_of.h); no array, no mesh.
//
//   THE DOMAIN of a factor (Domain): its coordinate and [0, top]: a line's frequency, [0, Nyquist]; a surface's eigenvalue of the pencil (L, ⋆0),
//     [0, 4 pi n / measure] by Weyl's law; a graph manifold's eigenvalue, [0, Gershgorin's bound]. Its grid's levels in a mode, each with the top of
//     the band it stands for (`scales`, ascending): a line's level k the frequency 1 / (2 2^k dt); a surface's level the Weyl eigenvalue of its
//     occupied grid cells.
//   THE BANDS (FactorBank), by default ONE BAND PER GRID LEVEL of the mode (ratio 2, ratio 4, uniform), its edges the grid's own level bands:
//     the coarsest level's band [0, s_0]; level i's band [s_(i-1), s_i]; THE TOP BAND, the finest level's, is open-ended: [s_(n-2), infinity). The
//     domain's top (Weyl's 4 pi n / measure, which is not an edge of any tree level when n is not a power of two) is never an edge: the top band
//     takes everything above the next coarser level's scale, the pencil's spectrum above Weyl's top included. A uniform mode has one level j: its
//     band [0, s_j] and the top band [s_j, infinity) (the band above the mode's level, `level` = -1); a level whose scale is the top: one band, all-pass.
//     `voices` > 1 splits each band between two finite edges into round(voices x its octaves) bands at log-spaced edges (each keeps its level).
//   SHAPES: meyer (the default): sin of the rise, cos of the fall (timefilterbank::meyerBand), each edge with its own transition half-width in
//     octaves, the stated one (1/3) or, where two neighbouring bands are narrower, half the narrower's span, so transitions never overlap and the
//     bank is a TIGHT frame, sum of g^2 = 1 on [0, infinity). gaussian: a Gaussian on each band (timefilterbank::morletBand: arithmetic centre, its width
//     the full width at half maximum; the coarsest centred on 0), constant Q, not tight. gabor: constant bandwidth w = the mode's coarsest level's
//     scale / voices, Gaussians of full width at half maximum w centred at 0, w, 2w, ... up to the top, each band's level the mode's level whose band
//     holds its centre (the -1 above the uniform mode's level); not tight.
//   A PRODUCT (Filterbank): the product of its factors' banks; an ATOM is a pair (a band of each factor), the first factor fastest; with one band a
//     level, one atom a joint grid level pair. atom -> bands and levels, and levels -> atoms, are lookups of the bank (one index for gains, grid and cells).
//
// COVERAGE AND APPLICATION (a surface's or a graph manifold's bank through its stored modes, often truncated at lambda_K < top):
//   coverage(band) = the fraction of the band's gain energy, the integral of g^2 over [0, top] (Weyl's density is uniform in the eigenvalue on a surface),
//   that lies within [0, lambda_K]. apply() gives one LinearOperator a band, its ROUTE stated: `modes` (synthesis . diagonal(g(lambda_k)) . analysis,
//   linear_forms.h) when the band's gain vanishes above lambda_K (its support ends at or below lambda_K) or the modes are complete; else the
//   announced fallback, `chebyshev`, g(M^-1 L) by its Chebyshev series on [0, the pencil's largest eigenvalue] (the polynomial form; no eigensolve),
//   its sup-norm gain error stated; or, when asked (Beyond::refuse), refused with the reason. A band is never dropped and never applied by modes it
//   reaches beyond.
#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "nxr/operators/linear_operator.h"
#include "nxr/spectral/surface/graphtransforms.h"
#include "nxr/spectral/surface/mode_spectrum.h"

namespace nxr::spectral::manifoldfilterbank {

/** one factor's spectral domain and its grid's levels in a mode */
struct Domain {
  std::string kind;                 // line | surface | graph
  std::string coordinate;           // frequency (Hz) | eigenvalue (of the pencil (L, star0))
  double top = 0;                   // the domain is [0, top]
  std::string mode = "dyadic";      // dyadic | uniform
  std::vector<int> levels;          // the grid's levels in the mode, ordered by ascending scale
  std::vector<double> scales;       // the top of each level's band, ascending (> 0)
  std::string source = "rows";      // where the structure came from: "rows", or what was computed
};

enum class Shape { meyer, gaussian, gabor };
Shape shapeOf(const std::string& name);   // "meyer" | "gaussian" | "gabor"; std::invalid_argument naming them
const char* shapeName(Shape shape);

struct Options {
  Shape shape = Shape::meyer;
  int voices = 1;                   // bands per octave inside a band between two finite edges (meyer, gaussian); gabor: the bandwidth divided by it
  double halfWidth = 1.0 / 3.0;     // meyer: the transition half-width in octaves where the neighbouring bands allow it
};

struct Band {
  int level = 0;                    // the grid level the band belongs to (-1: above the uniform mode's level)
  double lo = 0, hi = 0;            // the nominal band on the coordinate (hi = infinity: the top band)
  double supportLo = 0, supportHi = 0;   // where the gain is not zero (gaussian, gabor: 8 standard deviations, below 1.3e-14 of the peak beyond)
  graphtransforms::Gain gain;
};

struct FactorBank {
  Domain domain;
  Shape shape = Shape::meyer;
  int voices = 1;
  std::vector<double> edges;        // meyer: the band edges, ascending
  std::vector<double> halfWidths;   // meyer: each edge's transition half-width, octaves
  double bandwidth = std::numeric_limits<double>::quiet_NaN();   // gabor
  bool tight = false;               // meyer: sum of g^2 = 1 on [0, infinity)
  std::vector<Band> bands;
  int size() const { return static_cast<int>(bands.size()); }
  /** the bands of a grid level, ascending */
  std::vector<int> bandsAt(int level) const;
};

/** the bank on one factor's domain; std::invalid_argument with the reason (no level, scales not ascending, a shape the mode has no rule for) */
FactorBank design(const Domain& domain, const Options& options = {});

/** a manifold's bank: one factor bank, or a product's (an atom a pair of bands, the first factor fastest) */
struct Filterbank {
  std::vector<FactorBank> factors;
  std::int64_t size() const;
  /** an atom's band in each factor */
  std::vector<int> bandsOf(std::int64_t atom) const;
  /** an atom's grid level in each factor */
  std::vector<int> levelsOf(std::int64_t atom) const;
  /** the atom of one band in each factor */
  std::int64_t atomOf(const std::vector<int>& bands) const;
  /** the atoms of one grid level in each factor, ascending (one with one band a level) */
  std::vector<std::int64_t> atomsAt(const std::vector<int>& levels) const;
};
Filterbank design(const std::vector<Domain>& domains, const Options& options = {});

/** every band's gain at each point of the coordinate: [points x bands] */
Eigen::MatrixXd gains(const FactorBank& bank, const Eigen::VectorXd& coordinate);
/** every atom's gain on the product of the factors' points: [prod points x atoms], the first factor fastest on both */
Eigen::MatrixXd gains(const Filterbank& bank, const std::vector<Eigen::VectorXd>& coordinates);

/** each band's coverage: the fraction of its gain energy on [0, top] within [0, solvedTop] */
std::vector<double> coverage(const FactorBank& bank, double solvedTop);

enum class Route { modes, chebyshev };
enum class Beyond { chebyshev, refuse };
const char* routeName(Route route);

/** the solved (often truncated) modes: their analysis and synthesis and the eigenvalue of each kept mode, in the same order */
struct SolvedModes {
  std::shared_ptr<const ModeAnalysis> modes;
  Eigen::VectorXd eigenvalues;
  ModeNormalisation normalisation = ModeNormalisation::unit_mass;
  std::string eigenvalueLine = "eigenvalue";
};
struct ApplyOptions {
  Beyond beyond = Beyond::chebyshev;
  int order = 80;                   // the Chebyshev series' degree
};
struct BandRoute {
  double coverage = 0;
  Route route = Route::modes;
  std::string reason;
  double polynomialError = std::numeric_limits<double>::quiet_NaN();   // chebyshev: the largest |g - series| on [0, interval]
};
struct Applied {
  std::vector<operators::LinearOperator> bands;   // one a band, from the surface's space to itself
  std::vector<BandRoute> routes;
  double solvedTop = 0;             // lambda_K, the largest solved eigenvalue
  bool complete = false;            // as many modes as the space has elements
  double interval = std::numeric_limits<double>::quiet_NaN();   // the Chebyshev interval's top (the pencil's largest eigenvalue x 1.01), when used
};
/** each band of an eigenvalue bank as an operator on `surface` (its metric the mass); `stiffness` L and `mass` M are needed only by a band that
 *  takes the Chebyshev route. std::invalid_argument with the reason: a frequency bank, sizes that do not agree, a band refused (Beyond::refuse),
 *  or a band that needs the polynomial without a stiffness. */
Applied apply(const FactorBank& bank, const SolvedModes& solved, const operators::Space& surface, const Eigen::SparseMatrix<double>& stiffness = {},
              const Eigen::SparseMatrix<double>& mass = {}, const ApplyOptions& options = {});

}  // namespace nxr::spectral::manifoldfilterbank
