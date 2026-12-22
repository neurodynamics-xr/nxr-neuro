// nxr::spectral — the spectral geometry toolbox's implementations run as steps (nxr/spectral_geometry/operation_implementations.h): the toolbox's own solve
// (dirac.h, eigen.h) and analysis (mode_spectrum.h) between the arrays their signatures declare.
#include "nxr/spectral_geometry/operation_implementations.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include "nxr/core/operation.h"
#include "nxr/exterior_calculus/operation_implementations.h"
#include "nxr/exterior_calculus/product_fields.h"
#include "nxr/geometry/mesh_checks.h"
#include "nxr/geometry/surface_arrays.h"
#include "nxr/signal/shapes.h"
#include "nxr/spectral_geometry/dirac.h"
#include "nxr/spectral_geometry/eigen.h"
#include "nxr/spectral_geometry/flow_readout.h"
#include "nxr/spectral_geometry/intrinsic_forms.h"
#include "nxr/spectral_geometry/mode_spectrum.h"
#include "nxr/spectral_geometry/sharp_on_edges.h"
#include "nxr/spectral_geometry/tile_network.h"

namespace nxr::spectral {

namespace {

namespace ops = nxr::operators;
using RowMajor = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

std::vector<std::int32_t> indicesOf(const ops::OperationArray& a, const std::string& what) {
  std::vector<std::int32_t> out;
  for (const auto i : ops::integersOf(a, what)) out.push_back(static_cast<std::int32_t>(i));
  return out;
}

// L-M01: the surface's intrinsic triangulation (the one construction, with the stated mollify and flip_eps; checked to be the triangulation read, when one is,
// so the modes' rows are its cells), the Hodge-Dirac pencil on it, the split solve asked for `modes` (the reference method; shift, sigma, slice, normalize and
// dense_limit its named options), every mode under the one eigenvalue cut kept, or the lowest `keep`. Cost: the two ladders' sparse eigensolves (or the dense
// solve of a small mesh); the modes [N x K] are the one large array, written once in the stated precision.
ops::OperationArrays hodgeDiracModes(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const std::string where = "hodgeDiracEigensolve: ";
  const int count = static_cast<int>(ops::numberOf(parameters, "modes"));
  if (count < 2) throw std::invalid_argument(where + "modes must be at least 2");
  const int keep = ops::hasParameter(parameters, "keep") ? static_cast<int>(ops::numberOf(parameters, "keep")) : 0;
  if (ops::hasParameter(parameters, "keep") && keep < 1) throw std::invalid_argument(where + "keep is at least 1");
  const std::string& precision = ops::textOf(parameters, "precision");
  if (precision != "float32" && precision != "float64") throw std::invalid_argument(where + "precision is float32 or float64, not " + precision);
  geometry::HodgeSolveOptions options;
  const std::string& shift = ops::textOf(parameters, "shift");
  if (shift != "absolute" && shift != "relative") throw std::invalid_argument(where + "shift is absolute or relative, not " + shift);
  options.shift = shift == "absolute" ? geometry::HodgeShift::Absolute : geometry::HodgeShift::RelativeLadder;
  if (ops::hasParameter(parameters, "sigma")) options.sigma = ops::numberOf(parameters, "sigma");
  options.slice = static_cast<int>(ops::numberOf(parameters, "slice"));
  options.normalize = ops::flagOf(parameters, "normalize");
  const double dense = ops::numberOf(parameters, "dense_limit");
  if (dense < 0) throw std::invalid_argument(where + "dense_limit is a whole number of vertices and faces (0: never the dense solve)");
  options.denseLimit = static_cast<int>(dense);
  options.limit = keep;
  geometry::DelaunayOptions delaunay;
  delaunay.mollify = ops::numberOf(parameters, "mollify");
  delaunay.flipEps = ops::numberOf(parameters, "flip_eps");
  if (delaunay.mollify < 0 || delaunay.flipEps < 0) throw std::invalid_argument(where + "mollify and flip_eps are >= 0");
  const double floor = ops::numberOf(parameters, "star1_floor");
  const std::vector<double> positions = ops::realsOf(reads.at("surface/positions"), "the surface's positions");
  const std::vector<std::int32_t> faces = indicesOf(reads.at("surface/faces"), "the surface's faces");
  const int pieces = geometry::face_connected_pieces(faces, static_cast<std::int64_t>(positions.size() / 3));
  if (pieces != 1)
    throw std::invalid_argument(where + "the surface is " + std::to_string(pieces) +
                                " pieces: the Hodge-Dirac eigensolve takes a surface of one closed piece (glue a cortex's two hemispheres first)");
  const geometry::SurfaceArrays arrays =
      geometry::surfaceArrays(positions.data(), static_cast<int>(positions.size() / 3), faces.data(), static_cast<int>(faces.size() / 3), geometry::intrinsicOptions(true, delaunay));
  const geometry::hodgedirac::HodgeDirac pencil = geometry::hodgedirac::assemble(arrays, floor > 0 ? floor : 0.0, delaunay.mollify, delaunay.flipEps);
  if (reads.count("triangulation/faces") &&
      (indicesOf(reads.at("triangulation/faces"), "the triangulation's faces") != pencil.complex.faces ||
       indicesOf(reads.at("triangulation/edges"), "the triangulation's edges") != pencil.complex.edges))
    throw std::invalid_argument(where + "the triangulation is not the intrinsic triangulation of the surface with mollify " + std::to_string(delaunay.mollify) +
                                " and flip_eps " + std::to_string(delaunay.flipEps) + " (the triangulation L-M06 gives from the same surface with the same options)");
  const geometry::EigenResult solved = geometry::hodgeDiracEigensolve(pencil, count, false, options);
  if (keep > 0 && solved.k < keep)
    throw std::invalid_argument(where + "the solve asked for " + std::to_string(count) + " modes gave " + std::to_string(solved.k) + " under its eigenvalue cut, fewer than the " +
                                std::to_string(keep) + " kept: ask for more");
  const auto kept = static_cast<std::int64_t>(solved.k), cells = static_cast<std::int64_t>(solved.eigenvectors.rows());
  std::vector<double> mu(static_cast<std::size_t>(kept)), lambda(static_cast<std::size_t>(kept));
  std::vector<std::int32_t> kinds(static_cast<std::size_t>(kept));
  double smallest = 0, largest = 0;
  for (std::int64_t k = 0; k < kept; ++k) {
    const double m = solved.eigenvalues(k);
    mu[static_cast<std::size_t>(k)] = m;
    lambda[static_cast<std::size_t>(k)] = m * m;
    kinds[static_cast<std::size_t>(k)] = solved.kind(k);
    if (k == 0 || std::abs(m) < std::abs(smallest)) smallest = m;
    if (k == 0 || std::abs(m) > std::abs(largest)) largest = m;
  }
  ops::OperationArrays out;
  if (precision == "float64") {
    std::vector<double> values(static_cast<std::size_t>(cells * kept));
    Eigen::Map<RowMajor>(values.data(), cells, kept) = solved.eigenvectors.leftCols(kept);
    out["eigenvectors/values"] = ops::OperationArray::of(std::move(values), {cells, kept});
  } else {
    std::vector<float> values(static_cast<std::size_t>(cells * kept));
    Eigen::Map<Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(values.data(), cells, kept) = solved.eigenvectors.leftCols(kept).cast<float>();
    out["eigenvectors/values"] = ops::OperationArray::of(std::move(values), {cells, kept});
  }
  if (kept > 0) out["eigenvectors/eigenvalue_range"] = ops::OperationArray::of(std::vector<double>{smallest * smallest, largest * largest}, {2});
  out["line/positions"] = ops::OperationArray::of(std::move(mu), {kept});
  out["eigenvalues/values"] = ops::OperationArray::of(std::move(lambda), {kept});
  out["kinds/values"] = ops::OperationArray::of(std::move(kinds), {kept});
  out["stars/values"] = ops::OperationArray::of(std::vector<double>(pencil.M.data(), pencil.M.data() + pencil.M.size()), {static_cast<std::int64_t>(pencil.M.size())});
  const auto edges = static_cast<std::int64_t>(pencil.complex.edges.size() / 2), triangles = static_cast<std::int64_t>(pencil.complex.faces.size() / 3);
  out["triangulation/faces"] = ops::OperationArray::of(pencil.complex.faces, {triangles, 3});
  out["triangulation/edges"] = ops::OperationArray::of(pencil.complex.edges, {edges, 2});
  return out;
}

// the rows of the block of one rank in the stacked cells 0+1+2 of the modes' `to` manifold (its counts `modes_to_cells`): [first, first + count)
void blockOf(const ops::OperationParameters& parameters, int rank, Eigen::Index& first, Eigen::Index& count, Eigen::Index cells) {
  const auto& counts = ops::numbersOf(parameters, "modes_to_cells");
  if (rank < 0 || rank > 2) throw std::invalid_argument("modeAnalysis: rank is 0, 1 or 2, not " + std::to_string(rank));
  if (counts.size() < 3 || !std::isfinite(counts[0]) || !std::isfinite(counts[1]) || !std::isfinite(counts[2]))
    throw std::invalid_argument("modeAnalysis: the modes' manifold does not record its counts of cells of rank 0, 1 and 2");
  first = 0;
  for (int r = 0; r < rank; ++r) first += static_cast<Eigen::Index>(counts[static_cast<std::size_t>(r)]);
  count = static_cast<Eigen::Index>(counts[static_cast<std::size_t>(rank)]);
  if (static_cast<Eigen::Index>(counts[0] + counts[1] + counts[2]) != cells)
    throw std::invalid_argument("modeAnalysis: the modes have " + std::to_string(cells) + " rows, not one a cell of ranks 0, 1 and 2 of their manifold");
}

const ops::OperationArray& modesOf(const ops::OperationArrays& reads) {
  const auto& modes = reads.at("modes/values");
  if (modes.shape.size() != 2) throw std::invalid_argument("modeAnalysis: the modes' values are [cells x modes]");
  return modes;
}

// L-B05 analysis: sqrt(2) Phi_r^T star_r on the block of rank r (mode_spectrum.h's modeAnalysis, as stored, every mode: a mode with no part of that rank reads 0).
// Cost: one pass over the block [n_r x K].
ops::OperationArrays analysis(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const auto& modes = modesOf(reads);
  const Eigen::Index cells = modes.shape[0], count_of_modes = modes.shape[1];
  const int rank = static_cast<int>(ops::numberOf(parameters, "rank"));
  Eigen::Index first = 0, count = 0;
  blockOf(parameters, rank, first, count, cells);
  const std::vector<double> values = ops::realsOf(modes, "the modes"), stars = ops::realsOf(reads.at("stars/values"), "the stars");
  if (static_cast<Eigen::Index>(stars.size()) != cells) throw std::invalid_argument("modeAnalysis: the stars hold " + std::to_string(stars.size()) + " values, not one a cell of the modes");
  const Eigen::MatrixXd block = Eigen::Map<const RowMajor>(values.data(), cells, count_of_modes).middleRows(first, count);
  const Eigen::VectorXd star = Eigen::Map<const Eigen::VectorXd>(stars.data() + first, count);
  const ModeAnalysis read = modeAnalysis(block, star, std::vector<int>(static_cast<std::size_t>(count_of_modes), 0), ModeKinds::all, ModeNormalisation::as_stored);
  std::vector<double> out_values(static_cast<std::size_t>(count_of_modes * count));
  Eigen::Map<RowMajor>(out_values.data(), count_of_modes, count) = std::sqrt(2.0) * read.rows;
  ops::OperationArrays out;
  out["analysis/values"] = ops::OperationArray::of(std::move(out_values), {static_cast<std::int64_t>(count_of_modes), static_cast<std::int64_t>(count)});
  return out;
}

// L-B05 synthesis: sqrt(2) Phi_r, the block of rank r of the modes. Cost: one copy of the block.
ops::OperationArrays synthesis(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const auto& modes = modesOf(reads);
  const Eigen::Index cells = modes.shape[0], count_of_modes = modes.shape[1];
  Eigen::Index first = 0, count = 0;
  blockOf(parameters, static_cast<int>(ops::numberOf(parameters, "rank")), first, count, cells);
  const std::vector<double> values = ops::realsOf(modes, "the modes");
  std::vector<double> out_values(static_cast<std::size_t>(count * count_of_modes));
  Eigen::Map<RowMajor>(out_values.data(), count, count_of_modes) = std::sqrt(2.0) * Eigen::Map<const RowMajor>(values.data(), cells, count_of_modes).middleRows(first, count);
  ops::OperationArrays out;
  out["synthesis/values"] = ops::OperationArray::of(std::move(out_values), {static_cast<std::int64_t>(count), static_cast<std::int64_t>(count_of_modes)});
  return out;
}

// THE ANALYSIS OF A SURFACE'S STORED MODES at unit mass norm, the constant then the exact modes (modeAnalysis, exact_and_constant): read from `mass` (a diagonal CSR
// operator, one entry a vertex), `eigenvectors` [(V + E + F) x K] (their first V rows), `eigenvalues` and `kinds` (one a mode). What eigenmode_gain and the power
// on modes read. std::invalid_argument naming `operation` for arrays that do not fit.
struct SurfaceAnalysis {
  ModeAnalysis read;
  std::vector<double> lambda;
  Eigen::Index vertices = 0;
};
SurfaceAnalysis surfaceAnalysisOf(const ops::OperationArrays& reads, const std::string& operation) {
  const std::vector<double> mass = ops::realsOf(reads.at("mass/data"), "the mass");
  const std::vector<std::int64_t> mass_columns = ops::integersOf(reads.at("mass/indices"), "the mass's indices"), mass_rows = ops::integersOf(reads.at("mass/indptr"), "the mass's row pointers");
  SurfaceAnalysis out;
  out.vertices = static_cast<Eigen::Index>(mass.size());
  const Eigen::Index vertices = out.vertices;
  if (static_cast<Eigen::Index>(mass_rows.size()) != vertices + 1) throw std::invalid_argument(operation + ": `mass` is not diagonal: one entry a vertex");
  for (Eigen::Index v = 0; v < vertices; ++v)
    if (mass_rows[static_cast<std::size_t>(v)] != v || mass_columns[static_cast<std::size_t>(v)] != v) throw std::invalid_argument(operation + ": `mass` is not diagonal: one entry a vertex");
  const auto& modes = reads.at("eigenvectors/values");
  if (modes.shape.size() != 2 || modes.shape[0] < vertices)
    throw std::invalid_argument(operation + ": `eigenvectors` is [(V + E + F) x K] mixed forms with V = " + std::to_string(vertices));
  const Eigen::Index count_of_modes = modes.shape[1];
  out.lambda = ops::realsOf(reads.at("eigenvalues/values"), "the eigenvalues");
  const std::vector<std::int64_t> kind_values = ops::integersOf(reads.at("kinds/values"), "the kinds");
  if (static_cast<Eigen::Index>(out.lambda.size()) != count_of_modes || static_cast<Eigen::Index>(kind_values.size()) != count_of_modes)
    throw std::invalid_argument(operation + ": the eigenvalues and the kinds are one value a mode (" + std::to_string(count_of_modes) + " modes)");
  const std::vector<double> stacked = ops::realsOf(modes, "the eigenvectors");
  const std::vector<int> kind(kind_values.begin(), kind_values.end());
  try {
    out.read = modeAnalysis(Eigen::Map<const RowMajor>(stacked.data(), modes.shape[0], count_of_modes).topRows(vertices), Eigen::Map<const Eigen::VectorXd>(mass.data(), vertices), kind,
                            ModeKinds::exact_and_constant, ModeNormalisation::unit_mass);
  } catch (const std::invalid_argument& e) {
    throw std::invalid_argument(operation + ": " + e.what());
  }
  return out;
}

// L-F02 eigenmode_gain: one gain of the gain library (a real shape of lambda, the Laplacian's eigenvalue) applied to a field on the vertices through the stored modes
// (L-B05): the exact modes' 0-form parts (the first V rows of the stored mixed forms [(V + E + F) x K]) at unit mass norm with the constant added (modeAnalysis,
// exact_and_constant, unit_mass), so the analysis rows R [K' x V] and the synthesis S [V x K'] have S^T M S = I; the result S diag(g(lambda)) R f (the constant's
// gain at lambda 0). COMPOSE FIRST: the gains act on the K' coefficients of every channel at once; no [V x V] matrix is formed. Cost: O(K' V C) for the two products.
ops::OperationArrays eigenmodeGain(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const std::string& name = ops::textOf(parameters, "shape");
  const shapes::Shape* shape = nullptr;
  try {
    shape = &shapes::shape(name);
  } catch (const std::invalid_argument& e) {
    throw std::invalid_argument(std::string("eigenmode_gain: ") + e.what());
  }
  if (shape->joint || shape->complex)
    throw std::invalid_argument("eigenmode_gain: the shape '" + shape->name + "' is " + (shape->joint ? "a joint shape" : "complex") + ": a real shape of one coordinate is applied to a real field");
  if (shape->coordinate != "lambda")
    throw std::invalid_argument("eigenmode_gain: the shape '" + shape->name + "' is a function of " + shape->coordinate +
                                ", not of lambda: the stored eigenvalues are the Laplacian's lambda = mu^2 (the unsigned mu of a mode cannot say a Dirac mode's sign)");
  const auto& named = ops::namedOf(parameters, "parameters");
  const shapes::Parameters stated(named.begin(), named.end());
  const SurfaceAnalysis surface = surfaceAnalysisOf(reads, "eigenmode_gain");
  const ModeAnalysis& read = surface.read;
  const std::vector<double>& lambda = surface.lambda;
  const Eigen::Index vertices = surface.vertices;
  // the field [V] or [V x C]
  const auto& field = reads.at("field/values");
  if (field.shape.empty() || field.shape.size() > 2 || field.shape[0] != vertices)
    throw std::invalid_argument("eigenmode_gain: `field` is [" + std::to_string(vertices) + "] or [" + std::to_string(vertices) + " x channels] (one value a vertex of the mass's triangulation)");
  const Eigen::Index channels = field.shape.size() == 2 ? field.shape[1] : 1;
  Eigen::VectorXd at(static_cast<Eigen::Index>(read.modes.size()));
  for (std::size_t i = 0; i < read.modes.size(); ++i) at[static_cast<Eigen::Index>(i)] = read.modes[i] < 0 ? 0.0 : lambda[static_cast<std::size_t>(read.modes[i])];
  Eigen::VectorXd gains;
  try {
    gains = shapes::gain(shape->name, at, stated).real();
  } catch (const std::invalid_argument& e) {
    throw std::invalid_argument(std::string("eigenmode_gain: ") + e.what());
  }
  const std::vector<double> input = ops::realsOf(field, "the field");
  Eigen::MatrixXd coefficients = read.rows * Eigen::Map<const RowMajor>(input.data(), vertices, channels);   // [K' x C]
  coefficients.array().colwise() *= gains.array();
  std::vector<double> result(static_cast<std::size_t>(vertices * channels));
  Eigen::Map<RowMajor>(result.data(), vertices, channels) = read.synthesis * coefficients;
  ops::OperationArrays out;
  out["filtered/values"] = ops::OperationArray::of(std::move(result), field.shape);
  return out;
}

// L-ME06 powerOnModes: THE POWER OF A CROSS-SPECTRUM ON THE MODES OF A SURFACE (the spatial spectrum): p_k = (A C A^H)_kk, A = R T. `spectrum`: a Hermitian
// cross-spectrum C on M x M held as its draws (one cell of the rest); `interpolation`: a dense operator T [V x n] from M to the surface; the surface's solve
// (`eigenvalues`, `kinds`, `eigenvectors`) and vertex `mass`. R [K' x V] are the analysis rows of the constant and the exact modes at unit mass norm
// (surfaceAnalysisOf), so with every mode kept sum_k p_k = tr(T C T^H M) (Parseval). COMPOSE FIRST: A = R T formed once [K' x n] (O(K' V n)); C read through it
// on the diagonal only (product::readPairs on the draws, O(K' n D)); no [V x V] array. Gives the kept modes' line (its coordinate mu: 0 for the constant, then
// sqrt(lambda); K' known only when it runs), lambda and p on it.
ops::OperationArrays powerOnModes(const ops::OperationArrays& reads, const ops::OperationParameters&) {
  const std::string op = "power on modes";
  const SurfaceAnalysis surface = surfaceAnalysisOf(reads, op);
  const geometry::product::ProductField spectrum = geometry::productFieldOfParts(reads, "spectrum");
  if (!spectrum.hermitian() || spectrum.rest != 1) throw std::invalid_argument(op + ": `spectrum` is a Hermitian cross-spectrum of one cell of the rest, held as its draws");
  const auto& map = reads.at("interpolation/values");
  const Eigen::Index n = spectrum.left.rows();
  if (map.shape != std::vector<std::int64_t>{surface.vertices, n})
    throw std::invalid_argument(op + ": `interpolation` is a dense [" + std::to_string(surface.vertices) + " x " + std::to_string(n) + "] matrix: one row a vertex of the mass's triangulation, one column a cell of the spectrum's factor");
  const std::vector<double> values = ops::realsOf(map, "the interpolation");
  const Eigen::MatrixXd A = surface.read.rows * Eigen::Map<const RowMajor>(values.data(), surface.vertices, n);   // [K' x n], once
  const Eigen::VectorXd power = geometry::product::readPairs(spectrum, {A}, 1, {}, false, geometry::product::kPowerRead).power.col(0);
  const auto K = static_cast<std::int64_t>(A.rows());
  std::vector<double> mu(static_cast<std::size_t>(K)), lambda(static_cast<std::size_t>(K));
  for (std::int64_t i = 0; i < K; ++i) {
    const std::int64_t m = surface.read.modes[static_cast<std::size_t>(i)];
    lambda[static_cast<std::size_t>(i)] = m < 0 ? 0.0 : surface.lambda[static_cast<std::size_t>(m)];
    mu[static_cast<std::size_t>(i)] = std::sqrt(std::max(lambda[static_cast<std::size_t>(i)], 0.0));
  }
  ops::OperationArrays out;
  out["modes/positions"] = ops::OperationArray::of(std::move(mu), {K});
  out["eigenvalues/values"] = ops::OperationArray::of(std::move(lambda), {K});
  out["power/values"] = ops::OperationArray::of(std::vector<double>(power.data(), power.data() + K), {K});
  return out;
}

// L-B05 modeAnalysisOfComponents: THE ANALYSIS ROWS OF A SURFACE'S STORED MODES COMPOSED WITH A SOURCE OPERATOR whose rows are `components` values a vertex,
// vertex-major (a free-orientation kernel: x, y, z). The rows of the modes chosen by `modes` (exact | coexact | all | exact_and_constant: the constant, then the
// exact modes) at the stated `normalisation` (unit_mass | as_stored), the first `mode_count` modes of the solve when stated; `mass`, `eigenvectors` (their first V
// rows), `eigenvalues` and `kinds` as for the power on modes. COMPOSE FIRST: the rows R [K' x V] are made once and applied to each component's block of the
// source (modeAnalysisOfComponents): [components K' x channels], component-major (rows c K' .. (c + 1) K' - 1 are component c of mode modes[k]); no [V x V]
// matrix. Gives the modes' line (the coordinate mu of each row: 0 for the constant, sqrt(lambda) else; repeated for each component) and the operator.
// Cost: O(K' V channels components).
ops::OperationArrays modeAnalysisOfComponentsOnModes(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const std::string op = "modeAnalysisOfComponents";
  const std::string& selection = ops::textOf(parameters, "modes");
  const std::string& normalisation = ops::textOf(parameters, "normalisation");
  ModeKinds kinds;
  if (selection == "exact") kinds = ModeKinds::exact;
  else if (selection == "coexact") kinds = ModeKinds::coexact;
  else if (selection == "all") kinds = ModeKinds::all;
  else if (selection == "exact_and_constant") kinds = ModeKinds::exact_and_constant;
  else throw std::invalid_argument(op + ": modes is exact, coexact, all or exact_and_constant, not " + selection);
  if (normalisation != "unit_mass" && normalisation != "as_stored") throw std::invalid_argument(op + ": normalisation is unit_mass or as_stored, not " + normalisation);
  const int components = static_cast<int>(ops::numberOf(parameters, "components"));
  if (components < 1) throw std::invalid_argument(op + ": components is at least 1");
  const std::vector<double> mass = ops::realsOf(reads.at("mass/data"), "the mass");
  const std::vector<std::int64_t> mass_columns = ops::integersOf(reads.at("mass/indices"), "the mass's indices"), mass_rows = ops::integersOf(reads.at("mass/indptr"), "the mass's row pointers");
  const Eigen::Index vertices = static_cast<Eigen::Index>(mass.size());
  if (static_cast<Eigen::Index>(mass_rows.size()) != vertices + 1) throw std::invalid_argument(op + ": `mass` is not diagonal: one entry a vertex");
  for (Eigen::Index v = 0; v < vertices; ++v)
    if (mass_rows[static_cast<std::size_t>(v)] != v || mass_columns[static_cast<std::size_t>(v)] != v) throw std::invalid_argument(op + ": `mass` is not diagonal: one entry a vertex");
  const auto& stored = reads.at("eigenvectors/values");
  if (stored.shape.size() != 2 || stored.shape[0] < vertices) throw std::invalid_argument(op + ": `eigenvectors` is [(V + E + F) x K] mixed forms with V = " + std::to_string(vertices));
  Eigen::Index count_of_modes = stored.shape[1];
  const std::vector<double> lambda = ops::realsOf(reads.at("eigenvalues/values"), "the eigenvalues");
  const std::vector<std::int64_t> kind_values = ops::integersOf(reads.at("kinds/values"), "the kinds");
  if (static_cast<Eigen::Index>(lambda.size()) != count_of_modes || static_cast<Eigen::Index>(kind_values.size()) != count_of_modes)
    throw std::invalid_argument(op + ": the eigenvalues and the kinds are one value a mode (" + std::to_string(count_of_modes) + " modes)");
  if (ops::hasParameter(parameters, "mode_count")) {
    const auto first = static_cast<Eigen::Index>(ops::numberOf(parameters, "mode_count"));
    if (first < 1) throw std::invalid_argument(op + ": mode_count is at least 1");
    count_of_modes = std::min(count_of_modes, first);
  }
  const std::vector<double> stacked = ops::realsOf(stored, "the eigenvectors");
  const std::vector<int> kind(kind_values.begin(), kind_values.begin() + count_of_modes);
  const Eigen::MatrixXd zero_forms = Eigen::Map<const RowMajor>(stacked.data(), stored.shape[0], stored.shape[1]).topLeftCorner(vertices, count_of_modes);
  ModeAnalysis read;
  try {
    read = modeAnalysis(zero_forms, Eigen::Map<const Eigen::VectorXd>(mass.data(), vertices), kind, kinds,
                        normalisation == "unit_mass" ? ModeNormalisation::unit_mass : ModeNormalisation::as_stored);
  } catch (const std::invalid_argument& e) {
    throw std::invalid_argument(op + ": " + e.what());
  }
  const auto& source = reads.at("source/values");
  if (source.shape.size() != 2 || source.shape[0] != components * vertices)
    throw std::invalid_argument(op + ": `source` is [" + std::to_string(components * vertices) + " x channels]: " + std::to_string(components) + " rows a vertex of the mass's triangulation, vertex-major");
  const std::vector<double> source_values = ops::realsOf(source, "the source operator");
  const Eigen::Index channels = source.shape[1];
  const Eigen::MatrixXd composed = modeAnalysisOfComponents(read.rows, Eigen::Map<const RowMajor>(source_values.data(), source.shape[0], channels), components);
  const auto rows = static_cast<std::int64_t>(composed.rows());
  std::vector<double> values(static_cast<std::size_t>(rows * channels));
  Eigen::Map<RowMajor>(values.data(), rows, channels) = composed;
  std::vector<double> mu;
  for (int c = 0; c < components; ++c)
    for (const auto m : read.modes) mu.push_back(m < 0 ? 0.0 : std::sqrt(std::max(lambda[static_cast<std::size_t>(m)], 0.0)));
  ops::OperationArrays out;
  out["modes/positions"] = ops::OperationArray::of(std::move(mu), {rows});
  out["analysis/values"] = ops::OperationArray::of(std::move(values), {rows, static_cast<std::int64_t>(channels)});
  return out;
}

// L-E10 flow_split: THE HODGE SPLIT OF AN EDGE CURRENT on a surface's stored Hodge-Dirac modes. The complex is rebuilt from the surface with the solve's
// construction options and must name the current's edges exactly (else refused: another triangulation). The parts from the stored edge rows (L-B05): the
// coefficients c = 2 X1^T star1 j, the gradient potential alpha and the rotational stream function psi at the vertices (flowSplit); the part beyond the kept modes
// by the two Poisson solves (L-E09: Neumann for alpha, Dirichlet for psi on an open surface), added. Gives alpha, psi, the gradient part d0 alpha and the rotational
// part j - d0 alpha on the edges, the current at the vertices (the sharp, L-R02) and its magnitude, the coefficients, and the star1 energies of the whole, the
// gradient part, the rotational part and the part beyond the kept modes. Cost: the complex and the two factorisations (once a call), then products.
ops::OperationArrays flowSplitParts(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  geometry::DelaunayOptions delaunay;
  delaunay.mollify = ops::numberOf(parameters, "mollify");
  delaunay.flipEps = ops::numberOf(parameters, "flip_eps");
  const double star1_floor = ops::numberOf(parameters, "star1_floor");
  if (delaunay.mollify < 0 || delaunay.flipEps < 0 || star1_floor < 0) throw std::invalid_argument("flow_split: mollify, flip_eps and star1_floor are numbers of at least 0");
  const std::vector<double> positions = ops::realsOf(reads.at("surface/positions"), "the surface's positions");
  const std::vector<std::int32_t> faces = indicesOf(reads.at("surface/faces"), "the surface's faces");
  IntrinsicComplex complex;
  try {
    const geometry::SurfaceArrays arrays =
        geometry::surfaceArrays(positions.data(), static_cast<int>(positions.size() / 3), faces.data(), static_cast<int>(faces.size() / 3), geometry::intrinsicOptions(true, delaunay));
    complex = intrinsicComplex(arrays, star1_floor);
  } catch (const std::exception& e) {
    throw std::invalid_argument(std::string("flow_split: ") + e.what());
  }
  if (indicesOf(reads.at("triangulation/edges"), "the current's edges") != complex.edges)
    throw std::invalid_argument("flow_split: the current's surface is not the triangulation the construction makes from the surface with these options (its edges differ)");
  attachFaceToVertex(complex);
  const Eigen::Index V = complex.nV, E = complex.nE, F = complex.nF;
  const auto& stored = reads.at("eigenvectors/values");
  if (stored.shape.size() != 2 || stored.shape[0] != V + E + F)
    throw std::invalid_argument("flow_split: `eigenvectors` is not [(V + E + F) x K] mixed forms of this complex (" + std::to_string(V + E + F) + " rows)");
  const Eigen::Index K = stored.shape[1];
  const std::vector<double> lambda = ops::realsOf(reads.at("eigenvalues/values"), "the eigenvalues");
  const std::vector<std::int64_t> kinds = ops::integersOf(reads.at("kinds/values"), "the kinds");
  if (static_cast<Eigen::Index>(lambda.size()) != K || static_cast<Eigen::Index>(kinds.size()) != K)
    throw std::invalid_argument("flow_split: the eigenvalues and the kinds are one value a mode (" + std::to_string(K) + " modes)");
  Modes modes;
  {
    const std::vector<double> stacked = ops::realsOf(stored, "the eigenvectors");
    const Eigen::Map<const RowMajor> forms(stacked.data(), V + E + F, K);
    modes.P = forms.topRows(V);
    modes.X1 = forms.middleRows(V, E).cast<float>();   // the stored edge rows, read as they are
    modes.X2 = forms.bottomRows(F);
  }
  modes.mu = Eigen::Map<const Eigen::VectorXd>(lambda.data(), K).cwiseMax(0.0).cwiseSqrt();
  modes.kind.resize(static_cast<std::size_t>(K));
  for (Eigen::Index k = 0; k < K; ++k) {
    const auto kind = static_cast<int>(kinds[static_cast<std::size_t>(k)]);
    if (kind != 0 && kind != 2) throw std::invalid_argument("flow_split: mode " + std::to_string(k) + " is harmonic: the split reads exact and coexact modes (a surface with harmonic forms is not split here)");
    if (!(modes.mu(k) > 0)) throw std::invalid_argument("flow_split: mode " + std::to_string(k) + " has mu 0");
    modes.kind[static_cast<std::size_t>(k)] = kind;
  }
  const std::vector<double> values = ops::realsOf(reads.at("current/values"), "the current");
  if (static_cast<Eigen::Index>(values.size()) != E) throw std::invalid_argument("flow_split: `current` is one value an edge (" + std::to_string(E) + ")");
  const Eigen::Map<const Eigen::VectorXd> current(values.data(), E);
  FlowSplit split;
  std::unique_ptr<OneFormRemainderSplit> remainder;
  try {
    remainder = std::make_unique<OneFormRemainderSplit>(complex);
    split = flowSplit(complex, modes, current, remainder.get());
  } catch (const std::exception& e) {
    throw std::invalid_argument(std::string("flow_split: ") + e.what());
  }
  const Eigen::VectorXd alpha = split.potential.col(0) + split.remainderPotential.col(0), psi = split.stream.col(0) + split.remainderStream.col(0);
  const Eigen::VectorXd gradient = complex.d0 * alpha, rotational = current - gradient;
  const Eigen::VectorXd vectors = sharpOperator(complex) * current;   // [3V] x y z a vertex
  const Eigen::VectorXd magnitude = Eigen::Map<const RowMajor>(vectors.data(), V, 3).rowwise().norm();
  const auto as_vector = [](const Eigen::VectorXd& x) { return std::vector<double>(x.data(), x.data() + x.size()); };
  ops::OperationArrays out;
  out["potential/values"] = ops::OperationArray::of(as_vector(alpha), {V});
  out["stream/values"] = ops::OperationArray::of(as_vector(psi), {V});
  out["gradient_part/values"] = ops::OperationArray::of(as_vector(gradient), {E});
  out["rotational_part/values"] = ops::OperationArray::of(as_vector(rotational), {E});
  out["vertex_current/values"] = ops::OperationArray::of(as_vector(vectors), {V, 3});
  out["magnitude/values"] = ops::OperationArray::of(as_vector(magnitude), {V});
  out["coefficients/values"] = ops::OperationArray::of(as_vector(split.coefficients.col(0)), {static_cast<std::int64_t>(split.coefficients.rows())});
  out["parts/positions"] = ops::OperationArray::of(std::vector<double>{0, 0, 0, 1, 0, 0, 2, 0, 0, 3, 0, 0}, {4, 3});
  out["energies/values"] = ops::OperationArray::of(
      std::vector<double>{split.flowEnergy(0), gradient.cwiseAbs2().dot(complex.star1), rotational.cwiseAbs2().dot(complex.star1), split.remainderEnergy(0)}, {4});
  return out;
}

// L-R02 sharpOnNamedEdges: the sharp of a real 1-form on the surface's own named edges: its vector at each vertex [n x 3] (sharp_on_edges.h). Cost: one pass over
// the edges and one 3 x 3 solve a vertex.
ops::OperationArrays sharpOfEdgeCurrent(const ops::OperationArrays& reads, const ops::OperationParameters&) {
  const std::vector<double> positions = ops::realsOf(reads.at("surface/positions"), "the surface's positions");
  const std::vector<std::int32_t> faces = indicesOf(reads.at("surface/faces"), "the surface's faces");
  const ops::OperationArray& named = reads.at("surface/edges");
  if (named.shape.size() != 2 || named.shape[1] != 2) throw std::invalid_argument("edge_vectors: the surface names its edges [E x 2] (tail, tip)");
  const std::vector<std::int32_t> edges = indicesOf(named, "the surface's edges");
  const auto edgeCount = named.shape[0];
  const ops::OperationArray& current = reads.at("current/values");
  if (current.dtype == "complex128" || current.dtype == "complex64") throw std::invalid_argument("edge_vectors: `current` holds real values");
  const std::vector<double> flow = ops::realsOf(current, "the current");
  if (static_cast<std::int64_t>(flow.size()) != edgeCount)
    throw std::invalid_argument("edge_vectors: `current` holds one value an edge [" + std::to_string(edgeCount) + "], not " + std::to_string(flow.size()));
  const auto vertices = static_cast<std::int64_t>(positions.size() / 3);
  ops::OperationArrays out;
  out["vectors/values"] = ops::OperationArray::of(sharpOnNamedEdges(positions.data(), static_cast<int>(vertices), faces.data(), static_cast<int>(faces.size() / 3), edges.data(), edgeCount, flow.data()),
                                                  {vertices, 3});
  return out;
}

// wire-geometry. L-M01 graphHodgeDirac: the Hodge-Dirac modes of a graph (a 1-complex) under its node weights (the star of rank 0, a field on its vertices) and edge
// weights (the star of rank 1, a field on its edges): the exact modes of B^T star1 B psi = lambda star0 psi (one dense generalized symmetric solve, the graph is small, the
// constants out) and the cycle modes (the kernel of B^T star1); each mode's mixed form on the vertices and then the edges, orthonormal under the stars. Gives the
// eigenvalue line (mu), lambda, the kinds (exact, harmonic) and the modes [(V + E) x K].
ops::OperationArrays graphHodgeDiracModes(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const std::string op = "graph_hodge_dirac_eigensolve: ";
  const auto edges = indicesOf(reads.at("graph/edges"), "`graph` edges");
  const auto vertices = static_cast<std::int64_t>(ops::numbersOf(parameters, "graph_cells")[0]);
  const auto edge_count = static_cast<std::int64_t>(edges.size() / 2);
  const auto weights = [&](const char* role, std::int64_t n) {
    const auto v = ops::realsOf(reads.at(std::string(role) + "/values"), role);
    if (static_cast<std::int64_t>(v.size()) != n) throw std::invalid_argument(op + std::string(role) + " has " + std::to_string(v.size()) + " values, the graph " + std::to_string(n) + " cells of its rank");
    return Eigen::Map<const Eigen::VectorXd>(v.data(), n).eval();
  };
  const Eigen::VectorXd area = weights("area", vertices), conductance = weights("conductance", edge_count);
  GraphModes modes;
  try {
    modes = graphHodgeDirac(edges, vertices, area, conductance, ops::numberOf(parameters, "null_tolerance"));
  } catch (const std::invalid_argument& e) {
    throw std::invalid_argument(op + e.what());
  }
  const auto kept = static_cast<std::int64_t>(modes.mu.size());
  if (kept == 0) throw std::invalid_argument(op + "the graph has no mode (no edge)");
  std::vector<double> mu(modes.mu.data(), modes.mu.data() + kept), lambda(static_cast<std::size_t>(kept));
  for (std::int64_t k = 0; k < kept; ++k) lambda[static_cast<std::size_t>(k)] = mu[static_cast<std::size_t>(k)] * mu[static_cast<std::size_t>(k)];
  std::vector<std::int32_t> kinds(modes.kind.begin(), modes.kind.end());
  const std::int64_t rows = vertices + edge_count;
  std::vector<double> forms(static_cast<std::size_t>(rows * kept));
  Eigen::Map<RowMajor>(forms.data(), rows, kept) = modes.forms;
  ops::OperationArrays out;
  out["line/positions"] = ops::OperationArray::of(std::move(mu), {kept});
  out["eigenvalues/values"] = ops::OperationArray::of(std::move(lambda), {kept});
  out["kinds/values"] = ops::OperationArray::of(std::move(kinds), {kept});
  out["eigenvectors/values"] = ops::OperationArray::of(std::move(forms), {rows, kept});
  return out;
}

// L-ME11 fiberLengths: each fiber's length, the sum of its segments' lengths, in the points' unit. Cost: one pass over the points.
ops::OperationArrays fiberLengthsOf(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const std::string op = "fiber_lengths: ";
  const auto& fibers = reads.at("fibers/values");
  const auto per_fiber = static_cast<std::int64_t>(ops::numberOf(parameters, "points_per_fiber"));
  if (per_fiber < 2) throw std::invalid_argument(op + "points_per_fiber is the points of each fiber, a whole number of at least 2");
  if (fibers.shape.size() != 2 || fibers.shape[1] != 3 || fibers.shape[0] % per_fiber != 0) throw std::invalid_argument(op + "`fibers` is [nF * " + std::to_string(per_fiber) + " x 3]");
  std::vector<double> lengths;
  if (fibers.dtype == "float32") {
    const auto* v = static_cast<const float*>(fibers.data);
    lengths = fiberLengths(std::vector<float>(v, v + fibers.size()), per_fiber);
  } else {
    lengths = fiberLengths(ops::realsOf(fibers, "`fibers`"), per_fiber);
  }
  const auto count = static_cast<std::int64_t>(lengths.size());
  std::vector<double> ordinal(lengths.size());
  for (std::size_t i = 0; i < ordinal.size(); ++i) ordinal[i] = static_cast<double>(i);
  ops::OperationArrays out;
  out["of_fibers/positions"] = ops::OperationArray::of(std::move(ordinal), {count});
  out["lengths/values"] = ops::OperationArray::of(std::move(lengths), {count});
  return out;
}

void bindOne(const char* id, const char* function, ops::OperationArrays (*call)(const ops::OperationArrays&, const ops::OperationParameters&)) {
  auto callable = std::make_shared<ops::ArrayCallable>();
  callable->call = call;
  ops::bindOperationCallable(id, "C++", function, std::move(callable));
}

}  // namespace

void bindSpectralGeometryImplementations() {
  static std::once_flag once;
  std::call_once(once, [] {
    bindOne("L-M01", "hodgeDiracEigensolve", hodgeDiracModes);
    bindOne("L-B05", "modeAnalysis", analysis);
    bindOne("L-B05", "modeSynthesis", synthesis);
    bindOne("L-F02", "eigenmode_gain", eigenmodeGain);
    bindOne("L-E10", "flow_split", flowSplitParts);
    bindOne("L-ME06", "powerOnModes", powerOnModes);
    bindOne("L-B05", "modeAnalysisOfComponents", modeAnalysisOfComponentsOnModes);
    bindOne("L-R02", "sharpOnNamedEdges", sharpOfEdgeCurrent);
    bindOne("L-M01", "graphHodgeDirac", graphHodgeDiracModes);
    bindOne("L-ME11", "fiberLengths", fiberLengthsOf);
  });
}

}  // namespace nxr::spectral
