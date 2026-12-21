// nxr::spectral — the spectral geometry toolbox's implementations run as steps (nxr/spectral_geometry/operation_implementations.h): the toolbox's own solve
// (dirac.h, eigen.h) and analysis (mode_spectrum.h) between the arrays their signatures declare.
#include "nxr/spectral_geometry/operation_implementations.h"

#include <cmath>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include "nxr/core/operation.h"
#include "nxr/geometry/surface_arrays.h"
#include "nxr/signal/shapes.h"
#include "nxr/spectral_geometry/dirac.h"
#include "nxr/spectral_geometry/eigen.h"
#include "nxr/spectral_geometry/mode_spectrum.h"

namespace nxr::spectral {

namespace {

namespace ops = nxr::operators;
using RowMajor = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

std::vector<std::int32_t> indicesOf(const ops::OperationArray& a, const std::string& what) {
  std::vector<std::int32_t> out;
  for (const auto i : ops::integersOf(a, what)) out.push_back(static_cast<std::int32_t>(i));
  return out;
}

// L-M01: the surface's intrinsic triangulation (the one construction, with the stated mollify and flip_eps), checked to be the triangulation named (its faces and
// edges, so the modes' rows are its cells), the Hodge-Dirac pencil on it, the split solve asked for `count` modes, the lowest `modes` kept. Cost: the two
// ladders' sparse eigensolves; the modes [N x K] are the one large array, written once.
ops::OperationArrays hodgeDiracModes(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const int count = static_cast<int>(ops::numberOf(parameters, "count")), modes = static_cast<int>(ops::numberOf(parameters, "modes"));
  if (modes < 1 || count < modes) throw std::invalid_argument("hodgeDiracEigensolve: modes is at least 1 and count at least modes");
  geometry::DelaunayOptions delaunay;
  delaunay.mollify = ops::numberOf(parameters, "mollify");
  delaunay.flipEps = ops::numberOf(parameters, "flip_eps");
  const std::vector<double> positions = ops::realsOf(reads.at("surface/positions"), "the surface's positions");
  const std::vector<std::int32_t> faces = indicesOf(reads.at("surface/faces"), "the surface's faces");
  const geometry::SurfaceArrays arrays =
      geometry::surfaceArrays(positions.data(), static_cast<int>(positions.size() / 3), faces.data(), static_cast<int>(faces.size() / 3), geometry::intrinsicOptions(true, delaunay));
  const geometry::hodgedirac::HodgeDirac pencil = geometry::hodgedirac::assemble(arrays, ops::numberOf(parameters, "star1_floor"), delaunay.mollify, delaunay.flipEps);
  if (indicesOf(reads.at("triangulation/faces"), "the triangulation's faces") != pencil.complex.faces ||
      indicesOf(reads.at("triangulation/edges"), "the triangulation's edges") != pencil.complex.edges)
    throw std::invalid_argument("hodgeDiracEigensolve: the triangulation is not the intrinsic triangulation of the surface with mollify " + std::to_string(delaunay.mollify) +
                                " and flip_eps " + std::to_string(delaunay.flipEps) + " (the triangulation L-M06 gives from the same surface with the same options)");
  geometry::HodgeSolveOptions options;
  options.limit = modes;
  const geometry::EigenResult solved = geometry::hodgeDiracEigensolve(pencil, count, false, options);
  if (solved.k < modes)
    throw std::invalid_argument("hodgeDiracEigensolve: the solve asked for " + std::to_string(count) + " modes gave " + std::to_string(solved.k) + " under its eigenvalue cut, fewer than the " +
                                std::to_string(modes) + " kept: ask for more");
  const auto kept = static_cast<std::int64_t>(modes), cells = static_cast<std::int64_t>(solved.eigenvectors.rows());
  std::vector<double> mu(static_cast<std::size_t>(kept)), lambda(static_cast<std::size_t>(kept)), eigenvectors(static_cast<std::size_t>(cells * kept));
  std::vector<std::int32_t> kinds(static_cast<std::size_t>(kept));
  for (std::int64_t k = 0; k < kept; ++k) {
    mu[static_cast<std::size_t>(k)] = solved.eigenvalues(k);
    lambda[static_cast<std::size_t>(k)] = solved.eigenvalues(k) * solved.eigenvalues(k);
    kinds[static_cast<std::size_t>(k)] = solved.kind(k);
  }
  Eigen::Map<RowMajor>(eigenvectors.data(), cells, kept) = solved.eigenvectors.leftCols(kept);
  ops::OperationArrays out;
  out["line/positions"] = ops::OperationArray::of(std::move(mu), {kept});
  out["eigenvalues/values"] = ops::OperationArray::of(std::move(lambda), {kept});
  out["kinds/values"] = ops::OperationArray::of(std::move(kinds), {kept});
  out["stars/values"] = ops::OperationArray::of(std::vector<double>(pencil.M.data(), pencil.M.data() + pencil.M.size()), {static_cast<std::int64_t>(pencil.M.size())});
  out["eigenvectors/values"] = ops::OperationArray::of(std::move(eigenvectors), {cells, kept});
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
  // the vertex mass: a diagonal CSR operator, one entry a vertex
  const std::vector<double> mass = ops::realsOf(reads.at("mass/data"), "the mass");
  const std::vector<std::int64_t> mass_columns = ops::integersOf(reads.at("mass/indices"), "the mass's indices"), mass_rows = ops::integersOf(reads.at("mass/indptr"), "the mass's row pointers");
  const auto vertices = static_cast<Eigen::Index>(mass.size());
  if (static_cast<Eigen::Index>(mass_rows.size()) != vertices + 1) throw std::invalid_argument("eigenmode_gain: `mass` is not diagonal: one entry a vertex");
  for (Eigen::Index v = 0; v < vertices; ++v)
    if (mass_rows[static_cast<std::size_t>(v)] != v || mass_columns[static_cast<std::size_t>(v)] != v) throw std::invalid_argument("eigenmode_gain: `mass` is not diagonal: one entry a vertex");
  const auto& modes = reads.at("eigenvectors/values");
  if (modes.shape.size() != 2 || modes.shape[0] < vertices)
    throw std::invalid_argument("eigenmode_gain: `eigenvectors` is [(V + E + F) x K] mixed forms with V = " + std::to_string(vertices));
  const Eigen::Index count_of_modes = modes.shape[1];
  const std::vector<double> lambda = ops::realsOf(reads.at("eigenvalues/values"), "the eigenvalues");
  const std::vector<std::int64_t> kind_values = ops::integersOf(reads.at("kinds/values"), "the kinds");
  if (static_cast<Eigen::Index>(lambda.size()) != count_of_modes || static_cast<Eigen::Index>(kind_values.size()) != count_of_modes)
    throw std::invalid_argument("eigenmode_gain: the eigenvalues and the kinds are one value a mode (" + std::to_string(count_of_modes) + " modes)");
  const std::vector<double> stacked = ops::realsOf(modes, "the eigenvectors");
  const std::vector<int> kind(kind_values.begin(), kind_values.end());
  ModeAnalysis read;
  try {
    read = modeAnalysis(Eigen::Map<const RowMajor>(stacked.data(), modes.shape[0], count_of_modes).topRows(vertices), Eigen::Map<const Eigen::VectorXd>(mass.data(), vertices), kind,
                        ModeKinds::exact_and_constant, ModeNormalisation::unit_mass);
  } catch (const std::invalid_argument& e) {
    throw std::invalid_argument(std::string("eigenmode_gain: ") + e.what());
  }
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
  });
}

}  // namespace nxr::spectral
