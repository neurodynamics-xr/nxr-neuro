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
#include "nxr/geometry/mesh_checks.h"
#include "nxr/geometry/surface_arrays.h"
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
  });
}

}  // namespace nxr::spectral
