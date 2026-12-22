// nxr::geometry — the exterior calculus toolbox's implementations run as steps (nxr/exterior_calculus/operation_implementations.h): the toolbox's own assembly
// (surface_arrays.h, dec.h) between the arrays its signature declares.
#include "nxr/exterior_calculus/operation_implementations.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Sparse>

#include "nxr/core/operation.h"
#include "nxr/exterior_calculus/dec.h"
#include "nxr/exterior_calculus/lattice_conduction.h"
#include "nxr/exterior_calculus/product_fields.h"
#include "nxr/exterior_calculus/volume_complex.h"
#include "nxr/exterior_calculus/volume_conduction.h"
#include "nxr/exterior_calculus/volume_field_lines.h"
#include "nxr/exterior_calculus/volume_magnetic.h"
#include "nxr/geometry/lattice_fill.h"
#include "nxr/geometry/surface_arrays.h"
#include "nxr/exterior_calculus/product_complex.h"
#include "nxr/linear_algebra/crossspectral_decomposition.h"
#include "nxr/statistics/lagfree.h"
#include "nxr/signal/shapes.h"

namespace nxr::geometry {

namespace {

namespace ops = nxr::operators;

// a sparse matrix [to cells x from cells] as the three CSR arrays of `role` (data, indices, indptr; int64 indices)
void csrOf(const Eigen::SparseMatrix<double>& matrix, const std::string& role, ops::OperationArrays& out) {
  Eigen::SparseMatrix<double, Eigen::RowMajor> rows = matrix;
  rows.makeCompressed();
  const auto nonzeros = static_cast<std::int64_t>(rows.nonZeros()), count = static_cast<std::int64_t>(rows.rows());
  out[role + "/data"] = ops::OperationArray::of(std::vector<double>(rows.valuePtr(), rows.valuePtr() + nonzeros), {nonzeros});
  out[role + "/indices"] = ops::OperationArray::of(std::vector<std::int64_t>(rows.innerIndexPtr(), rows.innerIndexPtr() + nonzeros), {nonzeros});
  out[role + "/indptr"] = ops::OperationArray::of(std::vector<std::int64_t>(rows.outerIndexPtr(), rows.outerIndexPtr() + count + 1), {count + 1});
}

// L-M06: the operator mesh (intrinsic: the mollified Delaunay triangulation, its edge e the halfedge pair 2e, 2e + 1, tail to tip as d0 orients it; embedded: the
// input's faces, each edge's ends read from d0's row) and the DEC matrices on it, with the cotangent stiffness and the bending operator. Cost: the triangulation
// (flips), one sparse assembly and two sparse products.
ops::OperationArrays assembleDEC(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const std::string& mesh = ops::textOf(parameters, "mesh");
  if (mesh != "intrinsic" && mesh != "embedded") throw std::invalid_argument("assembleDECOperators: mesh is intrinsic or embedded, not '" + mesh + "'");
  IntrinsicOptions options;
  options.intrinsic = mesh == "intrinsic";
  options.mollify = ops::numberOf(parameters, "mollify");
  options.flipEps = ops::numberOf(parameters, "flip_eps");
  const std::vector<double> positions = ops::realsOf(reads.at("surface/positions"), "the surface's positions");
  std::vector<std::int32_t> faces;
  for (const auto i : ops::integersOf(reads.at("surface/faces"), "the surface's faces")) faces.push_back(static_cast<std::int32_t>(i));
  const int vertices = static_cast<int>(positions.size() / 3), triangles = static_cast<int>(faces.size() / 3);
  const SurfaceArrays arrays = surfaceArrays(positions.data(), vertices, faces.data(), triangles, options);
  const DECOperators dec = assembleDECOperators(arrays);
  const auto edges = static_cast<std::int64_t>(dec.d0.rows());
  std::vector<std::int32_t> ends(static_cast<std::size_t>(2 * edges)), corners(static_cast<std::size_t>(3 * triangles));
  if (options.intrinsic) {
    const auto& t = arrays.triangulation;
    for (std::int64_t e = 0; e < edges; ++e) {
      ends[static_cast<std::size_t>(2 * e)] = static_cast<std::int32_t>(t.halfedgeVertex[static_cast<std::size_t>(2 * e)]);
      ends[static_cast<std::size_t>(2 * e + 1)] = static_cast<std::int32_t>(t.halfedgeVertex[static_cast<std::size_t>(2 * e + 1)]);
    }
    for (int f = 0; f < triangles; ++f) {
      auto h = t.faceHalfedge[static_cast<std::size_t>(f)];
      for (int k = 0; k < 3; ++k, h = t.halfedgeNext[static_cast<std::size_t>(h)])
        corners[static_cast<std::size_t>(3 * f + k)] = static_cast<std::int32_t>(t.halfedgeVertex[static_cast<std::size_t>(h)]);
    }
  } else {
    corners = faces;
    const Eigen::SparseMatrix<double, Eigen::RowMajor> d0 = dec.d0;
    for (std::int64_t e = 0; e < edges; ++e)
      for (Eigen::SparseMatrix<double, Eigen::RowMajor>::InnerIterator it(d0, static_cast<Eigen::Index>(e)); it; ++it)
        ends[static_cast<std::size_t>(2 * e + (it.value() > 0 ? 1 : 0))] = static_cast<std::int32_t>(it.col());
  }
  ops::OperationArrays out;
  out["triangulation/faces"] = ops::OperationArray::of(std::move(corners), {triangles, 3});
  out["triangulation/edges"] = ops::OperationArray::of(std::move(ends), {edges, 2});
  csrOf(dec.d0, "d0", out);
  csrOf(dec.d1, "d1", out);
  csrOf(dec.hodge0, "hodge0", out);
  csrOf(dec.hodge1, "hodge1", out);
  csrOf(dec.hodge2, "hodge2", out);
  csrOf(dec.hodge1Inverse, "hodge1Inverse", out);
  csrOf(Eigen::SparseMatrix<double>(dec.d0.transpose() * dec.hodge1 * dec.d0), "laplacian", out);
  try {
    csrOf(bendingOperator(dec), "bending", out);
  } catch (const std::invalid_argument& e) {
    throw std::invalid_argument(std::string("assembleDECOperators: ") + e.what());
  }
  return out;
}

// ── A FIELD ON A PRODUCT M x M held as its parts (product_fields.h): the draws [D x n] complex (a draw's cells contiguous), the right draws (none: Hermitian), the
//    weights [D] (none: 1 each). Read and given as those arrays; the dense values are never formed here. ──

namespace pr = nxr::geometry::product;
using RowMajor = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

// complex values of an array: complex128, complex64, or their two parts on a last axis of 2 (float64, float32); the shape in complex values
std::vector<std::complex<double>> complexOf(const ops::OperationArray& a, const std::string& what, std::vector<std::int64_t>& shape) {
  shape = a.shape;
  const bool parts = (a.dtype == "float64" || a.dtype == "float32") && !shape.empty() && shape.back() == 2;
  if (parts) shape.pop_back();
  std::int64_t count = 1;
  for (const auto d : shape) count *= d;
  std::vector<std::complex<double>> out(static_cast<std::size_t>(count));
  if (a.dtype == "complex128" || (parts && a.dtype == "float64")) {
    const auto* v = static_cast<const std::complex<double>*>(a.data);
    out.assign(v, v + count);
  } else if (a.dtype == "complex64" || (parts && a.dtype == "float32")) {
    const auto* v = static_cast<const std::complex<float>*>(a.data);
    for (std::int64_t k = 0; k < count; ++k) out[static_cast<std::size_t>(k)] = std::complex<double>(v[k]);
  } else {
    throw std::invalid_argument(what + " holds complex values, not " + a.dtype);
  }
  return out;
}

// a field of draws on M, values [n x D] (the draw fastest) or [n], as the columns [n x D]
pr::MatrixXcd drawColumnsOf(const ops::OperationArray& a, const std::string& what) {
  std::vector<std::int64_t> shape;
  const auto values = complexOf(a, what, shape);
  if (shape.empty() || shape.size() > 2) throw std::invalid_argument(what + " is [cells x draws] or [cells]");
  const Eigen::Index n = shape[0], draws = shape.size() == 2 ? shape[1] : 1;
  return Eigen::Map<const Eigen::Matrix<std::complex<double>, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(values.data(), n, draws);
}

// a part of draws [D x n] (cells contiguous) as the columns [n x D]; one cross-spectrum only (a part [D x F x n] holds one a bin: refused)
pr::MatrixXcd partColumnsOf(const ops::OperationArray& a, const std::string& what) {
  std::vector<std::int64_t> shape;
  const auto values = complexOf(a, what, shape);
  if (shape.size() == 3 && shape[1] != 1)
    throw std::invalid_argument(what + " hold one cross-spectrum a frequency bin (" + std::to_string(shape[1]) + "): this operation reads one; a bin or a band of them is read first");
  if (shape.size() != 2 && shape.size() != 3) throw std::invalid_argument(what + " are [draws x cells]");
  return Eigen::Map<const pr::MatrixXcd>(values.data(), shape.back(), shape[0]);
}

// the field on M x M a role holds as its parts
pr::ProductField productFieldOf(const ops::OperationArrays& reads, const std::string& role) {
  const auto draws = reads.find(role + "/draws");
  if (draws == reads.end()) throw std::invalid_argument("`" + role + "` is not held as its draws");
  pr::MatrixXcd left = partColumnsOf(draws->second, "the draws of `" + role + "`"), right;
  if (const auto r = reads.find(role + "/right_draws"); r != reads.end()) right = partColumnsOf(r->second, "the right draws of `" + role + "`");
  Eigen::VectorXd weights;
  if (const auto w = reads.find(role + "/weights"); w != reads.end()) {
    const std::vector<double> per = ops::realsOf(w->second, "the weights of `" + role + "`");
    weights = Eigen::Map<const Eigen::VectorXd>(per.data(), static_cast<Eigen::Index>(per.size()));
  }
  const Eigen::Index count = left.cols();
  return pr::factoredField(std::move(left), std::move(right), std::move(weights), std::vector<std::int64_t>(static_cast<std::size_t>(count), 0), 1);
}

// a field on M x M given as its parts: draws, right draws when not Hermitian, weights when not 1 each
void giveProductField(const pr::ProductField& field, const std::string& role, ops::OperationArrays& out) {
  if (field.storage != pr::ProductField::Storage::factored || field.rest != 1 || field.leftBasis.size() || field.rightBasis.size())
    throw std::invalid_argument("a field on M x M is given as the draws of one cross-spectrum on the cells");
  const auto part = [](const pr::MatrixXcd& columns) {
    return ops::OperationArray::of(std::vector<std::complex<double>>(columns.data(), columns.data() + columns.size()), {static_cast<std::int64_t>(columns.cols()), static_cast<std::int64_t>(columns.rows())});
  };
  out[role + "/draws"] = part(field.left);
  if (field.right.size()) out[role + "/right_draws"] = part(field.right);
  bool ones = true;
  for (Eigen::Index k = 0; k < field.weights.size(); ++k) ones = ones && field.weights(k) == 1.0;
  if (!ones) out[role + "/weights"] = ops::OperationArray::of(std::vector<double>(field.weights.data(), field.weights.data() + field.weights.size()), {static_cast<std::int64_t>(field.weights.size())});
}

std::vector<double> realValuesOf(const ops::OperationArrays& reads, const std::string& key, const std::string& what, Eigen::Index cells) {
  std::vector<double> v = ops::realsOf(reads.at(key), what);
  if (static_cast<Eigen::Index>(v.size()) != cells) throw std::invalid_argument(what + " is one real value a cell of the spectrum's factor (" + std::to_string(cells) + ")");
  return v;
}

std::vector<std::int32_t> edgesOf(const ops::OperationArray& a, const std::string& what) {
  if (a.shape.size() != 2 || a.shape[1] != 2) throw std::invalid_argument(what + " names no edges [E x 2] (tail, tip)");
  std::vector<std::int32_t> out;
  for (const auto v : ops::integersOf(a, what)) out.push_back(static_cast<std::int32_t>(v));
  return out;
}

template <class F>
auto refusingAs(const std::string& operation, F run) {
  try {
    return run();
  } catch (const std::invalid_argument& e) {
    throw std::invalid_argument(operation + ": " + e.what());
  }
}

// L-M40 cross_spectrum: C(x, y) = sum over the draws of z(x) conj(z(y)) (Hermitian), or with right draws sum l(x) conj(r(y)); held as the draws. Cost: one copy.
ops::OperationArrays crossSpectrum(const ops::OperationArrays& reads, const ops::OperationParameters&) {
  return refusingAs("cross_spectrum", [&] {
    pr::MatrixXcd left = drawColumnsOf(reads.at("draws/values"), "`draws`"), right;
    if (const auto r = reads.find("right_draws/values"); r != reads.end()) {
      right = drawColumnsOf(r->second, "`right_draws`");
      if (right.rows() != left.rows() || right.cols() != left.cols()) throw std::invalid_argument("`right_draws` and `draws` have different shapes");
    }
    ops::OperationArrays out;
    const Eigen::Index count = left.cols();
    giveProductField(pr::factoredField(std::move(left), std::move(right), Eigen::VectorXd(), std::vector<std::int64_t>(static_cast<std::size_t>(count), 0), 1), "spectrum", out);
    return out;
  });
}

// L-E14 product_swap: (swap C)(x, y) = C(y, x), on the draws. Cost: O(n D).
ops::OperationArrays productSwap(const ops::OperationArrays& reads, const ops::OperationParameters&) {
  return refusingAs("product_swap", [&] {
    ops::OperationArrays out;
    giveProductField(pr::swap(productFieldOf(reads, "spectrum")), "swapped", out);
    return out;
  });
}

// L-M41 diagonal_pullback: C(x, x), real when Hermitian (the power), complex otherwise. Cost: O(n D).
ops::OperationArrays diagonalPullback(const ops::OperationArrays& reads, const ops::OperationParameters&) {
  return refusingAs("diagonal_pullback", [&] {
    const pr::ProductField field = productFieldOf(reads, "spectrum");
    const pr::MatrixXcd diagonal = pr::diagonal(field);   // [n x 1]
    const auto n = static_cast<std::int64_t>(diagonal.rows());
    ops::OperationArrays out;
    if (field.hermitian()) {
      std::vector<double> power(static_cast<std::size_t>(n));
      for (std::int64_t x = 0; x < n; ++x) power[static_cast<std::size_t>(x)] = diagonal(x, 0).real();
      out["power/values"] = ops::OperationArray::of(std::move(power), {n});
    } else {
      out["power/values"] = ops::OperationArray::of(std::vector<std::complex<double>>(diagonal.data(), diagonal.data() + n), {n});
    }
    return out;
  });
}

// L-D12 phase_current: Im C(tip, tail) on the named edges of the spectrum's factor; or, carried by a dense map T [V x n] from the factor to a triangulation, Im (T C T^T)(tip, tail)
// on its edges, T applied to the draws and only the edge pairs read (readPairs; T C T^T is never formed). Cost: O(n D + E D), carried O(V n D + E D).
ops::OperationArrays phaseCurrent(const ops::OperationArrays& reads, const ops::OperationParameters&) {
  return refusingAs("phase_current", [&] {
    const pr::ProductField field = productFieldOf(reads, "spectrum");
    const bool carried = reads.count("interpolation/values") > 0, onto = reads.count("triangulation/edges") > 0;
    if (carried != onto) throw std::invalid_argument("`interpolation` and `triangulation` are given together: the map from the spectrum's factor to a surface and the surface whose edges the current is read on");
    Eigen::VectorXd current;
    if (!carried) {
      if (!reads.count("factor/edges")) throw std::invalid_argument("the spectrum's factor names no edges [E x 2] (tail, tip)");
      current = pr::transverseDerivative(field, edgesOf(reads.at("factor/edges"), "the spectrum's factor")).col(0);
    } else {
      const std::vector<std::int32_t> edges = edgesOf(reads.at("triangulation/edges"), "`triangulation`");
      const auto& map = reads.at("interpolation/values");
      const Eigen::Index n = field.leftCells();
      if (map.shape.size() != 2 || map.shape[1] != n) throw std::invalid_argument("`interpolation` is a dense [vertices x " + std::to_string(n) + "] matrix: one column a cell of the spectrum's factor");
      const std::vector<double> values = ops::realsOf(map, "`interpolation`");
      const Eigen::MatrixXd readout = Eigen::Map<const RowMajor>(values.data(), map.shape[0], n);
      if (!field.hermitian()) throw std::invalid_argument("`spectrum` is not a Hermitian cross-spectrum (cross_spectrum of one field of draws makes one)");
      current = pr::readPairs(field, {readout}, 1, edges, false, pr::kCurrentRead).current.col(0);
    }
    ops::OperationArrays out;
    out["current/values"] = ops::OperationArray::of(std::vector<double>(current.data(), current.data() + current.size()), {static_cast<std::int64_t>(current.size())});
    return out;
  });
}

// L-E15 product_gain: h_left(x) h_right(y) on the cells, the draws scaled (stays factored). Cost: O(n D).
ops::OperationArrays productGain(const ops::OperationArrays& reads, const ops::OperationParameters&) {
  return refusingAs("product_gain", [&] {
    const pr::ProductField field = productFieldOf(reads, "spectrum");
    const auto left = realValuesOf(reads, "left_gain/values", "`left_gain`", field.leftCells()), right = realValuesOf(reads, "right_gain/values", "`right_gain`", field.rightCells());
    ops::OperationArrays out;
    giveProductField(pr::separableGain(field, Eigen::Map<const Eigen::VectorXd>(left.data(), static_cast<Eigen::Index>(left.size())),
                                       Eigen::Map<const Eigen::VectorXd>(right.data(), static_cast<Eigen::Index>(right.size()))),
                     "gained", out);
    return out;
  });
}

// L-E13 product_laplacian: the gain lambda_a + lambda_b on a spectrum on a line of eigenmodes, (Lambda l) r^H + l (Lambda r)^H: twice the draws. Cost: O(n D).
ops::OperationArrays productLaplacian(const ops::OperationArrays& reads, const ops::OperationParameters&) {
  return refusingAs("product_laplacian", [&] {
    const pr::ProductField field = productFieldOf(reads, "spectrum");
    const auto lambda = realValuesOf(reads, "eigenvalues/values", "`eigenvalues`", field.leftCells());
    const Eigen::Map<const Eigen::VectorXd> eigenvalues(lambda.data(), static_cast<Eigen::Index>(lambda.size()));
    ops::OperationArrays out;
    giveProductField(pr::productLaplacian(field, eigenvalues, eigenvalues), "laplacian", out);
    return out;
  });
}

// L-M42 near_diagonal: the pairs (x, y) within `rings` edges of each other on the factor's NAMED edges (both orders, the diagonal included; nearDiagonalPairs,
// a breadth-first search), and C there, read from the draws for those pairs alone (pairs: O(P D)). Gives the pairs as points (x, y, 0: the two cells'
// indices; their count known only when it runs) and the values on them.
ops::OperationArrays nearDiagonal(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  return refusingAs("near_diagonal", [&] {
    const pr::ProductField field = productFieldOf(reads, "spectrum");
    if (!reads.count("factor/edges")) throw std::invalid_argument("the spectrum's factor names no edges [E x 2] (tail, tip)");
    const double rings = ops::numberOf(parameters, "rings");
    if (!(rings >= 0)) throw std::invalid_argument("`rings` is a whole number of at least 0");
    const std::vector<std::int32_t> list = pr::nearDiagonalPairs(field.leftCells(), edgesOf(reads.at("factor/edges"), "the spectrum's factor"), static_cast<int>(rings));
    const auto count = static_cast<std::int64_t>(list.size() / 2);
    const pr::MatrixXcd values = pr::pairs(field, list);   // [P x 1]
    std::vector<double> positions(static_cast<std::size_t>(3 * count), 0.0);
    for (std::int64_t k = 0; k < count; ++k) {   // placement: the pair's two indices as the point's first two coordinates
      positions[static_cast<std::size_t>(3 * k)] = list[static_cast<std::size_t>(2 * k)];
      positions[static_cast<std::size_t>(3 * k + 1)] = list[static_cast<std::size_t>(2 * k + 1)];
    }
    ops::OperationArrays out;
    out["pairs/positions"] = ops::OperationArray::of(std::move(positions), {count, 3});
    out["values/values"] = ops::OperationArray::of(std::vector<std::complex<double>>(values.data(), values.data() + count), {count});
    return out;
  });
}

// L-M24 zero_lag_mixing: the symmetric square root of the real part of a cross-spectrum at unit mean channel variance, a dense operator on the spectrum's factor
// (a surrogate's unmixed draw awaits it). The cross-spectrum is formed densely [n x n]: for the channels of a sensor array, not for a cortex.
ops::OperationArrays zeroLagMixingOfSpectrum(const ops::OperationArrays& reads, const ops::OperationParameters&) {
  return refusingAs("zero_lag_mixing", [&] {
    const pr::ProductField field = productFieldOf(reads, "spectrum");
    const std::vector<pr::MatrixXcd> dense = pr::denseValues(field);
    if (dense.size() != 1) throw std::invalid_argument("`spectrum` holds one cross-spectrum on its cells (no rest cells)");
    const Eigen::MatrixXd mixing = nxr::statistics::zeroLagMixing(dense[0].real());
    std::vector<double> values(static_cast<std::size_t>(mixing.size()));
    for (Eigen::Index row = 0; row < mixing.rows(); ++row)
      for (Eigen::Index column = 0; column < mixing.cols(); ++column) values[static_cast<std::size_t>(row * mixing.cols() + column)] = mixing(row, column);   // row-major
    ops::OperationArrays out;
    out["mixing/values"] = ops::OperationArray::of(std::move(values), {mixing.rows(), mixing.cols()});
    return out;
  });
}

// L-M40 product_complex: THE PRODUCT COMPLEX OF A LIST OF MANIFOLDS (points, lines as paths, surfaces by their own triangles), assembled (productComplex: the
// cells by the product of the factors' counts, d by the Leibniz rule): its counts of cells a degree, its Betti numbers (bettiOf) and the largest |d_(k+1) d_k|
// (0 above the second to last degree). Each factor is read by its kind and counts (the attributes the plan states: factors_k_kind, factors_k_cells, a line's
// factors_k_spacing) and, a surface, its positions and faces. For small products only (about 2,000,000 cells at most: the factors' own rows give a larger
// product's Betti numbers by Kunneth). Gives the degrees as points (0, 1, ...; their count known only when it runs) and the three fields on them.
ops::OperationArrays productComplexOfFactors(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  return refusingAs("product_complex", [&] {
    const auto count = static_cast<std::int64_t>(ops::numberOf(parameters, "factors_count"));
    std::vector<pr::CellComplex> factors;
    for (std::int64_t k = 0; k < count; ++k) {
      const std::string role = "factors_" + std::to_string(k);
      const std::string& kind = ops::textOf(parameters, role + "_kind");
      const auto vertices = static_cast<std::int64_t>(ops::numbersOf(parameters, role + "_cells").at(0));
      if (kind == "points") factors.push_back(pr::pointsComplex(vertices));
      else if (kind == "line") factors.push_back(pr::lineComplex(vertices, ops::numberOf(parameters, role + "_spacing")));
      else if (kind == "surface") {
        if (!reads.count(role + "/positions") || !reads.count(role + "/faces")) throw std::invalid_argument("the surface " + role + " holds no positions and faces");
        const std::vector<double> positions = ops::realsOf(reads.at(role + "/positions"), "a surface's positions");
        std::vector<std::int32_t> faces;
        for (const auto v : ops::integersOf(reads.at(role + "/faces"), "a surface's faces")) faces.push_back(static_cast<std::int32_t>(v));
        factors.push_back(pr::surfaceComplex(embeddedDEC(surfaceArrays(positions.data(), static_cast<int>(positions.size() / 3), faces.data(), static_cast<int>(faces.size() / 3)))));
      } else {
        throw std::invalid_argument("the factor " + role + " is a " + kind + ": the factors of a product complex are points, line or surface manifolds");
      }
    }
    std::int64_t cells = 1;
    for (const auto& f : factors) {
      std::int64_t total = 0;
      for (const auto c : f.counts) total += c;
      cells *= std::max<std::int64_t>(total, 1);
    }
    if (cells > 2000000) throw std::invalid_argument("the product has about " + std::to_string(cells) + " cells: it is assembled for small products only (the factors' own rows carry its Betti numbers by Kunneth)");
    const pr::CellComplex product = pr::productComplex(factors);
    const homology::Betti betti = pr::bettiOf(product);
    const std::int64_t degrees = product.rank() + 1;
    std::vector<std::int64_t> counts(product.counts.begin(), product.counts.end()), numbers(betti.begin(), betti.end());
    numbers.resize(static_cast<std::size_t>(degrees), 0);
    std::vector<double> residual(static_cast<std::size_t>(degrees), 0.0), at(static_cast<std::size_t>(degrees));
    for (std::int64_t k = 0; k < degrees; ++k) {
      at[static_cast<std::size_t>(k)] = static_cast<double>(k);
      if (k + 1 < static_cast<std::int64_t>(product.d.size())) {
        const Eigen::SparseMatrix<double> dd = product.d[static_cast<std::size_t>(k + 1)] * product.d[static_cast<std::size_t>(k)];
        residual[static_cast<std::size_t>(k)] = dd.nonZeros() ? Eigen::Map<const Eigen::VectorXd>(dd.valuePtr(), dd.nonZeros()).cwiseAbs().maxCoeff() : 0.0;
      }
    }
    ops::OperationArrays out;
    out["degrees/positions"] = ops::OperationArray::of(std::move(at), {degrees});
    out["cells/values"] = ops::OperationArray::of(std::move(counts), {degrees});
    out["betti/values"] = ops::OperationArray::of(std::move(numbers), {degrees});
    out["residual/values"] = ops::OperationArray::of(std::move(residual), {degrees});
    return out;
  });
}

// L-M04 standing_patterns: THE STANDING PART OF A CROSS-SPECTRUM, SPLIT FROM THE TRAVELLING PART AND ANALYSED APART. `spectrum`: a Hermitian cross-spectrum C on
// M x M held as its draws, of one member or of several (its part `members`: each draw's member, a field on M x M x members, C_e the sum of the member's draws);
// `count`: how many leading patterns (no default). The standing part is Re C (symmetric, the in-phase coupling), the travelling part Im C (antisymmetric, the
// quadrature coupling the phase current reads), C = sum_e C_e. Each C_e made dense ONCE on M's cells (denseValues: one product a member, O(n^2 D)) and stacked as
// the columns of one [n^2 x E] array, every reduction over it at once; then the leading `count` eigenvectors of Re C (spectral::leading, one dense symmetric
// eigensolve, O(n^3)), each real at unit norm with its largest entry positive, and its eigenvalue's share of tr Re C; the parts' energies off the diagonal
// ||Re C||_F^2 - sum_x C(x, x)^2 and ||Im C||_F^2 and their shares; per member the same two energies and shares, and the travelling energy summed over the
// members against the net one of their sum (equal with one member). Gives [n x count] + 2 count + 4 + 4 E + 2 numbers.
ops::OperationArrays standingPatterns(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  return refusingAs("standing_patterns", [&] {
    pr::MatrixXcd left = partColumnsOf(reads.at("spectrum/draws"), "the draws of `spectrum`"), right;
    if (const auto r = reads.find("spectrum/right_draws"); r != reads.end()) right = partColumnsOf(r->second, "the right draws of `spectrum`");
    const Eigen::Index draws = left.cols();
    Eigen::VectorXd weights;
    if (const auto w = reads.find("spectrum/weights"); w != reads.end()) {
      const std::vector<double> per = ops::realsOf(w->second, "the weights of `spectrum`");
      weights = Eigen::Map<const Eigen::VectorXd>(per.data(), static_cast<Eigen::Index>(per.size()));
    }
    std::vector<std::int64_t> member_of(static_cast<std::size_t>(draws), 0);
    std::int64_t members = 1;
    if (const auto m = reads.find("spectrum/members"); m != reads.end()) {
      member_of = ops::integersOf(m->second, "the members of `spectrum`");
      if (static_cast<Eigen::Index>(member_of.size()) != draws) throw std::invalid_argument("the members of `spectrum` are one a draw");
      members = member_of.empty() ? 1 : *std::max_element(member_of.begin(), member_of.end()) + 1;
    }
    const std::vector<pr::MatrixXcd> per_member = pr::denseValues(pr::factoredField(std::move(left), std::move(right), std::move(weights), std::move(member_of), members));
    const auto E = static_cast<std::int64_t>(per_member.size());
    const std::int64_t n = per_member[0].rows();
    const auto count = static_cast<std::int64_t>(ops::numberOf(parameters, "count"));
    if (count < 1 || count > n) throw std::invalid_argument("`count` (" + std::to_string(count) + ") is at least 1 and at most the cells of the spectrum's factor (" + std::to_string(n) + ")");
    pr::MatrixXcd stack(n * n, E);
    for (std::int64_t e = 0; e < E; ++e) stack.col(e) = Eigen::Map<const Eigen::VectorXcd>(per_member[static_cast<std::size_t>(e)].data(), n * n);   // placement (a copy a member)
    const Eigen::VectorXcd summed = stack.rowwise().sum();
    const pr::MatrixXcd C = Eigen::Map<const pr::MatrixXcd>(summed.data(), n, n);
    const Eigen::MatrixXd re = stack.real(), im = stack.imag();
    const Eigen::Map<const Eigen::MatrixXd, 0, Eigen::Stride<Eigen::Dynamic, Eigen::Dynamic>> diagonal_rows(re.data(), n, E, Eigen::Stride<Eigen::Dynamic, Eigen::Dynamic>(re.rows(), n + 1));
    const Eigen::RowVectorXd member_standing = re.colwise().squaredNorm() - diagonal_rows.colwise().squaredNorm(), member_travelling = im.colwise().squaredNorm();
    const Eigen::MatrixXd standing = 0.5 * (C.real() + C.real().transpose()), travelling = 0.5 * (C.imag() - C.imag().transpose());
    const nxr::spectral::Leading lead = nxr::spectral::leading(standing.cast<std::complex<double>>(), static_cast<int>(count));
    Eigen::MatrixXd patterns = lead.vectors.real();   // real up to rounding: the eigenvectors of a real symmetric matrix after their free phase is fixed
    const Eigen::RowVectorXd norms = patterns.colwise().norm();
    Eigen::RowVectorXd sign(count);
    for (std::int64_t i = 0; i < count; ++i) {   // the sign convention a pattern (count numbers): its largest entry positive
      Eigen::Index largest = 0;
      patterns.col(i).cwiseAbs().maxCoeff(&largest);
      sign(i) = (patterns(largest, i) < 0 ? -1.0 : 1.0) / std::max(norms(i), 1e-300);
    }
    const RowMajor rows = patterns * sign.asDiagonal();
    const double trace = standing.trace();
    const Eigen::VectorXd shares = lead.values / (trace > 0 ? trace : 1.0);
    const double standing_energy = standing.squaredNorm() - standing.diagonal().squaredNorm(), travelling_energy = travelling.squaredNorm(), total = standing_energy + travelling_energy;
    std::vector<double> numbers(static_cast<std::size_t>(count)), event_numbers(static_cast<std::size_t>(E)), event_energies(static_cast<std::size_t>(2 * E)), event_balance(static_cast<std::size_t>(2 * E));
    for (std::int64_t i = 0; i < count; ++i) numbers[static_cast<std::size_t>(i)] = static_cast<double>(i + 1);
    const Eigen::RowVectorXd member_total = member_standing + member_travelling;
    for (std::int64_t e = 0; e < E; ++e) {   // placement into [E x 2] row-major (the parts fastest), no arithmetic beyond a share's one division
      const auto k = static_cast<std::size_t>(e);
      event_numbers[k] = static_cast<double>(e);
      event_energies[2 * k] = member_standing(e);
      event_energies[2 * k + 1] = member_travelling(e);
      event_balance[2 * k] = member_total(e) > 0 ? member_standing(e) / member_total(e) : 0.0;
      event_balance[2 * k + 1] = member_total(e) > 0 ? member_travelling(e) / member_total(e) : 0.0;
    }
    ops::OperationArrays out;
    out["patterns/values"] = ops::OperationArray::of(std::vector<double>(rows.data(), rows.data() + rows.size()), {n, count});
    out["pattern_numbers/positions"] = ops::OperationArray::of(std::move(numbers), {count});
    out["eigenvalues/values"] = ops::OperationArray::of(std::vector<double>(lead.values.data(), lead.values.data() + count), {count});
    out["shares/values"] = ops::OperationArray::of(std::vector<double>(shares.data(), shares.data() + count), {count});
    out["parts/positions"] = ops::OperationArray::of(std::vector<double>{0, 1}, {2});
    out["energies/values"] = ops::OperationArray::of(std::vector<double>{standing_energy, travelling_energy}, {2});
    out["balance/values"] = ops::OperationArray::of(std::vector<double>{total > 0 ? standing_energy / total : 0.0, total > 0 ? travelling_energy / total : 0.0}, {2});
    out["events/positions"] = ops::OperationArray::of(std::move(event_numbers), {E});
    out["event_energies/values"] = ops::OperationArray::of(std::move(event_energies), {2 * E});
    out["event_balance/values"] = ops::OperationArray::of(std::move(event_balance), {2 * E});
    out["sums/positions"] = ops::OperationArray::of(std::vector<double>{0, 1}, {2});
    out["travelling_energies/values"] = ops::OperationArray::of(std::vector<double>{member_travelling.sum(), travelling_energy}, {2});
    return out;
  });
}


namespace lcd = nxr::geometry::lattice_conduction;
namespace vcd = nxr::geometry::volume_conduction;
namespace vfl = nxr::geometry::volume_field_lines;

// the cell complex of the lattice a role lies on, as the dispatch states a read lattice's attributes (`<role>_shape`, `<role>_voxel_to_mm`): its voxel-to-mm axis-aligned
// (the spacing on the diagonal, the origin in the last column)
lcd::Lattice latticeOfRole(const ops::OperationParameters& parameters, const std::string& role, const std::string& op) {
  if (!ops::hasParameter(parameters, role + "_shape") || !ops::hasParameter(parameters, role + "_voxel_to_mm")) throw std::invalid_argument(op + "`" + role + "` lies on no lattice (a volume manifold)");
  const std::vector<double>& shape = ops::numbersOf(parameters, role + "_shape");
  const std::vector<double>& transform = ops::numbersOf(parameters, role + "_voxel_to_mm");
  if (shape.size() != 3 || transform.size() != 16) throw std::invalid_argument(op + "`" + role + "` is a lattice of three axes with its voxel-to-mm transform");
  lcd::Lattice g;
  for (int a = 0; a < 3; ++a) {
    for (int c = 0; c < 3; ++c)
      if (a != c && transform[static_cast<std::size_t>(4 * a + c)] != 0) throw std::invalid_argument(op + "the volume is not axis-aligned (its voxel-to-mm has off-diagonal terms)");
    if (!(transform[static_cast<std::size_t>(5 * a)] > 0)) throw std::invalid_argument(op + "the volume's voxel-to-mm has a diagonal term not above 0");
    g.counts[static_cast<std::size_t>(a)] = static_cast<std::int64_t>(shape[static_cast<std::size_t>(a)]);
    g.spacing[static_cast<std::size_t>(a)] = transform[static_cast<std::size_t>(5 * a)];
    g.origin[static_cast<std::size_t>(a)] = transform[static_cast<std::size_t>(4 * a + 3)];
  }
  return g;
}

// the values of an array as doubles: a real or an integer dtype
std::vector<double> numbersOfArray(const ops::OperationArray& a, const std::string& what) {
  if (a.dtype == "int32" || a.dtype == "int64") {
    const auto v = ops::integersOf(a, what);
    return std::vector<double>(v.begin(), v.end());
  }
  return ops::realsOf(a, what);
}

lcd::Measure measureOf(const ops::OperationParameters& parameters, const std::string& op, bool pointAllowed) {
  const std::string& m = ops::textOf(parameters, "measure");
  if (m == "point" && pointAllowed) return lcd::Measure::Point;
  if (m == "edge") return lcd::Measure::Edge;
  if (m == "dual_face") return lcd::Measure::DualFace;
  if (m == "face") return lcd::Measure::Face;
  throw std::invalid_argument(op + "`measure` is one of " + (pointAllowed ? "point, " : "") + "edge, dual_face, face, not " + m);
}

// L-M33 on a lattice: B = mu_0 curl (G * J) for a current on the 1-cells (a flux through each dual face): the vector potential A = mu_0 G * J (1-cells; free space by
// zero padding to twice the lattice) and its curl B = d1 A (2-cells). Cost: two FFTs of the padded lattice.
ops::OperationArrays biotSavartOnLattice(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const std::string op = "lattice_biot_savart: ";
  return refusingAs("lattice_biot_savart", [&] {
    const lcd::Lattice g = latticeOfRole(parameters, "current", "");
    const std::vector<double> current = ops::realsOf(reads.at("current/values"), "`current`");
    if (static_cast<std::int64_t>(current.size()) != lcd::edges(g)) throw std::invalid_argument("`current` is one value an edge of the volume (a flux through each dual face)");
    std::vector<double> potential = lcd::freeSpacePotential(g, current, ops::numberOf(parameters, "permeability"));
    std::vector<double> flux = lcd::d1(g, potential);
    ops::OperationArrays out;
    out["vector_potential/values"] = ops::OperationArray::of(std::move(potential), {lcd::edges(g)});
    out["magnetic/values"] = ops::OperationArray::of(std::move(flux), {lcd::faces(g)});
    return out;
  });
}

// L-M25 on a lattice: a form's values read at points (mm) as its density: trilinear on the points (point) or each axis' component on its own staggered sub-lattice over
// the cell's measure (edge, dual_face, face). Cost: O(points).
ops::OperationArrays readOnLattice(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  return refusingAs("lattice_read_points", [&] {
    const lcd::Lattice g = latticeOfRole(parameters, "field", "");
    const lcd::Measure measure = measureOf(parameters, "", true);
    const std::vector<double> at = ops::realsOf(reads.at("points/positions"), "the points' positions");
    std::vector<double> values = lcd::readAtPoints(g, numbersOfArray(reads.at("field/values"), "`field`"), measure, at);
    const auto n = static_cast<std::int64_t>(at.size() / 3);
    ops::OperationArrays out;
    out["values/values"] = measure == lcd::Measure::Point ? ops::OperationArray::of(std::move(values), {n}) : ops::OperationArray::of(std::move(values), {n, 3});
    return out;
  });
}

// L-DR04 on a lattice: lines everywhere tangent to a form's density, from each seed both ways (midpoint rule). Cost: O(steps) a seed.
ops::OperationArrays streamlinesOnLattice(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  return refusingAs("lattice_streamlines", [&] {
    const lcd::Lattice g = latticeOfRole(parameters, "field", "");
    const lcd::Measure measure = measureOf(parameters, "", false);
    const std::vector<double> seeds = ops::realsOf(reads.at("seeds/positions"), "the seeds' positions");
    lcd::Streamlines s = lcd::streamlines(g, numbersOfArray(reads.at("field/values"), "`field`"), measure, seeds, ops::numberOf(parameters, "step"), static_cast<int>(ops::numberOf(parameters, "max_steps")),
                                          ops::numberOf(parameters, "stop_fraction"));
    const auto n = static_cast<std::int64_t>(s.line.size());
    if (n == 0) throw std::invalid_argument("no line starts at the seeds (the density is 0 there, or they are outside the lattice)");
    ops::OperationArrays out;
    out["paths/positions"] = ops::OperationArray::of(std::move(s.positions), {n, 3});
    out["line/values"] = ops::OperationArray::of(std::move(s.line), {n});
    out["magnitude/values"] = ops::OperationArray::of(std::move(s.magnitude), {n});
    return out;
  });
}

// ── A TETRAHEDRAL MESH (kind volume: positions [n x 3], tetrahedra `volumes` [m x 4]) and the fields on its cells ──

struct Tetrahedra {
  std::vector<double> positions;
  std::vector<std::int32_t> cells;
  std::int64_t vertices() const { return static_cast<std::int64_t>(positions.size() / 3); }
  std::int64_t count() const { return static_cast<std::int64_t>(cells.size() / 4); }
};
Tetrahedra tetrahedraOf(const ops::OperationArrays& reads, const std::string& role) {
  Tetrahedra t;
  t.positions = ops::realsOf(reads.at(role + "/positions"), "the mesh's positions");
  for (const auto i : ops::integersOf(reads.at(role + "/volumes"), "the mesh's tetrahedra")) t.cells.push_back(static_cast<std::int32_t>(i));
  if (t.positions.size() % 3 != 0 || t.cells.size() % 4 != 0) throw std::invalid_argument("a tetrahedral mesh's positions are [n x 3] and its tetrahedra [m x 4]");
  return t;
}
// the conductivity on the tetrahedra (one value each, S/m; air as NaN is 0)
std::vector<double> conductivityOf(const ops::OperationArrays& reads, const Tetrahedra& mesh) {
  std::vector<double> sigma = ops::realsOf(reads.at("conductivity/values"), "`conductivity`");
  if (static_cast<std::int64_t>(sigma.size()) != mesh.count()) throw std::invalid_argument("`conductivity` has one value a tetrahedron (" + std::to_string(mesh.count()) + ")");
  for (auto& x : sigma)
    if (std::isnan(x)) x = 0;
  return sigma;
}
std::array<double, 3> tripleOf(const ops::OperationParameters& parameters, const std::string& name) {
  const std::vector<double>& v = ops::numbersOf(parameters, name);
  if (v.size() != 3) throw std::invalid_argument("`" + name + "` is three numbers");
  return {v[0], v[1], v[2]};
}

// L-E09 on a tetrahedral mesh: the conduction of a current dipole by finite elements, the stiffness d0^T M1 d0 with the Whitney mass weighted by the conductivity, the
// dipole's source a saint_venant, partial_integration, multipolar_venant or subtraction source model (volume_conduction.h: the head-model source models are
// parameters of this one operation), conjugate gradients to a relative residual. Cost: one assembly and one solve.
ops::OperationArrays conductionOnTetrahedra(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  return refusingAs("volume_conduction", [&] {
    const Tetrahedra mesh = tetrahedraOf(reads, "manifold");
    const std::vector<double> sigma = conductivityOf(reads, mesh);
    vcd::ConductionOptions options;
    options.source = vcd::sourceOf(ops::textOf(parameters, "source"));
    options.tolerance = ops::numberOf(parameters, "tolerance");
    options.maxIterations = static_cast<int>(ops::numberOf(parameters, "max_iterations"));
    options.venant.referenceLength = ops::numberOf(parameters, "reference_length");
    options.venant.weightingExponent = static_cast<int>(ops::numberOf(parameters, "weighting_exponent"));
    options.venant.relaxation = ops::numberOf(parameters, "relaxation");
    options.venant.restrict = ops::flagOf(parameters, "restrict");
    options.venant.moments = static_cast<int>(ops::numberOf(parameters, "moments"));
    options.venant.mixedMoments = ops::flagOf(parameters, "mixed_moments");
    options.boundaryQuadrature = static_cast<int>(ops::numberOf(parameters, "boundary_quadrature"));
    vcd::Conduction solved = vcd::conduct(mesh.positions, mesh.cells, sigma, tripleOf(parameters, "dipole_position"), tripleOf(parameters, "dipole_moment"), options);
    ops::OperationArrays out;
    out["source_density/values"] = ops::OperationArray::of(std::move(solved.sourceDensity), {mesh.vertices()});
    out["potential/values"] = ops::OperationArray::of(std::move(solved.potential), {mesh.vertices()});
    out["volume_current/values"] = ops::OperationArray::of(std::move(solved.current), {mesh.count(), 3});
    if (options.source == vcd::Source::subtraction) out["correction_current/values"] = ops::OperationArray::of(std::move(solved.correction), {mesh.count(), 3});
    out["answer/solve"] = ops::OperationArray::of(std::vector<double>{static_cast<double>(solved.iterations), solved.relativeResidual, static_cast<double>(solved.conductorVertices)}, {3});
    return out;
  });
}

// L-M25 on a tetrahedral mesh: a 0-form read at points, linear in the tetrahedron holding each point; NaN farther than `outside_distance` outside the mesh (within it,
// read at the nearest point of the nearest tetrahedron). Gives `inside`: 1 where a value was read. Cost: a locator search a point.
ops::OperationArrays readOnTetrahedra(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  return refusingAs("volume_read_points", [&] {
    const Tetrahedra mesh = tetrahedraOf(reads, "mesh");
    const std::vector<double> values = ops::realsOf(reads.at("field/values"), "`field`");
    if (static_cast<std::int64_t>(values.size()) != mesh.vertices()) throw std::invalid_argument("`field` has one value a vertex of the mesh");
    const double outside = ops::numberOf(parameters, "outside_distance");
    if (!(outside >= 0)) throw std::invalid_argument("`outside_distance` is a distance in mm, 0 or more (default 0: NaN outside the mesh)");
    const std::vector<double> at = ops::realsOf(reads.at("points/positions"), "the points' positions");
    const vcd::Locator locator(mesh.positions, mesh.cells);
    std::vector<std::uint8_t> held;
    std::vector<double> read = vcd::readAtPoints(locator, mesh.cells, values, at, outside, &held);
    const auto n = static_cast<std::int64_t>(at.size() / 3);
    ops::OperationArrays out;
    out["values/values"] = ops::OperationArray::of(std::move(read), {n});
    out["inside/values"] = ops::OperationArray::of(std::vector<double>(held.begin(), held.end()), {n});
    return out;
  });
}

// the magnetic field of a current on the mesh (volume_magnetic.h): the tetrahedra's current elements, the primary dipole's own element when `dipole_position` is stated,
// and, when a `conductivity` is read (a subtraction's correction current), the unbounded dipole's currents through the interfaces (Geselowitz's surface form, L-M34)
vcd::MagneticField magneticFieldOf(const ops::OperationArrays& reads, const ops::OperationParameters& parameters, const Tetrahedra& mesh, const std::vector<double>& current) {
  vcd::MagneticField field(mesh.positions, mesh.cells, current, ops::numberOf(parameters, "permeability"));
  const bool dipole = ops::hasParameter(parameters, "dipole_position") || ops::hasParameter(parameters, "dipole_moment");
  if (dipole) {
    if (!ops::hasParameter(parameters, "dipole_position") || !ops::hasParameter(parameters, "dipole_moment")) throw std::invalid_argument("`dipole_position` and `dipole_moment` are stated together");
    field.addDipole(tripleOf(parameters, "dipole_position"), tripleOf(parameters, "dipole_moment"));
  }
  if (reads.count("conductivity/values")) {
    if (!dipole) throw std::invalid_argument("with a `conductivity` the current is a subtraction's correction current: the primary dipole (`dipole_position`, `dipole_moment`) is required");
    field.addUnboundedCurrents(mesh.positions, mesh.cells, conductivityOf(reads, mesh), static_cast<int>(ops::numberOf(parameters, "boundary_quadrature")));
  }
  return field;
}
// how B is summed over the elements: grid (B once on a lattice, by the FFT, then read at each point) or direct (the sum over every element at every point)
void sumHow(vcd::MagneticField& field, const ops::OperationParameters& parameters, const std::vector<double>& points, double longestWay) {
  const std::string& how = ops::textOf(parameters, "field");
  if (how == "grid") {
    const double spacing = ops::numberOf(parameters, "grid_spacing"), padding = ops::numberOf(parameters, "grid_padding"), near = ops::numberOf(parameters, "grid_exact_within");
    if (!(spacing > 0) || !(padding >= 0) || !(near >= 0)) throw std::invalid_argument("`grid_spacing` is above 0, `grid_padding` and `grid_exact_within` at least 0");
    field.useGrid(spacing, std::min(padding, longestWay), points, near);
  } else if (how == "direct") {
    const double near = ops::numberOf(parameters, "exact_within");
    if (!(near >= 0)) throw std::invalid_argument("`exact_within` is at least 0 (0: every tetrahedron a point element at its centroid)");
    field.useDirect(near);
  } else {
    throw std::invalid_argument("`field` is grid (B once on a lattice by the FFT, read at the points) or direct (the sum over every element at every point), not " + how);
  }
}

// L-M33 on a tetrahedral mesh: B of a volume current on the tetrahedra at points (mm), by the Biot-Savart sum over the elements; with `normals` also the component along
// each point's normal (a coil's reading). Cost: grid: one FFT and O(1) a point; direct: O(tetrahedra) a point.
ops::OperationArrays biotSavartOnTetrahedra(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  return refusingAs("volume_biot_savart", [&] {
    const Tetrahedra mesh = tetrahedraOf(reads, "mesh");
    const std::vector<double> current = ops::realsOf(reads.at("current/values"), "`current`");
    if (static_cast<std::int64_t>(current.size()) != 3 * mesh.count()) throw std::invalid_argument("`current` is a current density on the mesh's tetrahedra ([m x 3], A/m^2)");
    const std::vector<double> at = ops::realsOf(reads.at("points/positions"), "the points' positions");
    vcd::MagneticField magnetic = magneticFieldOf(reads, parameters, mesh, current);
    sumHow(magnetic, parameters, at, std::numeric_limits<double>::infinity());
    std::vector<double> B = magnetic.at(at);
    const auto n = static_cast<std::int64_t>(at.size() / 3);
    ops::OperationArrays out;
    if (reads.count("normals/values")) {
      const std::vector<double> d = ops::realsOf(reads.at("normals/values"), "`normals`");
      if (d.size() != 3 * static_cast<std::size_t>(n)) throw std::invalid_argument("`normals` is a vector [P x 3], one a point");
      try {
        out["normal_component/values"] = ops::OperationArray::of(vcd::componentAlongDirections(B, d), {n});
      } catch (const std::invalid_argument& e) {
        throw std::invalid_argument(std::string("`normals` ") + e.what());
      }
    }
    out["magnetic/values"] = ops::OperationArray::of(std::move(B), {n, 3});
    return out;
  });
}

// the lines of a vector field through the seeds, as the signature gives them: the points of every line, the line each belongs to, |field| there, and for each seed
// whether its line closed, its length and whether it ended where the field is undefined
ops::OperationArrays givenLines(vfl::Lines lines, const std::string& operation) {
  const auto n = static_cast<std::int64_t>(lines.line.size()), seeds = static_cast<std::int64_t>(lines.length.size());
  bool any = false;
  for (const double length : lines.length) any = any || length > 0;
  if (!any) throw std::invalid_argument(operation + ": no line starts at the seeds (the field is 0 or undefined there: outside the mesh or the conductor)");
  ops::OperationArrays out;
  out["paths/positions"] = ops::OperationArray::of(std::move(lines.positions), {n, 3});
  out["line/values"] = ops::OperationArray::of(std::move(lines.line), {n});
  out["magnitude/values"] = ops::OperationArray::of(std::move(lines.magnitude), {n});
  out["closed/values"] = ops::OperationArray::of(std::vector<double>(lines.closed.begin(), lines.closed.end()), {seeds});
  out["length/values"] = ops::OperationArray::of(std::move(lines.length), {seeds});
  out["ends_undefined/values"] = ops::OperationArray::of(std::vector<double>(lines.undefinedEnds.begin(), lines.undefinedEnds.end()), {seeds});
  return out;
}
vfl::TraceOptions traceOptionsOf(const ops::OperationParameters& parameters) {
  vfl::TraceOptions options;
  options.step = ops::numberOf(parameters, "step");
  options.maxLength = ops::numberOf(parameters, "max_length");
  options.closing = ops::flagOf(parameters, "closing");
  if (!(options.step > 0) || !(options.maxLength > 0)) throw std::invalid_argument("`step` and `max_length` are above 0");
  return options;
}

// L-DR04 on a tetrahedral mesh, kind current: the lines of a vector on the tetrahedra (the patch recovery of the vectors at the vertices, or the tetrahedron's own vector,
// or the volume-weighted means), regions kept apart by an optional conductivity. Cost: a locator search a step.
ops::OperationArrays streamlinesOfCurrent(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  return refusingAs("volume_streamlines", [&] {
    const Tetrahedra mesh = tetrahedraOf(reads, "mesh");
    std::vector<double> values = ops::realsOf(reads.at("field/values"), "`field`");
    if (static_cast<std::int64_t>(values.size()) != 3 * mesh.count()) throw std::invalid_argument("the field is a vector on the mesh's tetrahedra ([m x 3])");
    const std::vector<double> seeds = ops::realsOf(reads.at("seeds/positions"), "the seeds' positions");
    const std::vector<double> regions = reads.count("conductivity/values") ? conductivityOf(reads, mesh) : std::vector<double>{};
    const vfl::CellVectorField reader(mesh.positions, mesh.cells, std::move(values), vfl::interpolationOf(ops::textOf(parameters, "interpolation")), regions);
    return givenLines(vfl::trace(reader.reader(), seeds, traceOptionsOf(parameters)), "volume_streamlines");
  });
}

// L-DR04 on a tetrahedral mesh, kind magnetic: the lines of B of a volume current (the Biot-Savart sum read at every Runge-Kutta stage, the grid by default).
ops::OperationArrays streamlinesOfMagneticField(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  return refusingAs("volume_streamlines", [&] {
    const Tetrahedra mesh = tetrahedraOf(reads, "mesh");
    const std::vector<double> current = ops::realsOf(reads.at("current/values"), "`current`");
    if (static_cast<std::int64_t>(current.size()) != 3 * mesh.count()) throw std::invalid_argument("the field is a vector on the mesh's tetrahedra ([m x 3])");
    const std::vector<double> seeds = ops::realsOf(reads.at("seeds/positions"), "the seeds' positions");
    const vfl::TraceOptions options = traceOptionsOf(parameters);
    vcd::MagneticField magnetic = magneticFieldOf(reads, parameters, mesh, current);
    sumHow(magnetic, parameters, seeds, options.maxLength);   // the lattice covers the elements and the seeds and, round them, what a line can reach: at most `max_length` mm of arc
    const vfl::Reader reader = [&magnetic](const std::vector<double>& points, std::vector<double>& vectors, std::vector<std::uint8_t>& defined) { vectors = magnetic.at(points, &defined); };
    return givenLines(vfl::trace(reader, seeds, options), "volume_streamlines");
  });
}

ops::OperationArrays givenSeeds(vfl::Seeds seeds) {
  const auto n = static_cast<std::int64_t>(seeds.weight.size());
  ops::OperationArrays out;
  out["seeds/positions"] = ops::OperationArray::of(std::move(seeds.positions), {n, 3});
  out["weight/values"] = ops::OperationArray::of(std::move(seeds.weight), {n});
  return out;
}

// L-DR04 seeds round a source, kind source_sphere: points of a sphere about the dipole, each carrying the same outflow of the field (volume_field_lines.h, sphereSeeds)
ops::OperationArrays seedsOnSphere(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  return refusingAs("volume_seeds", [&] {
    const Tetrahedra mesh = tetrahedraOf(reads, "mesh");
    std::vector<double> values = ops::realsOf(reads.at("field/values"), "`field`");
    if (static_cast<std::int64_t>(values.size()) != 3 * mesh.count()) throw std::invalid_argument("`field` is a vector on the mesh's tetrahedra ([m x 3])");
    const double radius = ops::numberOf(parameters, "radius"), count = ops::numberOf(parameters, "count"), candidates = ops::numberOf(parameters, "candidates");
    if (!(radius > 0) || count < 1 || candidates < count) throw std::invalid_argument("`radius` is above 0, `count` at least 1, `candidates` (default 4096) at least `count`");
    const std::vector<double> regions = reads.count("conductivity/values") ? conductivityOf(reads, mesh) : std::vector<double>{};
    const vfl::CellVectorField reader(mesh.positions, mesh.cells, std::move(values), vfl::interpolationOf(ops::textOf(parameters, "interpolation")), regions);
    return givenSeeds(vfl::sphereSeeds(reader.reader(), tripleOf(parameters, "dipole_position"), radius, static_cast<std::int64_t>(count), static_cast<std::int64_t>(candidates)));
  });
}

// L-DR04 seeds round a source, kind moment_circles: points round circles about the dipole's moment axis (volume_field_lines.h, circleSeeds)
ops::OperationArrays seedsOnCircles(const ops::OperationArrays&, const ops::OperationParameters& parameters) {
  return refusingAs("volume_seeds", [&] {
    const double around = ops::numberOf(parameters, "around");
    if (!(around >= 1)) throw std::invalid_argument("`around` (points round each circle, default 1) is at least 1");
    return givenSeeds(vfl::circleSeeds(tripleOf(parameters, "dipole_position"), tripleOf(parameters, "dipole_moment"), ops::numbersOf(parameters, "radii"), ops::numbersOf(parameters, "heights"),
                                       static_cast<std::int64_t>(around)));
  });
}

// L-E09 conductionOnLattice: THE CONDUCTION OF A CURRENT DIPOLE ON A LATTICE (lattice_conduction.h, conduct): the cubes' conductivity mixed from the inside
// fractions of S nested surfaces (the list `inside`, one value a cube each, innermost first; insideToConductivity, arithmetic or harmonic), or, mixing cut_cell,
// each edge's conductance from the sub-points of its dual face (lattice_fill.h cutCellEdgeStar; the list `surfaces`, the same surfaces, read as positions and
// faces); then the potential and every current of the dipole. The lattice is the read volume's own (its voxel-to-mm axis-aligned: spacing on the diagonal, the
// origin in the last column). Gives the conductivity (3-cells), the primary current, the electric field, the volume and total currents (1-cells), the source
// density and the potential (0-cells); the solve's iterations, relative residual and conductor points as its answer. Cost: one conjugate-gradient solve.
ops::OperationArrays conductionOnLattice(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const std::string op = "conduction on a lattice: ";
  const lcd::Lattice g = latticeOfRole(parameters, "volume", op);
  const auto surfaces = static_cast<std::int64_t>(ops::numberOf(parameters, "inside_count"));
  const std::int64_t cubes = lcd::cubes(g);
  std::vector<double> inside(static_cast<std::size_t>(cubes * surfaces));   // [cubes x S], the surface fastest
  for (std::int64_t k = 0; k < surfaces; ++k) {
    const std::vector<double> values = ops::realsOf(reads.at("inside_" + std::to_string(k) + "/values"), "an inside fraction");
    if (static_cast<std::int64_t>(values.size()) != cubes) throw std::invalid_argument(op + "an inside fraction has " + std::to_string(values.size()) + " values, the volume " + std::to_string(cubes) + " cubes");
    for (std::int64_t c = 0; c < cubes; ++c) inside[static_cast<std::size_t>(c * surfaces + k)] = values[static_cast<std::size_t>(c)];
  }
  const std::vector<double>& conductivity = ops::numbersOf(parameters, "conductivity");
  if (static_cast<std::int64_t>(conductivity.size()) != surfaces + 1) throw std::invalid_argument(op + "`conductivity` is one number a region: inside the first surface first, the outside last (" + std::to_string(surfaces + 1) + ")");
  const std::vector<double>& position = ops::numbersOf(parameters, "dipole_position");
  const std::vector<double>& moment = ops::numbersOf(parameters, "dipole_moment");
  const std::string& mixing = ops::textOf(parameters, "mixing");
  if (mixing != "arithmetic" && mixing != "harmonic" && mixing != "cut_cell") throw std::invalid_argument(op + "`mixing` is arithmetic, harmonic or cut_cell, not " + mixing);
  std::vector<double> sigma = lcd::insideToConductivity(inside, surfaces, conductivity, mixing == "harmonic" ? lcd::Mixing::Harmonic : lcd::Mixing::Arithmetic);   // cut_cell: shown as the cubes' arithmetic mean
  std::vector<double> star;
  if (mixing == "cut_cell") {
    if (!ops::hasParameter(parameters, "supersampling")) throw std::invalid_argument(op + "mixing cut_cell: `supersampling` is an even whole number of at least 2");
    const double sub = ops::numberOf(parameters, "supersampling");
    if (sub < 2 || std::fmod(sub, 2.0) != 0) throw std::invalid_argument(op + "`supersampling` is an even whole number of at least 2");
    if (!ops::hasParameter(parameters, "surfaces_count") || static_cast<std::int64_t>(ops::numberOf(parameters, "surfaces_count")) != surfaces)
      throw std::invalid_argument(op + "mixing cut_cell: `surfaces` are the same surfaces as `inside`, one each");
    std::vector<lattice_fill::Mesh> meshes(static_cast<std::size_t>(surfaces));
    for (std::int64_t k = 0; k < surfaces; ++k) {
      const std::string role = "surfaces_" + std::to_string(k);
      meshes[static_cast<std::size_t>(k)].positions = ops::realsOf(reads.at(role + "/positions"), "a surface's positions");
      const std::vector<std::int64_t> faces = ops::integersOf(reads.at(role + "/faces"), "a surface's faces");
      meshes[static_cast<std::size_t>(k)].faces.assign(faces.begin(), faces.end());
    }
    star = lattice_fill::cutCellEdgeStar(g.counts, g.origin, g.spacing, meshes, conductivity, static_cast<int>(sub));
  } else {
    star = lcd::edgeStar(g, sigma);
  }
  lcd::Conduction solved = lcd::conduct(g, star, {position.at(0), position.at(1), position.at(2)}, {moment.at(0), moment.at(1), moment.at(2)}, ops::numberOf(parameters, "tolerance"),
                                        static_cast<int>(ops::numberOf(parameters, "max_iterations")));
  const std::int64_t edges = lcd::edges(g), points = lcd::points(g);
  ops::OperationArrays out;
  out["conductivity/values"] = ops::OperationArray::of(std::move(sigma), {cubes});
  out["primary/values"] = ops::OperationArray::of(std::move(solved.primary), {edges});
  out["source_density/values"] = ops::OperationArray::of(std::move(solved.sourceDensity), {points});
  out["potential/values"] = ops::OperationArray::of(std::move(solved.potential), {points});
  out["electric/values"] = ops::OperationArray::of(std::move(solved.electric), {edges});
  out["volume_current/values"] = ops::OperationArray::of(std::move(solved.volumeCurrent), {edges});
  out["current/values"] = ops::OperationArray::of(std::move(solved.current), {edges});
  out["answer/solve"] = ops::OperationArray::of(std::vector<double>{static_cast<double>(solved.iterations), solved.relativeResidual, static_cast<double>(solved.conductorPoints)}, {3});
  return out;
}

// L-H04 calculusOfTetrahedra: THE CALCULUS OF A TETRAHEDRAL MESH (volume_complex.h, tetrahedralCalculus): the signed derivatives d0, d1, d2 and the metrics of the
// named dual (circumcentric, barycentric: diagonal stars; whitney: the Whitney masses), each a CSR matrix. Cost: one pass over the tetrahedra a matrix.
ops::OperationArrays calculusOfTetrahedra(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  namespace vol = nxr::geometry::volume;
  const std::vector<double> positions = ops::realsOf(reads.at("manifold/positions"), "the mesh's positions");
  const std::vector<std::int64_t> cells = ops::integersOf(reads.at("manifold/volumes"), "the mesh's tetrahedra");
  if (positions.size() % 3 != 0 || cells.size() % 4 != 0) throw std::invalid_argument("calculus of tetrahedra: positions are [n x 3] and tetrahedra [m x 4]");
  const vol::Positions at = Eigen::Map<const vol::Positions>(positions.data(), static_cast<Eigen::Index>(positions.size() / 3), 3);
  // the conductivity, optional: a field on the tetrahedra, a scalar [n_3] or a symmetric tensor [n_3 x 6] (xx, xy, xz, yy, yz, zz), weighting the 1-form metric
  vol::Conductivity sigma;
  if (reads.count("conductivity/values")) {
    const ops::OperationArray& values = reads.at("conductivity/values");
    const std::int64_t n3 = static_cast<std::int64_t>(cells.size() / 4);
    if (values.shape.empty() || values.shape[0] != n3) throw std::invalid_argument("calculus of tetrahedra: `conductivity` has a value for each of the " + std::to_string(n3) + " tetrahedra");
    const std::int64_t components = values.shape.size() == 1 ? 1 : values.shape[1];
    if (components != 1 && components != 6) throw std::invalid_argument("calculus of tetrahedra: `conductivity` is a scalar [n_3] or a symmetric tensor [n_3 x 6] (xx, xy, xz, yy, yz, zz)");
    sigma = components == 1 ? vol::Conductivity::scalar(ops::realsOf(values, "`conductivity`")) : vol::Conductivity::tensor(ops::realsOf(values, "`conductivity`"));
  }
  const vol::TetrahedralCalculus calculus = vol::tetrahedralCalculus(at, std::vector<std::int32_t>(cells.begin(), cells.end()), ops::textOf(parameters, "metric"), sigma);
  if (ops::hasParameter(parameters, "manifold_cells")) {   // the counts of edges and faces the manifold states, when it states them
    const auto& stated = ops::numbersOf(parameters, "manifold_cells");
    if (stated.size() >= 3 && ((std::isfinite(stated[1]) && static_cast<std::int64_t>(stated[1]) != calculus.complex.count(1)) || (std::isfinite(stated[2]) && static_cast<std::int64_t>(stated[2]) != calculus.complex.count(2))))
      throw std::invalid_argument("calculus of tetrahedra: `manifold` states counts of edges and faces its tetrahedra do not have");
  }
  ops::OperationArrays out;
  const auto give = [&](const vol::Sparse& matrix, const std::string& role) {
    vol::CompressedRows rows = vol::compressedRows(matrix);
    out[role + "/data"] = ops::OperationArray::of(std::move(rows.data), {static_cast<std::int64_t>(matrix.nonZeros())});
    out[role + "/indices"] = ops::OperationArray::of(std::move(rows.indices), {static_cast<std::int64_t>(matrix.nonZeros())});
    out[role + "/indptr"] = ops::OperationArray::of(std::move(rows.indptr), {static_cast<std::int64_t>(matrix.rows()) + 1});
  };
  for (int k = 0; k < 3; ++k) give(calculus.derivatives[static_cast<std::size_t>(k)], "d" + std::to_string(k));
  for (int k = 0; k < 4; ++k) give(calculus.metrics[static_cast<std::size_t>(k)], "metric" + std::to_string(k));
  return out;
}

// ── lane loop-wiring-2: L-ME04 a cross-spectrum summed over a cell, on the generic route (its sums are product fields of this toolbox: geometry::product) ──

std::int64_t wholeNumberOf(const ops::OperationParameters& parameters, const std::string& name) { return static_cast<std::int64_t>(std::llround(ops::numberOf(parameters, name))); }

// the complex values of a region read: complex128, complex64, or the two parts as a last axis of float64 / float32
std::vector<std::complex<double>> complexValuesOf(const ops::OperationArray& a, const std::string& what) {
  const std::int64_t n = a.size();
  std::vector<std::complex<double>> out;
  if (a.dtype == "complex128") {
    const auto* p = static_cast<const std::complex<double>*>(a.data);
    out.assign(p, p + n);
  } else if (a.dtype == "complex64") {
    const auto* p = static_cast<const std::complex<float>*>(a.data);
    out.assign(p, p + n);
  } else if ((a.dtype == "float64" || a.dtype == "float32") && !a.shape.empty() && a.shape.back() == 2) {
    out.resize(static_cast<std::size_t>(n / 2));
    for (std::int64_t k = 0; k < n / 2; ++k)
      out[static_cast<std::size_t>(k)] = a.dtype == "float64" ? std::complex<double>(static_cast<const double*>(a.data)[2 * k], static_cast<const double*>(a.data)[2 * k + 1])
                                                              : std::complex<double>(static_cast<const float*>(a.data)[2 * k], static_cast<const float*>(a.data)[2 * k + 1]);
  } else {
    throw std::invalid_argument(what + " are " + a.dtype + ", not complex");
  }
  return out;
}

// the field a cell's sum gives, as the arrays of a factored layout: draws [D x n] (a draw's cells contiguous), right draws, weights when not 1, members when
// more than one; and the members' points (their index) when the cells are a selection's members
ops::OperationArrays factoredArraysOf(const nxr::geometry::product::ProductField& field, bool members) {
  ops::OperationArrays out;
  out["band/draws"] = ops::OperationArray::of(std::vector<std::complex<double>>(field.left.data(), field.left.data() + field.left.size()), {field.left.cols(), field.left.rows()});
  if (field.right.size()) out["band/right_draws"] = ops::OperationArray::of(std::vector<std::complex<double>>(field.right.data(), field.right.data() + field.right.size()), {field.right.cols(), field.right.rows()});
  bool ones = true;
  for (Eigen::Index k = 0; k < field.weights.size(); ++k) ones = ones && field.weights(k) == 1.0;
  if (!ones) out["band/weights"] = ops::OperationArray::of(std::vector<double>(field.weights.data(), field.weights.data() + field.weights.size()), {field.weights.size()});
  if (members) {
    out["band/members"] = ops::OperationArray::of(std::vector<std::int64_t>(field.restOf), {static_cast<std::int64_t>(field.restOf.size())});
    std::vector<double> index(static_cast<std::size_t>(field.rest));
    for (std::int64_t e = 0; e < field.rest; ++e) index[static_cast<std::size_t>(e)] = static_cast<double>(e);
    out["members/positions"] = ops::OperationArray::of(std::move(index), {field.rest});
  }
  return out;
}

// the spans of a selection of spans: [k x 2] or [k x 3] (a code a span), as (start, stop) pairs
std::vector<std::pair<double, double>> spansOf(const ops::OperationArrays& reads, const ops::OperationParameters& parameters, const std::string& what) {
  if (!ops::hasParameter(parameters, "events_type") || !std::holds_alternative<std::string>(parameters.at("events_type")) || ops::textOf(parameters, "events_type") != "spans")
    throw std::invalid_argument(what + "`events` is a selection of spans on the recording's time line (each span an event)");
  const auto& a = reads.at("events/values");
  const std::vector<double> v = ops::realsOf(a, "the spans of `events`");
  const std::int64_t stride = a.shape.size() == 2 ? a.shape[1] : 2;
  std::vector<std::pair<double, double>> out;
  for (std::size_t k = 0; k + 1 < v.size(); k += static_cast<std::size_t>(stride)) out.emplace_back(v[k], v[k + 1]);
  if (out.empty()) throw std::invalid_argument(what + "`events` holds no span");
  return out;
}

// L-ME04 ON THE BAND'S OWN TIME CELLS: `coefficients` z_m(x, tau) of a filterbank analysis (a field on sensors x its time grid, [cells x sensors, bands] with the
// time slowest), the band `member` m: C = sum over the cells tau of dtau z(tau) z(tau)^H; with `events`, C_e sums the cells whose time lies in the span e. Each
// event's cells are one run of the sorted grid, found from its span by arithmetic; the member's column over the cells the events span is ONE region read.
ops::OperationArrays crossSpectrumOverTimeCells(const ops::OperationArrays& reads, const ops::OperationParameters& parameters, const std::string& what) {
  namespace pr = nxr::geometry::product;
  for (const char* other : {"bin", "gains", "shape", "parameters", "event_chunks"})
    if (ops::hasParameter(parameters, other))
      throw std::invalid_argument(what + "`" + other + "` is not read with `coefficients`: the band is a member of the analysis's bank (`member`) and an event holds the time cells in its span");
  if (!ops::hasParameter(parameters, "member")) throw std::invalid_argument(what + "`member` is the band of the analysis's bank to read, a whole number of at least 0 (it has no default)");
  const std::int64_t m = wholeNumberOf(parameters, "member");
  if (m < 0) throw std::invalid_argument(what + "`member` is a whole number of at least 0");
  const std::vector<double>& cells = ops::numbersOf(parameters, "coefficients_factor_cells");
  const std::vector<double>& spacing = ops::numbersOf(parameters, "coefficients_factor_spacing");
  const std::vector<double>& origins = ops::numbersOf(parameters, "coefficients_factor_origin");
  if (cells.size() != 2 || spacing.size() != 2 || !std::isfinite(spacing[1]))
    throw std::invalid_argument(what + "`coefficients` is not on sensors x a time grid (filterbank_analysis over every channel makes one)");
  const std::int64_t K = static_cast<std::int64_t>(cells[0]), S = static_cast<std::int64_t>(cells[1]);
  const double dtau = spacing[1], origin = std::isfinite(origins[1]) ? origins[1] : 0.0;
  const auto& values = reads.at("coefficients/values");
  if (values.dtype != "complex128" || values.shape.size() != 2 || values.shape[0] != S * K)
    throw std::invalid_argument(what + "the values of `coefficients` are complex [time cells x sensors, bands] (filterbank_analysis's coefficients)");
  const std::int64_t B = values.shape[1];
  if (m >= B) throw std::invalid_argument(what + "`member` " + std::to_string(m) + " is outside the " + std::to_string(B) + " bands of the analysis");
  std::vector<std::pair<std::int64_t, std::int64_t>> runs;   // the cells each member keeps
  const bool events = reads.count("events/values") != 0;
  if (events) {
    const auto cell_at = [&](double time) { return std::clamp<std::int64_t>(static_cast<std::int64_t>(std::ceil((time - origin) / dtau - 1e-9)), 0, S); };   // the first cell at or after a time
    const auto spans = spansOf(reads, parameters, what);
    for (std::size_t e = 0; e < spans.size(); ++e) {
      runs.emplace_back(cell_at(spans[e].first), cell_at(spans[e].second));
      if (runs.back().second <= runs.back().first)
        throw std::invalid_argument(what + "the event " + std::to_string(e) + " of `events` (" + std::to_string(spans[e].first) + " to " + std::to_string(spans[e].second) +
                                    ") holds no time cell of the analysis (its cells are " + std::to_string(dtau) + " s apart)");
    }
  } else {
    runs.emplace_back(0, S);
  }
  std::int64_t first = S, stop = 0, kept = 0;
  for (const auto& [f0, f1] : runs) { first = std::min(first, f0); stop = std::max(stop, f1); kept += f1 - f0; }
  const ops::OperationArray column = ops::readRegion(values, {first * K, m}, {stop * K, m + 1});   // the member's column over the cells the events span
  const Eigen::Map<const Eigen::MatrixXcd> read(static_cast<const std::complex<double>*>(column.data), K, stop - first);   // [sensors x cells]
  Eigen::MatrixXcd left(K, kept);
  std::vector<std::int64_t> rest_of(static_cast<std::size_t>(kept));
  std::int64_t at = 0;
  for (std::size_t e = 0; e < runs.size(); ++e) {
    const auto [f0, f1] = runs[e];
    left.middleCols(at, f1 - f0) = read.middleCols(f0 - first, f1 - f0);
    std::fill(rest_of.begin() + at, rest_of.begin() + at + (f1 - f0), static_cast<std::int64_t>(e));
    at += f1 - f0;
  }
  const pr::ProductField out = pr::factoredField(std::move(left), Eigen::MatrixXcd(), Eigen::VectorXd::Constant(kept, dtau), std::move(rest_of), static_cast<std::int64_t>(runs.size()));
  return factoredArraysOf(out, events);
}

// L-ME04 A BAND OF A CROSS-SPECTRUM HELD AS ITS DRAWS: `spectrum` on M x M x F, draws [T x F x n] (and right draws, weights a chunk), the band one of `bin`, `gains`
// (one a bin) or `shape` with its `parameters` (a shape of the gain library at each bin's frequency, the frequency line's origin + f spacing):
// C_g = sum_f g(f)^2 C(f) = sum_t sum_f w_t g(f)^2 z_t(f) z_t(f)^H, read by region (one region a run of bins with a gain; never the whole draws), kept factored.
// With `events` (spans on the recording's time line) and `event_chunks` (centre, overlapping, inside; no default): C_e sums the chunks the rule places in the
// event (the chunks' own spans from the partition the spectrum was made over), each stored draw kept once a member it belongs to.
ops::OperationArrays crossSpectrumOverBins(const ops::OperationArrays& reads, const ops::OperationParameters& parameters, const std::string& what) {
  namespace pr = nxr::geometry::product;
  if (ops::hasParameter(parameters, "member")) throw std::invalid_argument(what + "`member` is read with `coefficients` only (a band of an analysis's bank)");
  const int given = int(ops::hasParameter(parameters, "bin")) + int(ops::hasParameter(parameters, "gains")) + int(ops::hasParameter(parameters, "shape"));
  if (given != 1)
    throw std::invalid_argument(what + "the band is exactly one of `bin` (a bin's index), `gains` (one gain a bin) or `shape` (a shape of the gain library, with its `parameters`): it has no default");
  const bool events = reads.count("events/values") != 0;
  std::string rule;
  if (events) {
    if (!ops::hasParameter(parameters, "event_chunks"))
      throw std::invalid_argument(what + "`event_chunks` says which chunks an event holds: centre (a chunk whose own samples' centre lies in the span), overlapping (a chunk whose own samples meet it) or "
                                         "inside (a chunk whose own samples lie wholly in it); it has no default");
    rule = ops::textOf(parameters, "event_chunks");
    if (rule != "centre" && rule != "overlapping" && rule != "inside") throw std::invalid_argument(what + "`event_chunks` is centre, overlapping or inside, not '" + rule + "'");
  } else if (ops::hasParameter(parameters, "event_chunks")) {
    throw std::invalid_argument(what + "`event_chunks` is read with `events` only");
  }
  const auto& draws = reads.at("spectrum/draws");
  const bool parts_axis = (draws.dtype == "float64" || draws.dtype == "float32") && draws.shape.size() == 4 && draws.shape.back() == 2;
  if (draws.shape.size() != (parts_axis ? 4u : 3u)) throw std::invalid_argument(what + "the draws of `spectrum` are not [chunks x bins x cells] complex");
  const std::int64_t chunks = draws.shape[0], bins = draws.shape[1], n = draws.shape[2];
  const auto right = reads.find("spectrum/right_draws");
  if (right != reads.end() && right->second.shape != draws.shape) throw std::invalid_argument(what + "the right draws of `spectrum` have another shape than its draws");
  // THE GAINS g(f), one a bin
  std::vector<double> g(static_cast<std::size_t>(bins), 0.0);
  if (ops::hasParameter(parameters, "bin")) {
    const std::int64_t b = wholeNumberOf(parameters, "bin");
    if (b < 0 || b >= bins) throw std::invalid_argument(what + "`bin` " + std::to_string(b) + " is outside the " + std::to_string(bins) + " bins of the spectrum");
    g[static_cast<std::size_t>(b)] = 1.0;
  } else if (ops::hasParameter(parameters, "gains")) {
    const std::vector<double>& gains = ops::numbersOf(parameters, "gains");
    if (static_cast<std::int64_t>(gains.size()) != bins) throw std::invalid_argument(what + "`gains` holds " + std::to_string(gains.size()) + " numbers for " + std::to_string(bins) + " bins");
    g = gains;
  } else {
    const std::vector<double>& spacing = ops::numbersOf(parameters, "spectrum_factor_spacing");
    const std::vector<double>& origins = ops::numbersOf(parameters, "spectrum_factor_origin");
    if (spacing.size() != 3 || !std::isfinite(spacing[2])) throw std::invalid_argument(what + "the frequency line of `spectrum` states no spacing: a shape is read at each bin's frequency");
    nxr::spectral::shapes::Parameters p;
    if (ops::hasParameter(parameters, "parameters"))
      for (const auto& [key, value] : ops::namedOf(parameters, "parameters")) p[key] = value;
    const auto gain = nxr::spectral::shapes::gainOf(ops::textOf(parameters, "shape"), p);
    const double o = std::isfinite(origins[2]) ? origins[2] : 0.0;
    for (std::int64_t f = 0; f < bins; ++f) g[static_cast<std::size_t>(f)] = gain(o + spacing[2] * static_cast<double>(f));
  }
  // the band's bins: runs of bins with a gain, each read as one region of the draws
  std::vector<std::pair<std::int64_t, std::int64_t>> runs;
  for (std::int64_t f = 0; f < bins; ++f)
    if (g[static_cast<std::size_t>(f)] != 0.0) {
      if (!runs.empty() && runs.back().second == f) runs.back().second = f + 1;
      else runs.emplace_back(f, f + 1);
    }
  if (runs.empty()) throw std::invalid_argument(what + "the band has no gain on any bin of the spectrum");
  std::vector<std::int64_t> kept;
  for (const auto& [f0, f1] : runs)
    for (std::int64_t f = f0; f < f1; ++f) kept.push_back(f);
  const std::int64_t width = static_cast<std::int64_t>(kept.size());
  // columns: draw t of kept bin k at t width + k
  const auto columns_of = [&](const ops::OperationArray& part) {
    Eigen::MatrixXcd out(n, chunks * width);
    std::int64_t k0 = 0;
    for (const auto& [f0, f1] : runs) {
      std::vector<std::int64_t> start{0, f0, 0}, stop{chunks, f1, n};
      if (parts_axis) { start.push_back(0); stop.push_back(2); }
      const auto values = complexValuesOf(ops::readRegion(part, start, stop), what + "the draws of `spectrum`");
      const std::int64_t span = f1 - f0;
      for (std::int64_t t = 0; t < chunks; ++t)
        for (std::int64_t b = 0; b < span; ++b)
          for (std::int64_t x = 0; x < n; ++x) out(x, t * width + k0 + b) = values[static_cast<std::size_t>((t * span + b) * n + x)];
      k0 += span;
    }
    return out;
  };
  Eigen::MatrixXcd left = columns_of(draws), r;
  if (right != reads.end()) r = columns_of(right->second);
  Eigen::VectorXd w = Eigen::VectorXd::Ones(chunks * width);
  if (const auto weights = reads.find("spectrum/weights"); weights != reads.end()) {
    const std::vector<double> per_chunk = ops::realsOf(weights->second, "the weights of `spectrum`");
    if (static_cast<std::int64_t>(per_chunk.size()) != chunks) throw std::invalid_argument(what + "the weights of `spectrum` are one a chunk");
    for (std::int64_t t = 0; t < chunks; ++t) w.segment(t * width, width).setConstant(per_chunk[static_cast<std::size_t>(t)]);
  }
  Eigen::RowVectorXd band_gains(width);
  for (std::int64_t k = 0; k < width; ++k) band_gains(k) = g[static_cast<std::size_t>(kept[static_cast<std::size_t>(k)])];
  std::vector<std::int64_t> rest_of(static_cast<std::size_t>(chunks * width));
  Eigen::MatrixXd gains;
  std::int64_t rest = width;
  if (!events) {   // the whole run: one member, the band's gains on the kept bins (rest cell: the bin)
    for (std::int64_t c = 0; c < chunks * width; ++c) rest_of[static_cast<std::size_t>(c)] = c % width;
    gains = band_gains;
  } else {
    // THE EVENTS AS MEMBERS: each draw its own rest cell (chunk t, bin k) and the gains [E x chunks width] g_e(t, k) = g(k) when the chunk t belongs to the event e
    if (!ops::hasParameter(parameters, "spectrum_partition_width"))
      throw std::invalid_argument(what + "`spectrum` was made over no partition into pieces: its chunks have no times to place the events");
    const std::int64_t piece = wholeNumberOf(parameters, "spectrum_partition_width"), count = wholeNumberOf(parameters, "spectrum_partition_count"), line = wholeNumberOf(parameters, "spectrum_partition_cells");
    const double h = ops::numberOf(parameters, "spectrum_partition_spacing"), o = ops::numberOf(parameters, "spectrum_partition_origin");
    if (count != chunks) throw std::invalid_argument(what + "the partition of `spectrum` holds " + std::to_string(count) + " pieces for its " + std::to_string(chunks) + " chunks");
    const auto spans = spansOf(reads, parameters, what);
    const std::int64_t E = static_cast<std::int64_t>(spans.size());
    Eigen::MatrixXd member = Eigen::MatrixXd::Zero(E, chunks);   // membership by the caller's rule, from each chunk's own span on the line
    for (std::int64_t t = 0; t < chunks; ++t) {
      const double start = o + static_cast<double>(t * piece) * h, stop = o + static_cast<double>(std::min((t + 1) * piece, line)) * h, centre = 0.5 * (start + stop);
      for (std::int64_t e = 0; e < E; ++e) {
        const double a0 = spans[static_cast<std::size_t>(e)].first, a1 = spans[static_cast<std::size_t>(e)].second;
        const bool in = rule == "centre" ? (centre >= a0 && centre < a1) : rule == "overlapping" ? (start < a1 && stop > a0) : (start >= a0 && stop <= a1);
        if (in) member(e, t) = 1.0;
      }
    }
    for (std::int64_t e = 0; e < E; ++e)
      if (member.row(e).sum() == 0)
        throw std::invalid_argument(what + "the event " + std::to_string(e) + " of `events` (" + std::to_string(spans[static_cast<std::size_t>(e)].first) + " to " +
                                    std::to_string(spans[static_cast<std::size_t>(e)].second) + ") holds no chunk of the spectrum under `event_chunks` " + rule);
    for (std::int64_t c = 0; c < chunks * width; ++c) rest_of[static_cast<std::size_t>(c)] = c;
    gains.resize(E, chunks * width);
    for (std::int64_t t = 0; t < chunks; ++t) gains.middleCols(t * width, width) = member.col(t) * band_gains;   // placement: the outer product of membership and gains
    rest = chunks * width;
  }
  const pr::ProductField out = pr::reduceRest(pr::factoredField(std::move(left), std::move(r), std::move(w), std::move(rest_of), rest), gains);
  return factoredArraysOf(out, events);
}

// L-ME04: the one implementation run as a step, reading exactly one of `spectrum` (a band of bins) or `coefficients` (a member of an analysis's bank)
ops::OperationArrays crossSpectrumOverCell(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const std::string what = "cross_spectrum_band: ";
  const bool bins = reads.count("spectrum/draws") != 0, cells = reads.count("coefficients/values") != 0;
  if (bins == cells) throw std::invalid_argument(what + "it reads exactly one of `spectrum` (a cross-spectrum held as its draws, one a frequency bin) or `coefficients` (a filterbank analysis's coefficients)");
  return cells ? crossSpectrumOverTimeCells(reads, parameters, what) : crossSpectrumOverBins(reads, parameters, what);
}

}  // namespace

pr::ProductField productFieldOfParts(const ops::OperationArrays& reads, const std::string& role) { return productFieldOf(reads, role); }

namespace {
// lane route-products-2. L-M16 mapDrawsOfPieces: a dense map O [N x M] applied to every draw of a batch of pieces, bin by bin: draws [pieces x bins x M]
// complex64 -> [pieces x bins x N] complex64, as ONE product [(pieces bins) x M] O^T in double (C' = O C O^T is never formed). Right draws or weights are
// refused (the map of their layouts is not written yet). Cost: O(pieces bins M N).
ops::OperationArrays mapDrawsOfPieces(const ops::OperationArrays& reads, const ops::OperationParameters&) {
  const std::string op = "apply_to_spectra: ";
  if (reads.count("spectrum/right_draws") || reads.count("spectrum/weights"))
    throw std::invalid_argument(op + "`spectrum` holds right draws or weights: only a Hermitian field of unit weights is mapped draw by draw");
  const auto& draws = reads.at("spectrum/draws");
  if (draws.dtype != "complex64" || draws.shape.size() != 3) throw std::invalid_argument(op + "`spectrum` is held as its draws [pieces x bins x cells], complex64");
  const auto& map = reads.at("map/values");
  const std::int64_t pieces = draws.shape[0], bins = draws.shape[1], cells = draws.shape[2];
  if (map.shape.size() != 2 || map.shape[1] != cells) throw std::invalid_argument(op + "`map` is a dense [rows x " + std::to_string(cells) + "] matrix: one column a cell of the spectrum's factor");
  const std::int64_t rows = map.shape[0];
  const std::vector<double> map_values = ops::realsOf(map, "`map`");
  using ComplexRowMajor = Eigen::Matrix<std::complex<float>, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  const Eigen::Map<const ComplexRowMajor> in(static_cast<const std::complex<float>*>(draws.data), pieces * bins, cells);
  const Eigen::MatrixXcd transposed_map = Eigen::Map<const RowMajor>(map_values.data(), rows, cells).transpose().cast<std::complex<double>>();
  std::vector<std::complex<float>> mapped(static_cast<std::size_t>(pieces * bins * rows));
  Eigen::Map<ComplexRowMajor>(mapped.data(), pieces * bins, rows) = (in.cast<std::complex<double>>() * transposed_map).cast<std::complex<float>>();
  ops::OperationArrays out;
  out["mapped/draws"] = ops::OperationArray::of(std::move(mapped), {pieces, bins, rows});
  return out;
}

// lane route-products-2. L-M41 diagonalOfPieces: the diagonal of a cross-spectrum held as its draws (one a piece, with a frequency factor), summed over a batch:
// power(x, f) = sum over the batch's draws of |l(x, f)|^2, in double, [bins x cells] (cells fastest). Right draws or weights are refused. Cost: O(pieces bins cells).
ops::OperationArrays diagonalOfPieces(const ops::OperationArrays& reads, const ops::OperationParameters&) {
  const std::string op = "spectrum_power: ";
  if (reads.count("spectrum/right_draws") || reads.count("spectrum/weights"))
    throw std::invalid_argument(op + "`spectrum` holds right draws or weights: only a Hermitian field of unit weights is read draw by draw");
  const auto& draws = reads.at("spectrum/draws");
  if (draws.dtype != "complex64" || draws.shape.size() != 3) throw std::invalid_argument(op + "`spectrum` is held as its draws [pieces x bins x cells], complex64");
  const std::int64_t pieces = draws.shape[0], per_piece = draws.shape[1] * draws.shape[2];
  const auto* values = static_cast<const std::complex<float>*>(draws.data);
  std::vector<double> power(static_cast<std::size_t>(per_piece), 0.0);
  for (std::int64_t d = 0; d < pieces; ++d)
    for (std::int64_t k = 0; k < per_piece; ++k) power[static_cast<std::size_t>(k)] += std::norm(std::complex<double>(values[d * per_piece + k]));
  ops::OperationArrays out;
  out["power/values"] = ops::OperationArray::of(std::move(power), {per_piece});
  return out;
}
}  // namespace

void bindExteriorCalculusImplementations() {
  static std::once_flag once;
  std::call_once(once, [] {
    const auto bind = [](const char* id, const char* function, ops::OperationArrays (*call)(const ops::OperationArrays&, const ops::OperationParameters&)) {
      auto callable = std::make_shared<ops::ArrayCallable>();
      callable->call = call;
      ops::bindOperationCallable(id, "C++", function, std::move(callable));
    };
    bind("L-M06", "assembleDECOperators", assembleDEC);
    bind("L-M40", "cross_spectrum", crossSpectrum);
    bind("L-M16", "mapDrawsOfPieces", mapDrawsOfPieces);   // lane route-products-2
    bind("L-M41", "diagonalOfPieces", diagonalOfPieces);   // lane route-products-2
    bind("L-E14", "product_swap", productSwap);
    bind("L-M41", "diagonal_pullback", diagonalPullback);
    bind("L-D12", "phase_current", phaseCurrent);
    bind("L-E15", "product_gain", productGain);
    bind("L-E13", "product_laplacian", productLaplacian);
    bind("L-M42", "near_diagonal", nearDiagonal);
    bind("L-M24", "zero_lag_mixing", zeroLagMixingOfSpectrum);
    bind("L-M40", "product_complex", productComplexOfFactors);
    bind("L-M04", "standing_patterns", standingPatterns);
    bind("L-E09", "conductionOnLattice", conductionOnLattice);
    bind("L-H04", "calculusOfTetrahedra", calculusOfTetrahedra);
    bind("L-M33", "biotSavartOnLattice", biotSavartOnLattice);
    bind("L-M25", "readOnLattice", readOnLattice);
    bind("L-DR04", "streamlinesOnLattice", streamlinesOnLattice);
    bind("L-E09", "conductionOnTetrahedra", conductionOnTetrahedra);
    bind("L-M25", "readOnTetrahedra", readOnTetrahedra);
    bind("L-M33", "biotSavartOnTetrahedra", biotSavartOnTetrahedra);
    bind("L-DR04", "streamlinesOfCurrent", streamlinesOfCurrent);
    bind("L-DR04", "streamlinesOfMagneticField", streamlinesOfMagneticField);
    bind("L-DR04", "seedsOnSphere", seedsOnSphere);
    bind("L-DR04", "seedsOnCircles", seedsOnCircles);
    bind("L-ME04", "crossSpectrumOverCell", crossSpectrumOverCell);   // lane loop-wiring-2
  });
}

}  // namespace nxr::geometry
