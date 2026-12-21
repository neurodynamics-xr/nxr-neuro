// nxr::geometry — the exterior calculus toolbox's implementations run as steps (nxr/exterior_calculus/operation_implementations.h): the toolbox's own assembly
// (surface_arrays.h, dec.h) between the arrays its signature declares.
#include "nxr/exterior_calculus/operation_implementations.h"

#include <cmath>
#include <complex>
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
#include "nxr/geometry/lattice_fill.h"
#include "nxr/geometry/surface_arrays.h"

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


// L-E09 conductionOnLattice: THE CONDUCTION OF A CURRENT DIPOLE ON A LATTICE (lattice_conduction.h, conduct): the cubes' conductivity mixed from the inside
// fractions of S nested surfaces (the list `inside`, one value a cube each, innermost first; insideToConductivity, arithmetic or harmonic), or, mixing cut_cell,
// each edge's conductance from the sub-points of its dual face (lattice_fill.h cutCellEdgeStar; the list `surfaces`, the same surfaces, read as positions and
// faces); then the potential and every current of the dipole. The lattice is the read volume's own (its voxel-to-mm axis-aligned: spacing on the diagonal, the
// origin in the last column). Gives the conductivity (3-cells), the primary current, the electric field, the volume and total currents (1-cells), the source
// density and the potential (0-cells); the solve's iterations, relative residual and conductor points as its answer. Cost: one conjugate-gradient solve.
ops::OperationArrays conductionOnLattice(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  namespace lcd = nxr::geometry::lattice_conduction;
  const std::string op = "conduction on a lattice: ";
  const std::vector<double>& shape = ops::numbersOf(parameters, "volume_shape");
  const std::vector<double>& transform = ops::numbersOf(parameters, "volume_voxel_to_mm");
  if (shape.size() != 3 || transform.size() != 16) throw std::invalid_argument(op + "`volume` is a lattice of three axes with its voxel-to-mm transform");
  lcd::Lattice g;
  for (int a = 0; a < 3; ++a) {
    for (int c = 0; c < 3; ++c)
      if (a != c && transform[static_cast<std::size_t>(4 * a + c)] != 0) throw std::invalid_argument(op + "the volume is not axis-aligned (its voxel-to-mm has off-diagonal terms)");
    if (!(transform[static_cast<std::size_t>(5 * a)] > 0)) throw std::invalid_argument(op + "the volume's voxel-to-mm has a diagonal term not above 0");
    g.counts[static_cast<std::size_t>(a)] = static_cast<std::int64_t>(shape[static_cast<std::size_t>(a)]);
    g.spacing[static_cast<std::size_t>(a)] = transform[static_cast<std::size_t>(5 * a)];
    g.origin[static_cast<std::size_t>(a)] = transform[static_cast<std::size_t>(4 * a + 3)];
  }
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
  const vol::TetrahedralCalculus calculus = vol::tetrahedralCalculus(at, std::vector<std::int32_t>(cells.begin(), cells.end()), ops::textOf(parameters, "metric"));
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

}  // namespace

pr::ProductField productFieldOfParts(const ops::OperationArrays& reads, const std::string& role) { return productFieldOf(reads, role); }

namespace {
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
    bind("L-E14", "product_swap", productSwap);
    bind("L-M41", "diagonal_pullback", diagonalPullback);
    bind("L-D12", "phase_current", phaseCurrent);
    bind("L-E15", "product_gain", productGain);
    bind("L-E13", "product_laplacian", productLaplacian);
    bind("L-E09", "conductionOnLattice", conductionOnLattice);
    bind("L-H04", "calculusOfTetrahedra", calculusOfTetrahedra);
  });
}

}  // namespace nxr::geometry
