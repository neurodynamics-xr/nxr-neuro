// nxr::geometry::product — a field on a product and the product's operators (product_fields.h).
#include "nxr/exterior_calculus/product_fields.h"

#include <algorithm>
#include <cmath>
#include <queue>
#include <stdexcept>
#include <string>

#include <Eigen/Sparse>

namespace nxr::geometry::product {

namespace {

using cd = std::complex<double>;

[[noreturn]] void refuse(const std::string& why) { throw std::invalid_argument(why); }

void checkField(const ProductField& f) {
  if (f.rest < 1) refuse("a product field has at least one rest cell");
  if (f.storage == ProductField::Storage::dense) {
    if (static_cast<std::int64_t>(f.values.size()) != f.rest) refuse("a dense product field has one slice a rest cell");
    for (const auto& v : f.values)
      if (v.rows() != f.values.front().rows() || v.cols() != f.values.front().cols()) refuse("a dense product field's slices are of one size");
  } else {
    const Eigen::Index D = f.left.cols();
    if (f.right.size() != 0 && (f.right.cols() != D)) refuse("a factored product field has as many right draws as left");
    if (f.weights.size() != D) refuse("a factored product field has one weight a draw");
    if (static_cast<Eigen::Index>(f.restOf.size()) != D) refuse("a factored product field has one rest cell a draw");
    for (const auto r : f.restOf)
      if (r < 0 || r >= f.rest) refuse("a draw's rest cell is outside the field's rest");
  }
  if (f.leftBasis.size() != 0 && f.leftBasis.cols() != f.leftCoefficients()) refuse("the first factor's basis does not fit its coefficients");
  if (f.rightBasis.size() != 0 && f.rightBasis.cols() != f.rightCoefficients()) refuse("the second factor's basis does not fit its coefficients");
}

// the draws read through the bases: [n_M x D], [n_N x D] (compose first: each basis applied to the draws once)
MatrixXcd leftCells(const ProductField& f) { return f.leftBasis.size() == 0 ? f.left : MatrixXcd(f.leftBasis.cast<cd>() * f.left); }
MatrixXcd rightCells(const ProductField& f) {
  const MatrixXcd& r = f.right.size() == 0 ? f.left : f.right;
  return f.rightBasis.size() == 0 ? r : MatrixXcd(f.rightBasis.cast<cd>() * r);
}

// [D x R] sparse: the weight of draw s at its rest cell
Eigen::SparseMatrix<cd> drawsToRest(const ProductField& f) {
  std::vector<Eigen::Triplet<cd>> t;
  t.reserve(f.restOf.size());
  for (std::size_t s = 0; s < f.restOf.size(); ++s) t.emplace_back(static_cast<int>(s), static_cast<int>(f.restOf[s]), cd(f.weights(static_cast<Eigen::Index>(s)), 0.0));
  Eigen::SparseMatrix<cd> W(f.left.cols(), f.rest);
  W.setFromTriplets(t.begin(), t.end());
  return W;
}

// dense coefficients [K_M x K_N] a rest cell of a factored field: sum w l r^H (O(K^2 D))
std::vector<MatrixXcd> coefficientsOf(const ProductField& f) {
  if (f.storage == ProductField::Storage::dense) return f.values;
  // C_r = L_r diag(w_r) R_r^H: ONE product a rest cell over its draws (no rank-1 update a draw). The draws are grouped by rest cell first (a counting sort of the
  // indices and one gather of the columns: data movement, O(K D)); then each cell's block is contiguous and is one GEMM, O(K_M K_N D) in all.
  const std::size_t R = static_cast<std::size_t>(f.rest);
  const Eigen::Index D = f.left.cols();
  const MatrixXcd& r = f.right.size() == 0 ? f.left : f.right;
  std::vector<MatrixXcd> out(R, MatrixXcd::Zero(f.leftCoefficients(), f.rightCoefficients()));
  if (R == 1) {
    if (D > 0) out[0].noalias() = (f.left * f.weights.asDiagonal()) * r.adjoint();
    return out;
  }
  std::vector<Eigen::Index> start(R + 1, 0);
  for (Eigen::Index s = 0; s < D; ++s) ++start[static_cast<std::size_t>(f.restOf[static_cast<std::size_t>(s)]) + 1];
  for (std::size_t c = 0; c < R; ++c) start[c + 1] += start[c];
  MatrixXcd left(f.left.rows(), D), right(r.rows(), D);
  std::vector<Eigen::Index> next(start.begin(), start.end() - 1);
  for (Eigen::Index s = 0; s < D; ++s) {   // the gather (a column copy a draw, no arithmetic but the weight)
    const Eigen::Index to = next[static_cast<std::size_t>(f.restOf[static_cast<std::size_t>(s)])]++;
    left.col(to) = f.weights(s) * f.left.col(s);
    right.col(to) = r.col(s);
  }
  for (std::size_t c = 0; c < R; ++c) {
    const Eigen::Index count = start[c + 1] - start[c];
    if (count > 0) out[c].noalias() = left.middleCols(start[c], count) * right.middleCols(start[c], count).adjoint();
  }
  return out;
}

void checkPaired(const ProductField& f, const char* who) {
  if (f.leftCells() != f.rightCells()) refuse(std::string(who) + ": the two paired factors are one manifold (" + std::to_string(f.leftCells()) + " and " + std::to_string(f.rightCells()) + " cells)");
  if (f.leftBasis.size() != f.rightBasis.size() || (f.leftBasis.size() != 0 && !f.leftBasis.isApprox(f.rightBasis)))
    refuse(std::string(who) + ": the two paired factors are read through one basis");
}

void checkPairs(const std::vector<std::int32_t>& pairs, Eigen::Index nLeft, Eigen::Index nRight, const char* who) {
  if (pairs.size() % 2 != 0) refuse(std::string(who) + ": pairs are [P x 2] flat");
  for (std::size_t k = 0; k < pairs.size(); k += 2)
    if (pairs[k] < 0 || pairs[k] >= nLeft || pairs[k + 1] < 0 || pairs[k + 1] >= nRight) refuse(std::string(who) + ": a pair names a cell outside its factor");
}

}  // namespace

Eigen::Index ProductField::leftCoefficients() const {
  if (storage == Storage::dense) return values.empty() ? 0 : values.front().rows();
  return left.rows();
}
Eigen::Index ProductField::rightCoefficients() const {
  if (storage == Storage::dense) return values.empty() ? 0 : values.front().cols();
  return right.size() == 0 ? left.rows() : right.rows();
}
Eigen::Index ProductField::leftCells() const { return leftBasis.size() == 0 ? leftCoefficients() : leftBasis.rows(); }
Eigen::Index ProductField::rightCells() const { return rightBasis.size() == 0 ? rightCoefficients() : rightBasis.rows(); }

ProductField denseField(std::vector<MatrixXcd> values) {
  ProductField f;
  f.storage = ProductField::Storage::dense;
  f.rest = static_cast<std::int64_t>(values.size());
  f.values = std::move(values);
  checkField(f);
  return f;
}

ProductField factoredField(MatrixXcd left, MatrixXcd right, Eigen::VectorXd weights, std::vector<std::int64_t> restOf, std::int64_t rest) {
  ProductField f;
  f.storage = ProductField::Storage::factored;
  f.rest = rest;
  const Eigen::Index D = left.cols();
  f.left = std::move(left);
  f.right = std::move(right);
  f.weights = weights.size() == 0 ? Eigen::VectorXd::Ones(D) : std::move(weights);
  f.restOf = restOf.empty() ? std::vector<std::int64_t>(static_cast<std::size_t>(D), 0) : std::move(restOf);
  checkField(f);
  return f;
}

ProductField withBases(ProductField f, Eigen::MatrixXd leftBasis, Eigen::MatrixXd rightBasis) {
  f.leftBasis = std::move(leftBasis);
  f.rightBasis = std::move(rightBasis);
  checkField(f);
  if (f.hermitian()) checkPaired(f, "withBases (a Hermitian factored field)");
  return f;
}

std::vector<MatrixXcd> denseValues(const ProductField& f) {
  std::vector<MatrixXcd> out = coefficientsOf(f);
  for (auto& v : out) {
    if (f.leftBasis.size() != 0) v = f.leftBasis.cast<cd>() * v;
    if (f.rightBasis.size() != 0) v = v * f.rightBasis.cast<cd>().transpose();
  }
  return out;
}

ProductField swap(const ProductField& f) {
  ProductField out = f;
  out.leftBasis = f.rightBasis;
  out.rightBasis = f.leftBasis;
  if (f.storage == ProductField::Storage::dense) {
    for (auto& v : out.values) v = v.transpose().eval();
    return out;
  }
  if (f.hermitian()) {   // (swap C)(x, y) = C(y, x) = conj(C(x, y)): the draws conjugated, still Hermitian
    out.left = f.left.conjugate();
    return out;
  }
  out.left = f.right.conjugate();
  out.right = f.left.conjugate();
  return out;
}

bool isHermitian(const ProductField& f, double tolerance) {
  if (f.hermitian()) return true;
  if (f.leftCells() != f.rightCells()) return false;
  const auto a = denseValues(f), b = denseValues(swap(f));
  double top = 0, worst = 0;
  for (std::size_t r = 0; r < a.size(); ++r) {
    top = std::max(top, a[r].cwiseAbs().maxCoeff());
    worst = std::max(worst, (b[r] - a[r].conjugate()).cwiseAbs().maxCoeff());
  }
  return worst <= tolerance * std::max(top, 1e-300);
}

MatrixXcd diagonal(const ProductField& f) {
  checkPaired(f, "diagonal");
  const Eigen::Index n = f.leftCells();
  if (f.storage == ProductField::Storage::factored) {
    const MatrixXcd zl = leftCells(f), zr = f.hermitian() ? zl : rightCells(f);
    return MatrixXcd(zl.cwiseProduct(zr.conjugate())) * drawsToRest(f);
  }
  MatrixXcd out(n, f.rest);
  for (std::int64_t r = 0; r < f.rest; ++r) {
    const MatrixXcd& A = f.values[static_cast<std::size_t>(r)];
    if (f.leftBasis.size() == 0) { out.col(r) = A.diagonal(); continue; }
    const MatrixXcd T = f.leftBasis.cast<cd>() * A;   // [n x K_N]
    out.col(r) = T.cwiseProduct(f.rightBasis.cast<cd>()).rowwise().sum();
  }
  return out;
}

MatrixXcd pairs(const ProductField& f, const std::vector<std::int32_t>& p) {
  checkPairs(p, f.leftCells(), f.rightCells(), "pairs");
  const Eigen::Index P = static_cast<Eigen::Index>(p.size() / 2);
  if (f.storage == ProductField::Storage::factored) {
    const MatrixXcd zl = leftCells(f), zr = f.hermitian() ? zl : rightCells(f);
    MatrixXcd gathered(P, f.left.cols());
    for (Eigen::Index k = 0; k < P; ++k) gathered.row(k) = zl.row(p[2 * k]).cwiseProduct(zr.row(p[2 * k + 1]).conjugate());
    return gathered * drawsToRest(f);
  }
  MatrixXcd out(P, f.rest);
  for (std::int64_t r = 0; r < f.rest; ++r) {
    const MatrixXcd& A = f.values[static_cast<std::size_t>(r)];
    const MatrixXcd T = f.leftBasis.size() == 0 ? A : MatrixXcd(f.leftBasis.cast<cd>() * A);   // [n_M x K_N]
    for (Eigen::Index k = 0; k < P; ++k) {
      if (f.rightBasis.size() == 0) out(k, r) = T(p[2 * k], p[2 * k + 1]);
      else out(k, r) = T.row(p[2 * k]).cwiseProduct(f.rightBasis.row(p[2 * k + 1]).cast<cd>()).sum();   // the basis is real: C(x, y) = sum_b T(x, b) Phi_N(y, b)
    }
  }
  return out;
}

std::vector<std::int32_t> nearDiagonalPairs(std::int64_t nVertices, const std::vector<std::int32_t>& edges, int rings) {
  if (rings < 0) refuse("nearDiagonalPairs: rings is 0 or more");
  if (edges.size() % 2 != 0) refuse("nearDiagonalPairs: edges are [E x 2] flat");
  std::vector<std::vector<std::int32_t>> next(static_cast<std::size_t>(nVertices));
  for (std::size_t k = 0; k < edges.size(); k += 2) {
    const auto a = edges[k], b = edges[k + 1];
    if (a < 0 || b < 0 || a >= nVertices || b >= nVertices) refuse("nearDiagonalPairs: an edge names a vertex outside the manifold");
    next[static_cast<std::size_t>(a)].push_back(b);
    next[static_cast<std::size_t>(b)].push_back(a);
  }
  std::vector<std::int32_t> out;
  std::vector<int> depth(static_cast<std::size_t>(nVertices), -1);
  for (std::int32_t x = 0; x < nVertices; ++x) {
    std::vector<std::int32_t> seen{x};
    depth[static_cast<std::size_t>(x)] = 0;
    std::queue<std::int32_t> q;
    q.push(x);
    while (!q.empty()) {
      const auto v = q.front();
      q.pop();
      if (depth[static_cast<std::size_t>(v)] == rings) continue;
      for (const auto w : next[static_cast<std::size_t>(v)])
        if (depth[static_cast<std::size_t>(w)] < 0) { depth[static_cast<std::size_t>(w)] = depth[static_cast<std::size_t>(v)] + 1; seen.push_back(w); q.push(w); }
    }
    std::sort(seen.begin(), seen.end());
    for (const auto y : seen) { out.push_back(x); out.push_back(y); depth[static_cast<std::size_t>(y)] = -1; }
  }
  return out;
}

Eigen::MatrixXd transverseDerivative(const ProductField& f, const std::vector<std::int32_t>& edges) {
  checkPaired(f, "transverseDerivative");
  if (edges.size() % 2 != 0) refuse("transverseDerivative: edges are [E x 2] flat (tail, tip)");
  std::vector<std::int32_t> tipTail(edges.size());
  for (std::size_t k = 0; k < edges.size(); k += 2) { tipTail[k] = edges[k + 1]; tipTail[k + 1] = edges[k]; }
  return pairs(f, tipTail).imag();
}

BandPairReads readPairs(const ProductField& f, const std::vector<Eigen::MatrixXd>& readouts, int components, const std::vector<std::int32_t>& pairs, bool vertexReads, unsigned reads) {
  if (!f.hermitian() || f.rest != 1 || f.leftBasis.size() != 0) refuse("readPairs: a Hermitian factored field of one rest cell, on the coefficients (no basis)");
  if (readouts.empty() || components < 1 || readouts.front().rows() % components != 0) refuse("readPairs: at least one readout [components V x K]");
  if (pairs.size() % 2 != 0) refuse("readPairs: pairs are [P x 2] flat (tail, tip)");
  const Eigen::Index K = f.leftCoefficients(), D = f.draws(), R = static_cast<Eigen::Index>(readouts.size()), V = readouts.front().rows() / components;
  const Eigen::Index P = static_cast<Eigen::Index>(pairs.size() / 2);
  for (const auto& u : readouts) if (u.rows() != components * V || u.cols() != K) refuse("readPairs: every readout is [components V x K], K the field's coefficients");
  for (const auto v : pairs) if (v < 0 || v >= V) refuse("readPairs: a pair names a vertex outside the readout's vertices");
  const bool power = reads & kPowerRead, pairReal = (reads & kPairRealRead) && P > 0, current = ((reads & kCurrentRead) && P > 0) || vertexReads;
  const bool real = power || pairReal, imaginary = current;
  BandPairReads out;
  if (power) out.power = Eigen::MatrixXd::Zero(V, R * R);
  if (reads & kCurrentRead) out.current = Eigen::MatrixXd::Zero(P, R * R);
  if (reads & kPairRealRead) out.pairReal = Eigen::MatrixXd::Zero(P, R * R);
  if (vertexReads) {
    out.current = Eigen::MatrixXd::Zero(P, R * R);
    out.diagonalImaginary = Eigen::MatrixXd::Zero(V, R * R);
    out.reverseCurrent = Eigen::MatrixXd::Zero(P, R * R);
  }
  if (D == 0 || !(real || imaginary)) return out;
  // THE ORDER OF FEWER MULTIPLICATIONS (real ones). Draws: each readout on the draws' real and imaginary parts side by side, R cV K 2D, then 2D a read a part. Dense: each needed part
  // of C formed once, 2 K^2 D, and read through each readout, R cV K^2, then K a read a part.
  const double parts = double(real) + double(imaginary), entries = double(R) * double(R) * components * double(V + P);
  const double onDraws = double(R) * components * V * K * 2.0 * D + entries * 2.0 * D * parts;
  const double onDense = parts * (2.0 * K * K * D + double(R) * components * V * K * K) + entries * K * parts;
  const bool factored = onDraws <= onDense;
  const Eigen::VectorXd& w = f.weights;
  // the blocks a read multiplies, a readout each: factored, z = U L as zr | zi [cV x 2D] (left) and its weighted copy (right); dense, U [cV x K] (left) and U Re(C)^T, -U Im(C)^T (right),
  // so that every read is a row reduction of real products: Re M(a, b) = sum zr zr' + zi zi' (dense: U(a) . (U Re C^T)(b)), Im M(a, b) = sum zr zi' - zi zr' (dense: U(a) . (-U Im C^T)(b))
  std::vector<Eigen::MatrixXd> left, rightReal, rightImaginary;
  if (factored) {
    Eigen::MatrixXd parted(K, 2 * D);
    parted << f.left.real(), f.left.imag();
    for (const auto& u : readouts) {
      left.push_back(u * parted);
      Eigen::MatrixXd weighted = left.back();
      weighted.leftCols(D) = weighted.leftCols(D) * w.asDiagonal();
      weighted.rightCols(D) = weighted.rightCols(D) * w.asDiagonal();
      rightReal.push_back(std::move(weighted));
    }
  } else {
    const Eigen::MatrixXd lr = f.left.real(), li = f.left.imag(), lrw = lr * w.asDiagonal(), liw = li * w.asDiagonal();
    Eigen::MatrixXd cr, ci;
    if (real) cr = lrw * lr.transpose() + liw * li.transpose();       // Re C
    if (imaginary) ci = liw * lr.transpose() - lrw * li.transpose();  // Im C
    for (const auto& u : readouts) {
      left.push_back(u);
      if (real) rightReal.push_back(u * cr.transpose());
      if (imaginary) rightImaginary.push_back(-(u * ci.transpose()));
    }
  }
  Eigen::VectorXi tails(P), tips(P);
  for (Eigen::Index e = 0; e < P; ++e) { tails(e) = pairs[static_cast<std::size_t>(2 * e)]; tips(e) = pairs[static_cast<std::size_t>(2 * e + 1)]; }
  // the real and imaginary parts of M(a, b) for rows a of `a` and b of `b` (the same count of rows), as row reductions
  const auto realPart = [&](const Eigen::MatrixXd& a, const Eigen::MatrixXd& b) -> Eigen::VectorXd {
    if (factored) return (a.leftCols(D).cwiseProduct(b.leftCols(D)) + a.rightCols(D).cwiseProduct(b.rightCols(D))).rowwise().sum();
    return a.cwiseProduct(b).rowwise().sum();
  };
  const auto imaginaryPart = [&](const Eigen::MatrixXd& a, const Eigen::MatrixXd& b) -> Eigen::VectorXd {
    if (factored) return (a.leftCols(D).cwiseProduct(b.rightCols(D)) - a.rightCols(D).cwiseProduct(b.leftCols(D))).rowwise().sum();
    return a.cwiseProduct(b).rowwise().sum();
  };
  for (Eigen::Index p = 0; p < R; ++p)
    for (Eigen::Index q = 0; q < R; ++q) {
      const Eigen::Index col = p * R + q;
      for (int c = 0; c < components; ++c) {
        const Eigen::MatrixXd blockA = left[static_cast<std::size_t>(p)].middleRows(c * V, V);
        const Eigen::MatrixXd tailA = P ? Eigen::MatrixXd(blockA(tails, Eigen::all)) : Eigen::MatrixXd();
        if (real) {
          const Eigen::MatrixXd blockB = rightReal[static_cast<std::size_t>(q)].middleRows(c * V, V);
          if (power) out.power.col(col) += realPart(blockA, blockB);
          if (pairReal) out.pairReal.col(col) += realPart(tailA, Eigen::MatrixXd(blockB(tips, Eigen::all)));
        }
        if (imaginary) {
          const Eigen::MatrixXd blockB = (factored ? rightReal : rightImaginary)[static_cast<std::size_t>(q)].middleRows(c * V, V);
          if (vertexReads) out.diagonalImaginary.col(col) += imaginaryPart(blockA, blockB);
          if (P > 0) {
            out.current.col(col) += imaginaryPart(tailA, Eigen::MatrixXd(blockB(tips, Eigen::all)));
            if (vertexReads) out.reverseCurrent.col(col) += imaginaryPart(Eigen::MatrixXd(blockA(tips, Eigen::all)), Eigen::MatrixXd(blockB(tails, Eigen::all)));
          }
        }
      }
    }
  return out;
}

BandPairReads bandPairs(const ProductField& f, const Eigen::MatrixXd& gains, const std::vector<std::int32_t>& edges) {
  checkPaired(f, "bandPairs");
  if (!f.hermitian() || f.rest != 1) refuse("bandPairs: a Hermitian factored field of one rest cell (the draws of one cross-spectrum)");
  if (gains.cols() != f.leftCoefficients()) refuse("bandPairs: one gain a coefficient, [bands x K]");
  const Eigen::MatrixXd basis = f.leftBasis.size() == 0 ? Eigen::MatrixXd::Identity(f.leftCoefficients(), f.leftCoefficients()) : f.leftBasis;
  std::vector<Eigen::MatrixXd> readouts;
  for (Eigen::Index q = 0; q < gains.rows(); ++q) readouts.push_back(basis * gains.row(q).asDiagonal());
  ProductField draws = f;
  draws.leftBasis = Eigen::MatrixXd();
  draws.rightBasis = Eigen::MatrixXd();
  return readPairs(draws, readouts, 1, edges, true);
}

Eigen::MatrixXd vertexPhaseCurrent(const BandPairReads& reads, const std::vector<std::int32_t>& edges, const Eigen::SparseMatrix<double>& sharpWeights) {
  const Eigen::Index E = static_cast<Eigen::Index>(edges.size() / 2), n = reads.power.rows();
  if (sharpWeights.rows() != 3 * n || sharpWeights.cols() != E) refuse("vertexPhaseCurrent: the sharp weights are [3n x E]");
  Eigen::MatrixXd out = Eigen::MatrixXd::Zero(3 * n, reads.power.cols());
  for (Eigen::Index e = 0; e < E; ++e) {
    const Eigen::Index tail = edges[static_cast<std::size_t>(2 * e)];
    for (Eigen::SparseMatrix<double>::InnerIterator it(sharpWeights, e); it; ++it) {
      const Eigen::Index vertex = it.row() / 3;
      if (vertex == tail) out.row(it.row()) += it.value() * (reads.current.row(e) - reads.diagonalImaginary.row(tail));
      else out.row(it.row()) += it.value() * (reads.diagonalImaginary.row(edges[static_cast<std::size_t>(2 * e + 1)]) - reads.reverseCurrent.row(e));
    }
  }
  return out;
}

ProductField separableGain(const ProductField& f, const Eigen::VectorXd& hl, const Eigen::VectorXd& hr) {
  if (hl.size() != f.leftCoefficients() || hr.size() != f.rightCoefficients()) refuse("separableGain: one gain a coefficient of each factor");
  ProductField out = f;
  if (f.storage == ProductField::Storage::dense) {
    const Eigen::MatrixXd g = hl * hr.transpose();
    for (auto& v : out.values) v = v.cwiseProduct(g.cast<cd>());
    return out;
  }
  if (f.hermitian() && hl.isApprox(hr)) { out.left = hl.cast<cd>().asDiagonal() * f.left; return out; }
  out.right = hr.cast<cd>().asDiagonal() * (f.right.size() == 0 ? f.left : f.right);
  out.left = hl.cast<cd>().asDiagonal() * f.left;
  return out;
}

ProductField gain(const ProductField& f, const Eigen::MatrixXd& g) {
  if (g.rows() != f.leftCoefficients() || g.cols() != f.rightCoefficients()) refuse("gain: [K_M x K_N] gains, one a pair of coefficients");
  std::vector<MatrixXcd> values = coefficientsOf(f);
  for (auto& v : values) v = v.cwiseProduct(g.cast<cd>());
  ProductField out = denseField(std::move(values));
  out.leftBasis = f.leftBasis;
  out.rightBasis = f.rightBasis;
  return out;
}

Eigen::MatrixXd productEigenvalues(const Eigen::VectorXd& a, const Eigen::VectorXd& b) {
  return a.replicate(1, b.size()) + b.transpose().replicate(a.size(), 1);
}

ProductField productLaplacian(const ProductField& f, const Eigen::VectorXd& la, const Eigen::VectorXd& lb) {
  if (la.size() != f.leftCoefficients() || lb.size() != f.rightCoefficients()) refuse("productLaplacian: one eigenvalue a coefficient of each factor");
  if (f.storage == ProductField::Storage::dense) return gain(f, productEigenvalues(la, lb));
  const MatrixXcd& r = f.right.size() == 0 ? f.left : f.right;
  const Eigen::Index D = f.left.cols();
  ProductField out = f;
  out.left.resize(f.left.rows(), 2 * D);
  out.right.resize(r.rows(), 2 * D);
  out.left << la.cast<cd>().asDiagonal() * f.left, f.left;      // (Lambda l) r^H + l (Lambda r)^H
  out.right << r, lb.cast<cd>().asDiagonal() * r;
  out.weights.resize(2 * D);
  out.weights << f.weights, f.weights;
  out.restOf = f.restOf;
  out.restOf.insert(out.restOf.end(), f.restOf.begin(), f.restOf.end());
  return out;
}

ProductField reduceRest(const ProductField& f, const Eigen::MatrixXd& g) {
  if (g.cols() != f.rest) refuse("reduceRest: gains [members x rest cells]");
  const Eigen::Index M = g.rows();
  if (f.storage == ProductField::Storage::dense) {
    std::vector<MatrixXcd> values(static_cast<std::size_t>(M), MatrixXcd::Zero(f.leftCoefficients(), f.rightCoefficients()));
    for (Eigen::Index m = 0; m < M; ++m)
      for (std::int64_t r = 0; r < f.rest; ++r)
        if (g(m, r) != 0) values[static_cast<std::size_t>(m)] += g(m, r) * g(m, r) * f.values[static_cast<std::size_t>(r)];
    ProductField out = denseField(std::move(values));
    out.leftBasis = f.leftBasis;
    out.rightBasis = f.rightBasis;
    return out;
  }
  std::vector<Eigen::Index> column;
  std::vector<double> weight;
  std::vector<std::int64_t> member;
  for (Eigen::Index m = 0; m < M; ++m)
    for (Eigen::Index s = 0; s < f.left.cols(); ++s) {
      const double gm = g(m, f.restOf[static_cast<std::size_t>(s)]);
      if (gm == 0) continue;
      column.push_back(s);
      weight.push_back(f.weights(s) * gm * gm);
      member.push_back(m);
    }
  ProductField out = f;
  out.rest = M;
  const Eigen::Index D = static_cast<Eigen::Index>(column.size());
  out.left.resize(f.left.rows(), D);
  if (f.right.size() != 0) out.right.resize(f.right.rows(), D);
  out.weights.resize(D);
  for (Eigen::Index k = 0; k < D; ++k) {
    out.left.col(k) = f.left.col(column[static_cast<std::size_t>(k)]);
    if (f.right.size() != 0) out.right.col(k) = f.right.col(column[static_cast<std::size_t>(k)]);
    out.weights(k) = weight[static_cast<std::size_t>(k)];
  }
  out.restOf = member;
  return out;
}

}  // namespace nxr::geometry::product
