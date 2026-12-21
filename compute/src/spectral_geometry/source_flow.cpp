// nxr::spectral — the flow of a weighted cross-spectrum read through a linear readout onto a surface (see the header).
#include "nxr/spectral_geometry/source_flow.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <stdexcept>
#include <string>
#include <vector>

#include "nxr/core/parallel.h"


namespace nxr::spectral {

namespace {
[[noreturn]] void bad(const std::string& message) { throw std::invalid_argument(message); }
}  // namespace

Eigen::MatrixXd selectVertexRows(const Eigen::MatrixXd& perVertexRows, const std::vector<std::int64_t>& sourceVertex, int components) {
  if (components < 1 || perVertexRows.rows() % components != 0) bad("selectVertexRows: the rows are not whole vertices of " + std::to_string(components) + " components");
  const std::int64_t sourceVertices = perVertexRows.rows() / components;
  Eigen::MatrixXd out = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(sourceVertex.size()) * components, perVertexRows.cols());
  for (std::size_t target = 0; target < sourceVertex.size(); ++target) {
    const std::int64_t source = sourceVertex[target];
    if (source < 0) continue;                                                              // no source vertex (the glue's bridge): zero rows, never a blend
    if (source >= sourceVertices) bad("selectVertexRows: a source vertex " + std::to_string(source) + " outside the " + std::to_string(sourceVertices) + " vertices");
    out.middleRows(static_cast<Eigen::Index>(target) * components, components) = perVertexRows.middleRows(source * components, components);
  }
  return out;
}

Eigen::MatrixXd synthesisFromAnalysis(const Eigen::MatrixXd& analysisRows, const Eigen::VectorXd& vertexMass) {
  if (analysisRows.cols() != vertexMass.size()) bad("synthesisFromAnalysis: the analysis rows read " + std::to_string(analysisRows.cols()) + " vertices, the mass has " + std::to_string(vertexMass.size()));
  if (!(vertexMass.minCoeff() > 0)) bad("synthesisFromAnalysis: a vertex mass is not positive");
  return vertexMass.cwiseInverse().asDiagonal() * analysisRows.transpose();
}

Eigen::MatrixXd componentMajor(const Eigen::MatrixXd& kernelInColumns, int components) {
  if (components < 1 || kernelInColumns.rows() % components != 0) bad("componentMajor: the rows are not whole vertices");
  const Eigen::Index vertices = kernelInColumns.rows() / components;
  Eigen::MatrixXd out(kernelInColumns.rows(), kernelInColumns.cols());
  for (Eigen::Index v = 0; v < vertices; ++v)
    for (int c = 0; c < components; ++c) out.row(c * vertices + v) = kernelInColumns.row(components * v + c);
  return out;
}

std::vector<Eigen::MatrixXd> bandReadouts(const Eigen::MatrixXd& modeOperator, const Eigen::MatrixXd& modeSynthesis, const Eigen::MatrixXd& bandGains,
                                          const Eigen::MatrixXd& kernelInColumns, int components) {
  const Eigen::Index modes = modeSynthesis.cols(), vertices = modeSynthesis.rows(), bands = bandGains.rows(), columns = modeOperator.cols();
  if (modeOperator.rows() != components * modes || bandGains.cols() != modes || kernelInColumns.rows() != components * vertices || kernelInColumns.cols() != columns || bands < 1)
    bad("bandReadouts: a mode operator [components K x columns], a mode synthesis [V x K], band gains [bands x K] and a kernel [components V x columns] of one K, V and columns");
  std::vector<Eigen::MatrixXd> out;
  Eigen::MatrixXd complement = componentMajor(kernelInColumns, components);
  for (Eigen::Index q = 0; q + 1 < bands; ++q) {
    Eigen::MatrixXd readout(components * vertices, columns);
    // compose first: the band's synthesis [V x K] on the operator's K rows of each component (never the vertex x vertex filter)
    const Eigen::MatrixXd bandSynthesis = modeSynthesis * bandGains.row(q).transpose().asDiagonal();
    for (int c = 0; c < components; ++c) readout.middleRows(c * vertices, vertices) = bandSynthesis * modeOperator.middleRows(c * modes, modes);
    complement -= readout;
    out.push_back(std::move(readout));
  }
  out.push_back(std::move(complement));                                                    // the last band: the kernel minus every other band (its own gain and everything outside the modes)
  return out;
}

namespace {

// the fixed block of mode rows each worker's product writes: the same blocks for any thread count, so the same sums
constexpr Eigen::Index kModeRows = 64;

// out [rows x pairs] += left [batch x rows]ᵀ right [batch x pairs], in blocks of kModeRows rows on `threads` workers (each block its own rows)
void addProduct(Eigen::MatrixXd& out, const Eigen::MatrixXd& left, const Eigen::MatrixXd& right, int threads) {
  const Eigen::Index rows = out.rows(), blocks = (rows + kModeRows - 1) / kModeRows;
  nxr::core::forRanges(blocks, threads, [&](std::int64_t b0, std::int64_t b1) {
    for (std::int64_t b = b0; b < b1; ++b) {
      const Eigen::Index r0 = static_cast<Eigen::Index>(b) * kModeRows, n = std::min(kModeRows, rows - r0);
      out.middleRows(r0, n).noalias() += left.middleCols(r0, n).transpose() * right;
    }
  });
}

template <class TwoForm>
SourcePairOperators composeOntoModes(const IntrinsicComplex& c, const Eigen::Ref<const Eigen::MatrixXd>& P, const TwoForm& X2, const Eigen::VectorXd& mu,
                                     const std::vector<int>& kind, const Eigen::Ref<const Eigen::MatrixXd>& kernelRows, const Eigen::Ref<const Eigen::MatrixXd>& vertexAnalysis,
                                     std::int64_t batchBytes, int threads) {
  const Eigen::Index V = c.nV, E = c.nE, K = mu.size(), n = kernelRows.cols();
  if (P.rows() != V || P.cols() != K) bad("sourcePairOperators: the 0-form parts are not [" + std::to_string(V) + " vertices x " + std::to_string(K) + " modes]");
  if (X2.rows() != c.nF || X2.cols() != K) bad("sourcePairOperators: the 2-form parts are not [" + std::to_string(c.nF) + " faces x " + std::to_string(K) + " modes]");
  if (static_cast<Eigen::Index>(kind.size()) != K) bad("sourcePairOperators: a kind for every mode");
  if (kernelRows.rows() != 3 * V) bad("sourcePairOperators: the kernel's " + std::to_string(kernelRows.rows()) + " rows are not x y z for each of the " + std::to_string(V) + " vertices");
  if (vertexAnalysis.cols() != V) bad("sourcePairOperators: the vertex analysis is not over the " + std::to_string(V) + " vertices");
  if (n < 2) bad("sourcePairOperators: at least two sensors");
  if (static_cast<Eigen::Index>(c.edges.size()) != 2 * E) bad("sourcePairOperators: the complex's edges");
  for (Eigen::Index k = 0; k < K; ++k)
    if (!(mu(k) > 0) || (kind[static_cast<std::size_t>(k)] != 0 && kind[static_cast<std::size_t>(k)] != 2)) bad("sourcePairOperators: mode " + std::to_string(k) + " is not exact or coexact with mu > 0");
  threads = nxr::core::resolveThreads(threads == 0 ? nxr::core::processThreads() : threads);
  const Eigen::Index lagged = n * (n - 1) / 2, upper = n * (n + 1) / 2;
  std::vector<Eigen::Index> first, second;                                   // the pairs i<=j in row-major order; the lagged pairs are those with i<j, in the same order
  for (Eigen::Index i = 0; i < n; ++i) for (Eigen::Index j = i; j < n; ++j) { first.push_back(i); second.push_back(j); }
  Eigen::VectorXd exactOverMu(K), coexactOverMu(K);
  for (Eigen::Index k = 0; k < K; ++k) { const bool ex = kind[static_cast<std::size_t>(k)] == 0; exactOverMu(k) = ex ? 1.0 / mu(k) : 0.0; coexactOverMu(k) = ex ? 0.0 : 1.0 / mu(k); }
  const Eigen::SparseMatrix<double, Eigen::RowMajor> d1t = c.d1.transpose();   // [E x F]: an edge's faces
  SourcePairOperators out;
  out.current = Eigen::MatrixXd::Zero(K, lagged);
  Eigen::MatrixXd B = Eigen::MatrixXd::Zero(K, V);                          // (1/2) A d0
  auto rowsOf = [&](Eigen::Index v) { return kernelRows.middleRows(3 * v, 3); };   // [3 x n]
  // THE EDGES, in batches: a = 2 *1 phi a batch's rows [batch x K]; D [batch x lagged] the pair products G_ji - G_ij; Q += aᵀ D; B += (1/2) aᵀ d0
  const std::int64_t perEdge = 8 * (lagged + K);
  const Eigen::Index edgeBatch = std::max<Eigen::Index>(1, std::min<Eigen::Index>(E, static_cast<Eigen::Index>(batchBytes / perEdge)));
  if (batchBytes < perEdge) bad("sourcePairOperators: batch_bytes " + std::to_string(batchBytes) + " holds less than one edge (" + std::to_string(perEdge) + " bytes)");
  for (Eigen::Index e0 = 0; e0 < E; e0 += edgeBatch) {
    const Eigen::Index nb = std::min(edgeBatch, E - e0);
    Eigen::MatrixXd a(nb, K), D(nb, lagged);
    nxr::core::forRanges(nb, threads, [&](std::int64_t b0, std::int64_t b1) {
      for (std::int64_t b = b0; b < b1; ++b) {
        const Eigen::Index e = e0 + static_cast<Eigen::Index>(b);
        const int tail = c.edges[static_cast<std::size_t>(2 * e)], tip = c.edges[static_cast<std::size_t>(2 * e + 1)];
        // phi_e = d0 P / mu (exact) + *1^-1 d1ᵀ *2 X2 / mu (coexact), as oneFormFromParts makes it (a loop edge: no 0-form part)
        Eigen::RowVectorXd coexact = Eigen::RowVectorXd::Zero(K);
        for (Eigen::SparseMatrix<double, Eigen::RowMajor>::InnerIterator it(d1t, e); it; ++it)
          coexact += (it.value() * c.star2(it.col())) * X2.row(it.col()).template cast<double>();
        Eigen::RowVectorXd phi = coexact.cwiseProduct(coexactOverMu.transpose()) / c.star1(e);
        if (tail != tip) phi += (P.row(tip) - P.row(tail)).cwiseProduct(exactOverMu.transpose());
        a.row(b) = 2.0 * c.star1(e) * phi;
        const Eigen::Matrix<double, 3, Eigen::Dynamic> kt = rowsOf(tail), kh = rowsOf(tip);   // contiguous copies of the two rows
        Eigen::Index q = 0;
        for (std::size_t p = 0; p < first.size(); ++p) {
          const Eigen::Index i = first[p], j = second[p];
          if (i == j) continue;
          double s = 0;
          for (int comp = 0; comp < 3; ++comp) s += kt(comp, i) * kh(comp, j) - kh(comp, i) * kt(comp, j);
          D(b, q++) = s;
        }
      }
    });
    addProduct(out.current, a, D, threads);
    for (Eigen::Index b = 0; b < nb; ++b) {
      const Eigen::Index e = e0 + b;
      const int tail = c.edges[static_cast<std::size_t>(2 * e)], tip = c.edges[static_cast<std::size_t>(2 * e + 1)];
      if (tail == tip) continue;
      B.col(tip) += 0.5 * a.row(b).transpose();
      B.col(tail) -= 0.5 * a.row(b).transpose();
    }
  }
  // THE VERTICES, in batches: W [batch x upper] each vertex's sum_c k k^T packed (an off-diagonal pair twice); R += B W; power += analysis W
  const Eigen::Index K0 = vertexAnalysis.rows();
  out.standing = Eigen::MatrixXd::Zero(K, upper);
  out.power = Eigen::MatrixXd::Zero(K0, upper);
  const std::int64_t perVertex = 8 * (upper + K + K0);
  const Eigen::Index vertexBatch = std::max<Eigen::Index>(1, std::min<Eigen::Index>(V, static_cast<Eigen::Index>(batchBytes / perVertex)));
  for (Eigen::Index v0 = 0; v0 < V; v0 += vertexBatch) {
    const Eigen::Index nb = std::min(vertexBatch, V - v0);
    Eigen::MatrixXd W(nb, upper);
    nxr::core::forRanges(nb, threads, [&](std::int64_t b0, std::int64_t b1) {
      for (std::int64_t b = b0; b < b1; ++b) {
        const Eigen::Matrix<double, 3, Eigen::Dynamic> k = rowsOf(v0 + static_cast<Eigen::Index>(b));
        for (std::size_t p = 0; p < first.size(); ++p) {
          const Eigen::Index i = first[p], j = second[p];
          double s = 0;
          for (int comp = 0; comp < 3; ++comp) s += k(comp, i) * k(comp, j);
          W(b, static_cast<Eigen::Index>(p)) = i == j ? s : 2.0 * s;
        }
      }
    });
    addProduct(out.standing, Eigen::MatrixXd(B.middleCols(v0, nb).transpose()), W, threads);
    addProduct(out.power, Eigen::MatrixXd(vertexAnalysis.middleCols(v0, nb).transpose()), W, threads);
  }
  return out;
}

}  // namespace

SourcePairOperators sourcePairOperators(const IntrinsicComplex& c, const Eigen::Ref<const Eigen::MatrixXd>& zeroFormParts, const Eigen::Ref<const Eigen::MatrixXf>& twoFormParts,
                                        const Eigen::VectorXd& mu, const std::vector<int>& kind, const Eigen::Ref<const Eigen::MatrixXd>& kernelRows,
                                        const Eigen::Ref<const Eigen::MatrixXd>& vertexAnalysis, std::int64_t batchBytes, int threads) {
  return composeOntoModes(c, zeroFormParts, twoFormParts, mu, kind, kernelRows, vertexAnalysis, batchBytes, threads);
}

SourcePairOperators sourcePairOperators(const IntrinsicComplex& c, const Modes& modes, const Eigen::Ref<const Eigen::MatrixXd>& kernelRows,
                                        const Eigen::Ref<const Eigen::MatrixXd>& vertexAnalysis, std::int64_t batchBytes, int threads) {
  return composeOntoModes(c, modes.P, modes.X2, modes.mu, modes.kind, kernelRows, vertexAnalysis, batchBytes, threads);
}

}  // namespace nxr::spectral
