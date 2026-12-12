#pragma once
// nxr::spectral — THE FLOW OF A WEIGHTED CROSS-SPECTRUM READ THROUGH A LINEAR READOUT ONTO A SURFACE (spec docs/specs/2026-11-24-source-flow.md): the source side of the flow, where an
// existing minimum-norm kernel, written in the cortex's eigenmode coordinates, carries the sensor-side cross-spectrum onto the cortex. PURE MATHS: arrays in, arrays out; nothing here
// knows a file, a chunk, a subject or where a kernel came from.
//
//   selectVertexRows            rows of a per-vertex operator (`components` rows a vertex, vertex-major) selected onto another vertex set: a vertex whose source is -1 gets zero rows
//                               (a glued cortex's bridge: no current is estimated there). A hemisphere is the same selection with a vertex range. Never a blend.
//   synthesisFromAnalysis       a surface's coordinates at its vertices from their analysis rows: analysis = synthesisᵀ diag(mass) with a mass-orthonormal synthesis, so
//                               synthesis = diag(mass)⁻¹ analysisᵀ (the sensor surface's field coordinates back to its vertices, which are channels)
//   bandReadouts                the readout of each band of the cortical eigenvalue line, component-major rows [components V x columns]: band q < last is
//                               (I ⊗ modeSynthesis diag(g_q)) modeOperator; the LAST band is the complement, the kernel minus every other band, so the bands add back to the
//                               kernel exactly and the content outside the kept modes lies in the last band (the reference's convention)
//   (the flow read through these readouts, its time cells and its split: flow_readout.h, pairFlow, timeCellPairFlow, flowSplit)
//   sourcePairOperators         THE KERNEL COMPOSED ONTO THE MODES: three operators from a cell's sensor cross-spectrum C, packed over the sensor pairs, to the source flow's
//                               coefficients on a surface's Hodge-Dirac modes, with no source signal or source map formed (see the function's comment)
#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <cstdint>
#include <vector>

#include "nxr/spectral/surface/intrinsic_forms.h"
#include "nxr/spectral/joint/spectral_flow.h"

namespace nxr::spectral {

/** `perVertexRows` [components x sourceVertices, columns] (rows components v + c), `sourceVertex` [targetVertices] (the source vertex of each target vertex, -1: zero rows).
 *  Returns [components x targetVertices, columns]. Throws std::invalid_argument on a source vertex outside the rows. */
Eigen::MatrixXd selectVertexRows(const Eigen::MatrixXd& perVertexRows, const std::vector<std::int64_t>& sourceVertex, int components);

/** `analysisRows` [coordinates x vertices], `vertexMass` [vertices] > 0. Returns [vertices x coordinates]. */
Eigen::MatrixXd synthesisFromAnalysis(const Eigen::MatrixXd& analysisRows, const Eigen::VectorXd& vertexMass);

/** `modeOperator` [components K x columns] (component-major: rows c K + k), `modeSynthesis` [V x K], `bandGains` [bands x K] (at least one band),
 *  `kernelInColumns` [components V x columns] (vertex-major: rows components v + c, the kernel's own order). Returns the bands' readouts, each [components V x columns],
 *  component-major (rows c V + v). Throws std::invalid_argument on sizes that disagree. */
std::vector<Eigen::MatrixXd> bandReadouts(const Eigen::MatrixXd& modeOperator, const Eigen::MatrixXd& modeSynthesis, const Eigen::MatrixXd& bandGains,
                                          const Eigen::MatrixXd& kernelInColumns, int components);
/** A kernel's rows (vertex-major: components v + c) reordered component-major (c V + v): the whole field's readout. */
Eigen::MatrixXd componentMajor(const Eigen::MatrixXd& kernelInColumns, int components);

/** THE KERNEL COMPOSED ONTO THE MODES. A free-orientation kernel's rows on a surface (`kernelRows` [3 V x n], vertex-major: k_{v,c} the row of vertex v, component c) and
 *  the surface's Hodge-Dirac modes give three operators on a cell's sensor cross-spectrum C [n x n], each packed over the sensor pairs in row-major upper-triangle order
 *  (numpy's triu_indices):
 *    current   Q [K x n(n-1)/2], pairs i<j:   c_m = sum_{i<j} Im C_ij Q_{m,ij},   Q_{m,ij} = sum_e a_e(m) ((G_e)_ji - (G_e)_ij),   G_e = sum_c k_{tip(e),c} k_{tail(e),c}^T,
 *              a_e(m) = 2 *1_e phi_e(m) (projectOneForm's weights; phi the modes' 1-form parts, made from P and X2 as oneFormParts makes them): the coefficients of the
 *              lagged edge cross-spectrum J_e = Im sum_c k_tail,c^T C k_tip,c (the edge phase current);
 *    standing  R [K x n(n+1)/2], pairs i<=j:  g_m = sum_{i<=j} Re C_ij R_{m,ij}: the coefficients of G_e = (p_tip - p_tail) / 2, p_v = sum_c k_{v,c}^T Re C k_{v,c} the
 *              source power; R = B W with B = (1/2) A d0 [K x V] and W_{v,ij} = sum_c k_{v,c,i} k_{v,c,j}, an off-diagonal pair counted twice;
 *    power     [K0 x n(n+1)/2]: the source power p projected by `vertexAnalysis` [K0 x V] (rows: the analysis of the surface's vertex modes, e.g. modeAnalysis exact_and_constant
 *              at unit mass), = vertexAnalysis W.
 *  Each entry depends only on its pair's two kernel columns: a subset of the sensors reads its pairs' columns (a swapped pair: Q's sign flips, R's and power's do not).
 *  Batched by the stated memory: edges (then vertices) in batches of at most `batchBytes` of their pair products ([batch x pairs] and [batch x K] in double), never
 *  [edges x n x n]; each batch is one product into the operators, cut into fixed blocks of 64 mode rows on `threads` workers (0: the process's), so the result does not
 *  depend on the thread count. Cost: K E n^2 / 2 (Q), (K + K0) V n^2 / 2 (R, power). Throws std::invalid_argument on sizes that disagree. */
struct SourcePairOperators {
    Eigen::MatrixXd current;    // Q [K x n(n-1)/2]
    Eigen::MatrixXd standing;   // R [K x n(n+1)/2]
    Eigen::MatrixXd power;      // [K0 x n(n+1)/2]
};
/** `zeroFormParts` P [V x K], `twoFormParts` X2 [F x K] (a coexact mode's 2-form part; 0 on an exact one), `mu` [K], `kind` [K] (0 exact, 2 coexact). */
SourcePairOperators sourcePairOperators(const IntrinsicComplex& c, const Eigen::Ref<const Eigen::MatrixXd>& zeroFormParts, const Eigen::Ref<const Eigen::MatrixXf>& twoFormParts,
                                        const Eigen::VectorXd& mu, const std::vector<int>& kind, const Eigen::Ref<const Eigen::MatrixXd>& kernelRows,
                                        const Eigen::Ref<const Eigen::MatrixXd>& vertexAnalysis, std::int64_t batchBytes, int threads = 0);
SourcePairOperators sourcePairOperators(const IntrinsicComplex& c, const Modes& modes, const Eigen::Ref<const Eigen::MatrixXd>& kernelRows,
                                        const Eigen::Ref<const Eigen::MatrixXd>& vertexAnalysis, std::int64_t batchBytes, int threads = 0);

}  // namespace nxr::spectral
