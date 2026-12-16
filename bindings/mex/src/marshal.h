#pragma once

// ── nxr-compute/mex/marshal — mxArray ↔ Eigen converters ─────────────
//
// Stateless helpers used by the MEX dispatcher in nxr_compute_mex.cpp.
// MATLAB and Eigen both default to column-major dense storage,
// so most dense conversions are zero-shuffle copies.
//
// Two non-trivial cases:
//
//   1. **Vertex / face packed buffers.** MATLAB users pass V as
//      Vx3 double (column-major: x,x,…,y,y,…,z,z,…). nxr-compute's
//      geometry::surfaceArrays takes a flat row-major xyz buffer. We
//      repack at the boundary.
//
//   2. **Face indexing.** MATLAB convention is 1-based; nxr-compute uses
//      0-based. mxToFaceBuffer subtracts 1 on conversion.
//
// Sparse matrices: MATLAB sparse is CSC, Eigen SparseMatrix
// defaults to CSC. The index types differ (`mwIndex` vs `int`)
// so we copy through rather than alias.

#include "nxr/geometry/intrinsic_surface.h"
#include "nxr/geometry/surface_arrays.h"
#include "nxr/geometry/mesh.h"
#include "nxr/geometry/curvature.h"
#include "nxr/geometry/frames.h"
#include "nxr/geometry/geodesics.h"
#include "nxr/geometry/direction_fields.h"
#include "nxr/exterior_calculus/trivial_connection.h"
#include "nxr/geometry/transport.h"
#include "nxr/geometry/parametrization.h"
#include "nxr/exterior_calculus/factorization.h"
#include "nxr/exterior_calculus/dec.h"
#include "nxr/spectral_geometry/dirac.h"
#include "nxr/exterior_calculus/laplacians.h"
#include "nxr/spectral_geometry/eigen.h"
#include "nxr/exterior_calculus/hodge_split.h"
#include "nxr/exterior_calculus/assembled.h"
#include "nxr/spectral_geometry/fields.h"
#include "nxr/exterior_calculus/surface_calculus.h"
#include "mex.h"

#include <complex>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace nxr::geometry::mex {

// ── Scalar / string ─────────────────────────────────────────

inline std::string getStringArg(const mxArray* arr) {
    if (!mxIsChar(arr)) {
        throw std::invalid_argument("expected a string argument");
    }
    char buf[256];
    mxGetString(arr, buf, sizeof(buf));
    return std::string(buf);
}

// Accept logical as well as numeric: MATLAB leaves naturally pass flags as
// true/false (e.g. isLoop, alignToCurvature, connectOnSingularities), and a
// MATLAB logical is NOT mxIsNumeric. mxGetScalar yields 0/1 for logicals.
inline int getIntArg(const mxArray* arr) {
    if ((!mxIsNumeric(arr) && !mxIsLogical(arr)) || mxIsComplex(arr) ||
        mxGetNumberOfElements(arr) != 1) {
        throw std::invalid_argument("expected a real scalar");
    }
    return static_cast<int>(mxGetScalar(arr));
}

inline double getDoubleArg(const mxArray* arr) {
    if ((!mxIsNumeric(arr) && !mxIsLogical(arr)) || mxIsComplex(arr) ||
        mxGetNumberOfElements(arr) != 1) {
        throw std::invalid_argument("expected a real scalar");
    }
    return mxGetScalar(arr);
}

// ── Dense double matrix → Eigen ─────────────────────────────
// MATLAB and Eigen both column-major. Direct memcpy.

inline Eigen::MatrixXd mxToEigenMatrix(const mxArray* arr) {
    if (!mxIsDouble(arr) || mxIsComplex(arr) || mxIsSparse(arr)) {
        throw std::invalid_argument("expected real double dense matrix");
    }
    int rows = static_cast<int>(mxGetM(arr));
    int cols = static_cast<int>(mxGetN(arr));
    Eigen::MatrixXd out(rows, cols);
    std::memcpy(out.data(), mxGetPr(arr),
                static_cast<std::size_t>(rows) * cols * sizeof(double));
    return out;
}

inline Eigen::VectorXd mxToEigenVector(const mxArray* arr) {
    if (!mxIsDouble(arr) || mxIsComplex(arr) || mxIsSparse(arr)) {
        throw std::invalid_argument("expected real double dense vector");
    }
    std::size_t n = mxGetNumberOfElements(arr);
    Eigen::VectorXd out(n);
    std::memcpy(out.data(), mxGetPr(arr), n * sizeof(double));
    return out;
}

// ── Eigen → dense MATLAB ────────────────────────────────────

inline mxArray* eigenMatrixToMx(const Eigen::MatrixXd& m) {
    mxArray* arr = mxCreateDoubleMatrix(m.rows(), m.cols(), mxREAL);
    std::memcpy(mxGetPr(arr), m.data(),
                static_cast<std::size_t>(m.rows()) * m.cols() * sizeof(double));
    return arr;
}

inline mxArray* eigenVectorToMx(const Eigen::VectorXd& v) {
    // Return as column vector (Mx1).
    mxArray* arr = mxCreateDoubleMatrix(v.size(), 1, mxREAL);
    std::memcpy(mxGetPr(arr), v.data(),
                static_cast<std::size_t>(v.size()) * sizeof(double));
    return arr;
}

// ── Complex dense conversion (interleaved-complex API, R2018a+) ──
inline mxArray* eigenComplexMatrixToMx(const Eigen::MatrixXcd& m) {
    mxArray* arr = mxCreateDoubleMatrix(m.rows(), m.cols(), mxCOMPLEX);
    mxComplexDouble* p = mxGetComplexDoubles(arr);
    mwSize idx = 0;
    for (Eigen::Index j = 0; j < m.cols(); ++j)        // column-major (MATLAB native)
        for (Eigen::Index i = 0; i < m.rows(); ++i, ++idx) {
            p[idx].real = m(i, j).real();
            p[idx].imag = m(i, j).imag();
        }
    return arr;
}

inline mxArray* eigenComplexVectorToMx(const Eigen::VectorXcd& v) {
    return eigenComplexMatrixToMx(v);  // N×1
}

// ── 1-based index column from 0-based values ─────────────────
// The single MEX-boundary conversion point: 0-based C++/geometry-central
// indices become 1-based MATLAB uint32; a negative value (geometry-central
// INVALID / "none") becomes the 0 sentinel.
inline mxArray* indexVectorToMx1Based(const std::vector<long>& idx0) {
    mxArray* arr = mxCreateNumericMatrix(idx0.size(), 1, mxUINT32_CLASS, mxREAL);
    uint32_t* p = static_cast<uint32_t*>(mxGetData(arr));
    for (size_t i = 0; i < idx0.size(); ++i)
        p[i] = (idx0[i] < 0) ? 0u : static_cast<uint32_t>(idx0[i] + 1);
    return arr;
}

inline mxArray* logicalVectorToMx(const std::vector<char>& b) {
    mxArray* arr = mxCreateLogicalMatrix(b.size(), 1);
    mxLogical* p = mxGetLogicals(arr);
    for (size_t i = 0; i < b.size(); ++i) p[i] = b[i] ? 1 : 0;
    return arr;
}

inline mxArray* scalarToMx(double x) {
    mxArray* arr = mxCreateDoubleMatrix(1, 1, mxREAL);
    *mxGetPr(arr) = x;
    return arr;
}

// ── Sparse double matrix conversion (CSC ↔ CSC) ─────────────

inline Eigen::SparseMatrix<double> mxToEigenSparse(const mxArray* arr) {
    if (!mxIsSparse(arr) || !mxIsDouble(arr) || mxIsComplex(arr)) {
        throw std::invalid_argument("expected real double sparse matrix");
    }
    int rows = static_cast<int>(mxGetM(arr));
    int cols = static_cast<int>(mxGetN(arr));
    const mwIndex* jc = mxGetJc(arr);   // column pointers, length cols+1
    const mwIndex* ir = mxGetIr(arr);   // row indices,  length nnz
    const double*  pr = mxGetPr(arr);   // values,       length nnz
    int nnz = static_cast<int>(jc[cols]);

    // Build via triplets — robust across Eigen versions and MATLAB
    // sparse layouts. The constant per-nnz overhead is fine for the
    // matrices we ship through MEX (cotan Laplacian on fsaverage6
    // is ~300k nnz; triplet build is ~10 ms).
    std::vector<Eigen::Triplet<double>> trips;
    trips.reserve(nnz);
    for (int c = 0; c < cols; c++) {
        for (mwIndex k = jc[c]; k < jc[c + 1]; k++) {
            trips.emplace_back(static_cast<int>(ir[k]), c, pr[k]);
        }
    }
    Eigen::SparseMatrix<double> M(rows, cols);
    M.setFromTriplets(trips.begin(), trips.end());
    M.makeCompressed();
    return M;
}

inline mxArray* eigenSparseToMx(const Eigen::SparseMatrix<double>& src) {
    Eigen::SparseMatrix<double> m = src;  // ensure CSC + compressed
    m.makeCompressed();
    int rows = static_cast<int>(m.rows());
    int cols = static_cast<int>(m.cols());
    int nnz  = static_cast<int>(m.nonZeros());

    mxArray* arr = mxCreateSparse(rows, cols, nnz, mxREAL);
    mwIndex* jc = mxGetJc(arr);
    mwIndex* ir = mxGetIr(arr);
    double*  pr = mxGetPr(arr);

    // Eigen compressed CSC: outerIndexPtr() = col pointers (cols+1),
    // innerIndexPtr() = row indices (nnz), valuePtr() = values (nnz).
    for (int c = 0; c <= cols; c++) {
        jc[c] = static_cast<mwIndex>(m.outerIndexPtr()[c]);
    }
    for (int k = 0; k < nnz; k++) {
        ir[k] = static_cast<mwIndex>(m.innerIndexPtr()[k]);
        pr[k] = m.valuePtr()[k];
    }
    return arr;
}

// Eigen complex sparse → native MATLAB complex sparse (interleaved, R2018a+).
// Mirrors eigenSparseToMx exactly: makeCompressed(), raw outerIndexPtr /
// innerIndexPtr / valuePtr loop, cast int → mwIndex element-by-element.
inline mxArray* eigenComplexSparseToMx(
    const Eigen::SparseMatrix<std::complex<double>>& src) {
    Eigen::SparseMatrix<std::complex<double>> m = src;  // ensure CSC + compressed
    m.makeCompressed();
    int rows = static_cast<int>(m.rows());
    int cols = static_cast<int>(m.cols());
    int nnz  = static_cast<int>(m.nonZeros());

    mxArray* arr = mxCreateSparse(rows, cols, nnz, mxCOMPLEX);
    mwIndex*        jc = mxGetJc(arr);
    mwIndex*        ir = mxGetIr(arr);
    mxComplexDouble* pr = mxGetComplexDoubles(arr);

    // Eigen compressed CSC: outerIndexPtr() = col pointers (cols+1),
    // innerIndexPtr() = row indices (nnz), valuePtr() = values (nnz).
    for (int c = 0; c <= cols; c++) {
        jc[c] = static_cast<mwIndex>(m.outerIndexPtr()[c]);
    }
    for (int k = 0; k < nnz; k++) {
        ir[k]      = static_cast<mwIndex>(m.innerIndexPtr()[k]);
        pr[k].real = m.valuePtr()[k].real();
        pr[k].imag = m.valuePtr()[k].imag();
    }
    return arr;
}

// ── Vertex index lists (1-based MATLAB → 0-based C) ─────────
//
// Source-vertex arguments to vector heat / signed heat / find center
// are 1-based in MATLAB convention; we subtract 1 at the boundary to
// match the rest of nxr-compute. Accepts double, int32, or uint32 for
// caller flexibility.

inline std::vector<int> mxToVertexIndices(const mxArray* arr) {
    if (mxIsComplex(arr) || mxIsSparse(arr)) {
        throw std::invalid_argument("vertex indices must be a real dense vector");
    }
    std::size_t n = mxGetNumberOfElements(arr);
    std::vector<int> out(n);
    if (mxIsDouble(arr)) {
        const double* src = mxGetPr(arr);
        for (std::size_t i = 0; i < n; i++) out[i] = static_cast<int>(src[i]) - 1;
    } else if (mxIsInt32(arr)) {
        const std::int32_t* src = static_cast<const std::int32_t*>(mxGetData(arr));
        for (std::size_t i = 0; i < n; i++) out[i] = src[i] - 1;
    } else if (mxIsUint32(arr)) {
        const std::uint32_t* src = static_cast<const std::uint32_t*>(mxGetData(arr));
        for (std::size_t i = 0; i < n; i++) out[i] = static_cast<int>(src[i]) - 1;
    } else {
        throw std::invalid_argument("vertex indices must be double, int32, or uint32");
    }
    return out;
}

// ── Vertex / face buffer marshallers ────────────────────────
//
// MATLAB convention: vertices Vx3, faces Fx3 (1-based).
// nxr-compute convention: row-major flat xyz triples for vertices,
// row-major flat int32_t for faces (0-based).

inline std::vector<double> mxToVertexBuffer(const mxArray* arr, int& nVOut) {
    if (!mxIsDouble(arr) || mxIsComplex(arr) || mxIsSparse(arr)) {
        throw std::invalid_argument("vertices must be a real double matrix");
    }
    int rows = static_cast<int>(mxGetM(arr));
    int cols = static_cast<int>(mxGetN(arr));
    if (cols != 3) {
        throw std::invalid_argument("vertices must be Vx3 (got cols=" + std::to_string(cols) + ")");
    }
    const double* src = mxGetPr(arr);  // column-major: x col, y col, z col
    nVOut = rows;
    std::vector<double> out(static_cast<std::size_t>(rows) * 3);
    for (int r = 0; r < rows; r++) {
        out[3 * r + 0] = src[r + 0 * rows];
        out[3 * r + 1] = src[r + 1 * rows];
        out[3 * r + 2] = src[r + 2 * rows];
    }
    return out;
}

inline std::vector<std::int32_t> mxToFaceBuffer(const mxArray* arr, int& nFOut) {
    if (mxIsComplex(arr) || mxIsSparse(arr)) {
        throw std::invalid_argument("faces must be a real dense matrix");
    }
    int rows = static_cast<int>(mxGetM(arr));
    int cols = static_cast<int>(mxGetN(arr));
    if (cols != 3) {
        throw std::invalid_argument("faces must be Fx3 (got cols=" + std::to_string(cols) + ")");
    }
    nFOut = rows;
    std::vector<std::int32_t> out(static_cast<std::size_t>(rows) * 3);

    // Accept double, int32, or uint32 to be tolerant of how callers
    // store face indices in MATLAB. Convert 1-based → 0-based.
    if (mxIsDouble(arr)) {
        const double* src = mxGetPr(arr);
        for (int r = 0; r < rows; r++) {
            out[3 * r + 0] = static_cast<std::int32_t>(src[r + 0 * rows]) - 1;
            out[3 * r + 1] = static_cast<std::int32_t>(src[r + 1 * rows]) - 1;
            out[3 * r + 2] = static_cast<std::int32_t>(src[r + 2 * rows]) - 1;
        }
    } else if (mxIsInt32(arr)) {
        const std::int32_t* src = static_cast<const std::int32_t*>(mxGetData(arr));
        for (int r = 0; r < rows; r++) {
            out[3 * r + 0] = src[r + 0 * rows] - 1;
            out[3 * r + 1] = src[r + 1 * rows] - 1;
            out[3 * r + 2] = src[r + 2 * rows] - 1;
        }
    } else if (mxIsUint32(arr)) {
        const std::uint32_t* src = static_cast<const std::uint32_t*>(mxGetData(arr));
        for (int r = 0; r < rows; r++) {
            out[3 * r + 0] = static_cast<std::int32_t>(src[r + 0 * rows]) - 1;
            out[3 * r + 1] = static_cast<std::int32_t>(src[r + 1 * rows]) - 1;
            out[3 * r + 2] = static_cast<std::int32_t>(src[r + 2 * rows]) - 1;
        }
    } else {
        throw std::invalid_argument("faces must be double, int32, or uint32");
    }
    return out;
}

// ── Struct builders for compound return values ──────────────

inline mxArray* meshOperatorsToStruct(const nxr::geometry::ManifoldOperators& ops,
                                      int nV, int nE, int nF) {
    const char* fields[] = {
        "cotanLaplacian", "mass", "vertexDualAreas", "vertexNormals",
        "totalArea", "nV", "nE", "nF",
    };
    mxArray* s = mxCreateStructMatrix(1, 1, 8, fields);

    // ops.vertexNormals is [nV, 3] row-major; MATLAB takes col-major so copy through.
    Eigen::MatrixXd normalsT = ops.vertexNormals;  // already (nV, 3)

    mxSetField(s, 0, "cotanLaplacian",  eigenSparseToMx(ops.cotanLaplacian));
    mxSetField(s, 0, "mass",            eigenSparseToMx(ops.mass));
    mxSetField(s, 0, "vertexDualAreas", eigenVectorToMx(ops.vertexDualAreas));
    mxSetField(s, 0, "vertexNormals",   eigenMatrixToMx(normalsT));
    mxSetField(s, 0, "totalArea",       mxCreateDoubleScalar(ops.totalArea));
    mxSetField(s, 0, "nV",              mxCreateDoubleScalar(nV));
    mxSetField(s, 0, "nE",              mxCreateDoubleScalar(nE));
    mxSetField(s, 0, "nF",              mxCreateDoubleScalar(nF));
    return s;
}

inline mxArray* eigenResultToStruct(const nxr::geometry::EigenResult& r) {
    const char* fields[] = {"eigenvectors", "eigenvalues", "k", "nConverged"};
    mxArray* s = mxCreateStructMatrix(1, 1, 4, fields);
    mxSetField(s, 0, "eigenvectors", eigenMatrixToMx(r.eigenvectors));
    mxSetField(s, 0, "eigenvalues",  eigenVectorToMx(r.eigenvalues));
    mxSetField(s, 0, "k",            mxCreateDoubleScalar(r.k));
    mxSetField(s, 0, "nConverged",   mxCreateDoubleScalar(r.nConverged));
    return s;
}

/** Read back an EigenResult struct previously returned by
 *  eigenResultToStruct. Used by removeDC, which takes the result
 *  of solve and returns a trimmed copy. */
inline nxr::geometry::EigenResult mxToEigenResult(const mxArray* s) {
    if (!mxIsStruct(s)) {
        throw std::invalid_argument("expected an EigenResult struct");
    }
    nxr::geometry::EigenResult r;
    mxArray* uField = mxGetField(s, 0, "eigenvectors");
    mxArray* lField = mxGetField(s, 0, "eigenvalues");
    if (!uField || !lField) {
        throw std::invalid_argument("EigenResult struct missing eigenvectors / eigenvalues");
    }
    r.eigenvectors = mxToEigenMatrix(uField);
    r.eigenvalues  = mxToEigenVector(lField);
    r.k = static_cast<int>(r.eigenvalues.size());
    r.nConverged = r.k;
    return r;
}

// ── Parity return-struct builders (handle-mode ops) ─────────
//
// MEX is exempt from the §11 row-major flatten rule: dense → column-major
// mxArray, sparse → CSC, so these builders just forward to the existing
// eigen*ToMx helpers. Parity with WASM is numerical, not byte-layout.

inline mxArray* decOperatorsToStruct(const nxr::geometry::DECOperators& dec) {
    const char* fields[] = {"d0", "d1", "hodge0", "hodge1", "hodge2", "hodge1Inverse"};
    mxArray* s = mxCreateStructMatrix(1, 1, 6, fields);
    mxSetField(s, 0, "d0",            eigenSparseToMx(dec.d0));
    mxSetField(s, 0, "d1",            eigenSparseToMx(dec.d1));
    mxSetField(s, 0, "hodge0",        eigenSparseToMx(dec.hodge0));
    mxSetField(s, 0, "hodge1",        eigenSparseToMx(dec.hodge1));
    mxSetField(s, 0, "hodge2",        eigenSparseToMx(dec.hodge2));
    mxSetField(s, 0, "hodge1Inverse", eigenSparseToMx(dec.hodge1Inverse));
    return s;
}

inline mxArray* connectionLaplacianToStruct(
    const nxr::geometry::laplacian::connection::ConnectionLaplacian& cl) {
    namespace ns = nxr::geometry::laplacian::connection;
    const char* fields[] = {"K_real", "K_imag", "frameE1", "frameE2",
                            "baseDim", "outputDim",
                            "nSym", "regularization", "domain", "format"};
    mxArray* s = mxCreateStructMatrix(1, 1, 10, fields);

    if (cl.format == ns::ConnectionLaplacianFormat::Real2N) {
        mxSetField(s, 0, "K_real", eigenSparseToMx(cl.K_real));
        Eigen::SparseMatrix<double> empty(cl.outputDim, cl.outputDim);
        mxSetField(s, 0, "K_imag", eigenSparseToMx(empty));
    } else {
        // Complex Hermitian → parallel real/imag real-sparse (mirrors WASM).
        Eigen::SparseMatrix<double> re(cl.K_complex.rows(), cl.K_complex.cols());
        Eigen::SparseMatrix<double> im(cl.K_complex.rows(), cl.K_complex.cols());
        std::vector<Eigen::Triplet<double>> tr, ti;
        for (int k = 0; k < cl.K_complex.outerSize(); ++k) {
            for (Eigen::SparseMatrix<std::complex<double>>::InnerIterator it(cl.K_complex, k); it; ++it) {
                tr.emplace_back(static_cast<int>(it.row()), static_cast<int>(it.col()), it.value().real());
                ti.emplace_back(static_cast<int>(it.row()), static_cast<int>(it.col()), it.value().imag());
            }
        }
        re.setFromTriplets(tr.begin(), tr.end());
        im.setFromTriplets(ti.begin(), ti.end());
        mxSetField(s, 0, "K_real", eigenSparseToMx(re));
        mxSetField(s, 0, "K_imag", eigenSparseToMx(im));
    }
    mxSetField(s, 0, "frameE1",        eigenMatrixToMx(cl.frameE1));
    mxSetField(s, 0, "frameE2",        eigenMatrixToMx(cl.frameE2));
    mxSetField(s, 0, "baseDim",        mxCreateDoubleScalar(cl.baseDim));
    mxSetField(s, 0, "outputDim",      mxCreateDoubleScalar(cl.outputDim));
    mxSetField(s, 0, "nSym",           mxCreateDoubleScalar(cl.nSym));
    mxSetField(s, 0, "regularization", mxCreateDoubleScalar(cl.regularization));
    mxSetField(s, 0, "domain",         mxCreateDoubleScalar(static_cast<double>(cl.domain)));
    mxSetField(s, 0, "format",         mxCreateDoubleScalar(static_cast<double>(cl.format)));
    return s;
}

inline mxArray* faceFramesToStruct(const nxr::geometry::FaceFrames& f) {
    const char* fields[] = {"e1", "e2", "normals"};
    mxArray* s = mxCreateStructMatrix(1, 1, 3, fields);
    mxSetField(s, 0, "e1",      eigenMatrixToMx(f.e1));
    mxSetField(s, 0, "e2",      eigenMatrixToMx(f.e2));
    mxSetField(s, 0, "normals", eigenMatrixToMx(f.normals));
    return s;
}

inline mxArray* vertexFramesToStruct(const nxr::geometry::VertexFrames& f) {
    const char* fields[] = {"e1", "e2", "normals"};
    mxArray* s = mxCreateStructMatrix(1, 1, 3, fields);
    mxSetField(s, 0, "e1",      eigenMatrixToMx(f.e1));
    mxSetField(s, 0, "e2",      eigenMatrixToMx(f.e2));
    mxSetField(s, 0, "normals", eigenMatrixToMx(f.normals));
    return s;
}

inline mxArray* hodgeResultToStruct(const nxr::spectral::HodgeResult& r) {
    const char* fields[] = {
        "exactPotential", "coExactPotentialF", "coExactPotentialV",
        "combinedPotential", "omega", "dAlpha", "deltaBeta", "gamma",
        "omegaVectors", "dAlphaVectors", "deltaBetaVectors", "gammaVectors"};
    mxArray* s = mxCreateStructMatrix(1, 1, 12, fields);
    mxSetField(s, 0, "exactPotential",    eigenVectorToMx(r.exactPotential));
    mxSetField(s, 0, "coExactPotentialF", eigenVectorToMx(r.coExactPotentialF));
    mxSetField(s, 0, "coExactPotentialV", eigenVectorToMx(r.coExactPotentialV));
    mxSetField(s, 0, "combinedPotential", eigenVectorToMx(r.combinedPotential));
    mxSetField(s, 0, "omega",             eigenVectorToMx(r.omega));
    mxSetField(s, 0, "dAlpha",            eigenVectorToMx(r.dAlpha));
    mxSetField(s, 0, "deltaBeta",         eigenVectorToMx(r.deltaBeta));
    mxSetField(s, 0, "gamma",             eigenVectorToMx(r.gamma));
    mxSetField(s, 0, "omegaVectors",      eigenMatrixToMx(r.omegaVectors));
    mxSetField(s, 0, "dAlphaVectors",     eigenMatrixToMx(r.dAlphaVectors));
    mxSetField(s, 0, "deltaBetaVectors",  eigenMatrixToMx(r.deltaBetaVectors));
    mxSetField(s, 0, "gammaVectors",      eigenMatrixToMx(r.gammaVectors));
    return s;
}

inline mxArray* curvatureResultToStruct(const nxr::geometry::CurvatureResult& r) {
    const char* fields[] = {"gaussian", "mean", "kMin", "kMax", "principalDirMax"};
    mxArray* s = mxCreateStructMatrix(1, 1, 5, fields);
    mxSetField(s, 0, "gaussian",        eigenVectorToMx(r.gaussian));
    mxSetField(s, 0, "mean",            eigenVectorToMx(r.mean));
    mxSetField(s, 0, "kMin",            eigenVectorToMx(r.kMin));
    mxSetField(s, 0, "kMax",            eigenVectorToMx(r.kMax));
    mxSetField(s, 0, "principalDirMax", eigenMatrixToMx(r.principalDirMax));
    return s;
}

// Shared by isoline / streamline (both are positions [2*segs, 3] + count).
inline mxArray* positionsSegmentsToStruct(const Eigen::MatrixXd& positions, int segmentCount) {
    const char* fields[] = {"positions", "segmentCount"};
    mxArray* s = mxCreateStructMatrix(1, 1, 2, fields);
    mxSetField(s, 0, "positions",    eigenMatrixToMx(positions));
    mxSetField(s, 0, "segmentCount", mxCreateDoubleScalar(segmentCount));
    return s;
}

inline mxArray* directionFieldResultToStruct(
    const nxr::geometry::connection::DirectionFieldResult& r) {
    const char* fields[] = {"connections", "directionVectors", "orthogonalVectors",
                            "vertexVectors", "vertexOrthogonalVectors",
                            "eulerCharacteristic", "gaussBonnetSatisfied"};
    mxArray* s = mxCreateStructMatrix(1, 1, 7, fields);
    mxSetField(s, 0, "connections",              eigenVectorToMx(r.connections));
    mxSetField(s, 0, "directionVectors",         eigenMatrixToMx(r.directionVectors));
    mxSetField(s, 0, "orthogonalVectors",        eigenMatrixToMx(r.orthogonalVectors));
    mxSetField(s, 0, "vertexVectors",            eigenMatrixToMx(r.vertexVectors));
    mxSetField(s, 0, "vertexOrthogonalVectors",  eigenMatrixToMx(r.vertexOrthogonalVectors));
    mxSetField(s, 0, "eulerCharacteristic",      mxCreateDoubleScalar(r.eulerCharacteristic));
    mxSetField(s, 0, "gaussBonnetSatisfied",     mxCreateLogicalScalar(r.gaussBonnetSatisfied));
    return s;
}

// ── The surface: geometry::SurfaceArrays ↔ a MATLAB struct ──────
//
// `geometry.surfaceArrays` makes the surface once (the intrinsic triangulation is the expensive step); every surface command takes the struct it
// returned as its first argument and rebuilds SurfaceArrays from it, in both directions through the two functions below. Nothing is kept between calls.
//
//   S.positions [nV x 3] double
//   S.faces     [nF x 3] double, 1-based (as the input F)
//   S.triangulation.options   intrinsic (logical), mollify, flipEps, mass (char), surface (char)
//   S.triangulation.record    mesh, mollify, epsilon, flipEps, flips, delaunay (logical), mass, boundaryVertices, geometryCentral, fingerprint, gauge, gaugeId
//   S.triangulation.<arrays>  mass, inputEdgeLength, edgeLength, signpost, vertexAngleSum, halfedgeVectorInVertex (double);
//                             halfedgeNext, halfedgeVertex, halfedgeFace, vertexHalfedge, faceHalfedge (int64, geometry-central's own 0-based
//                             numbering, kept raw so the triangulation is rebuilt exactly); boundaryLoops (double)
// The triangulation's arrays are opaque to the user: pass the struct on, do not edit it.

inline mxArray* doubleVectorToMx(const std::vector<double>& v) {
    mxArray* arr = mxCreateDoubleMatrix(v.size(), 1, mxREAL);
    if (!v.empty()) std::memcpy(mxGetPr(arr), v.data(), v.size() * sizeof(double));
    return arr;
}

inline mxArray* int64VectorToMx(const std::vector<int64_t>& v) {
    mxArray* arr = mxCreateNumericMatrix(v.size(), 1, mxINT64_CLASS, mxREAL);
    if (!v.empty()) std::memcpy(mxGetData(arr), v.data(), v.size() * sizeof(int64_t));
    return arr;
}

inline const mxArray* surfaceField(const mxArray* s, const char* name) {
    if (!s || !mxIsStruct(s) || mxGetNumberOfElements(s) != 1)
        throw std::invalid_argument("expected the surface struct made by nxr_compute('geometry.surfaceArrays', V, F)");
    const mxArray* f = mxGetField(s, 0, name);
    if (!f) throw std::invalid_argument(std::string("the surface struct has no field '") + name + "': make it with nxr_compute('geometry.surfaceArrays', V, F)");
    return f;
}

inline std::vector<double> mxToDoubleVector(const mxArray* a, const char* name) {
    if (!mxIsDouble(a) || mxIsComplex(a) || mxIsSparse(a))
        throw std::invalid_argument(std::string("the surface field '") + name + "' must be a real double array");
    const std::size_t n = mxGetNumberOfElements(a);
    std::vector<double> out(n);
    if (n) std::memcpy(out.data(), mxGetPr(a), n * sizeof(double));
    return out;
}

inline std::vector<int64_t> mxToInt64Vector(const mxArray* a, const char* name) {
    const std::size_t n = mxGetNumberOfElements(a);
    std::vector<int64_t> out(n);
    if (mxIsInt64(a)) {
        if (n) std::memcpy(out.data(), mxGetData(a), n * sizeof(int64_t));
    } else if (mxIsDouble(a) && !mxIsComplex(a) && !mxIsSparse(a)) {
        const double* p = mxGetPr(a);
        for (std::size_t i = 0; i < n; ++i) out[i] = static_cast<int64_t>(p[i]);
    } else {
        throw std::invalid_argument(std::string("the surface field '") + name + "' must be an int64 array");
    }
    return out;
}

inline std::string massKindName(nxr::geometry::MassKind k) {
    switch (k) {
        case nxr::geometry::MassKind::InputMixedVoronoi: return "input-mixed-voronoi";
        case nxr::geometry::MassKind::Barycentric:       return "barycentric";
        case nxr::geometry::MassKind::Galerkin:          return "galerkin";
    }
    return "input-mixed-voronoi";
}

inline nxr::geometry::MassKind parseMassKind(const std::string& s) {
    if (s == "input-mixed-voronoi") return nxr::geometry::MassKind::InputMixedVoronoi;
    if (s == "barycentric")         return nxr::geometry::MassKind::Barycentric;
    if (s == "galerkin")            return nxr::geometry::MassKind::Galerkin;
    throw std::invalid_argument("the surface's mass is '" + s + "': use input-mixed-voronoi, barycentric or galerkin");
}

inline std::string stringField(const mxArray* s, const char* name) {
    const mxArray* f = surfaceField(s, name);
    if (!mxIsChar(f)) throw std::invalid_argument(std::string("the surface field '") + name + "' must be a string");
    char* c = mxArrayToString(f);
    std::string out(c ? c : "");
    mxFree(c);
    return out;
}

inline double scalarField(const mxArray* s, const char* name) {
    const mxArray* f = surfaceField(s, name);
    if ((!mxIsNumeric(f) && !mxIsLogical(f)) || mxGetNumberOfElements(f) != 1)
        throw std::invalid_argument(std::string("the surface field '") + name + "' must be a scalar");
    return mxGetScalar(f);
}

inline mxArray* surfaceToStruct(const nxr::geometry::SurfaceArrays& s) {
    namespace g = nxr::geometry;
    const g::IntrinsicTriangulation& t = s.triangulation;

    mxArray* opt = nullptr;
    {
        const char* f[] = {"intrinsic", "mollify", "flipEps", "mass", "surface"};
        opt = mxCreateStructMatrix(1, 1, 5, f);
        mxSetField(opt, 0, "intrinsic", mxCreateLogicalScalar(t.options.intrinsic));
        mxSetField(opt, 0, "mollify",   scalarToMx(t.options.mollify));
        mxSetField(opt, 0, "flipEps",   scalarToMx(t.options.flipEps));
        mxSetField(opt, 0, "mass",      mxCreateString(massKindName(t.options.mass).c_str()));
        mxSetField(opt, 0, "surface",   mxCreateString(t.options.surface.c_str()));
    }
    mxArray* rec = nullptr;
    {
        const g::IntrinsicRecord& r = t.record;
        const char* f[] = {"mesh", "mollify", "epsilon", "flipEps", "flips", "delaunay", "mass", "boundaryVertices", "geometryCentral", "fingerprint", "gauge", "gaugeId"};
        rec = mxCreateStructMatrix(1, 1, 12, f);
        mxSetField(rec, 0, "mesh",             mxCreateString(r.mesh.c_str()));
        mxSetField(rec, 0, "mollify",          scalarToMx(r.mollify));
        mxSetField(rec, 0, "epsilon",          scalarToMx(r.epsilon));
        mxSetField(rec, 0, "flipEps",          scalarToMx(r.flipEps));
        mxSetField(rec, 0, "flips",            scalarToMx(r.flips));
        mxSetField(rec, 0, "delaunay",         mxCreateLogicalScalar(r.delaunay));
        mxSetField(rec, 0, "mass",             mxCreateString(r.mass.c_str()));
        mxSetField(rec, 0, "boundaryVertices", scalarToMx(r.boundaryVertices));
        mxSetField(rec, 0, "geometryCentral",  mxCreateString(r.geometryCentral.c_str()));
        mxSetField(rec, 0, "fingerprint",      mxCreateString(r.fingerprint.c_str()));
        mxSetField(rec, 0, "gauge",            mxCreateString(r.gauge.c_str()));
        mxSetField(rec, 0, "gaugeId",          mxCreateString(r.gaugeId.c_str()));
    }
    const char* tf[] = {"options", "record", "mass", "inputEdgeLength", "halfedgeNext", "halfedgeVertex", "halfedgeFace", "vertexHalfedge", "faceHalfedge",
                        "boundaryLoops", "edgeLength", "signpost", "vertexAngleSum", "halfedgeVectorInVertex"};
    mxArray* tri = mxCreateStructMatrix(1, 1, 14, tf);
    mxSetField(tri, 0, "options",                opt);
    mxSetField(tri, 0, "record",                 rec);
    mxSetField(tri, 0, "mass",                   doubleVectorToMx(t.mass));
    mxSetField(tri, 0, "inputEdgeLength",        doubleVectorToMx(t.inputEdgeLength));
    mxSetField(tri, 0, "halfedgeNext",           int64VectorToMx(t.halfedgeNext));
    mxSetField(tri, 0, "halfedgeVertex",         int64VectorToMx(t.halfedgeVertex));
    mxSetField(tri, 0, "halfedgeFace",           int64VectorToMx(t.halfedgeFace));
    mxSetField(tri, 0, "vertexHalfedge",         int64VectorToMx(t.vertexHalfedge));
    mxSetField(tri, 0, "faceHalfedge",           int64VectorToMx(t.faceHalfedge));
    mxSetField(tri, 0, "boundaryLoops",          scalarToMx(static_cast<double>(t.boundaryLoops)));
    mxSetField(tri, 0, "edgeLength",             doubleVectorToMx(t.edgeLength));
    mxSetField(tri, 0, "signpost",               doubleVectorToMx(t.signpost));
    mxSetField(tri, 0, "vertexAngleSum",         doubleVectorToMx(t.vertexAngleSum));
    mxSetField(tri, 0, "halfedgeVectorInVertex", doubleVectorToMx(t.halfedgeVectorInVertex));

    const char* sf[] = {"positions", "faces", "triangulation"};
    mxArray* out = mxCreateStructMatrix(1, 1, 3, sf);
    Eigen::MatrixXd pos = s.positions;
    Eigen::MatrixXd fac = s.faces.cast<double>();
    fac.array() += 1.0;   // 0-based → 1-based at the MATLAB boundary
    mxSetField(out, 0, "positions",     eigenMatrixToMx(pos));
    mxSetField(out, 0, "faces",         eigenMatrixToMx(fac));
    mxSetField(out, 0, "triangulation", tri);
    return out;
}

inline nxr::geometry::SurfaceArrays structToSurface(const mxArray* s) {
    namespace g = nxr::geometry;
    g::SurfaceArrays out;
    int nV = 0, nF = 0;
    const std::vector<double> xyz = mxToVertexBuffer(surfaceField(s, "positions"), nV);   // row-major
    const std::vector<std::int32_t> tri = mxToFaceBuffer(surfaceField(s, "faces"), nF);   // 0-based
    out.positions = Eigen::Map<const g::RowMat3>(xyz.data(), nV, 3);
    out.faces     = Eigen::Map<const g::FaceMat>(tri.data(), nF, 3);

    const mxArray* tr = surfaceField(s, "triangulation");
    g::IntrinsicTriangulation& t = out.triangulation;
    const mxArray* opt = surfaceField(tr, "options");
    t.options.intrinsic = scalarField(opt, "intrinsic") != 0.0;
    t.options.mollify   = scalarField(opt, "mollify");
    t.options.flipEps   = scalarField(opt, "flipEps");
    t.options.mass      = parseMassKind(stringField(opt, "mass"));
    t.options.surface   = stringField(opt, "surface");
    const mxArray* rec = surfaceField(tr, "record");
    t.record.mesh             = stringField(rec, "mesh");
    t.record.mollify          = scalarField(rec, "mollify");
    t.record.epsilon          = scalarField(rec, "epsilon");
    t.record.flipEps          = scalarField(rec, "flipEps");
    t.record.flips            = static_cast<int>(scalarField(rec, "flips"));
    t.record.delaunay         = scalarField(rec, "delaunay") != 0.0;
    t.record.mass             = stringField(rec, "mass");
    t.record.boundaryVertices = static_cast<int>(scalarField(rec, "boundaryVertices"));
    t.record.geometryCentral  = stringField(rec, "geometryCentral");
    t.record.fingerprint      = stringField(rec, "fingerprint");
    t.record.gauge            = stringField(rec, "gauge");
    t.record.gaugeId          = stringField(rec, "gaugeId");
    t.mass                   = mxToDoubleVector(surfaceField(tr, "mass"), "mass");
    t.inputEdgeLength        = mxToDoubleVector(surfaceField(tr, "inputEdgeLength"), "inputEdgeLength");
    t.halfedgeNext           = mxToInt64Vector(surfaceField(tr, "halfedgeNext"), "halfedgeNext");
    t.halfedgeVertex         = mxToInt64Vector(surfaceField(tr, "halfedgeVertex"), "halfedgeVertex");
    t.halfedgeFace           = mxToInt64Vector(surfaceField(tr, "halfedgeFace"), "halfedgeFace");
    t.vertexHalfedge         = mxToInt64Vector(surfaceField(tr, "vertexHalfedge"), "vertexHalfedge");
    t.faceHalfedge           = mxToInt64Vector(surfaceField(tr, "faceHalfedge"), "faceHalfedge");
    t.boundaryLoops          = static_cast<int64_t>(scalarField(tr, "boundaryLoops"));
    t.edgeLength             = mxToDoubleVector(surfaceField(tr, "edgeLength"), "edgeLength");
    t.signpost               = mxToDoubleVector(surfaceField(tr, "signpost"), "signpost");
    t.vertexAngleSum         = mxToDoubleVector(surfaceField(tr, "vertexAngleSum"), "vertexAngleSum");
    t.halfedgeVectorInVertex = mxToDoubleVector(surfaceField(tr, "halfedgeVectorInVertex"), "halfedgeVectorInVertex");
    return out;
}

// MatrixXf [T, n] → double mxArray [T, n]. Both column-major; cast float→double.
inline mxArray* eigenMatrixXfToMx(const Eigen::MatrixXf& m) {
    mxArray* arr = mxCreateDoubleMatrix(m.rows(), m.cols(), mxREAL);
    double* dst = mxGetPr(arr);
    const float* src = m.data();
    std::size_t n = static_cast<std::size_t>(m.rows()) * m.cols();
    for (std::size_t i = 0; i < n; ++i) dst[i] = static_cast<double>(src[i]);
    return arr;
}

} // namespace nxr::geometry::mex
