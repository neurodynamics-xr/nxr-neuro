// nxr::geometry — the exterior calculus toolbox's implementations run as steps (nxr/exterior_calculus/operation_implementations.h): the toolbox's own assembly
// (surface_arrays.h, dec.h) between the arrays its signature declares.
#include "nxr/exterior_calculus/operation_implementations.h"

#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Sparse>

#include "nxr/core/operation.h"
#include "nxr/exterior_calculus/dec.h"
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

}  // namespace

void bindExteriorCalculusImplementations() {
  static std::once_flag once;
  std::call_once(once, [] {
    auto callable = std::make_shared<ops::ArrayCallable>();
    callable->call = assembleDEC;
    ops::bindOperationCallable("L-M06", "C++", "assembleDECOperators", std::move(callable));
  });
}

}  // namespace nxr::geometry
