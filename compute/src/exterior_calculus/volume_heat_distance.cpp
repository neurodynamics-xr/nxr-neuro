// The heat method's complex of a placed volume complex (nxr/exterior_calculus/volume_heat_distance.h; L-ME13 on L-M43, L-M44).
#include "nxr/exterior_calculus/volume_heat_distance.h"

#include <stdexcept>
#include <vector>

namespace nxr::geometry::heat_distance {

namespace {
using Triplets = std::vector<Eigen::Triplet<double>>;
Sparse diagonal(const Eigen::VectorXd& values) {
  Sparse m(values.size(), values.size());
  m.reserve(Eigen::VectorXi::Constant(values.size(), 1));
  for (Eigen::Index i = 0; i < values.size(); ++i) m.insert(i, i) = values[i];
  m.makeCompressed();
  return m;
}
}  // namespace

HeatComplex fromVolume(const volume::VolumeComplex& complex, Metric metric) {
  const int rank = complex.rank();
  if (rank != 2 && rank != 3) throw std::invalid_argument("heat distance: a volume complex of rank 2 or 3");
  const std::int64_t n0 = complex.count(0), top = complex.count(rank);
  CellGradient gradient = topCellGradient(complex.positions, complex.pointer.at(static_cast<std::size_t>(rank)), complex.vertices.at(static_cast<std::size_t>(rank)));
  // the metric
  const Sparse& d0 = complex.complex.d.at(0);
  Sparse star0, star1;
  if (metric == Metric::circumcentric || rank == 2) {
    const std::vector<Eigen::VectorXd> stars = volume::diagonalStars(complex, volume::Dual::circumcentric);
    if (stars[0].minCoeff() <= 0)
      throw std::invalid_argument("heat distance: the circumcentric star of 0-forms is not positive on this complex (a dual outside its cells): use whitney");
    star0 = diagonal(stars[0]);
    star1 = diagonal(stars[1]);   // on triangles d0^T star1 d0 is the cotangent (Whitney) stiffness either way
    if (metric == Metric::whitney) {   // rank 2: the Galerkin mass of the P1 (Whitney 0-form) elements, (area / 12) [2 1 1; 1 2 1; 1 1 2]
      Triplets t;
      for (std::int64_t c = 0; c < top; ++c) {
        const std::vector<std::int32_t> v = complex.cell(2, c);
        const double a = gradient.weights[static_cast<Eigen::Index>(c)] / 12;
        for (int i = 0; i < 3; ++i)
          for (int j = 0; j < 3; ++j) t.emplace_back(v[static_cast<std::size_t>(i)], v[static_cast<std::size_t>(j)], i == j ? 2 * a : a);
      }
      star0.resize(n0, n0);
      star0.setFromTriplets(t.begin(), t.end());
    }
  } else {
    star0 = volume::whitneyMass(complex, 0);
    star1 = volume::whitneyMass(complex, 1);
  }
  // the boundary's 0-cells
  std::vector<std::int32_t> boundary;
  if (rank == 3) {
    const volume::BoundaryFaces b = volume::boundaryFaces(complex);
    boundary.assign(b.vertices.begin(), b.vertices.end());
  } else {
    const Sparse d1t = Sparse(complex.complex.d.at(1).transpose());   // [n1 x n2]: row e the faces of edge e
    std::vector<int> faces(static_cast<std::size_t>(complex.count(1)), 0);
    for (int k = 0; k < d1t.outerSize(); ++k)
      for (Sparse::InnerIterator it(d1t, k); it; ++it) ++faces[static_cast<std::size_t>(it.row())];
    const std::vector<std::int32_t>& ev = complex.vertices.at(1);
    for (std::size_t e = 0; e < faces.size(); ++e)
      if (faces[e] == 1) {
        boundary.push_back(ev[2 * e]);
        boundary.push_back(ev[2 * e + 1]);
      }
  }
  const Eigen::VectorXd lengths = volume::cellMeasures(complex, 1);
  return assemble(d0, star0, star1, std::move(gradient), lengths.mean(), std::move(boundary));
}

}  // namespace nxr::geometry::heat_distance
