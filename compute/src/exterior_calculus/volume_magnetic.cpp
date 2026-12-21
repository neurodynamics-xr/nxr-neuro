// nxr::geometry::volume_conduction: the magnetic field of a current on a tetrahedral mesh (volume_magnetic.h).
#include "nxr/exterior_calculus/volume_magnetic.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace nxr::geometry::volume_conduction {

namespace lcd = lattice_conduction;

MagneticField::MagneticField(const std::vector<double>& positions, const std::vector<std::int32_t>& tetrahedra, const std::vector<double>& current, double permeability)
    : elements_(currentElements(positions, tetrahedra, current)), permeability_(permeability) {}

void MagneticField::addDipole(const Triple& position, const Triple& moment) {
  dipole_ = true;
  position_ = position;
  moment_ = moment;
}

void MagneticField::addUnboundedCurrents(const std::vector<double>& positions, const std::vector<std::int32_t>& tetrahedra, const std::vector<double>& conductivity, int quadrature) {
  if (!dipole_) throw std::invalid_argument("the unbounded dipole's currents need the primary dipole");
  const Locator locator(positions, tetrahedra);
  const Locator::Found found = locator.locate(position_);
  if (found.tetrahedron < 0 || found.least < -1e-9) throw std::invalid_argument("no tetrahedron holds the dipole's position");
  const CurrentElements unbounded = unboundedCurrentElements(positions, tetrahedra, conductivity, vertexStar(tetrahedra, static_cast<std::int64_t>(positions.size() / 3)), position_, moment_,
                                                            conductivity[static_cast<std::size_t>(found.tetrahedron)], quadrature);
  elements_.element.insert(elements_.element.end(), unbounded.element.begin(), unbounded.element.end());
  elements_.centre.insert(elements_.centre.end(), unbounded.centre.begin(), unbounded.centre.end());
}

void MagneticField::useDirect(double exactWithin) {
  grid_ = false;
  exactWithin_ = exactWithin;
}

void MagneticField::useGrid(double spacing, double padding, const std::vector<double>& also, double exactCells) {
  gridExactCells_ = exactCells;
  Triple lo{1e300, 1e300, 1e300}, hi{-1e300, -1e300, -1e300};
  const auto take = [&](const double* x, double scale) {
    for (int a = 0; a < 3; ++a) {
      lo[a] = std::min(lo[a], x[a] * scale);
      hi[a] = std::max(hi[a], x[a] * scale);
    }
  };
  for (std::size_t e = 0; e < elements_.centre.size() / 3; ++e) take(&elements_.centre[3 * e], 1e3);
  for (std::size_t q = 0; q < also.size() / 3; ++q) take(&also[3 * q], 1);
  if (dipole_) take(position_.data(), 1);
  if (!(hi[0] >= lo[0])) return;   // nothing to hold: no element and no point
  lattice_ = lcd::latticeAround(lo, hi, spacing, padding + spacing);   // one cell more, so the box's own points are read in the lattice
  flux_ = lcd::d1(lattice_, lcd::freeSpacePotential(lattice_, lcd::depositElements(lattice_, elements_.element, elements_.centre), permeability_));
  for (int a = 0; a < 3; ++a) {
    low_[a] = lattice_.origin[a] + lattice_.spacing[a];
    high_[a] = lattice_.origin[a] + static_cast<double>(lattice_.counts[a] - 2) * lattice_.spacing[a];
  }
  grid_ = true;
}

std::vector<double> MagneticField::at(const std::vector<double>& points, std::vector<std::uint8_t>* defined) const {
  std::vector<double> B;
  const std::size_t count = points.size() / 3;
  if (defined) defined->assign(count, 1);
  if (!grid_) {
    B = fieldOfElements(elements_, points, permeability_, exactWithin_);
  } else {
    std::vector<double> in;
    std::vector<std::size_t> in_at;
    for (std::size_t q = 0; q < count; ++q) {
      const double* x = &points[3 * q];
      const bool inside = x[0] >= low_[0] && x[0] <= high_[0] && x[1] >= low_[1] && x[1] <= high_[1] && x[2] >= low_[2] && x[2] <= high_[2];
      if (inside) {
        in.insert(in.end(), {x[0], x[1], x[2]});
        in_at.push_back(q);
      } else if (defined) {
        (*defined)[q] = 0;
      } else {
        throw std::invalid_argument("a point lies outside the lattice the field was summed on");
      }
    }
    B.assign(points.size(), 0.0);
    const std::vector<double> read = in.empty() ? std::vector<double>{} : lcd::readAtPoints(lattice_, flux_, lcd::Measure::Face, in);
    std::vector<double> near_exact, near_share;
    if (gridExactCells_ > 0 && !in.empty() && !elements_.size.empty()) {
      // the near field (particle-particle particle-mesh): the tetrahedra within gridExactCells_ spacings, in closed form, less what the grid made of them
      const double reach = gridExactCells_ * std::min({lattice_.spacing[0], lattice_.spacing[1], lattice_.spacing[2]}) * 1e-3;
      const NearLists near = nearTetrahedra(elements_, in, reach);
      near_exact = fieldOfListedTetrahedra(elements_, in, near, permeability_);
      near_share = lcd::latticeShareOfElements(lattice_, elements_.element, elements_.centre, in, near.start, near.items, permeability_);
    }
    for (std::size_t k = 0; k < in_at.size(); ++k)
      for (int c = 0; c < 3; ++c) {
        const std::size_t i = 3 * k + static_cast<std::size_t>(c);
        B[3 * in_at[k] + static_cast<std::size_t>(c)] = read[i] + (near_exact.empty() ? 0.0 : near_exact[i] - near_share[i]);
      }
  }
  if (dipole_) {   // the primary dipole: a current element Q at its position (L-M30's free-space field)
    const double scale = permeability_ / (4 * 3.14159265358979323846);
    for (std::size_t q = 0; q < count; ++q) {
      if (defined && !(*defined)[q]) continue;
      const double d[3] = {(points[3 * q] - position_[0]) * 1e-3, (points[3 * q + 1] - position_[1]) * 1e-3, (points[3 * q + 2] - position_[2]) * 1e-3};
      const double n2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2], inv3 = scale / (n2 * std::sqrt(n2));
      B[3 * q] += (moment_[1] * d[2] - moment_[2] * d[1]) * inv3;
      B[3 * q + 1] += (moment_[2] * d[0] - moment_[0] * d[2]) * inv3;
      B[3 * q + 2] += (moment_[0] * d[1] - moment_[1] * d[0]) * inv3;
    }
  }
  return B;
}

std::vector<double> componentAlongDirections(const std::vector<double>& vectors, const std::vector<double>& directions) {
  if (vectors.size() != directions.size() || vectors.size() % 3 != 0) throw std::invalid_argument("componentAlongDirections: vectors and directions are [P x 3] each");
  std::vector<double> along(vectors.size() / 3);
  for (std::size_t q = 0; q < along.size(); ++q) {
    const double* d = &directions[3 * q];
    const double length = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    if (!(length > 0)) throw std::invalid_argument("componentAlongDirections: a direction of length 0 at point " + std::to_string(q));
    along[q] = (vectors[3 * q] * d[0] + vectors[3 * q + 1] * d[1] + vectors[3 * q + 2] * d[2]) / length;
  }
  return along;
}

}  // namespace nxr::geometry::volume_conduction
