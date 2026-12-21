#pragma once
// nxr::geometry — THE SPACE-TIME VIEWS AS ARRAY FUNCTIONS (L-DR01 geodesic path with L-M14 read at its points, L-M21 log map). PURE MATHS on arrays:
// nothing is read from a stored object. A caller that holds a field on a product of a surface and a line hands these the surface's arrays and the field's values.
#include <complex>
#include <cstdint>
#include <string>
#include <vector>

namespace nxr::geometry {

/** a field on the product of a surface M and a line T restricted to a geodesic path of M, and the speed of the pattern along it */
struct PathRestriction {
  std::vector<double> positions;    // [N x 3] the path's points at equal steps of arc length
  std::vector<double> arclength;    // [N]
  std::vector<double> shown;        // [N x T], the path points fastest: the field read at the points (the part asked for)
  double speed = 0;                 // v = -sum(f_t f_s) / sum(f_s^2) over the cells: the least-squares solution of f_t + v f_s = 0 (exact for a wave f(s - v t) of any shape);
                                    // for the phase, the wrapped phase differences weighted by the amplitude squared. Positive: towards increasing arclength.
};
/** THE PATH between vertices `from` and `to` of the surface (positions [n x 3], faces [m x 3]), placed at equal steps `spacing` of arc length (above 0, the positions'
 *  unit); `values` the field [n x T] (the surface fastest; complex, or real when `complexValues` is false, then only the real parts are read), read at the points by their
 *  barycentric weights and linearly between two; `part` of a complex field: real, imag, abs or phase, of a real field: values. `timeSpacing` the line's step.
 *  std::invalid_argument with the reason (a path of fewer than two points, shorter than `spacing`, a field that does not vary along it, an unknown part). */
PathRestriction restrictToGeodesicPath(const double* positions, int vertexCount, const std::int32_t* faces, int faceCount, std::int64_t from, std::int64_t to, double spacing,
                                       const std::complex<double>* values, bool complexValues, std::int64_t timeCount, double timeSpacing, const std::string& part);

/** THE LOCAL CHART (L-M21) about vertex `centre`: each vertex's geodesic polar coordinates (r, theta) by the vector heat method, written as (r cos theta, r sin theta)
 *  [n x 2], theta 0 along the centre's reference edge; NaN off the centre's connected piece. `intrinsic`: the mollified Delaunay mesh, or the embedded one. */
std::vector<double> logMapChart(const double* positions, int vertexCount, const std::int32_t* faces, int faceCount, std::int64_t centre, bool intrinsic);

}  // namespace nxr::geometry
