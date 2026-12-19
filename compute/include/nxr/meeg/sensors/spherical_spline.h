// nxr::meeg — the SPHERICAL SPLINE of Perrin, Pernier, Bertrand and Echallier (1989): the values at sensor points carried to any other points of the same
// sphere, so a topography is a continuous map and not a disc a sensor. It is one LINEAR operator [targets x sensors] (L-M23, topography interpolation).
//
// The interpolant is a sum of the spline's kernel g at the sensors plus a constant, g(x) = sum_{n=1..N} (2n + 1) / (n^m (n + 1)^m 4 pi) P_n(x), x the cosine
// of the angle between two points, P_n the Legendre polynomials: a spectrum on the sphere (the kernel's Legendre coefficients are its gains, the order m its
// stiffness). Points are taken to the unit sphere about a centre (the sphere fitted to the sensors, or one given). The coefficients c and the constant c0 solve
//   [ G + alpha I   1 ] [ c  ]   [ values ]
//   [ 1^T           0 ] [ c0 ] = [ 0      ]
// (G the kernel between the sensors, alpha the regularisation), and the value at a target is g(target, sensors) c + c0, so the operator is
//   [ G_targets  1 ] [ G + alpha I  1 ; 1^T  0 ]^-1 restricted to its first S columns.
// MNE-Python's `_make_interpolation_matrix` (stiffness 4, 50 Legendre terms, alpha 1e-5) is the reference and the golden. Cost: the kernel is S x S and T x S
// Legendre series by the three-term recurrence (N steps a pair), one LU of the (S + 1) square system and T right-hand sides.
// PURE: arrays in, arrays out.
#pragma once
#include <array>
#include <optional>
#include <vector>

namespace nxr::meeg {

struct SphericalSplineOptions {
  double stiffness = 4;        // m of the kernel's gains 1 / (n (n + 1))^m: the order of the spline (MNE-Python: 4); above 0
  int legendreTerms = 50;      // N, the terms of the kernel's Legendre series (MNE-Python: 50); at least 1
  double regularization = 1e-5;   // alpha, added to the sensors' kernel diagonal (MNE-Python: 1e-5); not below 0
  std::optional<std::array<double, 3>> centre;   // the sphere's centre in the points' frame; none: the centre of the sphere fitted to the sensors (geometric cost)
};

/** The interpolation operator, [targets x sensors] row-major, from `sensors` [S x 3] and `targets` [T x 3] (row-major, one frame and unit): row t carries the
 *  sensors' values to target t. Rows sum to 1 (a constant stays constant). Refuses (std::invalid_argument) fewer than 4 sensors, a point at the centre, a
 *  non-finite number, and options outside the ranges above. */
std::vector<double> sphericalSplineMatrix(const std::vector<double>& sensors, const std::vector<double>& targets, const SphericalSplineOptions& options = {});

}  // namespace nxr::meeg
