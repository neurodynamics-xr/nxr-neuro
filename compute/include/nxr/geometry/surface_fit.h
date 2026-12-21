#pragma once
// nxr::geometry::surface_fit: A CORTEX'S WHITE AND PIAL SURFACES PLACED IN A VOLUME BY A GENERATIVE MODEL OF ITS INTENSITIES (the composite L-C07: the forward model of the
// surfaces' interiors on the volume's lattice and its shape derivative, alternated with the tissue levels and a smooth bias by least squares).
//
// THE MODEL. On the volume's lattice (cropped around the surfaces), the image of the interiors of closed surfaces is
//     I(x) = B(x) (c0 + c1 X_P(x) + c2 X_W(x)),   X_S = F^-1[ K(k) chi_S(k) ] / prod_a h_a,
// - chi_S(k) the Fourier transform of the interior of the surfaces S (P every pial, W every white): by the divergence theorem
//   chi_S(k) = sum_a (i k_a / |k|) |k|^-1 J_a(k) / (2 pi), chi_S(0) = the enclosed volume, J the transform of the surface measure n dA at a triangle rule's points
//   (nonuniform_fourier::spectrum, L-B10; the gains are lattice_spectrum::applyGain, L-F02);
// - K the acquisition gain: the lattice's own band (its truncated Fourier series), times a Gaussian point spread e^(-2 pi^2 sigma^2 |k|^2) (the shape `heat` at
//   lambda = (2 pi |k|)^2, t = sigma^2 / 2), times the voxel box prod_a sinc(k_a h_a) when asked;
// - c0 the level outside every pial, c1 the step into grey matter, c2 the step into white matter; B a bias, a sum of Legendre polynomials of degree at most `bias_degree`
//   in the crop's three axes (each mapped onto [-1, 1]), normalised so its constant coefficient is 1.
// The levels and the bias are fitted to the volume by weighted linear least squares (normal equations with a ridge, L-O03), alternated `alternations` times.
//
// THE STEP. For E = 1/2 sum_j w_j r_j^2 (r the model minus the volume, w the voxel weights times Huber's weights), the derivative of E with respect to a normal
// displacement of vertex v is c_t a_v (A^T R)(x_v), R = B w r, A^T R the band-limited function of spectrum K R^ read at the vertex (nonuniform_fourier::read: one read at
// every vertex of every surface fitted), a_v the vertex's area and c_t its surface's step (c1 for a pial, c2 for a white). The Gauss-Newton curvature of a plane moved
// along its normal is c_t^2 B^2 kappa0 a_v (kappa0 = sum_m K(m / L0, 0, 0)^2 / (N0 h0 prod_a h_a), the gain's self-overlap across a plane), so the step is
//     delta_v = -(A^T R)(x_v) / (c_t B(x_v)^2 kappa0)
// (the bias enters the derivative once, through R, and the curvature twice). It is clamped to +-2 `step_cap`, smoothed on the surface by (M + tau L)^-1 M (L the cotangent
// Laplacian with each corner's weight cot / 2 clamped to [0, `cotangent_cap`], M the lumped vertex areas; `smoothing_iterations` conjugate-gradient steps: the gain
// 1 / (1 + tau lambda) of L-E06 with no eigensolve), clamped to +-`step_cap`, scaled by the damping, and taken along the vertex normals (area-weighted). An umbrella
// relaxation follows: `tangential` times its tangential part and `bend` times its normal part. tau falls through `smoothing_times` over the iterations (coarse to fine on
// the surface's spectrum). An iteration whose energy rises above `rejection` times the last accepted one is undone and the damping halved.
// THE STOPPING RULE: a rejected or first iteration never stops; an accepted one whose energy differs from the last accepted by less than `energy_tolerance` times it ends the
// smoothing stage it is in (stage s of `smoothing_times` owns iterations [s I / n, (s + 1) I / n) for I = `iterations` and n the schedule's length): the next stage starts at once, and in
// the last stage the fit ends. `iterations` is the cap. 0: the stages run their whole share.
// After the steps, each white vertex is kept at least `minimum_thickness` inside its pial along the white's normal (the pair shares vertices): both move half the gap.
//
// THE CROP AND THE WEIGHTS. The lattice is cropped to the surfaces' bounds plus `crop_margin` (length unit), its counts rounded up to multiples of `crop_multiple`; a voxel
// of the crop outside the volume holds 0 with weight 0. The volume's values are divided by the `intensity_quantile` quantile of its positive values in the crop. The
// weights are the given ones (one a voxel of the volume) or 1; with `band_mask`, they are kept only in a band around the start surfaces (their indicators blurred by a
// Gaussian of `band_blur`, between `band_low` and `band_high`) away from the medial wall (start vertices whose white and pial are within `medial_thickness`, blurred by
// `medial_blur`, above `medial_level` of the peak).
//
// COORDINATES. The positions are in the length unit of the volume's voxel-to-length transform, whose three columns must be orthogonal (a rotation times the spacings,
// and a translation); the fit runs in the lattice's frame and returns positions in the same unit as given.
//
// COST AND MEMORY (an iteration): two type-1 transforms (every pial at once, every white at once: points = faces x quadrature, each support^3 multiply-adds, 3 components)
// and one type-2 read at every vertex fitted; about eight FFTs of the crop or its finer lattice; the least squares' Gram sums (about 60 products a voxel); the smoothing's
// conjugate gradients (vertices x iterations). Held at once: the finer lattice's working arrays (nonuniform_fourier::workingBytes, 3 components), the crop's values, weights,
// two images, the bias, the residual (8 bytes a voxel each) and three composed gains (16 bytes a bin each).
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace nxr::geometry::surface_fit {

using Counts = std::array<std::int64_t, 3>;

/** a volume: `counts` points along three axes, its values row-major (the last axis fastest), its voxel-to-length transform (row-major 4 x 4) */
struct Volume {
  Counts counts{};
  std::array<double, 16> voxel_to_length{};
  std::vector<double> values;
};

/** a hemisphere's white and pial surfaces of one topology: positions [n x 3] each, `faces` [f x 3] counter-clockwise seen from outside */
struct Pair {
  std::vector<double> white, pial;
  std::vector<std::int32_t> faces;
};

struct Options {
  // the forward model
  double oversampling = 1.5;   // the nonuniform transform's finer lattice (nonuniform_fourier::Plan)
  double width = 0.7;
  int support = 7;
  int quadrature = 3;          // the triangle rule of the surface measure: 1 (the centroid) or 3 (degree 2)
  double point_spread = 0.5;   // sigma of the Gaussian point spread, length unit; 0: none
  bool voxel_box = false;      // the voxel's box gain
  // the crop and the weights
  // the mask: which voxels the misfit counts and the intensity statistics are measured in (the weights). The given weights (one a voxel of the volume, above 0 inside) may be
  // grown, or replaced by the interior of the start pial surfaces:
  double weights_margin = 0;         // the given weights' region (above 0) grown by this distance (length unit; 0: as given): a voxel within it of the region gets weight 1
  bool mask_from_pial = false;       // the weights are the interior of the start pial surfaces (the voxels whose centre lies inside; each pial of `pairs` alone, by the parity of crossings
                                     // along a scanline, 2^3 sub-points a voxel, inside at half or more) grown by `pial_mask_margin`; the given weights are then not read
  double pial_mask_margin = 0;       // length unit, 0 or more
  bool statistics_in_weights = false;   // the intensity quantile is taken over the positive values of the voxels whose weight is above 0 (false: over every voxel of the crop)
  double crop_margin = 10;
  int crop_multiple = 8;
  double intensity_quantile = 0.98;
  bool band_mask = false;
  double band_blur = 2, band_low = 0.03, band_high = 0.97;
  double medial_thickness = 0.3, medial_blur = 3, medial_level = 1e-3;
  // levels and bias
  int bias_degree = 2;
  int alternations = 2;
  double ridge = 1e-9;
  double huber = 0.1;          // Huber's threshold on the residual (the volume's normalised unit); 0: least squares
  // the steps
  int iterations = 40;         // THE STEP CAP: the most iterations
  double energy_tolerance = 1e-4;   // THE STOPPING RULE: an iteration whose energy has changed from the last accepted one by less than this share of it ends its smoothing stage; the next
                               // stage (the next of `smoothing_times`) starts there, and the fit stops at the last stage's; 0: off, every stage runs its share of `iterations`
  std::vector<double> smoothing_times{16, 8, 4, 2, 1};   // tau, length unit squared, in turn over the iterations
  int smoothing_iterations = 30;
  double cotangent_cap = 10;
  double step_cap = 0.5;       // length unit
  double damping = 0.7;
  double rejection = 1.0005;
  double contrast_floor = 0.05;
  double tangential = 0.1, bend = 0;
  bool white_inside_pial = true;
  double minimum_thickness = 0;
  bool fit_white = true, fit_pial = true;
  int threads = 0;             // 0: the process's threads
};

struct Iteration {
  int index = 0;
  double energy = 0, smoothing_time = 0, damping = 0, seconds = 0;
  bool rejected = false;
  std::array<double, 3> levels{};
  double mean_step_white = 0, mean_step_pial = 0;   // mean |normal step| of the accepted iteration, length unit
};

struct Result {
  std::vector<Pair> pairs;            // the fitted surfaces (faces as given)
  std::array<double, 3> levels{};     // c0, c1, c2, in the volume's unit divided by the normalising quantile
  double normalisation = 1;           // the quantile the volume was divided by
  std::vector<double> bias;           // the Legendre coefficients, in the order (i, j, k) with i + j + k <= degree, i slowest
  Counts crop_counts{};
  std::array<std::int64_t, 3> crop_start{};   // the crop's first point in the volume's indices (can be negative)
  std::int64_t weighted_voxels = 0;   // voxels of the crop with a weight above 0
  double kappa = 0;
  bool converged = false;             // the fit stopped by `energy_tolerance` in its last stage, not by running out of `iterations`
  std::vector<Iteration> log;
};

/** the fit: `volume`, the start `pairs` (one a hemisphere), `weights` (empty, or one a voxel of the volume, at least 0). std::invalid_argument for a volume whose
 *  transform is not a rotation times spacings, sizes that disagree, a quadrature other than 1 or 3, or an empty schedule */
Result fit(const Volume& volume, const std::vector<Pair>& pairs, const std::vector<double>& weights, const Options& options);

/** the area-weighted unit vertex normals [n x 3] and the lumped vertex areas [n] (a third of each incident face's area) */
void normalsAndAreas(const std::vector<double>& positions, const std::vector<std::int32_t>& faces, std::vector<double>& normals, std::vector<double>& areas);

/** a surface offset along its area-weighted vertex normals by `offset` (length unit): the pial re-grown from a fitted white (L-M36, proposed) */
std::vector<double> offsetAlongNormals(const std::vector<double>& positions, const std::vector<std::int32_t>& faces, double offset);

}  // namespace nxr::geometry::surface_fit
