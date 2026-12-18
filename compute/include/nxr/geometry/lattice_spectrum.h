#pragma once
// nxr::geometry::lattice_spectrum: the Fourier transform of a field on a regular lattice (an image, a volume): L-B01 (the recording's spectrum) on a lattice's three axes.
//
// A lattice's values are row-major, the last axis fastest (as nxr::geometry::lattice). The spectrum of a real field is its HALF spectrum (numpy rfftn): [n0, n1, n2/2 + 1]
// complex bins, the last axis fastest; axes 0 and 1 hold their signed frequencies in FFT order (0, 1, ..., -2, -1), axis 2 its non-negative ones. A bin's frequency along an
// axis is its index (signed) over the axis' count times its spacing, in cycles per length unit. The FREQUENCY RADIUS |k| of a bin is the coordinate every gain on a lattice
// is a function of (a bank's shape, the Riesz gain i k_a / |k|).
//
//   forward(values, counts)                 values [n0 n1 n2] real -> the half spectrum, unscaled (numpy rfftn)
//   embed(spectrum, counts, read)           the half spectrum placed in that of a FINER lattice of `read` points (each axis at least its count) by zero padding, scaled so a read
//                                           of it by `inverse` has the field's own amplitudes: a read of the same field at the finer lattice's points (band-limited
//                                           interpolation). A source axis' Nyquist bin is shared between the two frequencies it stands for.
//   inverse(spectrum, counts)               the half spectrum of a lattice of `counts` -> real values (numpy irfftn)
//   frequencyRadius(counts, spacing)        |k| of every bin of the half spectrum, cycles per length unit
//   frequencyAxes(counts, spacing, axis)    the signed frequency of each index along one axis
#include <array>
#include <complex>
#include <cstdint>
#include <vector>

namespace nxr::geometry::lattice_spectrum {

using Counts = std::array<std::int64_t, 3>;
using Spacing = std::array<double, 3>;
using cd = std::complex<double>;

/** the bins of the half spectrum of a lattice of `counts`: n0 n1 (n2 / 2 + 1) */
std::int64_t bins(const Counts& counts);
/** the voxels of a lattice of `counts` */
std::int64_t voxels(const Counts& counts);

std::vector<cd> forward(const std::vector<double>& values, const Counts& counts);
std::vector<double> inverse(const std::vector<cd>& spectrum, const Counts& counts);
std::vector<cd> embed(const std::vector<cd>& spectrum, const Counts& counts, const Counts& read);

std::vector<double> frequencyAxes(const Counts& counts, const Spacing& spacing, int axis);
std::vector<double> frequencyRadius(const Counts& counts, const Spacing& spacing);

}  // namespace nxr::geometry::lattice_spectrum
