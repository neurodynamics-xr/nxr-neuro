// nxr::operators — APPLYING A MATRIX WHOSE OUTPUT ROWS COME IN GROUPS, and each group's norm (an imaging kernel's three rows a source is the
// common case). Pure: arrays in, arrays out; Eigen only. Moved from the MEG and EEG library: nothing here is specific to it.
//
//   J = K X       K [(o N) x M], o = 1 (fixed orientation) or 3 (free: rows x, y, z interleaved per source, as `unconstrainedKernel`), X [M x T] real, or complex
//                 coefficients (FFT bins, wt coefficients) of the same channels.
//   Orientation   what a free kernel's three rows become: Components (kept, 3N rows) or Norm (Brainstorm's "norm": sqrt(Jx^2 + Jy^2 + Jz^2) per source; for complex
//                 coefficients the amplitude sqrt(|Jx|^2 + |Jy|^2 + |Jz|^2)). A fixed kernel (o = 1): Components is K X, Norm is |K X|.
//
// SOURCE POWER FROM THE SENSOR CROSS-SPECTRUM is the psd of a linear map (nxr::spectral::welch::psd(K, S, rowsPerOutput), compute: diag(K Re(S) K^T) is exactly Welch run on K x).
//
// BANDS. A band's value is the MEAN of the spectrum's bins from lo to hi inclusive. The default band set is the preset `nxr::grid::band_preset("brainstorm")` (data, not a function here);
// the relative power is the derived measure `relative_power` (power_sum / total_power, nxr::selection::Registry), not a function here.
#pragma once
#include <Eigen/Dense>
#include <string>
#include <vector>

namespace nxr::operators {

enum class Orientation { Components, Norm };


/** J = K X. Orientation::Components: [(oN) x T]; Norm: [N x T] with the norm over each source's `orientations` rows. */
Eigen::MatrixXd applyKernel(const Eigen::MatrixXd& K, const Eigen::MatrixXd& X, int orientations = 3, Orientation orientation = Orientation::Components);
/** J = K X for complex coefficients [M x T]: [(oN) x T] complex. */
Eigen::MatrixXcd applyKernel(const Eigen::MatrixXd& K, const Eigen::MatrixXcd& X);
/** sqrt(sum over the source's rows of |J|^2): [N x T] from [(oN) x T]. */
Eigen::MatrixXd amplitude(const Eigen::MatrixXcd& J, int orientations = 3);
/** applyKernel then amplitude, in one go: [N x T] (Orientation::Norm) or |J| of every row (Components). */
Eigen::MatrixXd applyKernelAmplitude(const Eigen::MatrixXd& K, const Eigen::MatrixXcd& X, int orientations = 3, Orientation orientation = Orientation::Norm);

}  // namespace nxr::operators
