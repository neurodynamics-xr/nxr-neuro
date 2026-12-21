// nxr_neuro._core, the pure functions: Welch's PSD and cross-spectrum, PCA, the Laplace-Beltrami eigensolve. Each is one call into nxr_compute
// on arrays; the maths is the library's. Strings name the library's enums (the option names are the library's, as on the command line).
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <limits>
#include <optional>
#include <stdexcept>
#include <string>

#include "arrays.h"
#include "nxr/signal/fourier.h"
#include "nxr/geometry/transport.h"
#include "nxr/geometry/parametrization.h"
#include "nxr/exterior_calculus/surface_calculus.h"
#include "nxr/geometry/intrinsic_surface.h"
#include "nxr/geometry/surface_arrays.h"
#include "nxr/geometry/mesh.h"
#include "nxr/geometry/curvature.h"
#include "nxr/geometry/frames.h"
#include "nxr/geometry/geodesics.h"
#include "nxr/geometry/direction_fields.h"
#include "nxr/exterior_calculus/trivial_connection.h"
#include "nxr/exterior_calculus/factorization.h"
#include "nxr/exterior_calculus/dec.h"
#include "nxr/spectral_geometry/dirac.h"
#include "nxr/exterior_calculus/laplacians.h"
#include "nxr/spectral_geometry/eigen.h"
#include "nxr/exterior_calculus/hodge_split.h"
#include "nxr/exterior_calculus/assembled.h"
#include "nxr/spectral_geometry/fields.h"
#include "nxr/linear_algebra/pca.h"
#include "nxr/signal/spectral.h"

namespace nxrpy {

namespace {

[[noreturn]] void bad_name(const char* what, const std::string& got, const char* allowed) {
  throw std::invalid_argument(std::string(what) + " '" + got + "' is not one of " + allowed);
}

nxr::spectral::welch::Window parse_window(const std::string& s) {
  using nxr::spectral::welch::Window;
  if (s == "hann") return Window::Hann;
  if (s == "hamming") return Window::Hamming;
  if (s == "blackman") return Window::Blackman;
  if (s == "rectangular") return Window::Rectangular;
  bad_name("window", s, "hann, hamming, blackman, rectangular");
}
nxr::spectral::welch::Detrend parse_detrend(const std::string& s) {
  using nxr::spectral::welch::Detrend;
  if (s == "none") return Detrend::None;
  if (s == "constant") return Detrend::Constant;
  if (s == "linear") return Detrend::Linear;
  bad_name("detrend", s, "none, constant, linear");
}
nxr::spectral::welch::Scaling parse_scaling(const std::string& s) {
  using nxr::spectral::welch::Scaling;
  if (s == "density") return Scaling::Density;
  if (s == "spectrum") return Scaling::Spectrum;
  if (s == "chain") return Scaling::Chain;
  bad_name("scaling", s, "density, spectrum, chain");
}

nxr::spectral::welch::WelchOptions welch_options(double sfreq, size_t segment_samples, double overlap, const std::string& window, bool periodic,
                                       const std::string& detrend, const std::string& scaling) {
  nxr::spectral::welch::WelchOptions o;
  o.sfreq = sfreq;
  o.segmentSamples = segment_samples;
  o.overlap = overlap;
  o.window = parse_window(window);
  o.periodic = periodic;
  o.detrend = parse_detrend(detrend);
  o.scaling = parse_scaling(scaling);
  return o;
}

void check_good(const std::optional<Array1<bool>>& good, size_t samples) {
  if (good && good->shape(0) != samples) throw std::invalid_argument("good must hold one value per sample");
}
std::vector<std::uint8_t> good_vector(const Array1<bool>& g) {
  const bool* p = g.data();
  return std::vector<std::uint8_t>(p, p + g.shape(0));
}

// ---- Welch ----

template <class T>
nb::tuple welch_psd(const Array2<T>& x, double sfreq, size_t segment_samples, double overlap, const std::string& window, bool periodic,
                    const std::string& detrend, const std::string& scaling, const std::optional<Array1<bool>>& good) {
  check_good(good, x.shape(1));
  const auto opt = welch_options(sfreq, segment_samples, overlap, window, periodic, detrend, scaling);
  Eigen::MatrixXd X = to_matrix<T>(x);
  nxr::spectral::welch::WelchResult r;
  {
    nb::gil_scoped_release release;
    const std::vector<std::uint8_t> mask = good ? good_vector(*good) : std::vector<std::uint8_t>();
    r = nxr::spectral::welch::psd(X, opt, good ? &mask : nullptr);
  }
  return nb::make_tuple(hand_over(std::move(r.frequencies)), give<T>(std::move(r.psd)), r.segments, r.segmentsSkipped);
}

template <class T>
nb::tuple welch_cross_spectrum(const Array2<T>& x, double sfreq, size_t segment_samples, double overlap, const std::string& window, bool periodic,
                               const std::string& detrend, const std::string& scaling, const std::vector<std::pair<size_t, size_t>>& bins,
                               bool mean, bool quadrature, const std::optional<Array1<bool>>& good) {
  check_good(good, x.shape(1));
  const auto opt = welch_options(sfreq, segment_samples, overlap, window, periodic, detrend, scaling);
  std::vector<nxr::spectral::welch::BinGroup> groups;
  for (const auto& b : bins) groups.push_back({b.first, b.second, mean});
  Eigen::MatrixXd X = to_matrix<T>(x);
  nxr::spectral::welch::CrossWelchResult r;
  {
    nb::gil_scoped_release release;
    const std::vector<std::uint8_t> mask = good ? good_vector(*good) : std::vector<std::uint8_t>();
    r = nxr::spectral::welch::xpsd(X, opt, groups, quadrature, good ? &mask : nullptr);
  }
  const size_t c = static_cast<size_t>(X.rows());
  nb::object imag = quadrature ? give_stack<T>(r.Sq, c, c) : nb::none();
  return nb::make_tuple(hand_over(std::move(r.frequencies)), give_stack<T>(r.S, c, c), imag, r.segments, r.segmentsSkipped);
}

// ---- PCA ----

template <class T>
nb::tuple pca_fit(const Array2<T>& x, const std::string& scale) {
  nxr::statistics::PcaOptions o;
  if (scale == "none") o.scale = nxr::statistics::Scale::None;
  else if (scale == "unit_variance") o.scale = nxr::statistics::Scale::UnitVariance;
  else bad_name("scale", scale, "none, unit_variance");
  Eigen::MatrixXd X = to_matrix<T>(x);
  nxr::statistics::PcaResult r;
  {
    nb::gil_scoped_release release;
    r = nxr::statistics::pca(X, o);
  }
  return nb::make_tuple(give<T>(std::move(r.components)), give<T>(std::move(r.singularValues)), give<T>(std::move(r.explainedVariance)),
                        give<T>(std::move(r.explainedVarianceRatio)), give<T>(std::move(r.scores)), give<T>(std::move(r.mean)),
                        give<T>(std::move(r.scale)), r.rank);
}

template <class T>
nb::object pca_reconstruct(const Array2<T>& scores, const Array2<T>& components, const Array1<T>& mean, const Array1<T>& scale, int k) {
  if (k < 0 || static_cast<size_t>(k) > components.shape(0) || static_cast<size_t>(k) > scores.shape(1))
    throw std::invalid_argument("k is from 0 to the number of components held");
  if (components.shape(1) != mean.shape(0) || mean.shape(0) != scale.shape(0)) throw std::invalid_argument("mean and scale hold one value per feature");
  if (scores.shape(1) != components.shape(0)) throw std::invalid_argument("scores and components hold the same number of components");
  Eigen::MatrixXd S = to_matrix<T>(scores), C = to_matrix<T>(components);
  Eigen::VectorXd mu = to_vector<T>(mean), sc = to_vector<T>(scale);
  Eigen::MatrixXd out;
  {
    nb::gil_scoped_release release;
    out = nxr::statistics::reconstruct(S, C, mu, sc, k);
  }
  return give<T>(std::move(out));
}

// ---- eigenmodes of the Laplace-Beltrami operator on a triangle mesh ----

nb::tuple manifold_eigenmodes(const Array2<double>& vertices, const Array2<int32_t>& faces, int k, const std::optional<double>& sigma, bool normalize,
                              bool remove_dc, bool intrinsic_delaunay) {
  if (vertices.shape(1) != 3 || faces.shape(1) != 3) throw std::invalid_argument("vertices and faces are [n, 3]");
  const size_t nV = vertices.shape(0), nF = faces.shape(0);
  const int32_t* f = faces.data();
  for (size_t i = 0; i < nF * 3; ++i)
    if (f[i] < 0 || static_cast<size_t>(f[i]) >= nV) throw std::invalid_argument("a face names a vertex outside the mesh (indices are 0-based)");
  nxr::geometry::EigenResult r;
  {
    nb::gil_scoped_release release;
    const nxr::geometry::SurfaceArrays surface =
        nxr::geometry::surfaceArrays(vertices.data(), static_cast<int>(nV), f, static_cast<int>(nF), nxr::geometry::intrinsicOptions(intrinsic_delaunay));
    auto ops = nxr::geometry::assembleManifoldOperators(surface);
    r = nxr::geometry::eigensolve(ops.cotanLaplacian, ops.mass, k, sigma ? *sigma : nxr::geometry::kShiftLadder, normalize, remove_dc);
  }
  return nb::make_tuple(hand_over(std::move(r.eigenvalues)), hand_over(std::move(r.eigenvectors)), r.nConverged);
}

template <class F1, class F2, class... Extra>
void def_both(nb::module_& m, const char* name, F1 f64, F2 f32, Extra&&... extra) {
  m.def(name, f64, extra...);   // float64 first: integers and other types convert to it
  m.def(name, f32, extra...);
}

}  // namespace

// THE BAND SIGNAL OF A STORED CHUNK FFT (nxr::spectral::bandSignal): the stored bins [bins x rows] as their real and imaginary parts, the gain [bins]; the band's samples
// [rows x samples] back as real and imaginary parts
nb::tuple band_signal(const Array2<double>& re, const Array2<double>& im, std::int64_t first_bin, const Array1<double>& gain, std::int64_t transform, std::int64_t overlap,
                      std::int64_t samples, bool analytic) {
  const Eigen::MatrixXd R = to_matrix<double>(re), I = to_matrix<double>(im);
  if (R.rows() != I.rows() || R.cols() != I.cols()) throw std::invalid_argument("band_signal: the real and imaginary parts differ in shape");
  Eigen::MatrixXcd X(R.rows(), R.cols());
  X.real() = R; X.imag() = I;
  const Eigen::VectorXd g = Eigen::Map<const Eigen::VectorXd>(gain.data(), static_cast<Eigen::Index>(gain.shape(0)));
  Eigen::MatrixXcd z;
  {
    nb::gil_scoped_release release;
    z = nxr::spectral::bandSignal(X, first_bin, g, transform, overlap, samples, analytic);
  }
  return nb::make_tuple(give<double>(Eigen::MatrixXd(z.real())), give<double>(Eigen::MatrixXd(z.imag())));
}

void bind_compute(nb::module_& m) {
  using nb::arg;
  def_both(m, "spectral_psd", &welch_psd<double>, &welch_psd<float>, arg("x"), arg("sfreq"), arg("segment_samples"), arg("overlap"), arg("window"),
           arg("periodic"), arg("detrend"), arg("scaling"), arg("good").none());
  def_both(m, "spectral_xpsd", &welch_cross_spectrum<double>, &welch_cross_spectrum<float>, arg("x"), arg("sfreq"), arg("segment_samples"),
           arg("overlap"), arg("window"), arg("periodic"), arg("detrend"), arg("scaling"), arg("bins"), arg("mean"), arg("quadrature"), arg("good").none());
  m.def("spectral_bandSignal", &band_signal, arg("re"), arg("im"), arg("first_bin"), arg("gain"), arg("transform"), arg("overlap"), arg("samples"), arg("analytic"));
  def_both(m, "statistics_pca", &pca_fit<double>, &pca_fit<float>, arg("x"), arg("scale"));
  def_both(m, "statistics_reconstruct", &pca_reconstruct<double>, &pca_reconstruct<float>, arg("scores"), arg("components"), arg("mean"), arg("scale"), arg("k"));
  m.def("geometry_eigensolve", &manifold_eigenmodes, arg("vertices"), arg("faces"), arg("k"), arg("sigma").none(), arg("normalize"), arg("remove_dc"),
        arg("intrinsic_delaunay"));
}

}  // namespace nxrpy
