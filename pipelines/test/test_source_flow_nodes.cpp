// The source-flow nodes (pipelines/src/source_flow_steps.cpp) through the graph's dispatch point, on synthetic data only (never a real dataset):
//   a "cortex" of two spheres stored as one surface (each sphere a hemisphere, a component with its vertex range), each with its Hodge-Dirac modes solved here;
//   a sensor sheet of 42 channels with a complete, mass-orthonormal set of field coordinates (and a truncated one);
//   a free-orientation kernel whose x current on the left hemisphere is cos(2 z) from channel 0 and sin(2 z) from channel 1 (small random rows elsewhere);
//   a recording whose channels 0 and 1 carry cos(w t) and sin(w t), so the left hemisphere's current is cos(w t - 2 z): a wave TRAVELLING towards +z.
// Checked: spectral.mode_analysis selects each hemisphere's rows of the cortex kernel (and a glued-style package's bridge rows are zero); spectral.source_mode_operator option B is
// the mode operator itself and option A equals option B when the sensor basis is complete (nothing left out; the cortical flow identical), with a truncated basis what option A
// leaves out is stated; spectral.cortical_flow: the travelling source maps to an exact (travelling) flow with a small remainder, the band pairs add back to the whole field and the
// complement band holds the kernel's content outside the kept modes; spectral.cortical_time_cells (on a stored time grid, measurements over grid x atoms [x bands]) + statistics.sign_flip_consistency: the travelling wave is consistent over the cells.
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <complex>
#include <cstdio>
#include <random>

#include "check.h"
#include "portable_normal.h"
#include "mesh_helpers.h"
#include "nxr/geometry/surface_arrays.h"
#include "nxr/expression/dispatch.h"
#include "nxr/expression/node.h"
#include "nxr/spectral_geometry/dirac.h"
#include "nxr/spectral_geometry/eigen.h"
#include "nxr/pipelines/sensor_flow_steps.h"
#include "nxr/pipelines/source_flow_steps.h"
#include "nxr/pipelines/spectral_steps.h"
#include "nxr/signal/fourier.h"
#include "nxr/spectral_geometry/intrinsic_forms.h"
#include "nxr/signal/spectral_flow.h"

namespace ng = nxr::expression;
using ng::Json;
using RowMajor = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

namespace {
template <class F> bool refused(F f) { try { f(); } catch (const std::exception&) { return true; } return false; }
ng::Arrays run_array(const char* name, const ng::Arrays& c, const Json& p) {
  const ng::NodeSpec& node = ng::registry().at(name);
  ng::Shared shared;
  const ng::Types types;
  const ng::Arrays none;
  ng::NodeCall prep = ng::NodeCall::prepare(types, c, p, shared);
  ng::dispatch(node, prep);
  ng::NodeCall go = ng::NodeCall::run(prep.made, c);   // as the executor does: run is handed the arrays prepare was
  ng::dispatch(node, go);
  return go.made_arrays;
}
Eigen::MatrixXd matrix_of(const ng::Array& a) { const std::vector<double> v = a.values(); return Eigen::Map<const RowMajor>(v.data(), a.rows, a.cols); }
double relative(const std::vector<float>& a, const std::vector<float>& b) {
  double d = 0, s = 0;
  for (std::size_t i = 0; i < a.size(); ++i) { d = std::max(d, static_cast<double>(std::abs(a[i] - b[i]))); s = std::max(s, static_cast<double>(std::abs(b[i]))); }
  return a.size() == b.size() ? d / std::max(s, 1e-300) : 1e9;
}
// a sphere's Hodge-Dirac package as the runner hands it over
struct Sphere { std::vector<double> positions; std::vector<std::int32_t> faces; nxr::spectral::Modes modes; nxr::spectral::IntrinsicComplex complex; ng::Array package; };
Sphere sphere(int level, int modeCount, double xOffset) {
  Sphere s;
  icosphere(level, s.positions, s.faces, 1.0);
  // an ellipsoid of three different axes, so its eigenvalues are simple and the kept modes do not depend on the solver (a sphere's multiple eigenvalues do)
  for (std::size_t i = 0; i < s.positions.size(); i += 3) { s.positions[i + 1] *= 1.13; s.positions[i + 2] *= 1.29; }
  for (std::size_t i = 0; i < s.positions.size(); i += 3) s.positions[i] += xOffset;     // the right hemisphere moved along x
  const int nV = static_cast<int>(s.positions.size() / 3), nF = static_cast<int>(s.faces.size() / 3);
  const auto surface = nxr::geometry::surfaceArrays(s.positions.data(), nV, s.faces.data(), nF);
  const auto h = nxr::geometry::hodgedirac::assemble(surface);
  nxr::geometry::HodgeSolveOptions so; so.limit = 40;
  s.modes = nxr::spectral::modesOf(nxr::geometry::hodgeDiracEigensolve(h, modeCount, false, so), h.nV, h.nE, h.nF);
  s.complex = nxr::spectral::intrinsicComplex(surface);
  const int K = static_cast<int>(s.modes.mu.size());
  ng::Array& H = s.package;
  H.rows = K; H.cols = nV;
  for (int k = 0; k < K; ++k) for (int v = 0; v < nV; ++v) H.data.push_back(s.modes.P(v, k));
  H.meta["hodge"] = true; H.meta["mu"] = std::vector<double>(s.modes.mu.data(), s.modes.mu.data() + K); H.meta["kind"] = s.modes.kind; H.meta["positions"] = s.positions; H.meta["faces"] = s.faces;
  H.meta["mass"] = std::vector<double>(s.complex.star0.data(), s.complex.star0.data() + nV);
  std::vector<std::int64_t> keep(static_cast<std::size_t>(nV));
  for (int v = 0; v < nV; ++v) keep[static_cast<std::size_t>(v)] = v;
  H.meta["keep"] = keep;
  H.meta["input_positions"] = s.positions;
  std::vector<float> x2(static_cast<std::size_t>(s.complex.nF * K));
  for (int f = 0; f < s.complex.nF; ++f) for (int k = 0; k < K; ++k) x2[static_cast<std::size_t>(f * K + k)] = static_cast<float>(s.modes.X2(f, k));
  const auto* bytes = reinterpret_cast<const std::uint8_t*>(x2.data());
  H.meta["forms2"] = Json::binary(std::vector<std::uint8_t>(bytes, bytes + x2.size() * sizeof(float)));
  H.meta["forms2_shape"] = Json::array({s.complex.nF, K});
  H.meta["complex"] = Json{{"mollify", 1e-6}, {"flip_eps", 1e-6}, {"star1_floor", 0.0}};
  return s;
}
}  // namespace

int main() {
  nxr::pipelines::expression::register_sensor_flow_nodes();
  nxr::pipelines::expression::register_spectral_nodes();
  nxr::pipelines::expression::register_source_flow_nodes();
  for (const char* name : {"spectral.source_mode_operator", "spectral.cortical_flow", "spectral.cortical_time_cells"}) CHECK(ng::registry().at(name).traits.declared());
  nxr_test::PortableNormal normal(17);   // the same numbers on every platform (std::normal_distribution is implementation-defined)

  // ── the cortex: two spheres as hemispheres of one surface ──
  Sphere left = sphere(2, 80, 0.0), right = sphere(2, 80, 3.0);
  const int nV = static_cast<int>(left.positions.size() / 3);
  left.package.meta["input_component_of"] = "cortex"; left.package.meta["input_from_index"] = 0; left.package.meta["name"] = "left"; left.package.meta["input_surface_id"] = "left_input";
  right.package.meta["input_component_of"] = "cortex"; right.package.meta["input_from_index"] = nV; right.package.meta["name"] = "right"; right.package.meta["input_surface_id"] = "right_input";

  // ── the sensor sheet: 42 channels, a complete mass-orthonormal coordinate set (synthesis Psi = mass^-1/2 x an orthogonal matrix), the constant first ──
  const int channels = 42;
  Eigen::VectorXd sensorMass(channels);
  for (int c = 0; c < channels; ++c) sensorMass(c) = 0.5 + 0.01 * c;
  Eigen::MatrixXd orth = Eigen::MatrixXd::Zero(channels, channels);
  orth.col(0) = sensorMass.cwiseSqrt() / std::sqrt(sensorMass.sum());
  for (int j = 1; j < channels; ++j) for (int c = 0; c < channels; ++c) orth(c, j) = normal();
  const Eigen::HouseholderQR<Eigen::MatrixXd> qr(orth);
  Eigen::MatrixXd orthonormal = qr.householderQ() * Eigen::MatrixXd::Identity(channels, channels);
  if (orthonormal.col(0).dot(orth.col(0)) < 0) orthonormal.col(0) *= -1;
  const Eigen::MatrixXd sensorSynthesis = sensorMass.cwiseSqrt().cwiseInverse().asDiagonal() * orthonormal;   // [channels x K_s]
  auto sensorOperator = [&](int coordinates) {
    const Eigen::MatrixXd analysis = sensorSynthesis.leftCols(coordinates).transpose() * sensorMass.asDiagonal();
    ng::Array a;
    a.rows = analysis.rows(); a.cols = analysis.cols();
    for (Eigen::Index r = 0; r < analysis.rows(); ++r) for (Eigen::Index c = 0; c < analysis.cols(); ++c) a.data.push_back(analysis(r, c));
    std::vector<std::int32_t> ch(channels); std::vector<std::int64_t> modes;
    for (int c = 0; c < channels; ++c) ch[static_cast<std::size_t>(c)] = channels - 1 - c;       // the sheet's vertices list the channels backwards: the composition matches by channel
    for (int k = 0; k < coordinates; ++k) modes.push_back(k - 1);
    a.meta["channels"] = ch; a.meta["modes"] = modes; a.meta["mu"] = std::vector<double>(static_cast<std::size_t>(coordinates), 1.0);
    a.meta["rows"] = Json{{"normalisation", "unit_mass"}};
    return a;
  };
  // the sheet's vertex v is channel channels - 1 - v: the operator's columns are vertices; reorder the synthesis rows accordingly
  ng::Array sensorPackage;
  sensorPackage.meta["mass"] = std::vector<double>(sensorMass.data(), sensorMass.data() + channels);

  // ── the kernel: 3 x (2 nV) rows, the left hemisphere's x current cos(2 z) / sin(2 z) from channels 0 / 1 ──
  Eigen::MatrixXd W(3 * 2 * nV, channels);
  for (Eigen::Index i = 0; i < W.size(); ++i) W.data()[i] = 1e-3 * normal();
  for (int v = 0; v < nV; ++v) { const double z = left.positions[static_cast<std::size_t>(3 * v + 2)]; W(3 * v, 0) = std::cos(2 * z); W(3 * v, 1) = std::sin(2 * z); }
  ng::Array kernel;
  kernel.rows = W.rows(); kernel.cols = W.cols();
  for (Eigen::Index r = 0; r < W.rows(); ++r) for (Eigen::Index c = 0; c < W.cols(); ++c) kernel.data.push_back(W(r, c));
  std::vector<std::int32_t> kernelChannels(channels);
  for (int c = 0; c < channels; ++c) kernelChannels[static_cast<std::size_t>(c)] = c;
  kernel.meta["channels"] = kernelChannels; kernel.meta["to_manifold_id"] = "cortex"; kernel.meta["to_value_type"] = "vector3"; kernel.meta["name"] = "synthetic_kernel";

  // ── spectral.mode_analysis: each hemisphere's rows of the cortex kernel ──
  const Json modeChoice = Json{{"modes", "exact_and_constant"}, {"normalisation", "unit_mass"}};
  const ng::Array cortexLeft = run_array("spectral.mode_analysis", ng::Arrays{{"package", left.package}, {"kernel", kernel}}, modeChoice).at("operator");
  const ng::Array cortexRight = run_array("spectral.mode_analysis", ng::Arrays{{"package", right.package}, {"kernel", kernel}}, modeChoice).at("operator");
  {
    // the right hemisphere's operator from its own rows: the mode analysis of rows [3 nV, 6 nV) alone
    ng::Array alone = kernel;
    alone.rows = 3 * nV; alone.data.assign(kernel.data.begin() + 3 * nV * channels, kernel.data.end());
    alone.meta["to_manifold_id"] = "right_input";
    ng::Array own = right.package; own.meta.erase("input_from_index");
    const ng::Array direct = run_array("spectral.mode_analysis", ng::Arrays{{"package", own}, {"kernel", alone}}, modeChoice).at("operator");
    CHECK((matrix_of(direct) - matrix_of(cortexRight)).cwiseAbs().maxCoeff() == 0);
    // a glued-style package: its last 5 vertices are a bridge (keep -1), its input surface has 3 more (wall) vertices: the bridge rows are zero, never blended
    ng::Array glued = left.package;
    std::vector<std::int64_t> keep = glued.meta["keep"].get<std::vector<std::int64_t>>();
    for (int i = nV - 5; i < nV; ++i) keep[static_cast<std::size_t>(i)] = -1;
    glued.meta["keep"] = keep; glued.meta.erase("input_from_index");
    std::vector<double> inputPositions(left.positions.begin(), left.positions.begin() + 3 * (nV - 2));
    glued.meta["input_positions"] = inputPositions;
    ng::Array wall = kernel; wall.rows = 3 * (nV - 2); wall.data.assign(kernel.data.begin(), kernel.data.begin() + 3 * (nV - 2) * channels); wall.meta["to_manifold_id"] = "left_input";
    const ng::Array g = run_array("spectral.mode_analysis", ng::Arrays{{"package", glued}, {"kernel", wall}}, modeChoice).at("operator");
    // its operator equals the analysis of the kernel with the bridge rows zero: compare with a kernel whose bridge-source rows (the wall's) are 1e6 — nothing changes
    ng::Array loud = wall;
    for (std::size_t i = static_cast<std::size_t>(3 * (nV - 5) * channels); i < loud.data.size(); ++i) loud.data[i] = 1e6;
    const ng::Array g2 = run_array("spectral.mode_analysis", ng::Arrays{{"package", glued}, {"kernel", loud}}, modeChoice).at("operator");
    CHECK((matrix_of(g) - matrix_of(g2)).cwiseAbs().maxCoeff() == 0);
    // a kernel on the glued package's OWN surface (bridge rows included, as stored): taken as it is, row v for vertex v
    {
      ng::Array own = left.package; own.meta["surface_id"] = "glued"; own.meta.erase("input_from_index"); own.meta.erase("input_component_of");
      ng::Array onGlued = kernel; onGlued.rows = 3 * nV; onGlued.data.assign(kernel.data.begin(), kernel.data.begin() + 3 * nV * channels); onGlued.meta["to_manifold_id"] = "glued";
      const ng::Array direct = run_array("spectral.mode_analysis", ng::Arrays{{"package", own}, {"kernel", onGlued}}, modeChoice).at("operator");
      CHECK((matrix_of(direct) - matrix_of(cortexLeft)).cwiseAbs().maxCoeff() == 0);
      onGlued.meta["to_manifold_id"] = "elsewhere";
      own.meta["input_positions"] = std::vector<double>(left.positions.begin(), left.positions.begin() + 3 * (nV - 2));
      CHECK(refused([&] { run_array("spectral.mode_analysis", ng::Arrays{{"package", own}, {"kernel", onGlued}}, modeChoice); }));
    }
    // surfaces are related by ids only: a kernel with the input surface's vertex count but another surface's id is refused; so is one recording no surface;
    // an id match with the wrong vertex count is a corrupt store, refused
    {
      ng::Array other = alone; other.meta["to_manifold_id"] = "another_surface";
      CHECK(refused([&] { run_array("spectral.mode_analysis", ng::Arrays{{"package", own}, {"kernel", other}}, modeChoice); }));
      ng::Array none = alone; none.meta.erase("to_manifold_id");
      CHECK(refused([&] { run_array("spectral.mode_analysis", ng::Arrays{{"package", own}, {"kernel", none}}, modeChoice); }));
      ng::Array shorter = alone; shorter.rows = 3 * (nV - 1); shorter.data.resize(static_cast<std::size_t>(3 * (nV - 1) * channels));
      CHECK(refused([&] { run_array("spectral.mode_analysis", ng::Arrays{{"package", own}, {"kernel", shorter}}, modeChoice); }));
    }
    std::printf("  hemispheres selected by vertex range; a glued package's bridge rows zero (a wall at 1e6 changes nothing)\n");
    CHECK(refused([&] { ng::Array bad = right.package; bad.meta["input_component_of"] = "other"; run_array("spectral.mode_analysis", ng::Arrays{{"package", bad}, {"kernel", kernel}}, modeChoice); }));
  }

  // ── spectral.source_mode_operator: options B and A ──
  auto sourceOperator = [&](const ng::Array& cortexOperator, const ng::Array& package, const char* columns, int coordinates) {
    ng::Arrays in{{"cortex_operator", cortexOperator}, {"kernel", kernel}, {"package", package}};
    if (std::string(columns) == "sensor_coordinates") {
      // the sheet's operator columns are its vertices (channel channels-1-v): reorder the analysis columns to match
      ng::Array op = sensorOperator(coordinates);
      const Eigen::MatrixXd byChannel = matrix_of(op);
      op.data.clear();
      for (Eigen::Index r = 0; r < byChannel.rows(); ++r) for (int v = 0; v < channels; ++v) op.data.push_back(byChannel(r, channels - 1 - v));
      in["sensor_operator"] = op;
      ng::Array mass = sensorPackage;
      std::vector<double> mv(channels);
      for (int v = 0; v < channels; ++v) mv[static_cast<std::size_t>(v)] = sensorMass(channels - 1 - v);
      mass.meta["mass"] = mv;
      in["sensor_package"] = mass;
    }
    return run_array("spectral.source_mode_operator", in, Json{{"columns", columns}});
  };
  const ng::Arrays optionB = sourceOperator(cortexLeft, left.package, "channels", channels);
  const ng::Arrays optionA = sourceOperator(cortexLeft, left.package, "sensor_coordinates", channels);
  const ng::Arrays optionATruncated = sourceOperator(cortexLeft, left.package, "sensor_coordinates", channels - 6);
  CHECK((matrix_of(optionB.at("operator")) - matrix_of(cortexLeft)).cwiseAbs().maxCoeff() == 0);
  const double leftOutComplete = optionA.at("operator").meta.at("option_a_left_out").at("left_out_frobenius_share").get<double>();
  const double leftOutTruncated = optionATruncated.at("operator").meta.at("option_a_left_out").at("left_out_frobenius_share").get<double>();
  std::printf("  option A left out: complete sensor basis %.2e, truncated by 6 coordinates %.3f; operator %lld x %lld, rank %lld\n", leftOutComplete, leftOutTruncated,
              static_cast<long long>(optionA.at("operator").rows), static_cast<long long>(optionA.at("operator").cols), static_cast<long long>(optionA.at("operator").meta.at("rank").get<std::int64_t>()));
  CHECK(leftOutComplete < 1e-10 && leftOutTruncated > 1e-3);
  CHECK(refused([&] { run_array("spectral.source_mode_operator", ng::Arrays{{"cortex_operator", cortexLeft}, {"kernel", kernel}, {"package", left.package}}, Json{{"columns", "sensor_coordinates"}}); }));

  // ── the recording: channels 0 and 1 carry cos(w t) and sin(w t) (+ noise), three chunks; the chunk spectra through each option's serving operator ──
  const double fs = 128.0, f0 = 10.0;
  const std::int64_t chunk = 256, overlap = 128, transform = 512, total = 3 * chunk;
  Eigen::MatrixXd x(channels, total);
  for (int c = 0; c < channels; ++c) for (std::int64_t t = 0; t < total; ++t) x(c, t) = 0.01 * normal();
  for (std::int64_t t = 0; t < total; ++t) { x(0, t) += std::cos(2 * M_PI * f0 * t / fs); x(1, t) += std::sin(2 * M_PI * f0 * t / fs); }
  const std::int64_t bins = static_cast<std::int64_t>(40.0 / (fs / transform));
  auto spectra_through = [&](const ng::Array& serving) {
    const Eigen::MatrixXd op = matrix_of(serving);
    const std::vector<std::int32_t> ch = serving.meta.at("channels").get<std::vector<std::int32_t>>();
    Eigen::MatrixXd byColumn(op.cols(), total);
    for (std::size_t i = 0; i < ch.size(); ++i) byColumn.row(static_cast<Eigen::Index>(i)) = x.row(ch[i]);
    ng::Array a;
    Json chunks = Json::array();
    for (std::int64_t k = 0; k < 3; ++k) {
      const std::int64_t leftSide = std::min(overlap, k * chunk), rightSide = std::min(overlap, total - (k + 1) * chunk);
      // the chunk with its overlap through the serving operator, reflected where the recording ends, one rfft (as operators.linear_map and spectral.rfft serve it)
      const Eigen::MatrixXd present = op * byColumn.middleCols(k * chunk - leftSide, leftSide + chunk + rightSide);
      const Eigen::MatrixXcd X = nxr::spectral::rfft(nxr::spectral::padReflect(present, overlap - leftSide, transform - overlap - chunk - rightSide), 1).leftCols(bins);
      for (std::int64_t b = 0; b < bins; ++b) for (Eigen::Index r = 0; r < X.rows(); ++r) { a.single.push_back(static_cast<float>(X(r, b).real())); a.single.push_back(static_cast<float>(X(r, b).imag())); }
      chunks.push_back(Json{{"first", k * chunk}, {"samples", chunk}});
    }
    a.rows = 3; a.cols = bins * op.rows() * 2;
    a.meta["shape"] = Json::array({3, bins, op.rows(), 2});
    a.meta["producer"] = Json{{"sfreq", fs}, {"transform_samples", transform}, {"overlap_samples", overlap}, {"first_bin", 0}, {"bins", bins}, {"modes", serving.meta.at("modes")}, {"chunks", chunks}};
    return a;
  };
  const ng::Array spectraB = spectra_through(optionB.at("serving")), spectraA = spectra_through(optionA.at("serving"));

  // ── the atoms and the cortical bands as selection.kernels stores them ──
  auto kernel_set = [](const Json& members) { ng::Array a; a.meta["params"] = Json{{"kernels", Json{{"members", members}}}}; a.meta["type"] = "set"; return a; };
  Json atoms = Json::array();
  for (const double c : {5.0, 10.0, 20.0})
    atoms.push_back(Json{{"start", c}, {"stop", c}, {"family", "gaussian"}, {"chart", "linear"}, {"gain", 2.0}, {"params", Json{{"fwhm_per_centre", 2.0 * std::sqrt(2.0 * std::log(2.0)) / 12.0 * 3.0}}}});
  Json bands = Json::array();
  for (const double c : {1.5, 3.0, 5.0}) bands.push_back(Json{{"start", c}, {"stop", c}, {"family", "cos2_partition"}, {"chart", "log2"}, {"gain", 1.0}});
  const Json fp = Json{{"frequency_weighting", "kernels"}, {"frequency_normalisation", "sum_of_squared_gains"}, {"support_floor", 1e-3}};
  auto flow_of = [&](const ng::Arrays& source, const ng::Array& spectra) {
    return run_array("spectral.cortical_flow", ng::Arrays{{"spectra", spectra}, {"package", left.package}, {"operator", source.at("operator")}, {"kernel_columns", source.at("kernel_columns")},
                                                         {"frequency", kernel_set(atoms)}, {"scale", kernel_set(bands)}}, fp);
  };
  const ng::Arrays flowB = flow_of(optionB, spectraB), flowA = flow_of(optionA, spectraA);
  // PARITY WITH THE FLOW READOUT BEFORE ITS CROSS-SPECTRUM WAS A FIELD ON THE PRODUCT (pairFlow read it): the six outputs' digests (the sum, the sum of squares, and the sum weighted by 1 + index
  // mod 7 of every value) on this synthetic subject; the outputs are stored in single precision, so equal to 1e-5 relative. The parity with pairFlow was shown when the readout
  // moved to the product; the digests were taken again from this readout when the planted noise became portable and the sphere an ellipsoid (simple eigenvalues) (std::normal_distribution draws other numbers on another library)
  struct Digest { const char* name; std::int64_t rows, cols; double total, squares, weighted; };
  const Digest before[] = {
      {"whole_vertices", 486, 8, 3368279.0449966746, 18012105800203.785, 14220781.762481369},
      {"whole_edges", 1440, 1, -697210.52689705393, 1410138329913.3186, -3008606.1488639088},
      {"whole_modes", 126, 1, 699088317773.23132, 4.8754667171825601e+23, 2099321765553.126},
      {"pair_vertices", 4374, 8, 3368279.1502792439, 8653639383309.7012, 11944159.714874096},
      {"pair_edges", 12960, 1, -697210.56434229249, 1461330043391.6494, -2462691.0758925909},
      {"pair_modes", 1134, 1, 1399087656176.4036, 3.996613749503971e+23, 8046109633413.2773}};
  for (const Digest& d : before) {
    const ng::Array& a = flowB.at(d.name);
    double total = 0, squares = 0, weighted = 0;
    for (std::size_t k = 0; k < a.single.size(); ++k) { const double v = a.single[k]; total += v; squares += v * v; weighted += v * static_cast<double>(k % 7 + 1); }
    const double scale = std::sqrt(d.squares * static_cast<double>(a.single.size()));
    const bool same = a.rows == d.rows && a.cols == d.cols && std::abs(total - d.total) <= 1e-5 * scale && std::abs(squares - d.squares) <= 1e-5 * d.squares && std::abs(weighted - d.weighted) <= 1e-5 * scale * 7;
    if (!same) std::printf("  %s: %lld x %lld, total %.17g squares %.17g weighted %.17g\n", d.name, static_cast<long long>(a.rows), static_cast<long long>(a.cols), total, squares, weighted);
    CHECK(same);
  }
  // the frequency members on 1 and on 2 threads (OMP_NUM_THREADS): bit-identical, the members' order and the energies' sums unchanged
  {
    setenv("OMP_NUM_THREADS", "1", 1);
    const ng::Arrays one = flow_of(optionB, spectraB);
    setenv("OMP_NUM_THREADS", "2", 1);
    const ng::Arrays two = flow_of(optionB, spectraB);
    unsetenv("OMP_NUM_THREADS");
    for (const char* o : {"whole_vertices", "whole_edges", "whole_modes", "pair_vertices", "pair_edges", "pair_modes"})
      CHECK(one.at(o).single == two.at(o).single && one.at(o).meta == two.at(o).meta && one.at(o).single == flowB.at(o).single);
  }
  // option A = option B with a complete sensor basis
  double worst = 0;
  for (const char* o : {"whole_edges", "whole_vertices", "pair_edges"}) worst = std::max(worst, relative(flowA.at(o).single, flowB.at(o).single));
  std::printf("  option A vs option B, complete sensor basis: %.2e\n", worst);
  CHECK(worst < 1e-4);
  // the travelling source: at 10 Hz (member 1) the whole field's flow is mostly exact, and the remainder beyond the kept modes small
  const ng::Array& wm = flowB.at("whole_modes");
  const std::int64_t M = static_cast<std::int64_t>(left.modes.mu.size());
  double exact = 0, all = 0;
  for (std::int64_t k = 0; k < M; ++k) { const double c2 = std::pow(wm.single[static_cast<std::size_t>(k * 3 + 1)], 2); all += c2; if (left.modes.kind[static_cast<std::size_t>(k)] == 0) exact += c2; }
  const double energy = wm.single[static_cast<std::size_t>(M * 3 + 1)], remainder = wm.single[static_cast<std::size_t>((M + 1) * 3 + 1)];
  std::printf("  travelling source at 10 Hz: exact share of the flow %.3f, the remainder's share of the energy %.3f\n", exact / all, remainder / energy);
  CHECK(exact / all > 0.9 && remainder / energy < 0.2);
  // the travel direction: the exact potential (travel runs down it... J < 0 along travel) correlates with z: the phase current along +z edges is negative
  {
    const ng::Array& we = flowB.at("whole_edges");
    double along = 0;
    for (int e = 0; e < left.complex.nE; ++e) {
      const int tail = left.complex.edges[static_cast<std::size_t>(2 * e)], tip = left.complex.edges[static_cast<std::size_t>(2 * e + 1)];
      along += we.single[static_cast<std::size_t>(e * 3 + 1)] * (left.positions[static_cast<std::size_t>(3 * tip + 2)] - left.positions[static_cast<std::size_t>(3 * tail + 2)]);
    }
    std::printf("  phase current along +z: %.3g (negative: travel towards +z)\n", along);
    CHECK(along < 0);
  }
  // the band pairs add back to the whole field
  {
    const ng::Array& we = flowB.at("whole_edges"), &pe = flowB.at("pair_edges");
    double err = 0, scale = 0;
    for (int e = 0; e < left.complex.nE; ++e) {
      double sum = 0;
      for (int pq = 0; pq < 9; ++pq) sum += pe.single[static_cast<std::size_t>(e * 27 + 1 + 3 * pq)];
      err = std::max(err, std::abs(sum - we.single[static_cast<std::size_t>(e * 3 + 1)])); scale = std::max(scale, std::abs(static_cast<double>(we.single[static_cast<std::size_t>(e * 3 + 1)])));
    }
    std::printf("  band pairs vs whole field: %.2e\n", err / scale);
    CHECK(err < 1e-4 * scale);
    const double outside = flowB.at("whole_edges").meta.at("describe").at("attributes").at("source").at("kernel_outside_modes_energy_share").get<double>();
    std::printf("  the kernel's energy outside the kept modes (in the complement band): %.3f\n", outside);
    CHECK(outside > 0 && outside < 1);
  }

  // ── time cells on a stored grid (G7) and the sign-flip test on them ──
  {
    // the grid: tiles of 8 samples (one level of the line's dyadic tiling, select_time_grid's record); the products grid x atoms and grid x atoms x bands (select_product's records)
    ng::Array grid;
    grid.meta["name"] = "rec time grid L3";
    grid.meta["params"] = Json{{"grid", Json{{"kind", "time"}, {"origin", 0}, {"width", 8}, {"hop", 8}, {"count", total / 8}, {"size", total}, {"level", 3}, {"rate", fs}}}};
    auto product_of = [&](const Json& radices) {
      ng::Array g;
      Json factors = Json::array({Json{{"kind", "time"}, {"level", 3}}});
      for (std::size_t i = 1; i < radices.size(); ++i) factors.push_back(Json{{"kind", "kernels"}});
      g.meta["params"] = Json{{"product", Json{{"layout", "product"}, {"radices", radices}, {"factors", factors}}}};
      return g;
    };
    auto time_cells = [&] {
      return run_array("spectral.cortical_time_cells", ng::Arrays{{"spectra", spectraB}, {"package", left.package}, {"operator", optionB.at("operator")}, {"kernel_columns", optionB.at("kernel_columns")},
                                                                {"frequency", kernel_set(atoms)}, {"scale", kernel_set(bands)}, {"grid", grid},
                                                                {"whole_product", product_of(Json::array({total / 8, 3}))}, {"product", product_of(Json::array({total / 8, 3, 3}))}},
                       Json{{"frequency_weighting", "kernels"}, {"frequency_normalisation", "sum_of_squared_gains"}, {"support_floor", 1e-3}, {"cell_width", 2.0}});
    };
    // the (readout, atom) pairs on 1 and on 2 threads (OMP_NUM_THREADS): bit-identical, the groups in the same order; the values held in float32 as stored
    auto timed = [&](const char* threads, double& seconds) {
      setenv("OMP_NUM_THREADS", threads, 1);
      const auto t0 = std::chrono::steady_clock::now();
      ng::Arrays made = time_cells();
      seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      unsetenv("OMP_NUM_THREADS");
      return made;
    };
    double oneSeconds = 0, twoSeconds = 0;
    const ng::Arrays cells = timed("1", oneSeconds), cellsTwo = timed("2", twoSeconds);
    std::printf("  time cells: 1 thread %.3f s, 2 threads %.3f s\n", oneSeconds, twoSeconds);
    for (const char* o : {"whole_edge_cells", "whole_vertex_cells", "edge_cells", "vertex_cells"})
      CHECK(cells.at(o).is_single() && cells.at(o).single == cellsTwo.at(o).single && cells.at(o).meta == cellsTwo.at(o).meta);
    // the whole field's cells over grid x atoms, the bands' over grid x atoms x bands; each atom's own window recorded
    CHECK(cells.at("whole_edge_cells").rows == left.complex.nE * (total / 8) * 3 && cells.at("edge_cells").rows == left.complex.nE * (total / 8) * 9);
    CHECK(cells.at("whole_vertex_cells").cols == 4 && cells.at("whole_edge_cells").meta["describe"]["attributes"]["groups"][1]["own_level"] == 4);
    const ng::Arrays flip = run_array("statistics.sign_flip_consistency", ng::Arrays{{"whole_edge_cells", cells.at("whole_edge_cells")}, {"whole_vertex_cells", cells.at("whole_vertex_cells")},
                                                                                {"edge_cells", cells.at("edge_cells")}, {"vertex_cells", cells.at("vertex_cells")}},
                                      Json{{"elements", "edges"}, {"patterns", 200}, {"seed", 0}, {"cells_per_flip", 1}});
    const std::int64_t E = left.complex.nE;
    // the whole field's groups (band -1) are a measurement over the atoms, the bands' over atoms x bands: [E x members x 3] and [1 x members x 7]
    const ng::Array& whole = flip.at("whole_consistency_summary");
    CHECK(flip.at("whole_consistency").rows == E * 3 && flip.at("consistency").rows == E * 9 && whole.rows == 3 && flip.at("consistency_summary").rows == 9);
    // member 1 of the atoms: the 10 Hz atom's whole field
    const double median = whole.data[static_cast<std::size_t>(1 * 7 + 1)], medianP = whole.data[static_cast<std::size_t>(1 * 7 + 3)];
    std::printf("  10 Hz, whole field: median R1 %.3f, its p %.4f\n", median, medianP);
    CHECK(median > 0.8 && medianP < 0.05);
  }

  // ── refusals ──
  CHECK(refused([&] { flow_of(optionB, spectraA); }));                                        // the spectra are not the operator's columns
  return nxrtest::finish("test_source_flow_nodes");
}
