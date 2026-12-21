// The sensor-flow nodes (pipelines/src/sensor_flow_steps.cpp) through the graph's dispatch point, on a synthetic sphere whose Hodge-Dirac modes are solved here (never a real dataset):
//   a recording of three chunks made from a TRAVELLING wave on the sphere (phase growing from pole to pole) at one frequency, each vertex a channel;
//   operators.linear_map + spectral.rfft (with its overlap) + spectral.chunk_spectra: each chunk's spectrum equals the operator, padReflect and rfft on the chunk and its overlap (the first reflected on its left, the last on its
//     right), and the result does not depend on how the run is cut: the chunk spectra are the same whatever the block order of the neighbours;
//   spectral.spectral_flow: one Gaussian atom at the wave's frequency, two cos² bands: the whole field's flow is mostly exact (travel); the band pairs sum to the whole; the flow
//     coefficients add back to the phase current; every_bin gives one member per bin and the members' power sums to the atoms' unnormalised power where the gain is 1;
//   spectral.atom_time_cells: the sums over the tiles of a stored time grid (measurements over grid x atoms x bands; every tile summed = the whole run's); statistics.sign_flip_consistency
//   on them rolled up to each atom's own window: the travelling wave is consistent (small family-wise p);
//   spectral.sensor_power and statistics.aperiodic_fit run and give one fit per vertex; refusals with their reasons.
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstring>
#include <random>

#include "check.h"
#include "mesh_helpers.h"
#include "nxr/geometry/surface_arrays.h"
#include "nxr/expression/dispatch.h"
#include "nxr/expression/node.h"
#include "nxr/spectral_geometry/dirac.h"
#include "nxr/spectral_geometry/eigen.h"
#include "nxr/pipelines/select_nodes.h"
#include "nxr/pipelines/sensor_flow_steps.h"
#include "nxr/pipelines/spectral_steps.h"
#include "nxr/pipelines/welch_steps.h"
#include "nxr/signal/fourier.h"
#include "nxr/spectral_geometry/intrinsic_forms.h"
#include "nxr/spectral_geometry/mode_spectrum.h"
#include "nxr/signal/spectral_flow.h"

namespace ng = nxr::expression;
using ng::Json;

namespace {
template <class F> bool refused(F f) { try { f(); } catch (const std::exception&) { return true; } return false; }
ng::Arrays run_array(const ng::NodeSpec& node, const ng::Arrays& c, const Json& p) {
  ng::Shared shared;
  const ng::Types types;
  const ng::Arrays none;
  ng::NodeCall prep = ng::NodeCall::prepare(types, c, p, shared);
  ng::dispatch(node, prep);
  ng::NodeCall go = ng::NodeCall::run(prep.made, c);   // as the executor does: run is handed the arrays prepare was
  ng::dispatch(node, go);
  return go.made_arrays;
}
}  // namespace

// the chunk's transform with its overlap, as the retired overlappedSpectrum made it: the operator, the samples present (at most `overlap` a side), reflected where they end, one rfft
static Eigen::MatrixXcd overlappedReference(const Eigen::MatrixXd& op, const Eigen::MatrixXd& block, std::int64_t left, std::int64_t right, std::int64_t overlap, std::int64_t transform, std::int64_t bins) {
  const std::int64_t own = block.cols() - left - right, takeLeft = std::min(left, overlap), takeRight = std::min(right, transform - overlap - own);
  const Eigen::MatrixXd present = (op * block).middleCols(left - takeLeft, takeLeft + own + takeRight);
  return nxr::spectral::rfft(nxr::spectral::padReflect(present, overlap - takeLeft, transform - overlap - own - takeRight), 1).leftCols(bins);
}

int main() {
  nxr::pipelines::expression::register_sensor_flow_nodes();
  nxr::pipelines::expression::register_select_nodes();
  nxr::pipelines::expression::register_spectral_nodes();
  nxr::pipelines::expression::register_welch_nodes();
  for (const char* name : {"operators.linear_map", "spectral.rfft", "spectral.chunk_spectra", "spectral.spectral_flow", "spectral.atom_time_cells", "statistics.sign_flip_consistency", "spectral.sensor_power", "statistics.aperiodic_fit"})
    CHECK(ng::registry().at(name).traits.declared());

  // ── the sphere, its modes, as a package is handed over ──
  std::vector<double> V; std::vector<int32_t> F;
  icosphere(2, V, F, 1.0);
  // stretched to an ellipsoid of three different axes: a sphere's eigenvalues are multiple, and a kept count that cuts a multiple eigenvalue leaves which modes
  // are kept to the solver (other compilers keep others); the ellipsoid's are simple, so the kept modes and every digest below are the same on every platform
  for (std::size_t i = 0; i < V.size(); i += 3) { V[i + 1] *= 1.13; V[i + 2] *= 1.29; }
  const int nV = static_cast<int>(V.size() / 3), nF = static_cast<int>(F.size() / 3);
  const auto surface = nxr::geometry::surfaceArrays(V.data(), nV, F.data(), nF);
  const auto h = nxr::geometry::hodgedirac::assemble(surface);
  nxr::geometry::HodgeSolveOptions so; so.limit = 40;
  const auto r = nxr::geometry::hodgeDiracEigensolve(h, 80, false, so);
  const nxr::spectral::Modes md = nxr::spectral::modesOf(r, h.nV, h.nE, h.nF);
  const nxr::spectral::IntrinsicComplex cx = nxr::spectral::intrinsicComplex(surface);
  const int K = static_cast<int>(md.mu.size());
  ng::Array H;
  H.rows = K; H.cols = nV;
  for (int k = 0; k < K; ++k) for (int v = 0; v < nV; ++v) H.data.push_back(md.P(v, k));
  H.meta["hodge"] = true; H.meta["mu"] = std::vector<double>(md.mu.data(), md.mu.data() + K); H.meta["kind"] = md.kind; H.meta["positions"] = V; H.meta["faces"] = F;
  H.meta["mass"] = std::vector<double>(cx.star0.data(), cx.star0.data() + nV);
  std::vector<std::int64_t> keep(static_cast<std::size_t>(nV));
  for (int v = 0; v < nV; ++v) keep[static_cast<std::size_t>(v)] = v;
  H.meta["keep"] = keep;
  std::vector<float> x2(static_cast<std::size_t>(cx.nF * K));
  for (int f = 0; f < cx.nF; ++f) for (int k = 0; k < K; ++k) x2[static_cast<std::size_t>(f * K + k)] = static_cast<float>(md.X2(f, k));
  const auto* bytes = reinterpret_cast<const std::uint8_t*>(x2.data());
  H.meta["forms2"] = Json::binary(std::vector<std::uint8_t>(bytes, bytes + x2.size() * sizeof(float)));
  H.meta["forms2_shape"] = Json::array({cx.nF, K});
  H.meta["complex"] = Json{{"mollify", 1e-6}, {"flip_eps", 1e-6}, {"star1_floor", 0.0}};

  // ── the serving operator: the constant and the exact modes, composed with the identity channel map ──
  ng::Array map;
  map.rows = nV; map.cols = 1;
  for (int v = 0; v < nV; ++v) map.data.push_back(v);
  const ng::NodeSpec& analysis = ng::registry().at("spectral.mode_analysis");
  ng::Types ptypes;
  ng::PortType pk; ptypes["package"] = pk; ptypes["channel_map"] = pk;
  ng::Shared shared;
  const Json ap = Json{{"modes", "exact_and_constant"}, {"normalisation", "unit_mass"}};
  const ng::Arrays analysisInputs{{"package", H}, {"channel_map", map}};
  ng::NodeCall aprep = ng::NodeCall::prepare(ptypes, analysisInputs, ap, shared);
  ng::dispatch(analysis, aprep);
  const ng::Arrays none;
  ng::NodeCall arun = ng::NodeCall::run(aprep.made, none);
  ng::dispatch(analysis, arun);
  const ng::Array O = arun.made_arrays.at("operator");
  CHECK(O.meta.at("modes")[0] == -1);

  // ── a recording: a travelling wave at 10 Hz, three chunks of 256 samples at 128 Hz, plus a little noise ──
  const double fs = 128.0, f0 = 10.0;
  const std::int64_t chunk = 256, overlap = 128, transform = 512, total = 3 * chunk;
  Eigen::MatrixXd x(nV, total);
  std::mt19937 noise(3);   // its own output is fixed by the standard: the same numbers on every platform (std::rand is not)
  for (int v = 0; v < nV; ++v)
    for (std::int64_t t = 0; t < total; ++t) x(v, t) = std::cos(2 * M_PI * f0 * t / fs - 2.0 * V[3 * v + 2]) + 0.01 * (static_cast<double>(noise()) / 4294967295.0 - 0.5);
  const Json sp = Json{{"overlap_samples", overlap}, {"transform_samples", transform}, {"frequency_span", Json::array({0.0, 40.0})}};
  ng::Types stypes;
  ng::PortType xt; xt.sfreq = fs; xt.axis = ng::Axis::samples; stypes["x"] = xt; stypes["operator"] = pk;
  const ng::NodeSpec& serve = ng::registry().at("operators.linear_map");
  const ng::NodeSpec& transformNode = ng::registry().at("spectral.rfft");
  const ng::Arrays operatorInput{{"operator", O}};
  ng::NodeCall sprep = ng::NodeCall::prepare(stypes, operatorInput, Json::object(), shared);
  ng::dispatch(serve, sprep);
  ng::Types ttypes; ttypes["x"] = xt;
  ng::NodeCall tprep = ng::NodeCall::prepare(ttypes, ng::Arrays{}, sp, shared);
  ng::dispatch(transformNode, tprep);
  const ng::NodeSpec& gather = ng::registry().at("spectral.chunk_spectra");
  ng::Types gtypes;
  ng::PortType st; st.sfreq = fs; for (const auto& [k, v] : sp.items()) st.facts[k] = v; gtypes["spectrum"] = st;   // the spectrum carries how it was made (spectral.rfft's plan)
  gtypes["operator"] = pk;
  ng::NodeCall gprep = ng::NodeCall::prepare(gtypes, operatorInput, sp, shared);
  ng::dispatch(gather, gprep);
  ng::NodeCall gs = ng::NodeCall::start(gprep.made);
  ng::dispatch(gather, gs);
  std::any state = std::move(gs.made);
  const std::vector<double> ov = O.values();
  const Eigen::MatrixXd op = Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(ov.data(), O.rows, O.cols);
  double serveError = 0;
  std::vector<std::pair<ng::Block, ng::Place>> served;                     // each chunk's spectrum and its place: a span's spectra are gathered from them below (issue #291)
  std::vector<std::vector<std::uint8_t>> goods(3);
  for (std::int64_t k = 0; k < 3; ++k) {
    const std::int64_t left = std::min(overlap, k * chunk), right = std::min(overlap, total - (k + 1) * chunk);
    ng::Block b;
    b.rows = nV; b.width = left + chunk + right; b.left = left; b.right = right;
    for (int v = 0; v < nV; ++v) for (std::int64_t t = 0; t < b.width; ++t) b.re.push_back(static_cast<float>(x(v, k * chunk - left + t)));
    std::vector<std::uint8_t>& good = goods[static_cast<std::size_t>(k)];
    good.assign(static_cast<std::size_t>(chunk), 1);
    ng::Place at; at.first = k * chunk; at.n = chunk; at.good = &good;
    const ng::Blocks serveBlocks{{"x", b}};
    ng::NodeCall sc = ng::NodeCall::chunk(sprep.made, serveBlocks, overlap, at);
    ng::dispatch(serve, sc);
    const ng::Blocks transformBlocks{{"x", sc.made_blocks.at("z")}};
    ng::NodeCall tc = ng::NodeCall::chunk(tprep.made, transformBlocks, 0, at);
    ng::dispatch(transformNode, tc);
    const ng::Block& out = tc.made_blocks.at("spectrum");
    Eigen::MatrixXd block(nV, b.width);
    for (int v = 0; v < nV; ++v) for (std::int64_t t = 0; t < b.width; ++t) block(v, t) = b.re[static_cast<std::size_t>(v * b.width + t)];
    const Eigen::MatrixXcd want = overlappedReference(op, block, left, right, overlap, transform, out.width);
    for (Eigen::Index rr = 0; rr < want.rows(); ++rr) for (Eigen::Index kk = 0; kk < want.cols(); ++kk)
      serveError = std::max(serveError, std::abs(want(rr, kk) - std::complex<double>(out.re[static_cast<std::size_t>(rr * out.width + kk)], out.im[static_cast<std::size_t>(rr * out.width + kk)])) / (std::abs(want(rr, kk)) + 1.0));
    served.emplace_back(out, at);
    const ng::Blocks gatherBlocks{{"spectrum", out}};
    ng::NodeCall gst = ng::NodeCall::step(gprep.made, std::move(state), gatherBlocks, 0, at);
    ng::dispatch(gather, gst);
    state = std::move(gst.made_state);
  }
  CHECK(serveError < 1e-4);
  ng::NodeCall gfin = ng::NodeCall::finish(gprep.made, std::move(state));
  ng::dispatch(gather, gfin);
  const ng::Array spectra = gfin.made_arrays.at("spectra");
  CHECK(spectra.meta.at("shape")[0] == 3 && spectra.meta.at("shape")[2] == O.rows);

  // ── the atoms and the bands as selection.kernels stores them ──
  auto kernel_set = [](const Json& members) { ng::Array a; a.meta["params"] = Json{{"kernels", Json{{"members", members}}}}; a.meta["type"] = "set"; return a; };
  Json atoms = Json::array();
  for (const double c : {5.0, 10.0, 20.0})
    atoms.push_back(Json{{"start", c}, {"stop", c}, {"family", "gaussian"}, {"chart", "linear"}, {"gain", 2.0}, {"params", Json{{"fwhm_per_centre", 2.0 * std::sqrt(2.0 * std::log(2.0)) / 12.0 * 3.0}}}});
  Json bands = Json::array();
  for (const double c : {1.0, 4.0}) bands.push_back(Json{{"start", c}, {"stop", c}, {"family", "cos2_partition"}, {"chart", "log2"}, {"gain", 1.0}});
  const Json fp = Json{{"frequency_weighting", "kernels"}, {"frequency_normalisation", "sum_of_squared_gains"}, {"support_floor", 1e-3}};
  const ng::Arrays inputs{{"spectra", spectra}, {"package", H}, {"frequency", kernel_set(atoms)}, {"scale", kernel_set(bands)}};
  const ng::Arrays flow = run_array(ng::registry().at("spectral.spectral_flow"), inputs, fp);
  const ng::Array& wm = flow.at("whole_modes"), &we = flow.at("whole_edges"), &pe = flow.at("pair_edges");
  // PARITY WITH THE FLOW READOUT BEFORE ITS CROSS-SPECTRUM WAS A FIELD ON THE PRODUCT (nxr/spectral_geometry/flow_readout.h's pairFlow read it): the six outputs' digests on this
  // synthetic subject (the sum, the sum of squares, and the sum weighted by 1 + index mod 7 of every value), equal to 1e-10 relative. The parity with pairFlow was shown when the
  // readout moved to the product; the digests were taken again from this readout when the planted noise became portable and the sphere an ellipsoid (simple eigenvalues) (std::rand draws other numbers on another C library).
  // The modes' outputs are each mode's coefficient, and each mode's sign is the solver's
  // choice and may differ between compilers, so for them only the sum of squares (the same in any orthonormal basis of the kept modes) is compared
  struct Digest { const char* name; std::int64_t rows, cols; double total, squares, weighted; };
  const Digest before[] = {
      {"whole_vertices", 486, 6, 3422568.2780830329, 17949882902934.879, 16365099.918678386},
      {"whole_edges", 1440, 1, -694032.60906997975, 1404857241765.8562, -3001258.8112598266},
      {"whole_modes", 120, 1, 1048668.7248800329, 1389382173382.5474, 1961014.8079813023},
      {"pair_vertices", 1944, 6, 3422568.2780830418, 7246422752168.5957, 16136802.038055638},
      {"pair_edges", 5760, 1, -694032.60906998219, 1444455190414.469, -3040767.7720026611},
      {"pair_modes", 480, 1, 1048668.7248800325, 465542650456.87909, 2907498.5053878836}};
  for (const Digest& d : before) {
    const ng::Array& a = flow.at(d.name);
    double total = 0, squares = 0, weighted = 0;
    for (std::size_t k = 0; k < a.data.size(); ++k) { total += a.data[k]; squares += a.data[k] * a.data[k]; weighted += a.data[k] * static_cast<double>(k % 7 + 1); }
    const bool of_modes = std::strstr(d.name, "_modes") != nullptr;
    const bool same = a.rows == d.rows && a.cols == d.cols && std::abs(squares - d.squares) <= 1e-10 * d.squares &&
                      (of_modes || (std::abs(total - d.total) <= 1e-10 * std::sqrt(d.squares * static_cast<double>(a.data.size())) &&
                                    std::abs(weighted - d.weighted) <= 1e-10 * std::sqrt(d.squares * static_cast<double>(a.data.size())) * 7));
    if (!same) std::printf("  %s: %lld x %lld, total %.17g squares %.17g weighted %.17g\n", d.name, static_cast<long long>(a.rows), static_cast<long long>(a.cols), total, squares, weighted);
    CHECK(same);
  }
  // the 10 Hz atom (member 1): its flow mostly exact
  double exact = 0, all = 0;
  for (int k = 0; k < K; ++k) { const double c2 = wm.data[static_cast<std::size_t>(k * 3 + 1)] * wm.data[static_cast<std::size_t>(k * 3 + 1)]; all += c2; if (md.kind[static_cast<std::size_t>(k)] == 0) exact += c2; }
  std::printf("  travelling wave: exact share of the flow at 10 Hz %.3f\n", exact / all);
  CHECK(exact / all > 0.9);
  // the band pairs sum to the whole (member 1)
  double pairError = 0, scale = 0;
  for (int e = 0; e < cx.nE; ++e) {
    double sum = 0;
    for (int pq = 0; pq < 4; ++pq) sum += pe.data[static_cast<std::size_t>(e * 12 + 1 + 3 * pq)];
    pairError = std::max(pairError, std::abs(sum - we.data[static_cast<std::size_t>(e * 3 + 1)])); scale = std::max(scale, std::abs(we.data[static_cast<std::size_t>(e * 3 + 1)]));
  }
  CHECK(pairError < 1e-8 * scale);
  // every bin: one member per bin
  const ng::Arrays bins = run_array(ng::registry().at("spectral.spectral_flow"), ng::Arrays{{"spectra", spectra}, {"package", H}}, Json{{"frequency_weighting", "every_bin"}});
  CHECK(bins.at("whole_edges").rows == cx.nE * spectra.meta.at("shape")[1].get<std::int64_t>());
  // no bands wired: the band-pair outputs are ABSENT (the runner stores none), never empty arrays; a frequency kernel set every_bin would ignore is refused
  CHECK(bins.at("pair_vertices").meta.value("absent", false) && bins.at("pair_edges").meta.value("absent", false) && bins.at("pair_modes").meta.value("absent", false));
  CHECK(!flow.at("pair_vertices").meta.value("absent", false));
  CHECK(refused([&] { run_array(ng::registry().at("spectral.spectral_flow"), inputs, Json{{"frequency_weighting", "every_bin"}}); }));

  // ── time cells on a stored grid (G7) and the sign-flip statistic on them ──
  // the grid: one level of the line's dyadic tiling (select_time_grid's record); the product grid x atoms x bands (select_product's record). The atoms' own windows (2 time sd):
  // 5 Hz 32 samples, 10 Hz 16, 20 Hz 8: a grid of 8 samples serves all three
  auto time_grid = [&](int level) {
    ng::Array g;
    const std::int64_t width = std::int64_t(1) << level, count = (total + width - 1) / width;
    g.meta["name"] = "rec time grid L" + std::to_string(level);
    g.meta["params"] = Json{{"grid", Json{{"kind", "time"}, {"origin", 0}, {"width", width}, {"hop", width}, {"count", count}, {"size", total}, {"level", level}, {"rate", fs}}}};
    return g;
  };
  auto product_of = [&](int level) {
    ng::Array g;
    const std::int64_t width = std::int64_t(1) << level, count = (total + width - 1) / width;
    g.meta["params"] = Json{{"product", Json{{"layout", "product"}, {"radices", Json::array({count, 3, 2})}, {"factors", Json::array({Json{{"kind", "time"}, {"level", level}}, Json{{"kind", "kernels"}}, Json{{"kind", "kernels"}}})}}}};
    return g;
  };
  ng::Arrays cellInputs = inputs;
  cellInputs["grid"] = time_grid(3); cellInputs["product"] = product_of(3);
  const Json cp = Json{{"frequency_weighting", "kernels"}, {"frequency_normalisation", "sum_of_squared_gains"}, {"support_floor", 1e-3}, {"cell_width", 2.0}};
  const ng::Arrays cells = run_array(ng::registry().at("spectral.atom_time_cells"), cellInputs, cp);
  const ng::Array& tce = cells.at("edge_cells");
  const ng::Array& tcv = cells.at("vertex_cells");
  const Json groups = tce.meta.at("describe").at("attributes").at("groups");
  // measurements over grid x atoms x bands: [E x 96 x 6 x phase_current], [V x 96 x 6 x (x, y, z, power_sum)]
  CHECK(groups.size() == 6 && tce.rows == cx.nE * 96 * 6 && tce.cols == 1 && tcv.rows == nV * 96 * 6 && tcv.cols == 4);
  CHECK(groups[0]["own_level"] == 5 && groups[1]["own_level"] == 4 && groups[2]["own_level"] == 3);
  // the stored tiles roll up to the whole run's sums: every tile of member (10 Hz, band 0) summed = the one tile of a grid of 2^10 samples
  {
    ng::Arrays wholeInputs = inputs;
    wholeInputs["grid"] = time_grid(10); wholeInputs["product"] = product_of(10);
    Json wide = cp; wide["cell_width"] = 256.0;
    const ng::Arrays one = run_array(ng::registry().at("spectral.atom_time_cells"), wholeInputs, wide);
    double worst = 0, scale = 0;
    const std::vector<double> tcvValues = tcv.values(), oneValues = one.at("vertex_cells").values();   // the cells are held in float32 (83522266): read through values()
    for (std::int64_t v = 0; v < nV; ++v) {
      double sum = 0;
      for (std::int64_t n = 0; n < 96; ++n) sum += tcvValues[static_cast<std::size_t>(((v * 576) + n + 96 * 1) * 4 + 3)];
      const double w = oneValues[static_cast<std::size_t>(((v * 6) + 1) * 4 + 3)];
      worst = std::max(worst, std::abs(sum - w)); scale = std::max(scale, std::abs(w));
    }
    std::printf("  tiles rolled up to the whole run: power_sum %.2e of %.3g\n", worst, scale);
    CHECK(worst < 1e-5 * scale);
  }
  // ── A SPAN (issue #291): the spectra of chunk 1 alone (samples [256, 512)) on the same stored grid. Its tiles inside the span (codes 32..63 at 8 samples) equal the whole run's
  // for every measure, the same codes; only they are held (issue #295); the producer records the span; the sign-flip test reads only the span's whole cells ──
  {
    ng::NodeCall g1 = ng::NodeCall::prepare(gtypes, operatorInput, sp, shared);
    ng::dispatch(gather, g1);
    ng::NodeCall s1 = ng::NodeCall::start(g1.made);
    ng::dispatch(gather, s1);
    std::any st1 = std::move(s1.made);
    const ng::Blocks one{{"spectrum", served[1].first}};
    ng::NodeCall step1 = ng::NodeCall::step(g1.made, std::move(st1), one, 0, served[1].second);
    ng::dispatch(gather, step1);
    ng::NodeCall fin1 = ng::NodeCall::finish(g1.made, std::move(step1.made_state));
    ng::dispatch(gather, fin1);
    ng::Arrays spanInputs = cellInputs;
    spanInputs["spectra"] = fin1.made_arrays.at("spectra");
    const ng::Arrays spanCells = run_array(ng::registry().at("spectral.atom_time_cells"), spanInputs, cp);
    const ng::Array& sce = spanCells.at("edge_cells");
    const ng::Array& scv = spanCells.at("vertex_cells");
    // ONLY THE SPAN'S TILES (issue #295): the arrays hold the span's 32 of the grid's 96 tiles x the 6 groups, so memory follows the span, not the line; they say which
    CHECK(sce.rows * 3 == tce.rows && scv.rows * 3 == tcv.rows);
    CHECK(sce.meta.at("describe").at("held_members") == Json({{"factor", 0}, {"first", 32}, {"count", 32}, {"radix", 96}, {"groups", 6}}));
    CHECK(sce.meta.at("describe").at("shape").at(1) == 32 * 6 && !tce.meta.at("describe").contains("held_members"));
    const Json span = sce.meta.at("describe").at("attributes").at("grid").at("span");
    CHECK(span.at("start_sample") == chunk && span.at("stop_sample") == 2 * chunk && span.at("first_tile") == 32 && span.at("tiles") == 32 && span.at("whole_line") == false);
    CHECK(sce.meta.at("producer").at("grid").at("span") == span);                         // in the producer: never read as the whole recording's
    CHECK(tce.meta.at("producer").at("grid").at("span").at("whole_line") == true);
    double worst = 0, scale = 0;
    bool insideFinite = true;
    auto compare = [&](const ng::Array& partArray, const ng::Array& wholeArray, std::int64_t rows, std::int64_t K) {   // the span's tile j is the grid's tile 32 + j
      const std::vector<double> part = partArray.values(), whole = wholeArray.values();   // float32 cells (83522266)
      for (std::int64_t r = 0; r < rows; ++r)
        for (std::int64_t q = 0; q < 6; ++q)
          for (std::int64_t j = 0; j < 32; ++j)
            for (std::int64_t k = 0; k < K; ++k) {
              const double v = part[static_cast<std::size_t>(((r * 192) + j + 32 * q) * K + k)], w = whole[static_cast<std::size_t>(((r * 576) + 32 + j + 96 * q) * K + k)];
              insideFinite = insideFinite && std::isfinite(v);
              worst = std::max(worst, std::abs(v - w)); scale = std::max(scale, std::abs(w));
            }
    };
    compare(sce, tce, cx.nE, 1);
    compare(scv, tcv, nV, 4);
    std::printf("  a span (chunk 1) against the whole run on its tiles: %.2e of %.3g\n", worst, scale);
    CHECK(insideFinite && worst <= 1e-6 * scale);
    // the sign-flip test on the span's cells: only the cells of each atom's own window wholly inside the span (5 Hz: 32 samples, so 256 / 32 = 8 cells)
    const ng::Arrays spanFlip = run_array(ng::registry().at("statistics.sign_flip_consistency"), ng::Arrays{{"edge_cells", sce}, {"vertex_cells", scv}}, Json{{"elements", "edges"}, {"patterns", 200}, {"seed", 0}, {"cells_per_flip", 1}});
    const ng::Array& sfs = spanFlip.at("consistency_summary");
    CHECK(sfs.rows == 6 && sfs.data[static_cast<std::size_t>(0 * 7 + 5)] == 8 && sfs.data[static_cast<std::size_t>(1 * 7 + 5)] == 16);   // cells: 5 Hz 8, 10 Hz 16
    bool finite = true;
    for (const double v : spanFlip.at("consistency").data) finite = finite && std::isfinite(v);
    CHECK(finite);
    // a span that is not a run of whole tiles is refused: a grid coarser than the chunk (2^9 samples against chunks of 2^8)
    ng::Arrays tooCoarse = spanInputs;
    tooCoarse["grid"] = time_grid(9); tooCoarse["product"] = product_of(9);
    Json wide = cp; wide["cell_width"] = 256.0;
    CHECK(refused([&] { run_array(ng::registry().at("spectral.atom_time_cells"), tooCoarse, wide); }));
  }
  ng::Arrays coarse = inputs;
  coarse["grid"] = time_grid(4); coarse["product"] = product_of(4);
  CHECK(refused([&] { run_array(ng::registry().at("spectral.atom_time_cells"), coarse, cp); }));   // a grid coarser than the 20 Hz atom's own window
  const ng::Arrays flip = run_array(ng::registry().at("statistics.sign_flip_consistency"), ng::Arrays{{"edge_cells", tce}, {"vertex_cells", tcv}}, Json{{"elements", "edges"}, {"patterns", 200}, {"seed", 0}, {"cells_per_flip", 1}});
  const ng::Array& fc = flip.at("consistency");
  const ng::Array& fs_ = flip.at("consistency_summary");
  // measurements over the members atom x band (the groups' order): per element R1, p, family-wise p [E x 6 x 3]; the summary [1 x 6 x 7]
  const std::int64_t E = cx.nE;
  CHECK(fc.rows == E * 6 && fc.cols == 3 && fs_.rows == 6 && fs_.cols == 7);
  // member 1: the 10 Hz atom, band 0 (the coarse band holds the wave): its median R1 high and p small
  const double median = fs_.data[static_cast<std::size_t>(1 * 7 + 1)], medianP = fs_.data[static_cast<std::size_t>(1 * 7 + 3)];
  std::printf("  10 Hz, coarse band: median R1 %.3f, its p %.4f, cells %g\n", median, medianP, fs_.data[static_cast<std::size_t>(1 * 7 + 5)]);
  CHECK(median > 0.8 && medianP < 0.05);

  // ── the sensors' power and the aperiodic fit ──
  const ng::Arrays power = run_array(ng::registry().at("spectral.sensor_power"), ng::Arrays{{"spectra", spectra}, {"package", H}}, Json::object());
  const ng::Arrays fit = run_array(ng::registry().at("statistics.aperiodic_fit"), ng::Arrays{{"power", power.at("power")}},
                                   Json{{"knee", false}, {"fit_range", Json::array({1.0, 30.0})}, {"iterations", 3}, {"threshold", 2.0}});
  CHECK(fit.at("fit").rows == nV && fit.at("fit").cols == 5);

  // ── selection.kernels: a proportional width is stored as fwhm_per_centre (no flag); a Meyer band states its half-width; the width rule has no default ──
  {
    const Json proportional = Json{{"quantity", "frequency"}, {"profile", "gaussian"}, {"chart", "linear"}, {"width", 0.25}, {"width_rule", "proportional"}, {"gain", 1.0},
                                   {"centres", Json::array({4.0, 8.0})}};
    const ng::Arrays made = run_array(ng::registry().at("selection.kernels"), ng::Arrays{}, proportional);
    const Json member = made.at("kernels").meta["describe"]["kernels"][1];
    CHECK(member["params"].contains("fwhm_per_centre") && member["params"]["fwhm_per_centre"] == 0.25 && !member["params"].contains("width_rule") && member["start"] == 8.0);
    const Json meyer = Json{{"quantity", "frequency"}, {"profile", "meyer_band"}, {"chart", "log2"}, {"gain", 1.0}, {"bands", Json::array({Json::array({8.0, 12.0})})}};
    CHECK(refused([&] { run_array(ng::registry().at("selection.kernels"), ng::Arrays{}, meyer); }));
    Json noRule = proportional;
    noRule.erase("width_rule");
    CHECK(refused([&] { run_array(ng::registry().at("selection.kernels"), ng::Arrays{}, noRule); }));
  }

  // ── refusals ──
  {  // a kernel set stored before the proportional width was a number (fwhm + a width_rule flag) is refused, never read as an absolute width
    Json old = atoms;
    for (auto& member : old) { const double perCentre = member["params"]["fwhm_per_centre"]; member["params"] = Json{{"fwhm", perCentre}, {"width_rule", "proportional"}}; }
    ng::Arrays withOld = inputs;
    withOld["frequency"] = kernel_set(old);
    CHECK(refused([&] { run_array(ng::registry().at("spectral.spectral_flow"), withOld, fp); }));
  }
  CHECK(refused([&] { run_array(ng::registry().at("spectral.spectral_flow"), inputs, Json{{"frequency_weighting", "kernels"}}); }));          // no normalisation named
  CHECK(refused([&] { run_array(ng::registry().at("spectral.atom_time_cells"), ng::Arrays{{"spectra", spectra}, {"package", H}, {"frequency", kernel_set(bands)}, {"scale", kernel_set(bands)}, {"grid", time_grid(3)}, {"product", product_of(3)}}, cp); }));   // not Gaussian atoms
  const Json overlapOnly = Json{{"overlap_samples", overlap}};
  CHECK(refused([&] { ng::NodeCall p2 = ng::NodeCall::prepare(ttypes, ng::Arrays{}, overlapOnly, shared); ng::dispatch(transformNode, p2); }));   // an overlap needs the transform's length
  CHECK(refused([&] { transformNode.plan(ttypes, overlapOnly); }));
  return nxrtest::finish("test_sensor_flow");
}
