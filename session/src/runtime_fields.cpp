// nxr::session — the runtime fields (runtime_fields.h).
#include "runtime_fields.h"

#include <list>
#include <mutex>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>

#include <Eigen/Dense>

#include "nxr/io/classes/made_objects.h"
#include "nxr/io/identity.h"
#include "nxr/signal/chunk_transform.h"
#include "nxr/signal/shapes.h"
#include "nxr/signal/timefilterbank.h"
#include "nxr/signal/wavelet.h"
#include "nxr/spectral_geometry/mode_spectrum.h"
#include "array_values.h"
#include "operation_callables.h"

namespace nxr::session::runtime_fields {

namespace cl = io::classes;
using Object = ObjectFinder;
using Made = Objects;

// the ids the derivation gives the roles (defined below)
Json ids_of(const std::string& name, const Json& a);

namespace {

const char* kGain = "eigenmode_gain";
const char* kNoise = "noise_field";
const char* kDelta = "delta_field";
const char* kSpectrum = "recording_spectrum";
const char* kAnalysis = "filterbank_analysis";

[[noreturn]] void refuse(const std::string& operation, const std::string& why) { throw std::invalid_argument(operation + ": " + why); }

std::string text_of(const Json& a, const char* key, const std::string& operation, const char* what) {
  if (!a.contains(key) || !a[key].is_string()) refuse(operation, std::string("`") + key + "` is the id of " + what);
  return a[key].get<std::string>();
}
double number_of(const Json& a, const char* key, const std::string& operation, double fallback, bool required) {
  if (!a.contains(key) || a[key].is_null()) {
    if (required) refuse(operation, std::string("`") + key + "` is a number (it has no default)");
    return fallback;
  }
  if (!a[key].is_number() || !std::isfinite(a[key].get<double>())) refuse(operation, std::string("`") + key + "` is a finite number, not " + a[key].dump());
  return a[key].get<double>();
}
std::int64_t whole_of(const Json& a, const char* key, const std::string& operation, std::int64_t fallback, bool required) {
  if (!a.contains(key) || a[key].is_null()) {
    if (required) refuse(operation, std::string("`") + key + "` is a whole number (it has no default)");
    return fallback;
  }
  if (!a[key].is_number_integer() || a[key].get<std::int64_t>() < 0) refuse(operation, std::string("`") + key + "` is a whole number of at least 0, not " + a[key].dump());
  return a[key].get<std::int64_t>();
}

std::shared_ptr<cl::Manifold> manifold_under(const std::shared_ptr<cl::Field>& field) {
  const cl::Related related = field->relation("manifold");
  const auto on = std::get_if<std::shared_ptr<cl::Manifold>>(&related);
  return on ? *on : nullptr;
}

template <class T>
std::shared_ptr<T> held(const Object& object, const Json& a, const char* key, const std::string& operation, const char* what) {
  const auto o = std::dynamic_pointer_cast<T>(object(text_of(a, key, operation, what)));
  if (!o) refuse(operation, std::string("`") + key + "` is not " + what + " (or no object holds that id)");
  return o;
}

// ── the parameters, as stated, with their defaults ────────────────────────────────────────────────────────────────────────────────

// eigenmode_gain: the shape and its parameters (numbers), each stated back
Json gain_parameters(const Json& a) {
  if (!a.contains("shape") || !a["shape"].is_string()) refuse(kGain, "`shape` names a shape of the gain library (a real shape of lambda, the Laplacian's eigenvalue)");
  Json parameters = Json::object();
  if (a.contains("parameters")) {
    if (!a["parameters"].is_object()) refuse(kGain, "`parameters` are named numbers");
    for (const auto& [key, value] : a["parameters"].items()) {
      if (!value.is_number()) refuse(kGain, "the parameter '" + key + "' of the shape '" + a["shape"].get<std::string>() + "' is a number");
      parameters[key] = value.get<double>();
    }
  }
  return Json{{"shape", a["shape"].get<std::string>()}, {"parameters", parameters}};
}

Json noise_parameters(const Json& a) {
  const std::int64_t rank = whole_of(a, "rank", kNoise, 0, false);
  const std::int64_t seed = whole_of(a, "seed", kNoise, 0, true);
  if (!a.contains("distribution") || !a["distribution"].is_string()) refuse(kNoise, "`distribution` is normal (mean, standard_deviation) or uniform (low, high): it has no default");
  const std::string distribution = a["distribution"].get<std::string>();
  Json p{{"rank", rank}, {"seed", seed}, {"distribution", distribution}};
  if (distribution == "normal") {
    p["mean"] = number_of(a, "mean", kNoise, 0.0, false);
    p["standard_deviation"] = number_of(a, "standard_deviation", kNoise, 1.0, false);
    if (!(p["standard_deviation"].get<double>() >= 0)) refuse(kNoise, "`standard_deviation` is a number of at least 0");
  } else if (distribution == "uniform") {
    p["low"] = number_of(a, "low", kNoise, 0.0, false);
    p["high"] = number_of(a, "high", kNoise, 1.0, false);
    if (!(p["low"].get<double>() < p["high"].get<double>())) refuse(kNoise, "`low` is below `high`");
  } else {
    refuse(kNoise, "`distribution` is normal or uniform, not '" + distribution + "'");
  }
  return p;
}

Json delta_parameters(const Json& a) {
  return Json{{"rank", whole_of(a, "rank", kDelta, 0, false)}, {"cell", whole_of(a, "cell", kDelta, 0, true)}, {"amplitude", number_of(a, "amplitude", kDelta, 1.0, false)}};
}

// recording_spectrum: the chunking, each stated (no default: the caller's choice, as the rfft definition states its own)
Json spectrum_parameters(const Json& a) {
  Json p{{"samples_a_chunk", whole_of(a, "samples_a_chunk", kSpectrum, 0, true)}, {"overlap_samples", whole_of(a, "overlap_samples", kSpectrum, 0, true)},
         {"transform_samples", whole_of(a, "transform_samples", kSpectrum, 0, true)}};
  const std::int64_t chunk = p["samples_a_chunk"].get<std::int64_t>();
  if (chunk < 1 || (chunk & (chunk - 1)) != 0) refuse(kSpectrum, "a chunk is 2^n samples of the time line's grid, not " + std::to_string(chunk) + " (`samples_a_chunk`)");
  if (p["transform_samples"].get<std::int64_t>() < p["samples_a_chunk"].get<std::int64_t>() + p["overlap_samples"].get<std::int64_t>())
    refuse(kSpectrum, "`transform_samples` holds the left overlap and the chunk (overlap_samples + samples_a_chunk at least)");
  return p;
}

// filterbank_analysis: the bank (bands [lo, hi] in Hz and a band shape of the gain library, no default), the decimation of the time grid (no default: a whole number, or "fit": the
// largest power of two at which every member's bins fit the decimated transform and that divides the chunk, the overlap and the transform), the channel (optional: every channel)
Json analysis_parameters(const Json& a) {
  if (!a.contains("bands") || !a["bands"].is_array() || a["bands"].empty()) refuse(kAnalysis, "`bands` is a list of at least one [lo, hi] in Hz (it has no default)");
  Json bands = Json::array();
  for (const auto& b : a["bands"]) {
    if (!b.is_array() || b.size() != 2 || !b[0].is_number() || !b[1].is_number()) refuse(kAnalysis, "a band is [lo, hi] in Hz, not " + b.dump());
    const double lo = b[0].get<double>(), hi = b[1].get<double>();
    if (!(lo > 0) || !(hi > lo)) refuse(kAnalysis, "a band is [lo, hi] with 0 < lo < hi, not " + b.dump());
    bands.push_back(Json::array({lo, hi}));
  }
  if (!a.contains("shape") || !a["shape"].is_string()) refuse(kAnalysis, "`shape` is morlet or power_partition (it has no default)");
  const std::string shape = a["shape"].get<std::string>();
  try { (void)nxr::spectral::timefilterbank::bandFamilyOf(shape); } catch (const std::invalid_argument& e) { refuse(kAnalysis, e.what()); }
  const bool fit = a.contains("decimation") && a["decimation"] == "fit";
  if (!a.contains("decimation") || a["decimation"].is_string() && !fit)
    refuse(kAnalysis, "`decimation` is a whole number of at least 1, or \"fit\" (the largest power of two at which every member's bins fit the decimated transform); it has no default");
  Json p{{"bands", bands}, {"shape", shape}, {"decimation", fit ? Json("fit") : Json(whole_of(a, "decimation", kAnalysis, 0, true))}};
  if (!fit && p["decimation"].get<std::int64_t>() < 1) refuse(kAnalysis, "`decimation` is a whole number of at least 1, or \"fit\"");
  if (a.contains("channel") && !a["channel"].is_null()) p["channel"] = whole_of(a, "channel", kAnalysis, 0, true);
  return p;
}

std::string name_of(const Json& a, const std::string& fallback) {
  return a.contains("name") && a["name"].is_string() && !a["name"].get<std::string>().empty() ? a["name"].get<std::string>() : fallback;
}

}  // namespace

// THE STORED MODES OF A SURFACE as a scalar field's coordinates (L-B05), read from a solve's `eigenvalues`, `kinds` and `eigenvectors` and the vertex `mass` (shared by
// eigenmode_gain and mode_power): the exact modes normalised to unit mass norm and the constant added (spectral::modeAnalysis, exact_and_constant, unit_mass).
std::shared_ptr<const void> kept_binding(const std::string& key, const std::function<std::shared_ptr<const void>()>& make) {
  static std::mutex lock;
  static std::list<std::pair<std::string, std::shared_ptr<const void>>> kept;   // the most recent first
  {
    const std::lock_guard<std::mutex> hold(lock);
    for (auto it = kept.begin(); it != kept.end(); ++it)
      if (it->first == key) { kept.splice(kept.begin(), kept, it); return kept.front().second; }
  }
  std::shared_ptr<const void> made = make();   // outside the lock: a binding may take a while (a factorisation)
  const std::lock_guard<std::mutex> hold(lock);
  kept.emplace_front(key, made);
  while (kept.size() > 8) kept.pop_back();
  return made;
}

std::shared_ptr<const SurfaceModes> surface_modes(const std::function<std::shared_ptr<io::classes::Instance>(const std::string& id)>& object, const Json& a, const std::string& operation) {
  for (const char* k : {"eigenvalues", "kinds", "eigenvectors", "mass"})
    if (!a.contains(k) || !a[k].is_string()) refuse(operation, std::string("`") + k + "` is the id of an object");
  const std::string key = "surface_modes " + a["eigenvalues"].get<std::string>() + " " + a["kinds"].get<std::string>() + " " + a["eigenvectors"].get<std::string>() + " " + a["mass"].get<std::string>();
  return std::static_pointer_cast<const SurfaceModes>(kept_binding(key, [&]() -> std::shared_ptr<const void> {
  const auto eigenvalues = held<cl::Field>(object, a, "eigenvalues", operation, "the eigenvalues field of a solve");
  const auto kinds = held<cl::Field>(object, a, "kinds", operation, "the kinds labelling of a solve");
  const auto eigenvectors = held<cl::Operator>(object, a, "eigenvectors", operation, "the eigenvectors operator of a solve");
  const auto mass = held<cl::Operator>(object, a, "mass", operation, "the vertex mass (a diagonal operator of cells 0 to 0)");
  SurfaceModes out;
  out.line = manifold_under(eigenvalues);
  // the sizes, from the attributes
  const auto mass_rows = mass->row().value("n_rows", std::int64_t{0});
  const std::int64_t V = mass_rows;
  const auto modes = eigenvectors->array("values");
  if (!modes || modes->shape().size() != 2 || modes->shape()[0] < V) refuse(operation, "`eigenvectors` (" + eigenvectors->name() + ") is [(V + E + F) x K] mixed forms with V = " + std::to_string(V));
  const std::int64_t K = modes->shape()[1];
  out.lambda = doubles_of(*eigenvalues->array("values"));
  const std::vector<double> kind_values = doubles_of(*kinds->array("values"));
  if (static_cast<std::int64_t>(out.lambda.size()) != K || static_cast<std::int64_t>(kind_values.size()) != K) refuse(operation, "the eigenvalues and the kinds are one value a mode (" + std::to_string(K) + " modes)");
  // the vertex mass: the diagonal of the operator
  const auto data = doubles_of(*mass->array("data"));
  const auto indices = doubles_of(*mass->array("indices"));
  const auto pointer = doubles_of(*mass->array("indptr"));
  if (static_cast<std::int64_t>(pointer.size()) != V + 1 || static_cast<std::int64_t>(data.size()) != V) refuse(operation, "`mass` (" + mass->name() + ") is not diagonal: one entry a vertex");
  Eigen::VectorXd vertex_mass(V);
  for (std::int64_t v = 0; v < V; ++v) {
    if (pointer[static_cast<std::size_t>(v)] != static_cast<double>(v) || indices[static_cast<std::size_t>(v)] != static_cast<double>(v)) refuse(operation, "`mass` (" + mass->name() + ") is not diagonal: one entry a vertex");
    vertex_mass[v] = data[static_cast<std::size_t>(v)];
  }
  // the 0-form parts [V x K] (the first V rows of the stored mixed forms, row-major)
  const std::vector<double> stacked = doubles_of(*modes);
  using RowMajor = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  const Eigen::Map<const RowMajor> zero_forms(stacked.data(), V, K);
  std::vector<int> kind(static_cast<std::size_t>(K));
  for (std::int64_t k = 0; k < K; ++k) kind[static_cast<std::size_t>(k)] = static_cast<int>(kind_values[static_cast<std::size_t>(k)]);
  try {
    out.analysis = nxr::spectral::modeAnalysis(Eigen::MatrixXd(zero_forms), vertex_mass, kind, nxr::spectral::ModeKinds::exact_and_constant, nxr::spectral::ModeNormalisation::unit_mass);
  } catch (const std::invalid_argument& e) { refuse(operation, e.what()); }
  out.vertices = V;
  out.eigenvalues_unit = eigenvalues->property("unit").is_string() ? eigenvalues->property("unit").get<std::string>() : std::string();
  return std::make_shared<const SurfaceModes>(std::move(out));
  }));
}

namespace {

// ── eigenmode_gain ────────────────────────────────────────────────────────────────────────────────────────────────────────────────
// `field`: a scalar field on the surface's vertices, [V] or [V x C] (C channels); `eigenvalues` (lambda on the eigenvalue line), `kinds` (its labelling) and `eigenvectors` (the mixed forms,
// [(V + E + F) x K], whose first V rows are each mode's 0-form part): the stored eigenmodes (L-B05) of the surface's triangulation; `mass`: the diagonal operator of the vertex mass
// (exterior_calculus's hodge0 of the same triangulation). The exact modes are normalised to unit mass norm and the constant is added (spectral::modeAnalysis, exact_and_constant), so the
// analysis rows R [K' x V] and the synthesis S [V x K'] have S^T M S = I. The result is S diag(g(lambda_k)) R f: the gain at each kept mode's eigenvalue, applied to the K' coefficients once
// (a [V x V] matrix is never formed), which is the analysis, the gains and the synthesis composed.
Made gain_field(const Object& object, const Json& a) {
  const Json ids = ids_of(kGain, a), parameters = gain_parameters(a);
  const auto field = held<cl::Field>(object, a, "field", kGain, "a field");
  const auto on = manifold_under(field);
  if (!on) refuse(kGain, "`field` (" + field->name() + ") lies on no manifold");
  // the shape: a real shape of lambda
  const auto& shape = [&]() -> const nxr::spectral::shapes::Shape& {
    try { return nxr::spectral::shapes::shape(parameters["shape"].get<std::string>()); }
    catch (const std::invalid_argument& e) { refuse(kGain, e.what()); }
  }();
  if (shape.joint || shape.complex) refuse(kGain, "the shape '" + shape.name + "' is " + std::string(shape.joint ? "a joint shape" : "complex") + ": a real shape of one coordinate is applied to a real field");
  if (shape.coordinate != "lambda")
    refuse(kGain, "the shape '" + shape.name + "' is a function of " + shape.coordinate + ", not of lambda: the stored eigenvalues are the Laplacian's lambda = mu^2 (the unsigned mu of a mode cannot say a Dirac mode's sign)");
  nxr::spectral::shapes::Parameters q;
  for (const auto& [key, value] : parameters["parameters"].items()) q[key] = value.get<double>();
  // the sizes, from the attributes
  const auto values = field->array("values");
  if (!values) refuse(kGain, "`field` holds no values");
  const auto surface_held = surface_modes(object, a, kGain);
  const SurfaceModes& surface = *surface_held;
  const std::int64_t V = surface.vertices;
  const auto shape_of_field = values->shape();
  if (shape_of_field.empty() || shape_of_field.size() > 2 || shape_of_field[0] != V)
    refuse(kGain, "`field` (" + field->name() + ") is [" + std::to_string(V) + "] or [" + std::to_string(V) + " x channels] (one value a vertex of the mass's triangulation), not " + std::to_string(shape_of_field.empty() ? 0 : shape_of_field[0]) + " rows");
  const std::int64_t C = shape_of_field.size() == 2 ? shape_of_field[1] : 1;
  const nxr::spectral::ModeAnalysis& analysis = surface.analysis;
  const std::vector<double>& lambda = surface.lambda;
  using RowMajor = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  // the gain at each kept mode's eigenvalue (the constant's is 0), then the one composed application: coefficients, gains on them, synthesis
  Eigen::VectorXd at(static_cast<Eigen::Index>(analysis.modes.size()));
  for (std::size_t i = 0; i < analysis.modes.size(); ++i) at[static_cast<Eigen::Index>(i)] = analysis.modes[i] < 0 ? 0.0 : lambda[static_cast<std::size_t>(analysis.modes[i])];
  Eigen::VectorXd g;
  try { g = nxr::spectral::shapes::gain(shape.name, at, q).real(); }
  catch (const std::invalid_argument& e) { refuse(kGain, e.what()); }
  const std::vector<double> f = doubles_of(*values);
  const Eigen::Map<const RowMajor> input(f.data(), V, C);
  Eigen::MatrixXd coefficients = analysis.rows * input;     // [K' x C]
  coefficients.array().colwise() *= g.array();
  RowMajor out = analysis.synthesis * coefficients;          // [V x C]
  std::vector<double> result(out.data(), out.data() + out.size());
  Made made;
  const std::string unit = field->property("unit").is_string() ? field->property("unit").get<std::string>() : std::string();
  const std::string label = field->name() + " " + shape.name;
  made.push_back(cl::Field::made(on, cl::memory_source(std::move(result), C == 1 ? std::vector<std::int64_t>{V} : std::vector<std::int64_t>{V, C}), name_of(a, label), "scalar", unit, ids["filtered"].get<std::string>()));
  return made;
}

// ── noise_field ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
// The generator is mt19937_64 (its output is fixed by the standard) seeded with `seed`; a uniform number is its top 53 bits over 2^53, a normal one Box-Muller from two uniforms, so the same seed
// and distribution make the same values in every build and every copy. A cell is one draw, in the cells' order.
double uniform_of(std::mt19937_64& g) { return static_cast<double>(g() >> 11) * (1.0 / 9007199254740992.0); }

Made noise_field(const Object& object, const Json& a) {
  const Json ids = ids_of(kNoise, a), p = noise_parameters(a);
  const auto on = held<cl::Manifold>(object, a, "manifold", kNoise, "a manifold");
  const int rank = p["rank"].get<int>();
  const auto cells = on->cells(rank);
  if (!cells || *cells < 1) refuse(kNoise, "the manifold '" + on->name() + "' has no cells of rank " + std::to_string(rank) + " (its attributes state none)");
  std::mt19937_64 g(static_cast<std::uint64_t>(p["seed"].get<std::int64_t>()));
  std::vector<double> values(static_cast<std::size_t>(*cells));
  if (p["distribution"] == "uniform") {
    const double low = p["low"].get<double>(), high = p["high"].get<double>();
    for (auto& v : values) v = low + (high - low) * uniform_of(g);
  } else {
    const double mean = p["mean"].get<double>(), sd = p["standard_deviation"].get<double>();
    const double tau = 6.283185307179586;
    for (std::size_t k = 0; k < values.size(); k += 2) {
      const double r = std::sqrt(-2.0 * std::log(1.0 - uniform_of(g))), angle = tau * uniform_of(g);   // 1 - u in (0, 1]: the logarithm is finite
      values[k] = mean + sd * r * std::cos(angle);
      if (k + 1 < values.size()) values[k + 1] = mean + sd * r * std::sin(angle);
    }
  }
  Made made;
  made.push_back(cl::Field::made(on, cl::memory_source(std::move(values), {*cells}), name_of(a, on->name() + " noise"), "scalar", "", ids["noise"].get<std::string>(), rank));
  return made;
}

// ── delta_field ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
Made delta_field(const Object& object, const Json& a) {
  const Json ids = ids_of(kDelta, a), p = delta_parameters(a);
  const auto on = held<cl::Manifold>(object, a, "manifold", kDelta, "a manifold");
  const int rank = p["rank"].get<int>();
  const auto cells = on->cells(rank);
  if (!cells || *cells < 1) refuse(kDelta, "the manifold '" + on->name() + "' has no cells of rank " + std::to_string(rank) + " (its attributes state none)");
  const std::int64_t cell = p["cell"].get<std::int64_t>();
  if (cell >= *cells) refuse(kDelta, "the cell " + std::to_string(cell) + " is outside the manifold's " + std::to_string(*cells) + " cells of rank " + std::to_string(rank));
  std::vector<double> values(static_cast<std::size_t>(*cells), 0.0);
  values[static_cast<std::size_t>(cell)] = p["amplitude"].get<double>();
  Made made;
  made.push_back(cl::Field::made(on, cl::memory_source(std::move(values), {*cells}), name_of(a, on->name() + " delta"), "scalar", "", ids["delta"].get<std::string>(), rank));
  return made;
}

// ── recording_spectrum (L-B01) and filterbank_analysis (L-B02 giving L-T02) ────────────────────────────────────────────────────────────────────────────────────────────
// THE RECORDING'S SPECTRUM AS PREPARE MAKES IT, kept as its draws: a field on sensors x sensors x frequency in the factored layout (the part `draws`, complex64 [chunks x bins x
// sensors], the sensor fastest; C(a, b, f) = sum over chunks of z(a, f) conj z(b, f)), as the pipeline rfft stores `{recording}_rfft`. Its values are read through its parts
// (cross_spectrum_band); the chunking it was made with travels with it, so the filterbank analysis places each chunk's own samples.
class ChunkSpectra final : public cl::ArraySource {
 public:
  ChunkSpectra(std::shared_ptr<const cl::ArraySource> draws, std::int64_t cells, Json chunking) : draws_(std::move(draws)), cells_(cells), chunking_(std::move(chunking)) {}
  std::vector<std::int64_t> shape() const override { return {cells_}; }
  std::string dtype() const override { return "complex64"; }
  std::vector<std::uint8_t> read(const std::vector<std::int64_t>&, const std::vector<std::int64_t>&) const override {
    throw std::invalid_argument("the recording's spectrum is held as its draws (a factored layout): read a band of it (cross_spectrum_band) or its draws");
  }
  bool in_memory() const override { return true; }
  std::vector<std::pair<std::string, std::shared_ptr<const cl::ArraySource>>> parts() const override { return {{"draws", draws_}}; }
  const cl::ArraySource& draws() const { return *draws_; }
  const Json& chunking() const { return chunking_; }

 private:
  std::shared_ptr<const cl::ArraySource> draws_;
  std::int64_t cells_;
  Json chunking_;
};

bool is_time_line(const std::shared_ptr<cl::Manifold>& m) {
  if (!m || m->property("kind") != Json("line")) return false;
  const Json dims = m->property("dimensions");
  return dims.is_array() && !dims.empty() && dims[0].value("name", Json()) == Json("time");
}

// `field` a recording: a real field on the product of a sensor set and a time line in seconds, values [T x C] (the sensors fastest). Each chunk of `samples_a_chunk`, with
// `overlap_samples` of its neighbours on each side (reflected where the recording ends), is transformed ONCE by the chunk transform of the pipeline rfft's node
// (spectral::chunkTransform: one transform of `transform_samples`, no window, no taper, unscaled), every bin kept. A chunk is 2^n samples of the time line's grid
// (`samples_a_chunk`), as the session's application over time chunks a made field. Made: `spectrum`, the field on sensors x sensors x frequency held as its draws.
Made recording_spectrum(const Object& object, const Json& a) {
  const Json ids = ids_of(kSpectrum, a), p = spectrum_parameters(a);
  const auto field = held<cl::Field>(object, a, "field", kSpectrum, "a field");
  const auto on = manifold_under(field);
  const auto factors = on && on->made_by() ? cl::factor(on) : std::vector<std::shared_ptr<cl::Manifold>>{};
  if (factors.size() != 2 || !is_time_line(factors[1])) refuse(kSpectrum, "`field` (" + field->name() + ") is not a recording: a field on the product of a sensor set and a time line");
  const auto& sensors = factors[0];
  const auto& line = factors[1];
  if (!(line->property("unit") == Json("s"))) refuse(kSpectrum, "the time line '" + line->name() + "' is not in seconds: the frequencies are in Hz");
  const double spacing = line->property("spacing").get<double>();
  if (!(spacing > 0)) refuse(kSpectrum, "the time line's spacing must be positive");
  const double rate = 1.0 / spacing;
  const std::int64_t T = line->property("n_vertices").get<std::int64_t>(), C = sensors->property("n_vertices").get<std::int64_t>();
  const auto values = field->array("values");
  if (!values || values->size() != T * C) refuse(kSpectrum, "`field` (" + field->name() + ") does not hold one value a sample a sensor");
  if (values->dtype().rfind("complex", 0) == 0) refuse(kSpectrum, "`field` (" + field->name() + ") is complex: the recording's one-sided spectrum is of a real field");
  const std::int64_t chunk = p["samples_a_chunk"].get<std::int64_t>(), overlap = p["overlap_samples"].get<std::int64_t>(), transform = p["transform_samples"].get<std::int64_t>();
  const std::vector<double> x = doubles_of(*values);   // [T x C]
  const std::int64_t chunks = (T + chunk - 1) / chunk, bins = transform / 2 + 1;
  auto draws = std::make_shared<std::vector<std::complex<float>>>(static_cast<std::size_t>(chunks * bins * C));
  for (std::int64_t k = 0; k < chunks; ++k) {
    // the chunk with the overlap its neighbours give, then THE chunk transform the pipeline rfft's node makes (nxr/signal/chunk_transform.h), handed on in float32 as it stores it
    const std::int64_t start = k * chunk, own = std::min(chunk, T - start), left = std::min(overlap, start), right = std::min(transform - overlap - own, T - start - own);
    Eigen::MatrixXd present(C, left + own + right);
    for (std::int64_t t = 0; t < present.cols(); ++t)
      for (std::int64_t r = 0; r < C; ++r) present(r, t) = static_cast<float>(x[static_cast<std::size_t>((start - left + t) * C + r)]);
    Eigen::MatrixXcd X;   // [C x bins]
    try { X = nxr::spectral::chunkTransform(present, left, own, overlap, transform); } catch (const std::invalid_argument& e) { refuse(kSpectrum, e.what()); }
    for (std::int64_t f = 0; f < bins; ++f)
      for (std::int64_t r = 0; r < C; ++r) (*draws)[static_cast<std::size_t>((k * bins + f) * C + r)] = std::complex<float>(X(r, f));
  }
  const void* data = draws->data();
  auto part = cl::memory_source(std::shared_ptr<const void>(draws, data), data, "complex64", {chunks, bins, C});
  const Json chunking{{"samples_a_chunk", chunk}, {"overlap_samples", overlap}, {"transform_samples", transform}, {"chunks", chunks}, {"samples", T}, {"rate", rate},
                      {"origin", line->property("origin").is_number() ? line->property("origin").get<double>() : 0.0}};
  const auto frequency = cl::Manifold::line(bins, rate / static_cast<double>(transform), "Hz", 0.0, field->name() + " frequency", "frequency");
  const std::string unit = field->property("unit").is_string() ? field->property("unit").get<std::string>() : std::string();
  Made made;
  made.push_back(cl::Field::made(cl::product({sensors, sensors, frequency}), std::make_shared<ChunkSpectra>(std::move(part), C * C * bins, chunking),
                                 name_of(a, field->name() + " spectrum"), "complex", unit.empty() ? unit : unit + "^2", ids["spectrum"].get<std::string>()));
  return made;
}

// THE ONE SHARED FILTERBANK ANALYSIS reading the recording's spectrum: a bank of the gain library (one member a band [lo, hi] Hz of `shape`, designed once on the transform's
// grid), each member's row an inverse transform of transform / `decimation` points at baseband over the member's own bins (spectral::wtDecimated: exactly the coefficients at
// every decimation-th sample, not a filter), each chunk's own samples kept. Made: `coefficients`, complex, [S x B] on a time line of S = the recording's samples / decimation
// (one channel: `channel`) or [S C x B] on the sensors x that line (every channel), `envelope` |coefficients| (L-T02), and `bands`, a points manifold, a point a band (its
// centre sqrt(lo hi) Hz, then lo and hi), on which the columns lie.
Made filterbank_analysis(const Object& object, const Json& a) {
  const Json ids = ids_of(kAnalysis, a), p = analysis_parameters(a);
  const auto spectrum = held<cl::Field>(object, a, "spectrum", kAnalysis, "a field");
  const auto source = std::dynamic_pointer_cast<const ChunkSpectra>(spectrum->array("values"));
  if (!source) refuse(kAnalysis, "`spectrum` (" + spectrum->name() + ") is not a recording's spectrum made by recording_spectrum (its chunking places the coefficients)");
  const auto factors = cl::factor(manifold_under(spectrum));
  const auto& sensors = factors[0];
  const Json& ch = source->chunking();
  const std::int64_t chunk = ch["samples_a_chunk"], overlap = ch["overlap_samples"], transform = ch["transform_samples"], chunks = ch["chunks"], T = ch["samples"];
  const double rate = ch["rate"], origin = ch["origin"];
  const std::int64_t C = sensors->property("n_vertices").get<std::int64_t>(), bins = transform / 2 + 1;
  std::int64_t D = p["decimation"].is_number() ? p["decimation"].get<std::int64_t>() : 0;
  if (D == 0) D = 1;   // "fit": set after the bank is made (below), from its members' bins
  if (chunk % D || overlap % D || transform % D) refuse(kAnalysis, "the decimation " + std::to_string(D) + " does not divide the chunk (" + std::to_string(chunk) + "), the overlap (" + std::to_string(overlap) + ") and the transform (" + std::to_string(transform) + ")");
  const bool one = p.contains("channel");
  const std::int64_t channel = one ? p["channel"].get<std::int64_t>() : 0, K = one ? 1 : C;
  if (one && channel >= C) refuse(kAnalysis, "the channel " + std::to_string(channel) + " is outside the " + std::to_string(C) + " sensors");
  std::vector<std::pair<double, double>> bands;
  for (const auto& b : p["bands"]) {
    bands.emplace_back(b[0].get<double>(), b[1].get<double>());
    if (!(bands.back().second < rate / 2)) refuse(kAnalysis, "the band " + b.dump() + " reaches the Nyquist frequency (" + std::to_string(rate / 2) + " Hz)");
  }
  namespace tb = nxr::spectral::timefilterbank;
  // the peak gain 2 (one-sided bins counted twice), so |coefficients| is the amplitude of a sinusoid at the band's centre: the analytic signal, as spectral::bandAnalytic
  tb::Design design(tb::bandFamilyOf(p["shape"].get<std::string>()), 2.0, tb::Sides::Analytic);
  design.bands = bands;
  tb::TimeFilterbank bank;
  try { bank = tb::timeBank(design, static_cast<std::size_t>(transform), rate); } catch (const std::invalid_argument& e) { refuse(kAnalysis, e.what()); }
  const std::int64_t B = bank.size();
  if (B != static_cast<std::int64_t>(bands.size())) refuse(kAnalysis, "the bank made " + std::to_string(B) + " members for " + std::to_string(bands.size()) + " bands");
  // each member's bins and gains, prepared once for every chunk
  std::vector<nxr::spectral::MemberBins> members;
  std::int64_t widest = 0;
  for (std::int64_t m = 0; m < B; ++m) {
    try { members.push_back(nxr::spectral::memberBins(bank, static_cast<int>(m))); } catch (const std::invalid_argument& e) { refuse(kAnalysis, e.what()); }
    widest = std::max(widest, members.back().bins());
  }
  if (p["decimation"] == "fit") {   // the largest power of two that divides the chunking and keeps every member's bins in the decimated transform
    D = 1;
    while (chunk % (2 * D) == 0 && overlap % (2 * D) == 0 && transform % (2 * D) == 0 && transform / (2 * D) >= widest) D *= 2;
  }
  const std::int64_t S = (T + D - 1) / D;
  std::vector<std::complex<double>> out(static_cast<std::size_t>(S * K * B));   // [S K x B], the bands fastest
  std::int64_t s0 = 0;
  for (std::int64_t t = 0; t < chunks; ++t) {
    // the chunk's bins of the kept sensors, read by region
    const auto bytes = one ? source->draws().read({t, 0, channel}, {t + 1, bins, channel + 1}) : source->draws().read({t, 0, 0}, {t + 1, bins, C});
    Eigen::MatrixXcd X(bins, K);
    for (std::int64_t f = 0; f < bins; ++f)
      for (std::int64_t k = 0; k < K; ++k) {
        std::complex<float> c;
        std::memcpy(&c, bytes.data() + 8 * static_cast<std::size_t>(f * K + k), 8);
        X(f, k) = std::complex<double>(c);
      }
    const std::int64_t own = std::min(chunk, T - t * chunk), kept = (own + D - 1) / D, first = overlap / D;
    for (std::int64_t m = 0; m < B; ++m) {
      Eigen::MatrixXcd W;   // [K x transform / D]
      try { W = nxr::spectral::wtDecimated(members[static_cast<std::size_t>(m)], X, static_cast<int>(D)); } catch (const std::invalid_argument& e) { refuse(kAnalysis, e.what()); }
      for (std::int64_t i = 0; i < kept; ++i)
        for (std::int64_t k = 0; k < K; ++k) out[static_cast<std::size_t>(((s0 + i) * K + k) * B + m)] = W(k, first + i);
    }
    s0 += kept;
  }
  std::vector<double> envelope(out.size());
  for (std::size_t i = 0; i < out.size(); ++i) envelope[i] = std::abs(out[i]);
  std::vector<double> positions;
  for (const auto& [lo, hi] : bands) positions.insert(positions.end(), {std::sqrt(lo * hi), lo, hi});
  const auto line = cl::Manifold::line(S, static_cast<double>(D) / rate, "s", origin, spectrum->name() + " coefficient times", "time");
  const auto on = one ? line : cl::product({sensors, line});
  const std::string unit = spectrum->property("unit").is_string() ? spectrum->property("unit").get<std::string>() : std::string();
  const std::string draw_unit = unit.size() > 2 && unit.substr(unit.size() - 2) == "^2" ? unit.substr(0, unit.size() - 2) : unit;
  const std::string name = name_of(a, spectrum->name() + (one ? " channel " + std::to_string(channel) : std::string()) + " filterbank analysis");
  Made made;
  made.push_back(cl::Manifold::points(cl::memory_source(std::move(positions), {B, 3}), spectrum->name() + " bands", Json{{"name", "frequency"}}, ids["bands"].get<std::string>()));
  auto held_values = std::make_shared<std::vector<std::complex<double>>>(std::move(out));
  const auto values = cl::memory_source(std::shared_ptr<const void>(held_values, held_values.get()), held_values->data(), "complex128", {S * K, B});
  made.push_back(cl::Field::made(on, values, name, "complex", draw_unit, ids["coefficients"].get<std::string>()));
  made.push_back(cl::Field::made(on, cl::memory_source(std::move(envelope), {S * K, B}), name + " envelope", "scalar", draw_unit, ids["envelope"].get<std::string>()));
  return made;
}

std::string library_row(const std::string& name) {
  if (name == kGain) return "L-F02";
  if (name == kNoise || name == kDelta) return "L-C04";
  if (name == kSpectrum) return "L-B01";
  if (name == kAnalysis) return "L-B02";
  throw std::invalid_argument(name + " is no runtime field");
}

std::vector<std::string> roles_of(const std::string& name) {
  if (name == kGain) return {"filtered"};
  if (name == kNoise) return {"noise"};
  if (name == kDelta) return {"delta"};
  if (name == kSpectrum) return {"spectrum"};
  if (name == kAnalysis) return {"bands", "coefficients", "envelope"};
  return {};
}

}  // namespace

// the ids the derivation gives the roles (the inputs' ids, the options as stated with their defaults, the library row); a proposal naming every role's id keeps its own
Json ids_of(const std::string& name, const Json& a) {
  io::Inputs inputs;
  Json parameters;
  if (name == kGain) {
    for (const char* k : {"field", "eigenvalues", "kinds", "eigenvectors", "mass"}) inputs[k] = {text_of(a, k, name, "an object")};
    parameters = gain_parameters(a);
  } else if (name == kNoise || name == kDelta) {
    inputs["manifold"] = {text_of(a, "manifold", name, "a manifold")};
    parameters = name == kNoise ? noise_parameters(a) : delta_parameters(a);
  } else if (name == kSpectrum) {
    inputs["field"] = {text_of(a, "field", name, "a field")};
    parameters = spectrum_parameters(a);
  } else if (name == kAnalysis) {
    inputs["spectrum"] = {text_of(a, "spectrum", name, "a field")};
    parameters = analysis_parameters(a);
  } else {
    throw std::invalid_argument(name + " is no runtime field");
  }
  const std::string derivation = io::derivation_id(library_row(name), inputs, parameters, name + " 1");
  Json made = Json::object();
  for (const auto& role : roles_of(name)) made[role] = io::made_id(derivation, role);
  if (a.contains("made") && a["made"].is_object()) {   // a pipeline names the ids itself
    bool every = true;
    for (const auto& [role, id] : made.items()) every = every && a["made"].contains(role) && a["made"][role].is_string();
    if (every) return a["made"];
  }
  return made;
}

void bind_implementations() {
  using Call = Made (*)(const Object&, const Json&);
  const std::vector<std::pair<const char*, Call>> implementations = {
      {kGain, &gain_field}, {kNoise, &noise_field}, {kDelta, &delta_field}, {kSpectrum, &recording_spectrum}, {kAnalysis, &filterbank_analysis}};
  for (const auto& [name, call] : implementations) {
    const std::string function = name;
    ObjectCallable callable;
    callable.roles = [function](const Json&) { return roles_of(function); };
    callable.ids = [function](const Json& a) { return ids_of(function, a); };
    callable.call = [call](const Object& object, const Json& a) { return call(object, a); };
    bind_object_callable(library_row(function), function, std::move(callable));
  }
}

const Json* recording_chunking(const cl::ArraySource& values) {
  const auto* spectra = dynamic_cast<const ChunkSpectra*>(&values);
  return spectra ? &spectra->chunking() : nullptr;
}

}  // namespace nxr::session::runtime_fields
