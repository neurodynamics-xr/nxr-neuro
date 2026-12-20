// nxr::session — the makes of a runtime field (makes_runtime.h).
#include "makes_runtime.h"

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
#include "nxr/signal/shapes.h"
#include "nxr/signal/timefilterbank.h"
#include "nxr/signal/wavelet.h"
#include "nxr/spectral_geometry/mode_spectrum.h"

namespace nxr::session::makes {

namespace cl = io::classes;
using Object = std::function<std::shared_ptr<cl::Instance>(const std::string&)>;

namespace {

const char* kGain = "eigenmode_gain";
const char* kNoise = "noise_field";
const char* kDelta = "delta_field";
const char* kBand = "band_analytic";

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

// band_analytic: the bands (each [lo, hi] in Hz, no default), the shape (no default), the channel (optional: every channel when absent)
Json band_parameters(const Json& a) {
  if (!a.contains("bands") || !a["bands"].is_array() || a["bands"].empty()) refuse(kBand, "`bands` is a list of at least one [lo, hi] in Hz (it has no default)");
  Json bands = Json::array();
  for (const auto& b : a["bands"]) {
    if (!b.is_array() || b.size() != 2 || !b[0].is_number() || !b[1].is_number()) refuse(kBand, "a band is [lo, hi] in Hz, not " + b.dump());
    const double lo = b[0].get<double>(), hi = b[1].get<double>();
    if (!(lo > 0) || !(hi > lo)) refuse(kBand, "a band is [lo, hi] with 0 < lo < hi, not " + b.dump());
    bands.push_back(Json::array({lo, hi}));
  }
  if (!a.contains("shape") || !a["shape"].is_string()) refuse(kBand, "`shape` is morlet or power_partition (it has no default)");
  const std::string shape = a["shape"].get<std::string>();
  try { (void)nxr::spectral::timefilterbank::bandFamilyOf(shape); } catch (const std::invalid_argument& e) { refuse(kBand, e.what()); }
  Json p{{"bands", bands}, {"shape", shape}};
  if (a.contains("channel") && !a["channel"].is_null()) p["channel"] = whole_of(a, "channel", kBand, 0, true);
  return p;
}

std::string name_of(const Json& a, const std::string& fallback) {
  return a.contains("name") && a["name"].is_string() && !a["name"].get<std::string>().empty() ? a["name"].get<std::string>() : fallback;
}

// ── eigenmode_gain ────────────────────────────────────────────────────────────────────────────────────────────────────────────────
// `field`: a scalar field on the surface's vertices, [V] or [V x C] (C channels); `eigenvalues` (lambda on the eigenvalue line), `kinds` (its labelling) and `eigenvectors` (the mixed forms,
// [(V + E + F) x K], whose first V rows are each mode's 0-form part): the stored eigenmodes (L-B05) of the surface's triangulation; `mass`: the diagonal operator of the vertex mass
// (exterior_calculus's hodge0 of the same triangulation). The exact modes are normalised to unit mass norm and the constant is added (spectral::modeAnalysis, exact_and_constant), so the
// analysis rows R [K' x V] and the synthesis S [V x K'] have S^T M S = I. The result is S diag(g(lambda_k)) R f: the gain at each kept mode's eigenvalue, applied to the K' coefficients once
// (a [V x V] matrix is never formed), which is the analysis, the gains and the synthesis composed.
Made gain_make(const Object& object, const Json& a) {
  const Json ids = runtime_ids(kGain, a), parameters = gain_parameters(a);
  const auto field = held<cl::Field>(object, a, "field", kGain, "a field");
  const auto eigenvalues = held<cl::Field>(object, a, "eigenvalues", kGain, "the eigenvalues field of a solve");
  const auto kinds = held<cl::Field>(object, a, "kinds", kGain, "the kinds labelling of a solve");
  const auto eigenvectors = held<cl::Operator>(object, a, "eigenvectors", kGain, "the eigenvectors operator of a solve");
  const auto mass = held<cl::Operator>(object, a, "mass", kGain, "the vertex mass (a diagonal operator of cells 0 to 0)");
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
  const auto mass_rows = mass->row().value("n_rows", std::int64_t{0});
  const std::int64_t V = mass_rows;
  const auto values = field->array("values");
  if (!values) refuse(kGain, "`field` holds no values");
  const auto shape_of_field = values->shape();
  if (shape_of_field.empty() || shape_of_field.size() > 2 || shape_of_field[0] != V)
    refuse(kGain, "`field` (" + field->name() + ") is [" + std::to_string(V) + "] or [" + std::to_string(V) + " x channels] (one value a vertex of the mass's triangulation), not " + std::to_string(shape_of_field.empty() ? 0 : shape_of_field[0]) + " rows");
  const std::int64_t C = shape_of_field.size() == 2 ? shape_of_field[1] : 1;
  const auto modes = eigenvectors->array("values");
  if (!modes || modes->shape().size() != 2 || modes->shape()[0] < V) refuse(kGain, "`eigenvectors` (" + eigenvectors->name() + ") is [(V + E + F) x K] mixed forms with V = " + std::to_string(V));
  const std::int64_t K = modes->shape()[1];
  const std::vector<double> lambda = doubles_of(*eigenvalues->array("values"));
  const std::vector<double> kind_values = doubles_of(*kinds->array("values"));
  if (static_cast<std::int64_t>(lambda.size()) != K || static_cast<std::int64_t>(kind_values.size()) != K) refuse(kGain, "the eigenvalues and the kinds are one value a mode (" + std::to_string(K) + " modes)");
  // the vertex mass: the diagonal of the operator
  const auto data = doubles_of(*mass->array("data"));
  const auto indices = doubles_of(*mass->array("indices"));
  const auto pointer = doubles_of(*mass->array("indptr"));
  if (static_cast<std::int64_t>(pointer.size()) != V + 1 || static_cast<std::int64_t>(data.size()) != V) refuse(kGain, "`mass` (" + mass->name() + ") is not diagonal: one entry a vertex");
  Eigen::VectorXd vertex_mass(V);
  for (std::int64_t v = 0; v < V; ++v) {
    if (pointer[static_cast<std::size_t>(v)] != static_cast<double>(v) || indices[static_cast<std::size_t>(v)] != static_cast<double>(v)) refuse(kGain, "`mass` (" + mass->name() + ") is not diagonal: one entry a vertex");
    vertex_mass[v] = data[static_cast<std::size_t>(v)];
  }
  // the 0-form parts [V x K] (the first V rows of the stored mixed forms, row-major)
  const std::vector<double> stacked = doubles_of(*modes);
  using RowMajor = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  const Eigen::Map<const RowMajor> zero_forms(stacked.data(), V, K);
  std::vector<int> kind(static_cast<std::size_t>(K));
  for (std::int64_t k = 0; k < K; ++k) kind[static_cast<std::size_t>(k)] = static_cast<int>(kind_values[static_cast<std::size_t>(k)]);
  nxr::spectral::ModeAnalysis analysis;
  try {
    analysis = nxr::spectral::modeAnalysis(Eigen::MatrixXd(zero_forms), vertex_mass, kind, nxr::spectral::ModeKinds::exact_and_constant, nxr::spectral::ModeNormalisation::unit_mass);
  } catch (const std::invalid_argument& e) { refuse(kGain, e.what()); }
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

Made noise_make(const Object& object, const Json& a) {
  const Json ids = runtime_ids(kNoise, a), p = noise_parameters(a);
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
Made delta_make(const Object& object, const Json& a) {
  const Json ids = runtime_ids(kDelta, a), p = delta_parameters(a);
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

// ── band_analytic ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────
// L-B02 (time filterbank analysis) giving L-T02 (the analytic signal of each band): `field` a recording (a real field on the product of a sensor set and a time line, the sensors
// fastest: values [T x C]) or a real field on a time line [T]; ONE transform of the field's whole span shared by every band (spectral::bandAnalytic: the rfft once, each band's
// one-sided gain on its bins, the inverse a band), so the coefficients are periodic on the span (its ends carry the edge effect). The rate is the time line's (1 / spacing, the
// line in seconds). Made: `coefficients`, complex, [T x B] on the time line (one channel: `channel`, or a field on a time line) or [T C x B] on the recording's manifold (every channel),
// `envelope`, |coefficients| (real, the same layout), and `bands`, a points manifold of one point a band (its position the band's centre, sqrt(lo hi) Hz, then lo and hi), on which the columns lie.
Made band_make(const Object& object, const Json& a) {
  const Json ids = runtime_ids(kBand, a), p = band_parameters(a);
  const auto field = held<cl::Field>(object, a, "field", kBand, "a field");
  const auto on = manifold_under(field);
  if (!on) refuse(kBand, "`field` (" + field->name() + ") lies on no manifold");
  std::shared_ptr<cl::Manifold> line, sensors;
  const auto is_time_line = [](const std::shared_ptr<cl::Manifold>& m) {
    if (!m || m->property("kind") != Json("line")) return false;
    const Json dims = m->property("dimensions");
    return dims.is_array() && !dims.empty() && dims[0].value("name", Json()) == Json("time");
  };
  if (is_time_line(on)) line = on;
  else {
    const auto factors = cl::factor(on);
    if (factors.size() == 2 && is_time_line(factors[1])) { sensors = factors[0]; line = factors[1]; }
  }
  if (!line) refuse(kBand, "`field` (" + field->name() + ") lies on neither a time line nor the product of a sensor set and a time line");
  const Json unit_of_line = line->property("unit");
  if (!(unit_of_line == Json("s"))) refuse(kBand, "the time line '" + line->name() + "' is in " + unit_of_line.dump() + ", not seconds: the bands are in Hz");
  const double spacing = line->property("spacing").get<double>();
  if (!(spacing > 0)) refuse(kBand, "the time line's spacing must be positive");
  const double rate = 1.0 / spacing;
  const std::int64_t T = line->property("n_vertices").get<std::int64_t>();
  const std::int64_t C = sensors ? sensors->property("n_vertices").get<std::int64_t>() : 1;
  const auto values = field->array("values");
  if (!values || values->size() != T * C) refuse(kBand, "`field` (" + field->name() + ") holds " + std::to_string(values ? values->size() : 0) + " values, not " + std::to_string(T * C) + " (one a sample a channel)");
  if (values->dtype().rfind("complex", 0) == 0) refuse(kBand, "`field` (" + field->name() + ") is complex: the analytic signal is made of a real field");
  std::vector<std::pair<double, double>> bands;
  for (const auto& b : p["bands"]) {
    bands.emplace_back(b[0].get<double>(), b[1].get<double>());
    if (!(bands.back().second < rate / 2)) refuse(kBand, "the band " + b.dump() + " reaches the Nyquist frequency (" + std::to_string(rate / 2) + " Hz)");
  }
  const bool one = p.contains("channel");
  const std::int64_t channel = one ? p["channel"].get<std::int64_t>() : 0;
  if (one && channel >= C) refuse(kBand, "the channel " + std::to_string(channel) + " is outside the " + std::to_string(C) + " channels");
  const std::vector<double> x = doubles_of(*values);   // [T x C], the channels fastest
  const std::int64_t K = one ? 1 : C;
  Eigen::MatrixXd input(T, K);
  for (std::int64_t t = 0; t < T; ++t)
    for (std::int64_t k = 0; k < K; ++k) input(t, k) = x[static_cast<std::size_t>(t * C + (one ? channel : k))];
  nxr::spectral::timefilterbank::Coefficients W;
  try { W = nxr::spectral::bandAnalytic(input, rate, bands, nxr::spectral::timefilterbank::bandFamilyOf(p["shape"].get<std::string>())); }
  catch (const std::invalid_argument& e) { refuse(kBand, e.what()); }
  const std::int64_t B = static_cast<std::int64_t>(bands.size());
  std::vector<std::complex<double>> out(static_cast<std::size_t>(T * K * B));   // [T K x B], row-major: the bands fastest
  for (std::int64_t b = 0; b < B; ++b)
    for (std::int64_t t = 0; t < T; ++t)
      for (std::int64_t k = 0; k < K; ++k) out[static_cast<std::size_t>((t * K + k) * B + b)] = W[static_cast<std::size_t>(b)](t, k);
  std::vector<double> envelope(out.size());   // |coefficients|: the envelope of each band (L-T02), the same layout
  for (std::size_t i = 0; i < out.size(); ++i) envelope[i] = std::abs(out[i]);
  std::vector<double> positions;
  for (const auto& [lo, hi] : bands) positions.insert(positions.end(), {std::sqrt(lo * hi), lo, hi});
  Made made;
  made.push_back(cl::Manifold::points(cl::memory_source(std::move(positions), {B, 3}), field->name() + " bands", Json{{"name", "frequency"}}, ids["bands"].get<std::string>()));
  const std::string unit = field->property("unit").is_string() ? field->property("unit").get<std::string>() : std::string();
  auto held_values = std::make_shared<std::vector<std::complex<double>>>(std::move(out));
  const auto source = cl::memory_source(std::shared_ptr<const void>(held_values, held_values.get()), held_values->data(), "complex128", {T * K, B});
  made.push_back(cl::Field::made(one ? line : on, source, name_of(a, field->name() + (one ? " channel " + std::to_string(channel) : std::string()) + " analytic signal"), "complex", unit,
                                 ids["coefficients"].get<std::string>()));
  made.push_back(cl::Field::made(one ? line : on, cl::memory_source(std::move(envelope), {T * K, B}), name_of(a, field->name() + (one ? " channel " + std::to_string(channel) : std::string()) + " analytic signal") + " envelope",
                                 "scalar", unit, ids["envelope"].get<std::string>()));
  return made;
}

}  // namespace

bool is_runtime_make(const std::string& name) { return name == kGain || name == kNoise || name == kDelta || name == kBand; }

std::vector<std::string> runtime_make_names() { return {kGain, kNoise, kDelta, kBand}; }

std::string runtime_library_row(const std::string& name) {
  if (name == kGain) return "L-F02";
  if (name == kNoise || name == kDelta) return "L-C04";
  if (name == kBand) return "L-B02";
  throw std::invalid_argument(name + " is no runtime make");
}

std::vector<std::string> runtime_roles(const std::string& name, const Json&) {
  if (name == kGain) return {"filtered"};
  if (name == kNoise) return {"noise"};
  if (name == kDelta) return {"delta"};
  if (name == kBand) return {"bands", "coefficients", "envelope"};
  return {};
}

Json runtime_ids(const std::string& name, const Json& a) {
  io::Inputs inputs;
  Json parameters;
  if (name == kGain) {
    for (const char* k : {"field", "eigenvalues", "kinds", "eigenvectors", "mass"}) inputs[k] = {text_of(a, k, name, "an object")};
    parameters = gain_parameters(a);
  } else if (name == kNoise || name == kDelta) {
    inputs["manifold"] = {text_of(a, "manifold", name, "a manifold")};
    parameters = name == kNoise ? noise_parameters(a) : delta_parameters(a);
  } else if (name == kBand) {
    inputs["field"] = {text_of(a, "field", name, "a field")};
    parameters = band_parameters(a);
  } else {
    throw std::invalid_argument(name + " is no runtime make");
  }
  const std::string derivation = io::derivation_id(runtime_library_row(name), inputs, parameters, name + " 1");
  Json made = Json::object();
  for (const auto& role : runtime_roles(name, a)) made[role] = io::made_id(derivation, role);
  if (a.contains("made") && a["made"].is_object()) {   // a pipeline names the ids itself
    bool every = true;
    for (const auto& [role, id] : made.items()) every = every && a["made"].contains(role) && a["made"][role].is_string();
    if (every) return a["made"];
  }
  return made;
}

Made runtime_make(const std::string& name, const Object& object, const Json& a) {
  if (name == kGain) return gain_make(object, a);
  if (name == kNoise) return noise_make(object, a);
  if (name == kDelta) return delta_make(object, a);
  if (name == kBand) return band_make(object, a);
  throw std::invalid_argument(name + " is no runtime make");
}

}  // namespace nxr::session::makes
