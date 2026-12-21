// nxr::session — the operations on a field on a product M x M (product_operations.h).
#include "product_operations.h"
#include "array_values.h"
#include "operation_callables.h"
#include "runtime_fields.h"

#include <algorithm>
#include <atomic>
#include <complex>
#include <cstring>
#include <stdexcept>

#include "nxr/io/classes/made_objects.h"
#include "nxr/io/identity.h"
#include "nxr/signal/shapes.h"

namespace nxr::session::product_operations {

// a recording spectrum's chunking, read from the runtime fields (runtime_fields.h)
using runtime_fields::recording_chunking;

namespace cl = io::classes;
namespace pr = geometry::product;
using Object = ObjectFinder;
using Made = Objects;
using Eigen::MatrixXcd;

namespace {

const char* kBand = "cross_spectrum_band";

[[noreturn]] void refuse(const std::string& operation, const std::string& why) { throw std::invalid_argument(operation + ": " + why); }

std::string text_of(const Json& a, const char* key, const std::string& operation) {
  if (!a.contains(key) || !a[key].is_string()) refuse(operation, std::string("`") + key + "` is the id of an object");
  return a[key].get<std::string>();
}

std::shared_ptr<cl::Field> field_of(const std::shared_ptr<cl::Instance>& object, const std::string& operation, const char* role) {
  const auto f = std::dynamic_pointer_cast<cl::Field>(object);
  if (!f) refuse(operation, std::string("`") + role + "` is a field");
  return f;
}
std::shared_ptr<cl::Manifold> manifold_under(const std::shared_ptr<cl::Field>& field) {
  const cl::Related related = field->relation("manifold");
  const auto on = std::get_if<std::shared_ptr<cl::Manifold>>(&related);
  return on ? *on : nullptr;
}


// the made objects' roles: the band, and with `events` the members' line
std::vector<std::string> roles_of(const Json& a) { return a.contains("events") ? std::vector<std::string>{"band", "members"} : std::vector<std::string>{"band"}; }

Json derived(const Json& a, const std::vector<const char*>& input_keys, const Json& parameters) {
  io::Inputs inputs;
  for (const char* k : input_keys) inputs[k] = {text_of(a, k, kBand)};
  const std::string derivation = io::derivation_id("L-ME04", inputs, parameters, std::string(kBand) + " 1");
  Json made = Json::object();
  for (const auto& role : roles_of(a)) made[role] = io::made_id(derivation, role);
  return made;
}


std::shared_ptr<cl::Field> spectrum_field(const std::shared_ptr<cl::Manifold>& on_m, pr::ProductField field, const std::string& name, const std::string& unit, const std::string& id,
                                          const std::shared_ptr<cl::Manifold>& members = nullptr) {
  const auto product = members ? cl::product({on_m, on_m, members}) : cl::product({on_m, on_m});
  return cl::Field::made(product, std::make_shared<FactoredSource>(std::move(field)), name, "complex", unit, id);
}

}  // namespace

FactoredSource::FactoredSource(pr::ProductField field) : field_(std::move(field)), n_(field_.leftCells()), m_(field_.rightCells()) {
  if (field_.rest < 1 || (field_.rest != 1 && field_.storage != pr::ProductField::Storage::factored) || field_.leftBasis.size() || field_.rightBasis.size())
    throw std::invalid_argument("a cross-spectrum source holds the draws (or the dense values) of one cross-spectrum, or the draws of one a member, on the cells themselves");
}

std::vector<std::uint8_t> FactoredSource::read(const std::vector<std::int64_t>& start, const std::vector<std::int64_t>& stop) const {
  if (start.size() != 1 || stop.size() != 1) throw std::invalid_argument("a region of a cross-spectrum is a range of the product's cells");
  const std::int64_t k0 = start[0], k1 = stop[0];
  if (k0 < 0 || k1 > n_ * m_ * field_.rest || k1 < k0) throw std::invalid_argument("a region outside the cross-spectrum");
  std::vector<std::uint8_t> out(static_cast<std::size_t>(16 * (k1 - k0)));
  if (k1 == k0) return out;
  if (field_.storage == pr::ProductField::Storage::dense) {   // read back from the store: the values themselves, [n x m] column-major, the region's own order
    std::memcpy(out.data(), field_.values.front().data() + k0, out.size());
    return out;
  }
  const MatrixXcd& l = field_.left;
  const MatrixXcd& r = field_.right.size() ? field_.right : field_.left;
  // C_member = (L w) R^H over the member's draws, for the columns y the region reaches: one product a member, column-major [n x columns], the first factor fastest
  // as the product's cells are (cell k = x + n y + n m member); the region is a contiguous run of it
  const std::int64_t block = n_ * m_, first_member = k0 / block, last_member = (k1 - 1) / block;
  std::vector<std::vector<Eigen::Index>> draws_of(static_cast<std::size_t>(last_member - first_member + 1));
  for (Eigen::Index s = 0; s < l.cols(); ++s) {
    const std::int64_t member = field_.rest == 1 ? 0 : field_.restOf[static_cast<std::size_t>(s)];
    if (member >= first_member && member <= last_member) draws_of[static_cast<std::size_t>(member - first_member)].push_back(s);
  }
  for (std::int64_t member = first_member; member <= last_member; ++member) {
    const std::int64_t from = std::max(k0, member * block), to = std::min(k1, (member + 1) * block);   // the region's cells of this member
    const std::int64_t y0 = (from - member * block) / n_, y1 = (to - 1 - member * block) / n_;          // the columns they reach
    const auto& draws = draws_of[static_cast<std::size_t>(member - first_member)];
    const Eigen::Index D = static_cast<Eigen::Index>(draws.size());
    MatrixXcd weighted(n_, D), right(y1 - y0 + 1, D);
    for (Eigen::Index j = 0; j < D; ++j) {
      weighted.col(j) = field_.weights(draws[static_cast<std::size_t>(j)]) * l.col(draws[static_cast<std::size_t>(j)]);
      right.col(j) = r.col(draws[static_cast<std::size_t>(j)]).segment(y0, y1 - y0 + 1);
    }
    const MatrixXcd values = D ? MatrixXcd(weighted * right.adjoint()) : MatrixXcd::Zero(n_, y1 - y0 + 1);
    std::memcpy(out.data() + 16 * static_cast<std::size_t>(from - k0), values.data() + (from - member * block - y0 * n_), 16 * static_cast<std::size_t>(to - from));
  }
  return out;
}

namespace {
// a [cells x draws] matrix (column-major: a draw's cells contiguous) as [draws x cells] complex128, the cells fastest: the same bytes
std::shared_ptr<const cl::ArraySource> draws_source(const MatrixXcd& m) {
  auto held = std::make_shared<std::vector<std::complex<double>>>(m.data(), m.data() + m.size());
  const void* data = held->data();
  return cl::memory_source(std::shared_ptr<const void>(held, held.get()), data, "complex128", {static_cast<std::int64_t>(m.cols()), static_cast<std::int64_t>(m.rows())});
}
}  // namespace

std::shared_ptr<const pr::ProductField> factored_field_of(const io::classes::ArraySource& values) {
  const auto parts = values.parts();
  if (parts.empty()) return nullptr;
  std::shared_ptr<const cl::ArraySource> draws, right, weights, members;
  for (const auto& [part, source] : parts) {
    if (part == "draws") draws = source;
    else if (part == "right_draws") right = source;
    else if (part == "weights") weights = source;
    else if (part == "members") members = source;
  }
  if (!draws) throw std::invalid_argument("a factored layout without its draws");
  // [T x F x n] (or [T x n]) complex, or with a last axis of two parts, as [n x T F]: column t F + f
  std::int64_t chunks = 0, bins = 1;
  const auto as_columns = [&](const cl::ArraySource& a, const char* what) {
    auto shape = a.shape();
    const std::string dt = a.dtype();
    const bool parts_axis = (dt == "float64" || dt == "float32") && !shape.empty() && shape.back() == 2;
    if (parts_axis) shape.pop_back();
    const bool wide = dt == "complex128" || dt == "float64";
    if ((shape.size() != 2 && shape.size() != 3) || !(wide || dt == "complex64" || dt == "float32"))
      throw std::invalid_argument(std::string("its ") + what + " are not [draws x cells] or [draws x bins x cells] complex");
    const std::int64_t t = shape[0], f = shape.size() == 3 ? shape[1] : 1, n = shape.back();
    if (chunks == 0) { chunks = t; bins = f; }
    else if (t != chunks || f != bins) throw std::invalid_argument(std::string("its ") + what + " have other draws or bins than the draws");
    const auto bytes = a.read();
    MatrixXcd out(n, t * f);   // column-major: a column's n cells contiguous, as [T x F x n] with the cells fastest
    for (Eigen::Index k = 0; k < out.size(); ++k) {
      if (wide) std::memcpy(&out.data()[k], bytes.data() + 16 * static_cast<std::size_t>(k), 16);
      else { std::complex<float> c; std::memcpy(&c, bytes.data() + 8 * static_cast<std::size_t>(k), 8); out.data()[k] = std::complex<double>(c); }
    }
    return out;
  };
  MatrixXcd left = as_columns(*draws, "draws"), r;
  if (right) r = as_columns(*right, "right draws");
  Eigen::VectorXd w = Eigen::VectorXd::Ones(chunks * bins);
  if (members) {   // one member a draw (a field on M x M x members, held by FactoredSource): the weights are one a draw
    if (bins != 1 || members->shape() != std::vector<std::int64_t>{chunks}) throw std::invalid_argument("its members are one a draw of [draws x cells] draws");
    std::vector<std::int64_t> member_of;
    for (const auto v : ints_of(*members)) member_of.push_back(v);
    std::int64_t count = 0;
    for (const auto m : member_of) count = std::max(count, m + 1);
    if (weights) {
      if (weights->shape() != std::vector<std::int64_t>{chunks}) throw std::invalid_argument("its weights are one a draw");
      const auto per = doubles_of(*weights);
      w = Eigen::Map<const Eigen::VectorXd>(per.data(), chunks);
    }
    return std::make_shared<const pr::ProductField>(pr::factoredField(std::move(left), std::move(r), std::move(w), std::move(member_of), count));
  }
  if (weights) {
    if (weights->shape() != std::vector<std::int64_t>{chunks} || weights->dtype() != "float64") throw std::invalid_argument("its weights are float64, one a draw");
    const auto bytes = weights->read();
    std::vector<double> per_chunk(static_cast<std::size_t>(chunks));
    std::memcpy(per_chunk.data(), bytes.data(), bytes.size());
    for (std::int64_t t = 0; t < chunks; ++t)
      for (std::int64_t f = 0; f < bins; ++f) w(t * bins + f) = per_chunk[static_cast<std::size_t>(t)];
  }
  std::vector<std::int64_t> rest_of(static_cast<std::size_t>(chunks * bins));
  for (std::int64_t c = 0; c < chunks * bins; ++c) rest_of[static_cast<std::size_t>(c)] = c % bins;
  return std::make_shared<const pr::ProductField>(pr::factoredField(std::move(left), std::move(r), std::move(w), std::move(rest_of), bins));
}

std::vector<std::pair<std::string, std::shared_ptr<const io::classes::ArraySource>>> FactoredSource::parts() const {
  if (field_.storage != pr::ProductField::Storage::factored) return {};
  std::vector<std::pair<std::string, std::shared_ptr<const io::classes::ArraySource>>> out{{"draws", draws_source(field_.left)}};
  if (field_.right.size()) out.emplace_back("right_draws", draws_source(field_.right));
  bool ones = true;
  for (Eigen::Index s = 0; s < field_.weights.size(); ++s) ones = ones && field_.weights(s) == 1.0;
  if (!ones) out.emplace_back("weights", cl::memory_source(std::vector<double>(field_.weights.data(), field_.weights.data() + field_.weights.size()), {field_.weights.size()}));
  if (field_.rest != 1) out.emplace_back("members", cl::memory_source(std::vector<std::int64_t>(field_.restOf), {static_cast<std::int64_t>(field_.restOf.size())}));
  return out;
}

namespace {
// cross_spectrum_band: the band as stated, exactly one of `bin` (a whole number), `gains` (one number a bin) or `shape` (with its `parameters`), stated back
Json band_parameters(const Json& a) {
  const int given = int(a.contains("bin")) + int(a.contains("gains")) + int(a.contains("shape"));
  if (given != 1) refuse(kBand, "the band is exactly one of `bin` (a bin's index), `gains` (one gain a bin) or `shape` (a shape of the gain library, with its `parameters`): it has no default");
  if (a.contains("bin")) {
    if (!a["bin"].is_number_integer() || a["bin"].get<std::int64_t>() < 0) refuse(kBand, "`bin` is a whole number of at least 0");
    return Json{{"bin", a["bin"].get<std::int64_t>()}};
  }
  if (a.contains("gains")) {
    if (!a["gains"].is_array() || a["gains"].empty()) refuse(kBand, "`gains` is a list of numbers, one a bin");
    Json gains = Json::array();
    for (const auto& g : a["gains"]) {
      if (!g.is_number()) refuse(kBand, "`gains` holds numbers");
      gains.push_back(g.get<double>());
    }
    return Json{{"gains", gains}};
  }
  if (!a["shape"].is_string()) refuse(kBand, "`shape` names a shape of the gain library (a real shape of the frequency)");
  Json parameters = Json::object();
  if (a.contains("parameters")) {
    if (!a["parameters"].is_object()) refuse(kBand, "`parameters` are named numbers");
    for (const auto& [key, value] : a["parameters"].items()) {
      if (!value.is_number()) refuse(kBand, "the parameter '" + key + "' of the shape '" + a["shape"].get<std::string>() + "' is a number");
      parameters[key] = value.get<double>();
    }
  }
  return Json{{"shape", a["shape"].get<std::string>()}, {"parameters", parameters}};
}
// cross_spectrum_band with `events`: which chunks an event (a span) holds (no default: the caller states it). centre: a chunk whose own samples' centre lies in the span;
// overlapping: a chunk whose own samples meet the span; inside: a chunk whose own samples lie wholly in the span
std::string band_event_chunks(const Json& a) {
  if (!a.contains("events")) {
    if (a.contains("event_chunks")) refuse(kBand, "`event_chunks` is read with `events` only");
    return {};
  }
  if (!a["events"].is_string()) refuse(kBand, "`events` is the id of a selection of spans on the recording's time line (each span an event)");
  const std::string rule = a.value("event_chunks", std::string());
  if (rule != "centre" && rule != "overlapping" && rule != "inside")
    refuse(kBand, "`event_chunks` says which chunks an event holds: centre (a chunk whose own samples' centre lies in the span), overlapping (a chunk whose own samples meet it) or inside "
                  "(a chunk whose own samples lie wholly in it); it has no default");
  return rule;
}
// cross_spectrum_band on THE BAND'S OWN TIME CELLS: `coefficients` (a filterbank analysis's coefficients on sensors x its time grid) and `member` (which band of its bank, no
// default) in place of `spectrum` and a band of bins; `events` (optional) selects the cells whose time lies in each span, so `event_chunks` (a chunk rule) is not read
Json band_cell_parameters(const Json& a) {
  for (const char* other : {"spectrum", "bin", "gains", "shape", "parameters", "event_chunks"})
    if (a.contains(other)) refuse(kBand, std::string("`") + other + "` is not read with `coefficients`: the band is a member of the analysis's bank (`member`) and an event holds the time cells in its span");
  if (!a.contains("member") || !a["member"].is_number_integer() || a["member"].get<std::int64_t>() < 0)
    refuse(kBand, "`member` is the band of the analysis's bank to read, a whole number of at least 0 (it has no default)");
  if (a.contains("events") && !a["events"].is_string()) refuse(kBand, "`events` is the id of a selection of spans on the recording's time line (each span an event)");
  return Json{{"member", a["member"].get<std::int64_t>()}};
}
}  // namespace

// the ids the derivation gives the roles (the inputs' ids, the band and the event rule as stated, the library row); a proposal naming every role's id keeps its own
Json ids_of(const Json& a) {
  Json from_inputs;
  if (a.contains("coefficients")) {
    const Json parameters = band_cell_parameters(a);
    from_inputs = a.contains("events") ? derived(a, {"coefficients", "events"}, parameters) : derived(a, {"coefficients"}, parameters);
  } else {
    Json parameters = band_parameters(a);
    if (a.contains("events")) {
      parameters["event_chunks"] = band_event_chunks(a);
      from_inputs = derived(a, {"spectrum", "events"}, parameters);
    } else from_inputs = derived(a, {"spectrum"}, parameters);
  }
  if (a.contains("made") && a["made"].is_object()) {   // a pipeline names the ids itself
    bool every = true;
    for (const auto& [role, id] : from_inputs.items()) every = every && a["made"].contains(role) && a["made"][role].is_string();
    if (every) return a["made"];
  }
  return from_inputs;
}


// ── cross_spectrum_band (L-ME04: a cross-spectrum summed over a cell, here a band of frequency bins): a bin or a band of a cross-spectrum on M x M x F (one a frequency bin, held as its draws [T x F x n]), a cross-spectrum on
// M x M: C_g(x, y) = sum_f g(f)^2 C(x, y, f) = sum_t sum_f w_t g(f)^2 z_t(x, f) conj z_t(y, f). Only the band's bins are read from the draws, by region (one region a run of bins with a
// gain), never the whole part and never a dense K x K x F; the result stays factored (its draws: T times the band's bins). The band: `bin` (gain 1 there), `gains` (g(f), one a bin) or
// `shape` with its `parameters` (a shape of the gain library at each bin's frequency, the line's origin + f spacing).
// EVENTS (a selection's members as a level of the rest, as the bins are: L-ME04 summed over a time selection): with `events` (spans on the recording's time line) and `event_chunks`
// (no default), C_e = sum over the event's chunks t and the band's bins of w_t g(f)^2 z z^H: the same stored draws, each kept once a member it belongs to (geometry::product::reduceRest
// with gains [E x chunks*bins]), on M x M x members. A chunk in no event is not read into any member; an event holding no chunk is refused.
static std::atomic<std::int64_t> band_bytes_read{0};

std::int64_t cross_spectrum_band_bytes_read() { return band_bytes_read.load(); }

// THE BAND'S OWN TIME CELLS (L-ME04 summed over a time selection, on L-B02's grid): `coefficients` z_m(x, tau) of a filterbank analysis (a field on sensors x its time grid, [cells
// x bands] with the time slowest, as filterbank_analysis makes it), the band `member` m. C = sum over the cells tau of dtau z(tau) z(tau)^H, dtau the grid's spacing; with `events`, C_e
// sums the cells whose time lies in the span e, so an event is resolved at the band's own time cells, whatever the chunks of the transform were. Each event's cells are one run of the
// sorted grid, found from its span by arithmetic (no events x cells comparison or gain matrix); the member's column is read by region and the event's cells are gathered once
// into the draws of a factored field on M x M x members (the sums are formed where it is read, one product a member). A cell in no event is not kept; an event holding no cell is refused.
Made band_cells_fields(const Object& object, const Json& a) {
  const Json ids = ids_of(a);
  const std::int64_t m = a["member"].get<std::int64_t>();
  const auto coefficients = field_of(object(text_of(a, "coefficients", kBand)), kBand, "coefficients");
  const auto on = manifold_under(coefficients);
  const auto factors = on && on->made_by() ? cl::factor(on) : std::vector<std::shared_ptr<cl::Manifold>>{};
  if (factors.size() != 2 || !factors[1]->property("spacing").is_number())
    refuse(kBand, "`coefficients` (" + coefficients->name() + ") is not on sensors x a time grid (filterbank_analysis over every channel makes one)");
  const auto& sensors = factors[0];
  const auto& grid = factors[1];
  const std::int64_t K = sensors->property("n_vertices").get<std::int64_t>(), S = grid->property("n_vertices").get<std::int64_t>();
  const double dtau = grid->property("spacing").get<double>(), origin = grid->property("origin").is_number() ? grid->property("origin").get<double>() : 0.0;
  const auto values = coefficients->array("values");
  if (!values || values->dtype() != "complex128" || values->shape().size() != 2 || values->shape()[0] != S * K)
    refuse(kBand, "the values of `coefficients` are complex [time cells x sensors, bands] (filterbank_analysis's coefficients)");
  const std::int64_t B = values->shape()[1];
  if (m >= B) refuse(kBand, "`member` " + std::to_string(m) + " is outside the " + std::to_string(B) + " bands of the analysis");
  // the cells each member keeps: the whole grid, or each event's run [first, stop) of cells whose time lies in its span
  std::vector<std::pair<std::int64_t, std::int64_t>> runs;
  std::shared_ptr<cl::Selection> events;
  std::vector<double> spans;
  if (a.contains("events")) {
    events = std::dynamic_pointer_cast<cl::Selection>(object(text_of(a, "events", kBand)));
    if (!events || events->row().value("type", std::string()) != "spans") refuse(kBand, "`events` is a selection of spans on the recording's time line (each span an event)");
    spans = doubles_of(*events->array("values"));
    if (spans.size() < 2) refuse(kBand, "`events` (" + events->name() + ") holds no span");
    const auto cell_at = [&](double time) { return std::clamp<std::int64_t>(static_cast<std::int64_t>(std::ceil((time - origin) / dtau - 1e-9)), 0, S); };   // the first cell at or after a time
    for (std::size_t e = 0; 2 * e + 1 < spans.size(); ++e) {
      runs.emplace_back(cell_at(spans[2 * e]), cell_at(spans[2 * e + 1]));
      if (runs.back().second <= runs.back().first)
        refuse(kBand, "the event " + std::to_string(e) + " of `events` (" + events->name() + ", " + std::to_string(spans[2 * e]) + " to " + std::to_string(spans[2 * e + 1]) +
                          ") holds no time cell of the analysis (its cells are " + std::to_string(dtau) + " s apart)");
    }
  } else runs.emplace_back(0, S);
  std::int64_t first = S, stop = 0, kept = 0;
  for (const auto& [f0, f1] : runs) { first = std::min(first, f0); stop = std::max(stop, f1); kept += f1 - f0; }
  // the member's column over the cells the events span, read by region (time slowest, then the sensor)
  const auto bytes = values->read({first * K, m}, {stop * K, m + 1});
  band_bytes_read += static_cast<std::int64_t>(bytes.size());
  const Eigen::Map<const MatrixXcd> read(reinterpret_cast<const std::complex<double>*>(bytes.data()), K, stop - first);   // [sensors x cells]
  MatrixXcd left(K, kept);
  std::vector<std::int64_t> rest_of(static_cast<std::size_t>(kept));
  std::int64_t at = 0;
  for (std::size_t e = 0; e < runs.size(); ++e) {
    const auto [f0, f1] = runs[e];
    left.middleCols(at, f1 - f0) = read.middleCols(f0 - first, f1 - f0);
    std::fill(rest_of.begin() + at, rest_of.begin() + at + (f1 - f0), static_cast<std::int64_t>(e));
    at += f1 - f0;
  }
  pr::ProductField out;
  try {
    out = pr::factoredField(std::move(left), MatrixXcd(), Eigen::VectorXd::Constant(kept, dtau), std::move(rest_of), static_cast<std::int64_t>(runs.size()));
  } catch (const std::invalid_argument& e) { refuse(kBand, e.what()); }
  const std::string unit = coefficients->property("unit").is_string() ? coefficients->property("unit").get<std::string>() : std::string();
  Made made;
  std::shared_ptr<cl::Manifold> members;
  if (events) {
    std::vector<double> index(runs.size());
    for (std::size_t e = 0; e < runs.size(); ++e) index[e] = static_cast<double>(e);
    members = cl::Manifold::points(cl::memory_source(std::move(index), {static_cast<std::int64_t>(runs.size())}), coefficients->name() + " band " + std::to_string(m) + ": the events of " + events->name(),
                                   Json{{"name", "cross_spectrum_band members"}}, ids["members"].get<std::string>());
    made.push_back(members);
  }
  made.push_back(spectrum_field(sensors, std::move(out), coefficients->name() + " band " + std::to_string(m) + (events ? ", one member an event of " + events->name() : std::string()),
                                unit.empty() ? std::string("s") : unit + "^2 s", ids["band"].get<std::string>(), members));
  return made;
}

Made band_fields(const Object& object, const Json& a) {
  if (a.contains("coefficients")) return band_cells_fields(object, a);
  const Json ids = ids_of(a), parameters = band_parameters(a);
  const auto spectrum = field_of(object(text_of(a, "spectrum", kBand)), kBand, "spectrum");
  const auto on = manifold_under(spectrum);
  if (!on || !on->made_by()) refuse(kBand, "`spectrum` (" + spectrum->name() + ") is not a field on a product");
  const auto factors = cl::factor(on);
  if (factors.size() != 3 || factors[0]->id() != factors[1]->id()) refuse(kBand, "`spectrum` (" + spectrum->name() + ") is not on M x M x F, one cross-spectrum a frequency bin");
  const auto& factor = factors[0];
  const auto& line = factors[2];
  const auto values = spectrum->array("values");
  std::shared_ptr<const cl::ArraySource> draws, right, weights;
  if (values)
    for (const auto& [part, source] : values->parts()) {
      if (part == "draws") draws = source;
      else if (part == "right_draws") right = source;
      else if (part == "weights") weights = source;
    }
  if (!draws) refuse(kBand, "`spectrum` (" + spectrum->name() + ") is not held as its draws (a factored layout): its bins are read from the draws");
  auto shape = draws->shape();
  const std::string dt = draws->dtype();
  const bool parts_axis = (dt == "float64" || dt == "float32") && shape.size() == 4 && shape.back() == 2;
  const bool wide = dt == "complex128" || dt == "float64";
  if (parts_axis) shape.pop_back();
  if (shape.size() != 3 || !(wide || dt == "complex64" || dt == "float32")) refuse(kBand, "the draws of `spectrum` are not [chunks x bins x cells] complex");
  const std::int64_t chunks = shape[0], bins = shape[1], n = shape[2];
  if (right && right->shape() != draws->shape()) refuse(kBand, "the right draws of `spectrum` have another shape than its draws");

  // THE GAINS g(f), one a bin
  std::vector<double> g(static_cast<std::size_t>(bins), 0.0);
  if (parameters.contains("bin")) {
    const std::int64_t b = parameters["bin"].get<std::int64_t>();
    if (b >= bins) refuse(kBand, "`bin` " + std::to_string(b) + " is outside the " + std::to_string(bins) + " bins of the spectrum");
    g[static_cast<std::size_t>(b)] = 1.0;
  } else if (parameters.contains("gains")) {
    if (static_cast<std::int64_t>(parameters["gains"].size()) != bins) refuse(kBand, "`gains` holds " + std::to_string(parameters["gains"].size()) + " numbers for " + std::to_string(bins) + " bins");
    for (std::int64_t f = 0; f < bins; ++f) g[static_cast<std::size_t>(f)] = parameters["gains"][static_cast<std::size_t>(f)].get<double>();
  } else {
    const Json origin = line->property("origin"), spacing = line->property("spacing");
    if (!spacing.is_number()) refuse(kBand, "the frequency line '" + line->name() + "' states no spacing: a shape is read at each bin's frequency");
    nxr::spectral::shapes::Parameters p;
    for (const auto& [key, value] : parameters["parameters"].items()) p[key] = value.get<double>();
    std::function<double(double)> gain;
    try { gain = nxr::spectral::shapes::gainOf(parameters["shape"].get<std::string>(), p); } catch (const std::invalid_argument& e) { refuse(kBand, e.what()); }
    const double o = origin.is_number() ? origin.get<double>() : 0.0, h = spacing.get<double>();
    for (std::int64_t f = 0; f < bins; ++f) g[static_cast<std::size_t>(f)] = gain(o + h * static_cast<double>(f));
  }
  // the band's bins: runs of bins with a gain, each read as one region of the draws
  std::vector<std::pair<std::int64_t, std::int64_t>> runs;
  for (std::int64_t f = 0; f < bins; ++f)
    if (g[static_cast<std::size_t>(f)] != 0.0) {
      if (!runs.empty() && runs.back().second == f) runs.back().second = f + 1;
      else runs.emplace_back(f, f + 1);
    }
  if (runs.empty()) refuse(kBand, "the band has no gain on any bin of the spectrum");
  std::vector<std::int64_t> kept;
  for (const auto& [f0, f1] : runs)
    for (std::int64_t f = f0; f < f1; ++f) kept.push_back(f);
  const std::int64_t width = static_cast<std::int64_t>(kept.size());
  // columns: draw t of kept bin k at t width + k, its rest cell k
  const auto columns_of = [&](const cl::ArraySource& part) {
    MatrixXcd out(n, chunks * width);
    std::int64_t k0 = 0;
    for (const auto& [f0, f1] : runs) {
      std::vector<std::int64_t> start{0, f0, 0}, stop{chunks, f1, n};
      if (parts_axis) { start.push_back(0); stop.push_back(2); }
      const auto bytes = part.read(start, stop);
      band_bytes_read += static_cast<std::int64_t>(bytes.size());
      const std::int64_t span = f1 - f0;
      for (std::int64_t t = 0; t < chunks; ++t)
        for (std::int64_t b = 0; b < span; ++b)
          for (std::int64_t x = 0; x < n; ++x) {
            const std::size_t at = static_cast<std::size_t>((t * span + b) * n + x);
            std::complex<double> v;
            if (wide) std::memcpy(&v, bytes.data() + 16 * at, 16);
            else { std::complex<float> c; std::memcpy(&c, bytes.data() + 8 * at, 8); v = std::complex<double>(c); }
            out(x, t * width + k0 + b) = v;
          }
      k0 += span;
    }
    return out;
  };
  MatrixXcd left = columns_of(*draws), r;
  if (right) r = columns_of(*right);
  Eigen::VectorXd w = Eigen::VectorXd::Ones(chunks * width);
  if (weights) {
    if (weights->shape() != std::vector<std::int64_t>{chunks} || weights->dtype() != "float64") refuse(kBand, "the weights of `spectrum` are float64, one a chunk");
    const auto bytes = weights->read();
    band_bytes_read += static_cast<std::int64_t>(bytes.size());
    std::vector<double> per_chunk(static_cast<std::size_t>(chunks));
    std::memcpy(per_chunk.data(), bytes.data(), bytes.size());
    for (std::int64_t t = 0; t < chunks; ++t) w.segment(t * width, width).setConstant(per_chunk[static_cast<std::size_t>(t)]);
  }
  Eigen::RowVectorXd band_gains(width);
  for (std::int64_t k = 0; k < width; ++k) band_gains(k) = g[static_cast<std::size_t>(kept[static_cast<std::size_t>(k)])];
  std::vector<std::int64_t> rest_of(static_cast<std::size_t>(chunks * width));
  Eigen::MatrixXd gains;
  std::int64_t rest = width;
  std::shared_ptr<cl::Selection> events;
  if (!a.contains("events")) {   // the whole run: one member, the band's gains on the kept bins (rest cell: the bin)
    for (std::int64_t c = 0; c < chunks * width; ++c) rest_of[static_cast<std::size_t>(c)] = c % width;
    gains = band_gains;
  } else {
    // THE EVENTS AS MEMBERS (a level of the rest, as the bins are): each draw its own rest cell (chunk t, bin k) and the gains [E x chunks*width] g_e(t, k) = g(k) when the chunk t
    // belongs to the event e, so that reduceRest gives C_e = sum over the event's chunks and the band's bins of g(k)^2 z z^H: the sums of the stored draws, never recomputed.
    const std::string rule = band_event_chunks(a);
    events = std::dynamic_pointer_cast<cl::Selection>(object(text_of(a, "events", kBand)));
    if (!events || events->row().value("type", std::string()) != "spans") refuse(kBand, "`events` is a selection of spans on the recording's time line (each span an event)");
    const Json* chunking = recording_chunking(*values);
    if (!chunking) refuse(kBand, "`spectrum` (" + spectrum->name() + ") is not a recording's spectrum made by recording_spectrum: its chunks have no times to place the events");
    const auto spans_source = events->array("values");
    const auto spans = doubles_of(*spans_source);
    const std::int64_t E = static_cast<std::int64_t>(spans.size() / 2);
    if (E < 1) refuse(kBand, "`events` (" + events->name() + ") holds no span");
    const double rate = (*chunking)["rate"].get<double>(), origin = (*chunking)["origin"].get<double>();
    const std::int64_t chunk = (*chunking)["samples_a_chunk"].get<std::int64_t>(), samples = (*chunking)["samples"].get<std::int64_t>();
    // each chunk's own samples [start, stop) in seconds (the last chunk may be short); membership [E x chunks] by the caller's rule: E x chunks comparisons, no arithmetic on data
    Eigen::MatrixXd member = Eigen::MatrixXd::Zero(E, chunks);
    for (std::int64_t t = 0; t < chunks; ++t) {
      const double start = origin + static_cast<double>(t * chunk) / rate, stop = origin + static_cast<double>(std::min((t + 1) * chunk, samples)) / rate, centre = 0.5 * (start + stop);
      for (std::int64_t e = 0; e < E; ++e) {
        const double a0 = spans[static_cast<std::size_t>(2 * e)], a1 = spans[static_cast<std::size_t>(2 * e + 1)];
        const bool in = rule == "centre" ? (centre >= a0 && centre < a1) : rule == "overlapping" ? (start < a1 && stop > a0) : (start >= a0 && stop <= a1);
        if (in) member(e, t) = 1.0;
      }
    }
    for (std::int64_t e = 0; e < E; ++e)
      if (member.row(e).sum() == 0)
        refuse(kBand, "the event " + std::to_string(e) + " of `events` (" + events->name() + ", " + std::to_string(spans[static_cast<std::size_t>(2 * e)]) + " to " +
                          std::to_string(spans[static_cast<std::size_t>(2 * e + 1)]) + ") holds no chunk of the spectrum under `event_chunks` " + rule);
    for (std::int64_t c = 0; c < chunks * width; ++c) rest_of[static_cast<std::size_t>(c)] = c;
    gains.resize(E, chunks * width);
    for (std::int64_t t = 0; t < chunks; ++t) gains.middleCols(t * width, width) = member.col(t) * band_gains;   // placement: the outer product of membership and gains
    rest = chunks * width;
  }
  pr::ProductField out;
  try {
    out = pr::reduceRest(pr::factoredField(std::move(left), std::move(r), std::move(w), std::move(rest_of), rest), gains);
  } catch (const std::invalid_argument& e) { refuse(kBand, e.what()); }
  Made made;
  std::shared_ptr<cl::Manifold> members;
  if (events) {   // the members' line: one point an event, at the event's index (the field lies on M x M x members, the members slowest)
    std::vector<double> at(static_cast<std::size_t>(out.rest));
    for (std::int64_t e = 0; e < out.rest; ++e) at[static_cast<std::size_t>(e)] = static_cast<double>(e);
    members = cl::Manifold::points(cl::memory_source(std::move(at), {out.rest}), spectrum->name() + " band: the events of " + events->name(),
                                   Json{{"name", "cross_spectrum_band members"}}, ids["members"].get<std::string>());
    made.push_back(members);
  }
  made.push_back(spectrum_field(factor, std::move(out), spectrum->name() + (events ? " band, one member an event of " + events->name() : " band"), spectrum->property("unit").is_string() ? spectrum->property("unit").get<std::string>() : std::string(),
                                ids["band"].get<std::string>(), members));
  return made;
}


std::string library_row(const std::string& name) {
  if (name == kBand) return "L-ME04";   // a cross-spectrum summed over a cell (a band is a cell in frequency): coarser reads are sums of the stored draws
  throw std::invalid_argument(name + " is no product operation");
}
std::vector<std::string> roles_of(const std::string& name, const Json& a) {
  if (name != kBand) throw std::invalid_argument(name + " is no product operation");
  return roles_of(a);
}
Json ids_of(const std::string& name, const Json& a) {
  if (name != kBand) throw std::invalid_argument(name + " is no product operation");
  return ids_of(a);
}

bool is_unlisted_operation(const std::string& name) { return name == kBand; }
std::vector<std::string> unlisted_operation_names() { return {kBand}; }
Made unlisted_call(const std::string& name, const Object& object, const Json& a) {
  if (!is_unlisted_operation(name)) throw std::invalid_argument(name + " is not run by this route");
  return band_fields(object, a);
}

// STOPPED HERE (issues #491/#492): cross_spectrum_band is declared (L-ME04) but stays on this route, not the generic one: the route reads an array whole, while the band reads
// only its bins' region of the stored draws (cross_spectrum_band_bytes_read), the events variant reads the PRIVATE chunk partition of the recording spectrum
// (recording_chunking) and the cell variant reads the analysis's time grid. It moves when the route reads a region of an array named by a Selection of a grid.
void bind_implementations() {}

}  // namespace nxr::session::product_operations
