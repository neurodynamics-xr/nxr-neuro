// THE PRODUCT NODES RUN BY THE SESSION'S PIPELINE (geometry.product_*, registered in pipelines/src/product_steps.cpp, realised in session/src/pipeline.cpp through the product makes).
// Synthetic: a flat patch of 5 x 4 vertices stored as a subject's surface with complex draws (a travelling wave of amplitude 1.5) and a real gain field. A definition written here chains
//   product_cross_spectrum -> product_swap, product_diagonal, product_gain, product_laplacian
// and the session runs it (product_phase_current and product_near_diagonal read the factor's NAMED edges, which a stored surface names too, as a complex does: #426):
//   1. every node computed once, its outputs the makes' (the power is the draws' squared magnitudes summed, the swap of the Hermitian spectrum its conjugate);
//   2. run again: every node found by its derivation, nothing computed;
//   3. refused before anything runs: a spectrum asked of a field that is no complex draws.
#include <unistd.h>

#include <cmath>
#include <complex>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>

#include "nxr/io.h"
#include "nxr/io/classes/classes.h"
#include "nxr/io/task/commands.h"
#include "nxr/io/task/handle.h"
#include "nxr/io/classes/object_file.h"
#include "nxr/pipelines/face.h"
#include "nxr/session/pipeline.h"
#include "nxr/session/session.h"

namespace fs = std::filesystem;
namespace cl = nxr::io::classes;
using nxr::io::Json;
namespace task = nxr::io::task;
using cd = std::complex<double>;

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::printf("  CHECK failed: %s @ %s:%d\n", #c, __FILE__, __LINE__); ++failures; } } while (0)

namespace {
// A FACTORED SOURCE WITH WEIGHTS made here (no make produces weights yet): C(x, y) = sum_s w_s z_s(x) conj(z_s(y)), parts `draws` [D x n] and `weights` [D]
class WeightedDraws final : public cl::ArraySource {
 public:
  WeightedDraws(std::vector<std::complex<double>> draws, std::vector<double> weights, std::int64_t n) : z_(std::move(draws)), w_(std::move(weights)), n_(n) {}
  std::vector<std::int64_t> shape() const override { return {n_ * n_}; }
  std::string dtype() const override { return "complex128"; }
  std::vector<std::uint8_t> read(const std::vector<std::int64_t>& start, const std::vector<std::int64_t>& stop) const override {
    std::vector<std::uint8_t> out(static_cast<std::size_t>(16 * (stop[0] - start[0])));
    for (std::int64_t k = start[0]; k < stop[0]; ++k) {
      const std::complex<double> v = value(k % n_, k / n_);
      std::memcpy(out.data() + 16 * static_cast<std::size_t>(k - start[0]), &v, 16);
    }
    return out;
  }
  bool in_memory() const override { return false; }
  std::vector<std::pair<std::string, std::shared_ptr<const cl::ArraySource>>> parts() const override {
    auto held = std::make_shared<std::vector<std::complex<double>>>(z_);
    const void* data = held->data();
    return {{"draws", cl::memory_source(std::shared_ptr<const void>(held, data), data, "complex128", {static_cast<std::int64_t>(w_.size()), n_})},
            {"weights", cl::memory_source(std::vector<double>(w_), {static_cast<std::int64_t>(w_.size())})}};
  }
  std::complex<double> value(std::int64_t x, std::int64_t y) const {
    std::complex<double> v = 0;
    for (std::size_t s = 0; s < w_.size(); ++s) v += w_[s] * z_[s * static_cast<std::size_t>(n_) + static_cast<std::size_t>(x)] * std::conj(z_[s * static_cast<std::size_t>(n_) + static_cast<std::size_t>(y)]);
    return v;
  }

 private:
  std::vector<std::complex<double>> z_;
  std::vector<double> w_;
  std::int64_t n_;
};

const std::int64_t NX = 5, NY = 4, D = 1;   // one draw: a stored complex field has one value a vertex

template <class T>
std::vector<T> values_of(const std::shared_ptr<cl::Instance>& object) {
  const auto bytes = std::dynamic_pointer_cast<cl::Field>(object)->array("values")->read();
  std::vector<T> out(bytes.size() / sizeof(T));
  std::memcpy(out.data(), bytes.data(), bytes.size());
  return out;
}
template <class F>
bool refused(F f) {
  try { f(); } catch (const std::exception& e) { std::printf("  refused: %s\n", e.what()); return true; }
  return false;
}
}  // namespace

int main() {
  const char* tmp = std::getenv("TMPDIR");
  const fs::path root = fs::path(tmp ? tmp : fs::temp_directory_path().string()) / ("nxr_test_pipeline_product_" + std::to_string(::getpid()));
  fs::remove_all(root);
  fs::create_directories(root);
  struct Cleanup { fs::path p; ~Cleanup() { fs::remove_all(p); } } cleanup{root};

  const std::int64_t n = NX * NY;
  std::vector<double> positions;
  std::vector<std::int32_t> faces;
  for (std::int64_t y = 0; y < NY; ++y)
    for (std::int64_t x = 0; x < NX; ++x) positions.insert(positions.end(), {double(x), double(y), 0.0});
  const auto at = [&](std::int64_t x, std::int64_t y) { return static_cast<std::int32_t>(y * NX + x); };
  for (std::int64_t y = 0; y + 1 < NY; ++y)
    for (std::int64_t x = 0; x + 1 < NX; ++x) faces.insert(faces.end(), {at(x, y), at(x + 1, y), at(x + 1, y + 1), at(x, y), at(x + 1, y + 1), at(x, y + 1)});
  std::vector<cd> draws(static_cast<std::size_t>(n * D));
  for (std::int64_t v = 0; v < n; ++v)
    for (std::int64_t k = 0; k < D; ++k) draws[static_cast<std::size_t>(v * D + k)] = 1.5 * std::exp(cd(0, 0.7 * positions[3 * v] - 0.4 * positions[3 * v + 1] + 0.3 * k));

  const std::string folder = (root / "demo").string(), by = "test_pipeline_product";
  task::create_dataset({.dataset = folder, .created_by = by});
  task::create_subject({.dataset = folder, .name = "S1", .created_by = by});
  {
    task::Lease lease = task::open_writing(folder, "S1");
    nxr::io::SubjectWriter s = nxr::io::SubjectWriter::open(*lease, "S1");
    s.compose([&] { nxr::io::add_surface(s, nxr::io::SurfaceOptions{.name = "patch"}, positions, faces); });
  }
  const auto add = [&](const std::string& name, const std::string& type, const std::string& dtype, std::vector<std::int64_t> shape, const void* data, std::size_t bytes) {
    task::AddFieldRequest f;
    f.dataset = folder; f.subject = "S1"; f.name = name; f.manifold = "patch"; f.value_type = type; f.unit = "a.u."; f.created_by = by;
    std::vector<std::uint8_t> raw(bytes);
    std::memcpy(raw.data(), data, bytes);
    f.values = task::ArrayInput::memory(name + ".npy", dtype, std::move(shape), std::move(raw));
    task::add_field(f);
  };
  add("draws", "complex", "float64", {n, 2}, draws.data(), draws.size() * sizeof(cd));   // a complex value is two trailing float64 components
  const std::vector<double> gain(static_cast<std::size_t>(n), 2.0);
  add("gain", "scalar", "float64", {n}, gain.data(), gain.size() * sizeof(double));

  const fs::path yaml = root / "product_chain.yaml";
  {
    std::ofstream out(yaml);
    out << R"(pipeline: product_chain
version: 1
description: a cross-spectrum held as its draws and what is read from it, through the geometry.product_* nodes
scope: subject
inputs:
  draws: {field: any, where: {name: $draws}}
  gain: {field: any, where: {name: $gain}}
parameters:
  draws: {default: draws, meaning: the complex draws, unit: "-"}
  gain: {default: gain, meaning: "a real field on the same manifold, used as both gains and as the eigenvalues", unit: "-"}
steps:
  before:
    - {node: geometry.product_cross_spectrum, in: {draws: draws}, out: [spectrum]}
    - {node: geometry.product_swap, in: {spectrum: spectrum}, out: [swapped]}
    - {node: geometry.product_diagonal, in: {spectrum: spectrum}, out: [power]}
    - {node: geometry.product_gain, in: {spectrum: spectrum, left_gain: gain, right_gain: gain}, out: [gained]}
    - {node: geometry.product_laplacian, in: {spectrum: spectrum, eigenvalues: gain}, out: [laplacian]}
outputs:
  power: {kind: field, name: product power}
  swapped: {kind: field, name: product swapped}
  gained: {kind: field, name: product gained}
  laplacian: {kind: field, name: product laplacian}
)";
  }

  const auto subject = cl::Dataset::open(folder)->subject("S1");
  const nxr::session::PipelineRun first = nxr::session::run_pipeline(subject, yaml.string(), Json::object());
  CHECK(first.found.empty() && first.computed.size() == 5);
  {
    const auto again = cl::Dataset::open(folder)->subject("S1");
    const auto power = values_of<double>(again->field(first.names.at("power")));
    double worst = 0;
    for (const double p : power) worst = std::max(worst, std::abs(p - 2.25));
    std::printf("  the session's power: %zu cells, worst difference from the draws' squared magnitudes %.2e\n", power.size(), worst);
    CHECK(power.size() == static_cast<std::size_t>(n) && worst < 1e-12);
    const auto swapped = values_of<cd>(again->field(first.names.at("swapped")));
    CHECK(swapped.size() == static_cast<std::size_t>(n * n));
  }
  // run again: what it gives back found by its derivation, nothing computed
  const nxr::session::PipelineRun second = nxr::session::run_pipeline(cl::Dataset::open(folder)->subject("S1"), yaml.string(), Json::object());
  CHECK(second.computed.empty() && second.found.size() == 4);   // the steps that make what it gives back; the intermediates are recipes, not visited
  // the two nodes that read the factor's named edges run on a stored surface, which names its edges (#426): the distinct vertex pairs of its faces, tail the lower vertex
  for (const char* node : {"geometry.product_phase_current", "geometry.product_near_diagonal"}) {
    const fs::path edge_yaml = root / (std::string(node).substr(9) + ".yaml");
    std::ofstream(edge_yaml) << "pipeline: " << std::string(node).substr(9) << "\nversion: 1\ndescription: one node that reads the named edges\nscope: subject\ninputs:\n  draws: {field: any, where: {name: draws}}\n"
                             << "steps:\n  before:\n    - {node: geometry.product_cross_spectrum, in: {draws: draws}, out: [spectrum]}\n    - {node: " << node
                             << ", in: {spectrum: spectrum}, " << (std::string(node).find("near") != std::string::npos ? "with: {rings: 1}, out: [pairs, values]" : "out: [current]") << "}\noutputs:\n  spectrum: {kind: field, name: edge spectrum}\n";
    bool ran = false;
    try { ran = !nxr::session::run_pipeline(cl::Dataset::open(folder)->subject("S1"), edge_yaml.string(), Json::object()).computed.empty(); } catch (const std::exception& e) { std::printf("  refused: %s\n", e.what()); }
    CHECK(ran);
  }
  // an optional input named by a parameter that is null binds nothing (#399): `right_draws` is absent, the spectrum Hermitian; the subject holds fields it could wrongly bind
  {
    const fs::path optional_yaml = root / "optional_right.yaml";
    std::ofstream(optional_yaml) << "pipeline: optional_right\nversion: 1\ndescription: an optional input named by a parameter that defaults to null\nscope: subject\ninputs:\n"
                                 << "  draws: {field: any, where: {name: draws}}\n  right_draws: {field: any, where: {name: $right}, required: false}\n"
                                 << "parameters:\n  right: {default: null, meaning: \"the second draws, by name; none: the first alone\", unit: \"-\"}\n"
                                 << "steps:\n  before:\n    - {node: geometry.product_cross_spectrum, in: {draws: draws, right_draws: right_draws}, out: [spectrum]}\n"
                                 << "outputs:\n  spectrum: {kind: field, name: optional spectrum}\n";
    const auto run = nxr::session::run_pipeline(cl::Dataset::open(folder)->subject("S1"), optional_yaml.string(), Json::object());
    const auto values = values_of<cd>(cl::Dataset::open(folder)->subject("S1")->field(run.names.at("spectrum")));
    double asymmetry = 0;
    for (std::int64_t x = 0; x < n; ++x)
      for (std::int64_t y = 0; y < n; ++y) asymmetry = std::max(asymmetry, std::abs(values[static_cast<std::size_t>(x * n + y)] - std::conj(values[static_cast<std::size_t>(y * n + x)])));
    CHECK(values.size() == static_cast<std::size_t>(n * n) && asymmetry < 1e-12);
    // THE FACTORED LAYOUT (#427): the spectrum is kept as its draws [D x n] (16 n D bytes), never as its n x n values; read back, its values sum the draws
    const auto kept = std::dynamic_pointer_cast<cl::Field>(cl::Dataset::open(folder)->subject("S1")->field(run.names.at("spectrum")));
    std::vector<std::string> parts;   // the parts the stored values are read from
    for (const auto& [part, source] : kept->array("values")->parts()) parts.push_back(part);
    CHECK(kept->row().value("layout", std::string()) == "factored" && parts == std::vector<std::string>{"draws"});
    const auto kept_draws = kept->array("draws");
    CHECK(kept_draws->shape() == (std::vector<std::int64_t>{D, n}) && kept_draws->dtype() == "complex128");
    double worst = 0;
    for (std::int64_t x = 0; x < n; ++x)
      for (std::int64_t y = 0; y < n; ++y) {
        cd expected = 0;
        for (std::int64_t k = 0; k < D; ++k) expected += draws[static_cast<std::size_t>(x * D + k)] * std::conj(draws[static_cast<std::size_t>(y * D + k)]);
        worst = std::max(worst, std::abs(values[static_cast<std::size_t>(x + n * y)] - expected));
      }
    std::printf("  the factored spectrum read back: parts %zu, worst difference from the sum of the draws %.2e\n", parts.size(), worst);
    CHECK(worst < 1e-12);
  }
  // the factored layout of a field that is not Hermitian (two different draws): kept as `draws` and `right_draws`, read back as C(x, y) = l(x) conj(r(y))
  {
    std::vector<cd> other(draws.size());
    for (std::size_t k = 0; k < other.size(); ++k) other[k] = std::conj(draws[k]) * cd(0.5, 0.25 * double(k % 3));
    add("draws right", "complex", "float64", {n, 2}, other.data(), other.size() * sizeof(cd));
    const fs::path optional_yaml = root / "optional_right.yaml";
    const auto run = nxr::session::run_pipeline(cl::Dataset::open(folder)->subject("S1"), optional_yaml.string(), Json{{"right", "draws right"}});
    const auto kept = std::dynamic_pointer_cast<cl::Field>(cl::Dataset::open(folder)->subject("S1")->field(run.names.at("spectrum")));
    CHECK(kept->row().value("layout", std::string()) == "factored" && kept->array("values")->parts().size() == 2 &&
          kept->array("values")->parts()[1].first == "right_draws");
    const auto values = values_of<cd>(kept);
    double worst = 0;
    for (std::int64_t x = 0; x < n; ++x)
      for (std::int64_t y = 0; y < n; ++y)
        worst = std::max(worst, std::abs(values[static_cast<std::size_t>(x + n * y)] - draws[static_cast<std::size_t>(x)] * std::conj(other[static_cast<std::size_t>(y)])));
    std::printf("  the factored spectrum with right draws read back: worst difference %.2e\n", worst);
    CHECK(values.size() == static_cast<std::size_t>(n * n) && worst < 1e-12);
  }
  // #427: a cross-spectrum a LATER run finds by its derivation reads back as a field on a product, and the step after it accepts it. One definition, run twice: its outputs first name only
  // the spectrum (the gain is computed from the spectrum made in memory, and not kept), then the gain too (the spectrum is found, the gain is computed from the spectrum as the store gives it back)
  {
    const std::vector<double> gain_again(static_cast<std::size_t>(n), 3.0);
    add("gain again", "scalar", "float64", {n}, gain_again.data(), gain_again.size() * sizeof(double));
    const fs::path later_yaml = root / "later_gain.yaml";
    const auto definition = [&](bool with_gain) {
      std::ofstream(later_yaml, std::ios::trunc) << "pipeline: later_gain\nversion: 1\ndescription: a gain of a cross-spectrum\nscope: subject\ninputs:\n"
                                << "  draws: {field: any, where: {name: draws}}\n  gain: {field: any, where: {name: \"gain again\"}}\n"
                                << "steps:\n  before:\n    - {node: geometry.product_cross_spectrum, in: {draws: draws}, out: [spectrum]}\n"
                                << "    - {node: geometry.product_gain, in: {spectrum: spectrum, left_gain: gain, right_gain: gain}, out: [gained]}\n"
                                << "outputs:\n  spectrum: {kind: field, name: later spectrum}\n" << (with_gain ? "  gained: {kind: field, name: later gained}\n" : "");
    };
    definition(false);
    const auto first_later = nxr::session::run_pipeline(cl::Dataset::open(folder)->subject("S1"), later_yaml.string(), Json::object());
    CHECK(first_later.computed.size() == 1 && first_later.names.count("spectrum") == 1);   // the gain, given back by nothing, is not computed (lazily)
    definition(true);
    nxr::session::PipelineRun later;
    try { later = nxr::session::run_pipeline(cl::Dataset::open(folder)->subject("S1"), later_yaml.string(), Json::object()); }
    catch (const std::exception& e) { std::printf("  refused: %s\n", e.what()); CHECK(false); }
    CHECK(later.found.size() == 1 && later.computed.size() == 1);   // the spectrum found, the gain computed
    if (later.names.count("gained")) {
      const auto gained = values_of<cd>(cl::Dataset::open(folder)->subject("S1")->field(later.names.at("gained")));
      CHECK(gained.size() == static_cast<std::size_t>(n * n) && std::abs(gained[0] - cd(9 * 2.25, 0)) < 1e-9);   // 3 x 3 x |1.5|^2 on the first cell (0, 0)
    }
  }
  // THE STORE OPTION (store: subject | session | run; the default: the outputs to the subject, the intermediates held for the run). A two-step definition, cross-spectrum then
  // gain, giving back the gain only: by default the gain is written and the spectrum it was made from kept as a RECIPE (rows and derivation, no array); a second run finds the
  // gain and computes nothing; held for the run, nothing is written; the intermediates written, the spectrum is written; held in a session, the second run finds it in play
  // and the session's store writes it with its derivation; the ids are the same whatever the option; a name the definition does not make, an object file and `session`
  // without a session are refused
  {
    const fs::path option_yaml = root / "store_option.yaml";
    std::ofstream(option_yaml) << "pipeline: store_option\nversion: 1\ndescription: a gain of a cross-spectrum\nscope: subject\ninputs:\n"
                               << "  draws: {field: any, where: {name: draws}}\n  gain: {field: any, where: {name: $gain}}\nparameters:\n  gain: null\n"
                               << "steps:\n  before:\n    - {node: geometry.product_cross_spectrum, in: {draws: draws}, out: [spectrum]}\n"
                               << "    - {node: geometry.product_gain, in: {spectrum: spectrum, left_gain: gain, right_gain: gain}, out: [gained]}\n"
                               << "outputs:\n  gained: {kind: field, name: \"option gained {gain}\"}\n";
    const fs::path package = fs::path(folder) / "S1.nxr.zarr";
    const auto state = [&](const std::string& id) {
      auto store = nxr::io::ObjectStore::open(package / "store.sqlite", true);
      const auto s = store.stored_state(id);
      store.close();
      return s ? nxr::io::text(*s) : std::string("absent");
    };
    for (const char* g : {"gain one", "gain two", "gain three", "gain four", "gain five"}) {
      const std::vector<double> values(static_cast<std::size_t>(n), 2.0);
      add(g, "scalar", "float64", {n}, values.data(), values.size() * sizeof(double));
    }
    const auto run = [&](const char* gain, const Json& store, nxr::session::Session* session = nullptr) {
      return nxr::session::run_pipeline(cl::Dataset::open(folder)->subject("S1"), option_yaml.string(), Json{{"gain", gain}}, "", {}, nxr::io::StoreOptions::from_json(store), session);
    };
    // 1. the default
    const auto one = run("gain one", Json());
    const std::string spectrum_id = [&] { for (const auto& e : one.stored) if (e["name"] == "store_option: spectrum") return e["id"].get<std::string>(); return std::string(); }();
    CHECK(one.computed.size() == 2 && !spectrum_id.empty());
    CHECK(state(one.outputs.at("gained")->id()) == "written" && state(spectrum_id) == "recipe");
    CHECK(!fs::exists(package / "objects" / spectrum_id));   // a recipe: no array written
    const auto one_again = run("gain one", Json());
    CHECK(one_again.computed.empty() && one_again.found.size() == 1);
    CHECK(one_again.outputs.at("gained")->id() == one.outputs.at("gained")->id());
    // MISSING: a run reading the spectrum, which is a recipe (not written): refused, naming its recipe and its bytes, under `missing: refuse`; made again from its
    // derivation under `recompute` (the default), under the same id, held for the run (its recipe stays), said with its recipe and bytes
    {
      const fs::path reader_yaml = root / "recipe_reader.yaml";
      std::ofstream(reader_yaml) << "pipeline: recipe_reader\nversion: 1\ndescription: the power of a cross-spectrum kept as a recipe\nscope: subject\ninputs:\n"
                                 << "  spectrum: {field: any, where: {name: \"store_option: spectrum\"}}\nsteps:\n  before:\n"
                                 << "    - {node: geometry.product_diagonal, in: {spectrum: spectrum}, out: [power]}\noutputs:\n  power: {kind: field, name: \"recipe power\"}\n";
      std::string refusal;
      try { nxr::session::run_pipeline(cl::Dataset::open(folder)->subject("S1"), reader_yaml.string(), Json::object(), "", {}, {}, nullptr, nxr::io::Missing::refuse); }
      catch (const std::exception& e) { refusal = e.what(); }
      std::printf("  missing refuse: %s\n", refusal.c_str());
      CHECK(refusal.find("was not written") != std::string::npos && refusal.find("product_cross_spectrum") != std::string::npos && refusal.find("bytes") != std::string::npos);
      CHECK(state(one.outputs.at("gained")->id()) == "written");   // nothing computed or written by the refused run
      const auto reread = nxr::session::run_pipeline(cl::Dataset::open(folder)->subject("S1"), reader_yaml.string(), Json::object());
      std::printf("  missing recompute: %s\n", reread.recomputed.dump().c_str());
      CHECK(reread.recomputed.size() == 1 && reread.computed.size() == 1);
      if (reread.recomputed.size() == 1) CHECK(reread.recomputed[0]["id"] == spectrum_id);
      CHECK(state(spectrum_id) == "recipe" && !fs::exists(package / "objects" / spectrum_id));   // held for the run: its recipe stays
    }
    // THE NODE THAT MADE EACH OBJECT is kept with it (outside its id): the written gain's and the recipe spectrum's
    {
      auto store = nxr::io::ObjectStore::open(package / "store.sqlite", true);
      const auto gained_kept = store.object(one.outputs.at("gained")->id());
      const auto spectrum_kept = store.object(spectrum_id);
      store.close();
      CHECK(gained_kept && gained_kept->node == "geometry.product_gain");
      CHECK(spectrum_kept && spectrum_kept->node == "geometry.product_cross_spectrum");
    }
    // THE SESSION'S READ OF A RECIPE follows its `missing`: refused (naming the recipe and its bytes), or made again under the same id and held (its recipe stays)
    std::vector<cd> remade_values;
    {
      nxr::session::Session session;
      CHECK(session.run("open_subject", {{"dataset", folder}, {"subject", "S1"}}).applied());
      session.set_missing(nxr::io::Missing::refuse);
      std::string refusal;
      try { session.object(spectrum_id); } catch (const std::exception& e) { refusal = e.what(); }
      std::printf("  session read, missing refuse: %s\n", refusal.c_str());
      CHECK(refusal.find("was not written") != std::string::npos && refusal.find("product_cross_spectrum") != std::string::npos && refusal.find("bytes") != std::string::npos);
      session.set_missing(nxr::io::Missing::recompute);
      const auto remade = session.object(spectrum_id);
      CHECK(remade && remade->id() == spectrum_id);
      if (remade) remade_values = values_of<cd>(remade);
      CHECK(!remade_values.empty() && session.object(spectrum_id) == remade);   // held: the same object read again
      CHECK(state(spectrum_id) == "recipe" && !fs::exists(package / "objects" / spectrum_id));
    }
    // THE FACE'S READ OF A RECIPE is refused, naming its recipe and pointing to the session's read (a face computes nothing)
    {
      nxr::pipelines::face::ReadNodeRequest request;
      request.dataset = folder;
      request.subject = "S1";
      request.name = "store_option: spectrum";
      std::string refusal;
      try { nxr::pipelines::face::read_field(request); } catch (const std::exception& e) { refusal = e.what(); }
      std::printf("  face read of a recipe: %s\n", refusal.c_str());
      CHECK(refusal.find("kept as a recipe") != std::string::npos && refusal.find("product_cross_spectrum") != std::string::npos &&
            refusal.find("bytes") != std::string::npos && refusal.find("Session::object") != std::string::npos);
    }
    // 2. held for the run: nothing written, the same ids
    const auto two = run("gain two", Json{{"default", "run"}});
    CHECK(two.computed.size() == 2 && state(two.outputs.at("gained")->id()) == "absent");
    for (const auto& e : two.stored) CHECK(e["state"] == "held");
    const auto two_written = run("gain two", Json());
    CHECK(two_written.outputs.at("gained")->id() == two.outputs.at("gained")->id() && two_written.computed.size() == 2);
    // 3. the intermediates written: the spectrum too
    const auto three = run("gain three", Json{{"intermediates", "subject"}});
    for (const auto& e : three.stored) CHECK(e["state"] == "written");
    CHECK(three.stored.size() == 2);
    CHECK(state(spectrum_id) == "written");   // the recipe filled in place: the values made again by the session's read are the ones written now
    CHECK(values_of<cd>(cl::Dataset::open(folder)->subject("S1")->field(spectrum_id)) == remade_values);
    // 4. held in a session: found in play by the next run of that session; the session's store writes it with its derivation, found then in the store
    {
      nxr::session::Session session;
      CHECK(session.run("open_subject", {{"dataset", folder}, {"subject", "S1"}}).applied());
      const auto four = run("gain four", Json{{"default", "session"}}, &session);   // the spectrum found (3 wrote it), the gain computed
      const std::string id = four.outputs.at("gained")->id();
      CHECK(four.computed.size() == 1 && state(id) == "absent" && session.in_play(id) != nullptr);
      const auto four_again = run("gain four", Json{{"default", "session"}}, &session);
      CHECK(four_again.computed.empty() && four_again.found.size() == 1 && four_again.outputs.at("gained")->id() == id);
      const auto kept = session.run("store", {{"id", id}, {"name", "option gained gain four"}});
      CHECK(kept.applied());
      if (!kept.applied()) std::printf("  %s\n", kept.result.c_str());
      CHECK(state(id) == "written");
      CHECK(session.derivations().size() == 1);   // the gain: the spectrum was found (written by 3)
    }
    const auto four_later = run("gain four", Json());   // a new run, no session: found in the store
    CHECK(four_later.computed.empty() && four_later.found.size() == 1);
    // 5. refused before anything is computed
    auto refused = [](auto&& f) { try { f(); } catch (const std::exception& e) { std::printf("  refused: %s\n", e.what()); return true; } return false; };
    CHECK(refused([&] { run("gain one", Json{{"no_such", "run"}}); }));
    CHECK(refused([&] { run("gain one", Json{{"default", "file:/x.field.zarr"}}); }));   // a file holds one object: named, never a default
    // 6. an OBJECT FILE: the output written by save_object at the path, not into the subject; read back with the same id and values
    {
      const fs::path file = root / "gain-five.field.zarr";
      const auto three = run("gain five", Json{{"gained", "file:" + file.string()}});
      bool in_file = false;
      for (const auto& e : three.stored) in_file = in_file || (e["name"] == "gained" && e["state"] == "file");
      CHECK(in_file && fs::exists(file / "zarr.json"));
      CHECK(state(three.outputs.at("gained")->id()) == "absent");   // not into the subject
      const auto back = std::dynamic_pointer_cast<cl::Field>(cl::open_object(file));
      CHECK(back && back->id() == three.outputs.at("gained")->id());
      if (back) CHECK(values_of<cd>(back) == values_of<cd>(three.outputs.at("gained")));
    }
    CHECK(refused([&] { run("gain one", Json{{"gained", "session"}}); }));
  }
  // SESSION::STORE of a made cross-spectrum: kept as its factored layout (draws), never dense; read back, its values the sum of the draws
  {
    nxr::session::Session session;
    CHECK(session.run("open_subject", {{"dataset", folder}, {"subject", "S1"}}).applied());
    const std::string draws_id = cl::Dataset::open(folder)->subject("S1")->field("draws")->id();
    const auto cross = session.run("cross_spectrum", {{"draws", draws_id}});
    CHECK(cross.applied());
    if (!cross.applied()) std::printf("  %s\n", cross.result.c_str());
    else {
      const std::string id = cross.arguments["made"]["spectrum"].get<std::string>();
      const auto stored = session.run("store", {{"id", id}, {"name", "session spectrum"}});
      CHECK(stored.applied());
      if (!stored.applied()) std::printf("  %s\n", stored.result.c_str());
      const auto kept = std::dynamic_pointer_cast<cl::Field>(cl::Dataset::open(folder)->subject("S1")->field("session spectrum"));
      const auto parts = kept->array("values")->parts();
      CHECK(kept->row().value("layout", std::string()) == "factored" && parts.size() == 1 && parts[0].first == "draws");
      const auto values = values_of<cd>(kept);
      double worst = 0;
      for (std::int64_t x = 0; x < n; ++x)
        for (std::int64_t y = 0; y < n; ++y) worst = std::max(worst, std::abs(values[static_cast<std::size_t>(x + n * y)] - draws[static_cast<std::size_t>(x)] * std::conj(draws[static_cast<std::size_t>(y)])));
      std::printf("  Session::store, factored: worst difference %.2e\n", worst);
      CHECK(values.size() == static_cast<std::size_t>(n * n) && worst < 1e-12);
    }
  }
  // WEIGHTS, AND AN OBJECT FILE: a factored field with weights round-trips through an object file (its parts carried, no dense values) and the store
  // (Session::store), and a later operation (the diagonal pullback) reads the weighted draws back: the power sum_s w_s |z_s(x)|^2
  {
    const std::int64_t draws_count = 3;
    std::vector<cd> z(static_cast<std::size_t>(draws_count * n));
    for (std::int64_t s = 0; s < draws_count; ++s)
      for (std::int64_t x = 0; x < n; ++x) z[static_cast<std::size_t>(s * n + x)] = (1.0 + 0.5 * double(s)) * std::exp(cd(0, 0.3 * double(x) + 0.7 * double(s)));
    const std::vector<double> w{0.5, 2.0, 0.25};
    const auto source = std::make_shared<const WeightedDraws>(z, w, n);
    const auto patch = cl::Dataset::open(folder)->subject("S1")->manifold("patch");
    const auto product = cl::product({patch, patch});
    const auto made = cl::Field::made(product, source, "weighted spectrum", "complex", "a.u.^2");
    CHECK(made->row().value("layout", std::string()) == "factored");
    const auto worst_of = [&](const std::shared_ptr<cl::Field>& f) {
      const auto values = values_of<cd>(f);
      if (values.size() != static_cast<std::size_t>(n * n)) return 1e300;
      double worst = 0;
      for (std::int64_t x = 0; x < n; ++x)
        for (std::int64_t y = 0; y < n; ++y) worst = std::max(worst, std::abs(values[static_cast<std::size_t>(x + n * y)] - source->value(x, y)));
      return worst;
    };
    // the object file: its arrays are the parts, never the n x n values
    const fs::path file = root / "weighted.field.zarr";
    const Json saved = cl::save_object(*made, file);
    CHECK(!fs::exists(file / "values") && fs::exists(file / "draws") && fs::exists(file / "weights"));
    const auto opened = std::dynamic_pointer_cast<cl::Field>(cl::open_object(file));
    const double from_file = opened ? worst_of(opened) : 1e300;
    std::printf("  object file with weights: worst difference %.2e\n", from_file);
    CHECK(opened && opened->array("values")->parts().size() == 2 && from_file < 1e-12);
    // the store, then a later operation on the stored field
    nxr::session::Session session;
    CHECK(session.run("open_subject", {{"dataset", folder}, {"subject", "S1"}}).applied());
    session.put_made(made);
    const auto stored = session.run("store", {{"id", made->id()}, {"name", "weighted spectrum"}});
    CHECK(stored.applied());
    if (!stored.applied()) std::printf("  %s\n", stored.result.c_str());
    const auto kept = std::dynamic_pointer_cast<cl::Field>(cl::Dataset::open(folder)->subject("S1")->field("weighted spectrum"));
    const auto parts = kept->array("values")->parts();
    const double from_store = worst_of(kept);
    std::printf("  stored with weights: worst difference %.2e\n", from_store);
    CHECK(parts.size() == 2 && parts[1].first == "weights" && from_store < 1e-12);
    nxr::session::Session later;
    CHECK(later.run("open_subject", {{"dataset", folder}, {"subject", "S1"}}).applied());
    const auto power = later.run("diagonal_pullback", {{"spectrum", kept->id()}});
    CHECK(power.applied());
    if (!power.applied()) std::printf("  %s\n", power.result.c_str());
    else {
      const auto p = values_of<double>(later.object(power.arguments["made"]["power"].get<std::string>()));
      double worst = 0;
      for (std::int64_t x = 0; x < n; ++x) worst = std::max(worst, std::abs(p[static_cast<std::size_t>(x)] - source->value(x, x).real()));
      std::printf("  power of the stored weighted draws: worst difference %.2e\n", worst);
      CHECK(p.size() == static_cast<std::size_t>(n) && worst < 1e-12);
    }
  }
  {
    // A HELD OBJECT A PIPELINE MADE, STORED LATER (the store option `session`): the session's store keeps its derivation, so a later run finds it by its derivation;
    // an object made in memory with no derivation is stored as before and found by none
    const auto on = cl::Manifold::line(7, 0.5, "s", 0, "held line");
    nxr::io::Derivation der;
    der.operator_id = nxr::io::library_operator("L-M28").id();
    der.inputs["on"] = {on->id()};
    der.parameters = Json{{"scale", 2}};
    const auto held = cl::Field::made(on, cl::memory_source(std::vector<double>{1, 2, 3, 4, 5, 6, 7}, {7}), "held values", "scalar", "", nxr::io::made_id(der.id(), "values"));
    const auto plain = cl::Field::made(on, cl::memory_source(std::vector<double>{7, 6, 5, 4, 3, 2, 1}, {7}), "plain values");
    nxr::session::Session session;
    session.derivations().remember(held->id(), der, "values");   // what a run given this session records; released with the session
    CHECK(session.run("open_subject", {{"dataset", folder}, {"subject", "S1"}}).applied());
    session.put_made(on);
    session.put_made(held);
    session.put_made(plain);
    const auto a = session.run("store", {{"id", held->id()}, {"name", "held values"}});
    const auto b = session.run("store", {{"id", plain->id()}, {"name", "plain values"}});
    CHECK(a.applied() && b.applied());
    if (!a.applied()) std::printf("  %s\n", a.result.c_str());
    if (!b.applied()) std::printf("  %s\n", b.result.c_str());
    const auto found = cl::Dataset::open(folder)->subject("S1")->made_by(der.id(), "values");
    CHECK(found && found->id() == held->id());
    nxr::io::Derivation other = der;
    other.parameters = Json{{"scale", 3}};
    CHECK(!cl::Dataset::open(folder)->subject("S1")->made_by(other.id(), "values"));
  }
  // THE LIST PORT (geometry.product_complex): `factors` takes any number of manifolds, wired `factors.0`, `factors.1`, ... in the list's order. A disk (the patch) times itself: five degrees,
  // its Betti numbers those of a point (1 0 0 0 0), the product's cells counted by degree as the factors' counts convolved, d d zero; run again, every output found by its derivation
  {
    const fs::path list_yaml = root / "product_list.yaml";
    std::ofstream(list_yaml) << "pipeline: product_list\nversion: 1\ndescription: the product complex of a list of manifolds\nscope: subject\ninputs:\n"
                             << "  left: {manifold: surface, where: {name: patch}}\n  right: {manifold: surface, where: {name: patch}}\n"
                             << "steps:\n  before:\n    - {node: geometry.product_complex, in: {factors.0: left, factors.1: right}, out: [degrees, cells, betti, residual]}\n"
                             << "outputs:\n  betti: {kind: field, name: list betti}\n  cells: {kind: field, name: list cells}\n  residual: {kind: field, name: list residual}\n";
    nxr::session::PipelineRun listed;
    try { listed = nxr::session::run_pipeline(cl::Dataset::open(folder)->subject("S1"), list_yaml.string(), Json::object()); }
    catch (const std::exception& e) { std::printf("  refused: %s\n", e.what()); CHECK(false); }
    CHECK(listed.computed.size() == 1 && listed.names.count("betti") == 1 && listed.names.count("cells") == 1);
    if (listed.names.count("betti") && listed.names.count("cells") && listed.names.count("residual")) {
      const auto again = cl::Dataset::open(folder)->subject("S1");
      const auto betti = values_of<std::int64_t>(again->field(listed.names.at("betti")));
      CHECK(betti == (std::vector<std::int64_t>{1, 0, 0, 0, 0}));
      const auto cells = values_of<std::int64_t>(again->field(listed.names.at("cells")));
      const std::int64_t V = NX * NY, E = (NX - 1) * NY + NX * (NY - 1) + (NX - 1) * (NY - 1), F = 2 * (NX - 1) * (NY - 1);
      const std::vector<std::int64_t> want{V * V, 2 * V * E, 2 * V * F + E * E, 2 * E * F, F * F};
      CHECK(cells == want);
      for (const double r : values_of<double>(again->field(listed.names.at("residual")))) CHECK(r == 0.0);
    }
    const auto second_list = nxr::session::run_pipeline(cl::Dataset::open(folder)->subject("S1"), list_yaml.string(), Json::object());
    CHECK(second_list.computed.empty() && second_list.found.size() == 1);
  }
  // refused: draws that are not complex
  CHECK(refused([&] { nxr::session::run_pipeline(cl::Dataset::open(folder)->subject("S1"), yaml.string(), Json{{"draws", "gain"}}); }));
  std::printf(failures ? "FAIL test_pipeline_product (%d)\n" : "PASS test_pipeline_product\n", failures);
  return failures ? 1 : 0;
}
