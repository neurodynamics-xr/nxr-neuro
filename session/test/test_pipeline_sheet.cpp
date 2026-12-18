// THE SHEET DETECTOR RUN BY THE SESSION (pipelines/definitions/sheet_detection.yaml, nodes realised in session/src/pipeline.cpp, makes in session/src/makes_lattice.cpp). Synthetic: a 24^3 volume of 1 mm voxels
// holding a curved dark sheet 1 mm wide, stored as a subject's volume and field (the phantom of compute/test/golden/gen_sheet_detector.py).
//   1. run by the session: the positions are the golden's exactly (the gap-width study's formulas in numpy), the congruency and width agree (1e-8, 1e-6); the mean width at the ridge is near the sheet's;
//   2. run again: every node found by its derivation, nothing computed;
//   3. refused before anything runs: a parameter the definition lacks, a read lattice with fewer points than the volume.
#include <unistd.h>

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <tuple>

#include "check.h"
#include "nxr/io/classes/classes.h"
#include "nxr/io/task/commands.h"
#include "nxr/session/pipeline.h"

namespace fs = std::filesystem;
namespace cl = nxr::io::classes;
using nxr::io::Json;
namespace task = nxr::io::task;

namespace {
std::vector<double> doubles(const std::shared_ptr<cl::Instance>& object) {
  const auto a = std::dynamic_pointer_cast<cl::Field>(object)->array("values");
  const auto bytes = a->read();
  std::vector<double> out(static_cast<std::size_t>(a->size()));
  if (a->dtype() == "float64") std::memcpy(out.data(), bytes.data(), bytes.size());
  else if (a->dtype() == "int32") for (std::size_t k = 0; k < out.size(); ++k) { std::int32_t v; std::memcpy(&v, bytes.data() + 4 * k, 4); out[k] = v; }
  else if (a->dtype() == "float32") for (std::size_t k = 0; k < out.size(); ++k) { float v; std::memcpy(&v, bytes.data() + 4 * k, 4); out[k] = v; }
  else throw std::runtime_error("dtype " + a->dtype());
  return out;
}
}  // namespace

int main() {
  const char* tmp = std::getenv("TMPDIR");
  const fs::path root = fs::path(tmp ? tmp : fs::temp_directory_path().string()) / ("nxr_test_pipeline_sheet_" + std::to_string(::getpid()));
  fs::remove_all(root);
  fs::create_directories(root);
  struct Cleanup { fs::path p; ~Cleanup() { fs::remove_all(p); } } cleanup{root};

  // the golden's phantom
  std::ifstream in(std::string(NXR_TEST_GOLDEN_DIR) + "/sheet_detector_golden.txt");
  CHECK(in.good());
  double width = 0, centre = 0, bend = 0, sigma_b = 0, reference_sigma = 0;
  std::map<std::tuple<int, int, int>, std::array<double, 3>> golden;
  for (std::string line; std::getline(in, line);) {
    std::istringstream words(line);
    std::string head, t;
    words >> head;
    if (head == "#") {
      std::string a;
      words >> a;
      int n, r;
      if (a == "counts") words >> n >> t >> r >> t >> width >> t >> centre >> t >> bend >> t >> sigma_b >> t >> reference_sigma;
    } else if (head == "p") {
      int i, j, k;
      double pc, sc, w;
      words >> i >> j >> k >> pc >> sc >> w;
      golden[{i, j, k}] = {pc, sc, w};
    }
  }
  std::vector<double> values(24 * 24 * 24);
  const double s = std::sqrt(2.0) * sigma_b;
  for (int i = 0; i < 24; ++i)
    for (int j = 0; j < 24; ++j)
      for (int k = 0; k < 24; ++k) {
        const double c = centre + bend * std::sin(2 * 3.14159265358979323846 * j / 24.0), a = c - width / 2, b = c + width / 2;
        values[static_cast<std::size_t>((i * 24 + j) * 24 + k)] = 0.62 + (0.20 - 0.62) * 0.5 * (std::erf((i - a) / s) - std::erf((i - b) / s));
      }
  const std::string folder = (root / "demo").string(), by = "test_pipeline_sheet";
  task::create_dataset({.dataset = folder, .created_by = by});
  task::create_subject({.dataset = folder, .name = "S1", .created_by = by});
  {
    task::AddVolumeRequest v;
    v.dataset = folder; v.subject = "S1"; v.name = "t1 lattice"; v.created_by = by; v.shape = {24, 24, 24};
    v.voxel_to_mm_values = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    task::add_volume(v);
    task::AddFieldRequest f;
    f.dataset = folder; f.subject = "S1"; f.name = "t1"; f.manifold = "t1 lattice"; f.unit = "a.u."; f.created_by = by;
    std::vector<std::uint8_t> bytes(values.size() * sizeof(double));
    std::memcpy(bytes.data(), values.data(), bytes.size());
    f.values = task::ArrayInput::memory("t1.npy", "float64", {24 * 24 * 24}, std::move(bytes));
    task::add_field(f);
  }

  const Json given{{"volume", "t1 lattice"}, {"field", "t1"}, {"read_shape", Json::array({48, 48, 48})}};
  const auto subject = cl::Dataset::open(folder)->subject("S1");
  const nxr::session::PipelineRun first = nxr::session::run_pipeline(subject, "sheet_detection", given);
  CHECK(first.found.empty() && first.computed.size() == 10);
  {
    const auto again = cl::Dataset::open(folder)->subject("S1");
    const auto position = doubles(again->field(first.names.at("position")));
    const auto congruency = doubles(again->field(first.names.at("congruency")));
    const auto measured = doubles(again->field(first.names.at("width")));
    std::int64_t found = 0, missing = 0, extra = 0;
    double worst_congruency = 0, worst_width = 0, mean_width = 0;
    for (int i = 0; i < 48; ++i)
      for (int j = 0; j < 48; ++j)
        for (int k = 0; k < 48; ++k) {
          const std::size_t v = static_cast<std::size_t>((i * 48 + j) * 48 + k);
          const auto g = golden.find({i, j, k});
          const bool here = position[v] > 0.5;
          if (here) ++found;
          if (here && g == golden.end()) ++extra;
          if (!here && g != golden.end()) ++missing;
          if (here && g != golden.end()) {
            worst_congruency = std::max(worst_congruency, std::abs(congruency[v] - g->second[0]));
            worst_width = std::max(worst_width, std::abs(measured[v] - g->second[2]));
            mean_width += measured[v];
          }
        }
    std::printf("  the session's sheets: %lld positions, %lld missing, %lld extra, congruency within %.2e, width within %.2e, mean width %.3f (the sheet's %.3f)\n", static_cast<long long>(found),
                static_cast<long long>(missing), static_cast<long long>(extra), worst_congruency, worst_width, mean_width / static_cast<double>(found), width);
    CHECK(found > 100 && missing == 0 && extra == 0);
    CHECK(worst_congruency < 1e-8 && worst_width < 1e-6);
    CHECK(std::abs(mean_width / static_cast<double>(found) - width) < 0.1);
    const Json made = again->field(first.names.at("width"))->derivation();
    CHECK(made.value("operation", std::string()) == "L-ME20");
  }
  // run again: every output found under its derivation, nothing computed; nothing between steps was stored (the clipped volume, the spectra, the banks)
  const nxr::session::PipelineRun second = nxr::session::run_pipeline(cl::Dataset::open(folder)->subject("S1"), "sheet_detection", given);
  CHECK(second.computed.empty() && !second.found.empty() && second.outputs.size() == first.outputs.size());
  for (const auto& [name, object] : second.outputs) CHECK(object->id() == first.outputs.at(name)->id());
  {
    const auto reopened = cl::Dataset::open(folder)->subject("S1");
    std::size_t kept_fields = 0;
    for (const auto& f : reopened->fields()) kept_fields += f->name().find("sheet_") != std::string::npos;
    std::printf("  fields kept with 'sheet_' in their name: %zu (the three outputs)\n", kept_fields);
    CHECK(kept_fields == 3);
  }
  auto refused = [](auto&& f) { try { f(); } catch (const std::exception& e) { std::printf("  refused: %s\n", e.what()); return true; } return false; };
  CHECK(refused([&] { nxr::session::run_pipeline(cl::Dataset::open(folder)->subject("S1"), "sheet_detection", Json{{"volume", "t1 lattice"}, {"field", "t1"}, {"read_shape", Json::array({48, 48, 48})}, {"no_such", 1}}); }));
  CHECK(refused([&] { nxr::session::run_pipeline(cl::Dataset::open(folder)->subject("S1"), "sheet_detection", Json{{"volume", "t1 lattice"}, {"field", "t1"}, {"read_shape", Json::array({20, 48, 48})}}); }));
  return nxrtest::finish("test_pipeline_sheet");
}
