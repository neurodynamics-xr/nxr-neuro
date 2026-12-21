// THE REGION OF A STORED CHUNK SPECTRUM (nxr::pipelines::chunk_spectra_region), read from a factored field's draws in the subject package on synthetic data: only the
// run's chunks and the bins of the frequency span asked are read, in their stored float32, with the region's producer record (first bin, bins, chunks, region).
#include <unistd.h>

#include <cstring>
#include <filesystem>

#include "check.h"
#include "nxr/io.h"
#include "nxr/pipelines/reading.h"

using namespace nxr::io;
namespace fs = std::filesystem;

int main() {
  const char* tmp = std::getenv("TMPDIR");
  const fs::path root = fs::path(tmp ? tmp : fs::temp_directory_path().string()) / ("nxr_test_chunk_spectra_region_" + std::to_string(::getpid()));
  fs::remove_all(root);
  struct Cleanup { fs::path p; ~Cleanup() { fs::remove_all(p); } } cleanup{root};
  DatasetWriter ds = create_dataset(root, "demo");
  SubjectWriter sub = SubjectWriter::create(ds, "S1");
  const std::int64_t n = 3;
  const std::string sensors_id = uuid7();
  const std::vector<float> positions = {0, 0, 0, 1, 0, 0, 0, 1, 0};
  sub.compose([&] {
    ManifoldSpec m;
    m.id = sensors_id; m.name = "sensors"; m.path = "sensor/sensors"; m.type = "points"; m.n_vertices = n;
    m.topology = {"none", 0, 1, std::nullopt, {}};
    GeometrySpec g; g.form = "stored"; g.cs_key = "scs"; g.positions_path = "sensor/sensors"; m.geometry = g;
    m.populate = [&](nxr::io::Store&, const std::string&) { sub.write_array("sensor/sensors", view(positions, {n, 3}), {}, std::nullopt, "manifold", sensors_id); };
    sub.manifold(std::move(m));
  });
  // 4 chunks of 16 samples at 8 Hz (bins 0.5 Hz apart), bins 2..7 stored (1 to 3.5 Hz), 3 sensors: value(c, k, x) = c * 100 + k * 10 + x, imaginary part its negative
  const std::int64_t C = 4, K = 6;
  std::vector<float> draws(static_cast<std::size_t>(C * K * n * 2));
  for (std::int64_t c = 0; c < C; ++c)
    for (std::int64_t k = 0; k < K; ++k)
      for (std::int64_t x = 0; x < n; ++x) {
        const std::size_t at = static_cast<std::size_t>(((c * K + k) * n + x) * 2);
        draws[at] = static_cast<float>(c * 100 + k * 10 + x);
        draws[at + 1] = -draws[at];
      }
  Json chunks = Json::array();
  for (std::int64_t c = 0; c < C; ++c) chunks.push_back(Json{{"first", c * 16}, {"samples", 16}});
  const Json producer{{"sfreq", 8.0}, {"transform_samples", 16}, {"first_bin", 2}, {"chunks", chunks}};
  sub.compose([&] {
    FieldSpec f; f.name = "cross"; f.path = "sensor/cross"; f.kind = "cross-spectrum"; f.value_type = "complex"; f.manifold_id = sensors_id;
    f.factored = SparseArrays{{{"draws", view(draws, {C, K, n, 2})}}};
    f.cols.json("producer_json", producer);
    sub.field(std::move(f));
  });
  const std::string path = "sensor/cross/draws";   // where the writer puts a factored field's draws: under its path
  Span span;
  span.s0 = 16; span.s1 = 48;   // chunks 1 and 2
  const Json region{{"chunks", "run"}, {"frequency_span", Json::array({1.5, 3.0})}};   // bins 3, 4, 5
  const auto r = nxr::pipelines::chunk_spectra_region(sub.store(), path, producer, region, span, "test");
  CHECK(r.shape == (std::vector<std::int64_t>{2, 3, n, 2}) && r.first_chunk == 1 && r.end_chunk == 3);
  CHECK(r.values.size() == static_cast<std::size_t>(2 * 3 * n * 2));
  bool same = true;
  for (std::int64_t c = 0; c < 2; ++c)
    for (std::int64_t k = 0; k < 3; ++k)
      for (std::int64_t x = 0; x < n; ++x) {
        const std::size_t at = static_cast<std::size_t>(((c * 3 + k) * n + x) * 2);
        const float want = static_cast<float>((c + 1) * 100 + (k + 1) * 10 + x);
        same = same && r.values[at] == want && r.values[at + 1] == -want;
      }
  CHECK(same);
  CHECK(r.producer.at("first_bin") == 3 && r.producer.at("bins") == 3 && r.producer.at("chunks").size() == 2 && r.producer.at("chunks").at(0).at("first") == 16);
  CHECK(r.producer.at("region") == (Json{{"chunks", Json::array({1, 3})}, {"bins", Json::array({3, 6})}, {"of", Json::array({C, K})}}));
  // the whole of it when no region is asked; a span with no stored chunk refused; a frequency span past the stored bins refused
  CHECK(nxr::pipelines::chunk_spectra_region(sub.store(), path, producer, Json::object(), std::nullopt, "test").shape == (std::vector<std::int64_t>{C, K, n, 2}));
  Span after; after.s0 = 64; after.s1 = 80;
  bool refused = false;
  try { nxr::pipelines::chunk_spectra_region(sub.store(), path, producer, Json{{"chunks", "run"}}, after, "test"); } catch (const Error&) { refused = true; }
  CHECK(refused);
  refused = false;
  try { nxr::pipelines::chunk_spectra_region(sub.store(), path, producer, Json{{"frequency_span", Json::array({0.0, 3.0})}}, std::nullopt, "test"); } catch (const Error&) { refused = true; }
  CHECK(refused);
  return nxrtest::finish("test_chunk_spectra_region");
}
