// AN OPERATOR APPLIED TO A TIME-RESOLVED FIELD, CHUNK BY CHUNK (nxr/session/objects.h, ApplyOverTime), synthetic only:
//   1. compiled from attributes: a kernel (6 channels -> 4 targets, vector3) on a recording (6 channels x 300 samples): its plan, chunks and batch;
//   2. each chunk equals the kernel applied directly to the selected channels' samples (the selection in another order than the kernel's columns), the norm
//      the per-target length, the made fields on (target x the chunk's line), the last chunk partial; a walk visits every chunk once, in order;
//   3. refused: another recording's channels (both ends named), a selection lacking a channel the kernel reads, a chunk that is not 2^n samples, a chunk over the budget.
#include <cmath>
#include <random>
#include <string>

#include "check.h"
#include "nxr/io/classes/classes.h"
#include "nxr/io/errors.h"
#include "nxr/session/objects.h"

namespace cl = nxr::io::classes;
namespace ss = nxr::session;

namespace {
template <class F>
std::string refusal(F&& f) {
  try { f(); } catch (const nxr::io::Error& e) { return e.what(); }
  return "";
}
std::shared_ptr<cl::Manifold> channels_of(int n, const std::string& name) {
  std::vector<double> p(static_cast<std::size_t>(3 * n));
  for (int i = 0; i < 3 * n; ++i) p[static_cast<std::size_t>(i)] = i;
  return cl::Manifold::points(cl::memory_source(std::move(p), {n, 3}), name);
}
}  // namespace

int main() {
  const int C = 6, T = 300, V = 4, K = 6;   // channels, samples, targets, the kernel's channels
  auto channels = channels_of(C, "channels"), other = channels_of(C, "other channels"), targets = channels_of(V, "targets");
  auto line = cl::Manifold::line(T, 1.0 / 100, "s", 0.0, "rec_time");
  std::mt19937 g(7);
  std::normal_distribution<double> n(0, 1);
  std::vector<float> x(static_cast<std::size_t>(C * T));            // x[c][t]
  for (auto& v : x) v = static_cast<float>(n(g));
  std::vector<float> points(x.size());                                // a made field: one value a point, the channels fastest
  for (int c = 0; c < C; ++c)
    for (int t = 0; t < T; ++t) points[static_cast<std::size_t>(t * C + c)] = x[static_cast<std::size_t>(c * T + t)];
  auto recording = cl::Field::made(cl::product({channels, line}), cl::memory_source(points, {C * T}), "rec");
  
  std::vector<float> k(static_cast<std::size_t>(3 * V * K));
  for (auto& v : k) v = static_cast<float>(n(g));
  auto kernel = cl::Operator::made(channels, targets, cl::memory_source(k, {3 * V, K}), "kernel", "0", "0", "vector3");
  // a made operator names no from_selection: its columns are every channel; the selection picks them in another order
  auto picked = cl::Selection::cells(channels, cl::memory_source(std::vector<std::int64_t>{4, 2, 5, 0, 1, 3}, {K}), 0, "picked");

  // 1. compiled
  ss::ApplyOverTime over(kernel, recording, picked, 64, std::int64_t(1) << 20);
  CHECK(over.chunks() == 5 && over.samples_a_chunk() == 64 && over.chunks_a_batch() >= 1);
  CHECK(over.plan()["nodes"].size() == 9 && over.plan()["nodes"][7]["makes"]["value_type"] == "vector3");
  CHECK(over.chunk_at(0) == 0 && over.chunk_at(299) == 4);

  // 2. each chunk = the kernel applied directly
  double worst = 0;
  std::int64_t seen = 0;
  over.walk(0, over.chunks(), [&](const ss::ApplyOverTime::Chunk& c) {
    CHECK(c.index == seen);
    ++seen;
    CHECK(c.samples == (c.index == 4 ? 300 - 256 : 64));
    const auto out = c.output->array("values"), norm = c.norm->array("values");
    CHECK(out->shape() == (std::vector<std::int64_t>{V * c.samples, 3}) && norm->shape() == (std::vector<std::int64_t>{V * c.samples}));
    CHECK(c.output->time_line() && c.output->time_line()->property("n_vertices") == c.samples && c.output->channels()->id() == targets->id());
    const auto* y = static_cast<const float*>(out->data());
    const auto* r = static_cast<const float*>(norm->data());
    for (std::int64_t t = 0; t < c.samples; ++t)
      for (int v = 0; v < V; ++v) {
        double length = 0;
        for (int q = 0; q < 3; ++q) {
          double direct = 0;
          for (int j = 0; j < K; ++j) direct += double(k[static_cast<std::size_t>((3 * v + q) * K + j)]) * x[static_cast<std::size_t>(j * T + c.first_sample + t)];
          worst = std::max(worst, std::abs(direct - y[(t * V + v) * 3 + q]));
          length += direct * direct;
        }
        worst = std::max(worst, std::abs(std::sqrt(length) - r[t * V + v]));
      }
  });
  CHECK(seen == 5 && worst < 1e-5);

  // 3. refused, from attributes, before anything is read
  auto elsewhere = cl::Field::made(cl::product({other, line}), cl::memory_source(points, {C * T}), "rec2");
  const std::string ends = refusal([&] { ss::ApplyOverTime(kernel, elsewhere, picked); });
  CHECK(ends.find("'kernel' maps from 'channels'") != std::string::npos && ends.find("'rec2' lies on 'other channels'") != std::string::npos);
  const std::string lacks = refusal([&] { ss::ApplyOverTime(kernel, recording, cl::Selection::cells(channels, cl::memory_source(std::vector<std::int64_t>{0, 1, 2, 3, 5}, {5}), 0, "four")); });
  CHECK(lacks.find("lacks channel 4") != std::string::npos);
  CHECK(refusal([&] { ss::ApplyOverTime(kernel, recording, picked, 100); }).find("2^n") != std::string::npos);
  CHECK(refusal([&] { ss::ApplyOverTime(kernel, recording, picked, 64, 1000); }).find("over the budget") != std::string::npos);
  return nxrtest::finish("test_apply_over_time");
}
