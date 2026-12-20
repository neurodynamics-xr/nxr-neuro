// Test helper: a CROSS-SPECTRUM FIELD kept as its draws (layout `factored`: the chunk spectra the pipeline rfft and the flow pipelines store), read back by name: its id and kind, the
// draws' shape and values (float32 [chunks x bins x coordinates x 2], as stored), its producer record and the factors of the product it lies on. For the tests that check what
// a run stored; a pipeline reads it through the runner, never through this.
#pragma once
#include <cstring>
#include <string>
#include <vector>

#include "nxr/io.h"
#include "nxr/io/task/task.h"

namespace nxrtest {
struct StoredDraws {
  std::string id, kind;
  std::vector<std::int64_t> shape;
  std::vector<float> values;
  nxr::io::Json producer;
  std::vector<std::string> factors;   // the product's factors in axis order (coordinates, coordinates, frequency)
};
inline StoredDraws read_draws(nxr::io::SubjectWriter& sub, const std::string& name, bool with_values = true) {
  const nxr::io::task::Subject ts = nxr::io::task::Subject::of(sub);
  const auto node = ts.by_id_or_name(nxr::io::task::Cls::field, name);
  if (!node) throw nxr::io::Error(nxr::io::code::no_such_row, "no field named '" + name + "'");
  StoredDraws s;
  s.id = node->id; s.kind = node->kind.value_or("");
  const nxr::io::Json stored_parts = node->fact("parts_json");   // where each part lives (as text, or read as an object)
  const nxr::io::Json parts = stored_parts.is_string() ? nxr::io::Json::parse(stored_parts.get<std::string>(), nullptr, false) : stored_parts;
  if (node->fact("layout") != nxr::io::Json("factored") || !parts.is_object() || !parts.contains("draws"))
    throw nxr::io::Error(nxr::io::code::invalid_argument, "'" + name + "' is not a field kept as its draws (layout factored)");
  const nxr::io::ArrayReader ar = nxr::io::ArrayReader::open(sub.store(), parts.at("draws").get<std::string>());
  s.shape = ar.shape();
  if (with_values) {
    std::vector<std::int64_t> start(s.shape.size(), 0);
    const std::vector<std::uint8_t> bytes = ar.read(start, s.shape);
    s.values.resize(bytes.size() / sizeof(float));
    std::memcpy(s.values.data(), bytes.data(), bytes.size());
  }
  s.producer = node->producer.is_string() ? nxr::io::Json::parse(node->producer.get<std::string>(), nullptr, false) : node->producer;
  if (!s.producer.is_object()) s.producer = nxr::io::Json::object();
  s.factors = ts.factors(node->manifold_id.value_or(""));
  return s;
}
}  // namespace nxrtest
