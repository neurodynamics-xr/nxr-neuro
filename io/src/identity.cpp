#include "nxr/io/identity.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "nxr/io/errors.h"
#include "nxr/io/hash.h"

namespace nxr::io {
namespace {
// the value with every object's keys sorted and every real that is a whole number (within int64) written as an integer
Json canonical(const Json& v) {
  if (v.is_object()) {
    std::vector<std::string> keys;
    for (auto it = v.begin(); it != v.end(); ++it) keys.push_back(it.key());
    std::sort(keys.begin(), keys.end());
    Json out = Json::object();
    for (const auto& k : keys) out[k] = canonical(v.at(k));
    return out;
  }
  if (v.is_array()) {
    Json out = Json::array();
    for (const auto& e : v) out.push_back(canonical(e));
    return out;
  }
  if (v.is_number_float()) {
    const double d = v.get<double>();
    if (!std::isfinite(d)) throw Error(code::invalid_argument, "a parameter is not finite: it has no canonical text, so no identity");
    if (d == std::trunc(d) && std::fabs(d) < 9.2e18) return static_cast<std::int64_t>(d);   // 1.0 and 1 are one number; -0.0 is 0
    return v;
  }
  return v;
}
std::string hashed(const Json& record) { return sha256_hex(canonical_json(record)); }
}  // namespace

std::string canonical_json(const Json& value) { return canonical(value).dump(); }

std::string derivation_id(const std::string& operator_id, const Inputs& inputs, const Json& parameters, const std::string& code_version) {
  Json in = Json::object();
  for (const auto& [slot, objects] : inputs) in[slot] = objects;
  return hashed(Json{{"kind", "derivation"}, {"operator", operator_id}, {"inputs", in}, {"parameters", parameters}, {"code", code_version}});
}

std::string made_id(const std::string& derivation_id, const std::string& output) {
  return hashed(Json{{"kind", "made"}, {"derivation", derivation_id}, {"output", output}});
}

std::string import_id(const std::string& path, std::uint64_t size, std::int64_t mtime_ns, const std::string& importer, const std::string& importer_version) {
  return hashed(Json{{"kind", "import"}, {"path", path}, {"size", size}, {"mtime_ns", mtime_ns}, {"importer", importer}, {"version", importer_version}});
}

}  // namespace nxr::io
